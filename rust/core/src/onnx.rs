//! ONNX Runtime embedding provider using all-MiniLM-L6-v2.
//!
//! Loads a BERT-based sentence-transformer model exported to ONNX format and
//! runs inference locally on CPU. Produces 384-dimensional L2-normalized
//! embeddings suitable for cosine similarity search.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Value as OrtValue;
use tokenizers::{EncodeOptions, Tokenizer, TruncationParams};

use crate::purpose::check_marking_is_decided;
use crate::EmbeddingProvider;
use crate::{Error, Prefixes, Purpose, Result};

/// Configuration for the ONNX embedding provider.
#[derive(Debug, Clone)]
pub struct OnnxEmbeddingConfig {
    /// Directory containing `model.onnx` and `tokenizer.json`.
    pub model_dir: PathBuf,
    /// Maximum sequence length (tokens), special tokens included. Texts are
    /// truncated to this by the tokenizer, which keeps the end-of-sequence
    /// token a model's training inputs always ended with.
    /// Default: [`DEFAULT_ONNX_MAX_SEQ_LENGTH`] (256, all-MiniLM-L6-v2). Set it
    /// to match the model in `model_dir` — 128 for the multilingual MiniLM.
    pub max_seq_length: usize,
    /// Batch size for inference. Default: 32.
    pub batch_size: usize,
    /// Number of intra-op threads for ONNX Runtime. 0 = auto.
    pub num_threads: usize,
    /// Output embedding dimension of the model, validated against the ONNX
    /// output. Default: [`DEFAULT_ONNX_EMBEDDING_DIM`] (384, all-MiniLM-L6-v2).
    /// Set this to match a different local model.
    pub embedding_dim: usize,
    /// Reported by [`EmbeddingProvider::name`]. `None` derives it from the
    /// directory name, which is what identifies the model in practice — the
    /// provider loads whatever `model_dir` contains, so a hard-coded name lies
    /// as soon as anyone points it at a different model.
    pub model_name: Option<String>,
    /// How this model wants a query told apart from a document.
    ///
    /// Default [`Prefixes::Symmetric`], which is right for all-MiniLM and
    /// wrong for E5, BGE and Arctic-embed — so [`OnnxEmbeddingProvider::new`]
    /// REFUSES a model whose name says it is one of those while this is left
    /// at the default. The refusal names what to set instead. See
    /// [`Purpose`] for why a default that guesses would be worse than a
    /// refusal.
    pub prefixes: Prefixes,
}

impl Default for OnnxEmbeddingConfig {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::from("./models/embedding"),
            max_seq_length: DEFAULT_ONNX_MAX_SEQ_LENGTH,
            batch_size: 32,
            num_threads: 0,
            embedding_dim: DEFAULT_ONNX_EMBEDDING_DIM,
            model_name: None,
            prefixes: Prefixes::Symmetric,
        }
    }
}

/// ONNX-based embedding provider for sentence-transformer models.
///
/// Implements the full BERT inference pipeline:
/// 1. Tokenize with HuggingFace tokenizer
/// 2. Pad to max length in batch
/// 3. Run ONNX session with input_ids + attention_mask + token_type_ids
/// 4. Mean-pool hidden states (attention-masked)
/// 5. L2-normalize
///
/// Inference is CPU-bound, so each chunk runs on tokio's blocking pool
/// (`spawn_blocking`), and the session lock is taken only there. It ran on
/// the calling task under a blocking mutex: a large ingest occupied an async
/// worker for seconds, every concurrent call blocked another one on the lock,
/// and a server with as many such requests as workers answered nothing, its
/// health check included. Calling `embed` therefore needs a tokio runtime.
pub struct OnnxEmbeddingProvider {
    inner: Arc<Inner>,
    /// Precomputed because `name()` returns a borrow.
    name: String,
}

/// What a blocking inference task needs, shared with it by `Arc`.
struct Inner {
    session: Mutex<Session>,
    tokenizer: Tokenizer,
    /// Truncation, set once at load (see [`encode_options`]): a loaded
    /// tokenizer is read-only, so it travels with every encode.
    encode: EncodeOptions,
    config: OnnxEmbeddingConfig,
}

impl std::fmt::Debug for OnnxEmbeddingProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxEmbeddingProvider")
            .field("config", &self.inner.config)
            .finish_non_exhaustive()
    }
}

/// Output dimensionality of the shipped all-MiniLM-L6-v2 model. Default for
/// [`OnnxEmbeddingConfig::embedding_dim`]; override it for a different model.
pub const DEFAULT_ONNX_EMBEDDING_DIM: usize = 384;

/// Sequence length of the shipped all-MiniLM-L6-v2 model, in tokens. Default for
/// [`OnnxEmbeddingConfig::max_seq_length`].
///
/// A PER-MODEL property, and one that differs between models of the same
/// dimensionality: paraphrase-multilingual-MiniLM-L12-v2 is also 384-dim but its
/// sequence length is 128. Getting it wrong is silent — an XLM-R encoder has 512
/// position embeddings, so it accepts the longer input and merely leaves the
/// distribution it was trained on.
pub const DEFAULT_ONNX_MAX_SEQ_LENGTH: usize = 256;

/// Bytes read from each end of the model file when fingerprinting it.
const FINGERPRINT_EDGE_BYTES: usize = 64 * 1024;

/// A short, stable fingerprint of the model file at `path`.
///
/// Hashes the file *length* plus the leading and trailing
/// [`FINGERPRINT_EDGE_BYTES`], rather than the whole file: a sentence-transformer
/// model is 90 MB - 470 MB and this runs on every provider construction, so a
/// full hash would cost far more than it buys. Two distinct models differ in
/// length essentially always, and the ONNX protobuf header (graph name, input
/// and output shapes, first initializers) sits in the leading bytes — so the
/// combination discriminates every model swap this guard is meant to catch. It
/// is deliberately NOT a tamper-proof checksum: the threat here is an operator
/// silently replacing a model, not an adversary forging one.
///
/// Uses blake3 rather than [`std::hash::DefaultHasher`] because the value is
/// persisted and compared across processes; `DefaultHasher` is explicitly not
/// stable across Rust releases.
fn model_fingerprint(path: &std::path::Path) -> std::io::Result<String> {
    use std::io::{Read, Seek, SeekFrom};

    let mut file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();

    let mut hasher = blake3::Hasher::new();
    hasher.update(&len.to_le_bytes());

    let edge = FINGERPRINT_EDGE_BYTES.min(len as usize);
    let mut buf = vec![0u8; edge];

    file.read_exact(&mut buf)?;
    hasher.update(&buf);

    // Skip the tail read when the file is small enough that it would re-hash
    // bytes already covered above.
    if len as usize > edge * 2 {
        file.seek(SeekFrom::End(-(edge as i64)))?;
        file.read_exact(&mut buf)?;
        hasher.update(&buf);
    }

    Ok(hasher.finalize().to_hex()[..12].to_string())
}

impl OnnxEmbeddingProvider {
    /// Create a new ONNX embedding provider.
    ///
    /// Loads `model.onnx` and `tokenizer.json` from `config.model_dir`.
    /// Fails fast if files are missing or the model cannot be loaded.
    pub fn new(config: OnnxEmbeddingConfig) -> Result<Self> {
        let model_path = config.model_dir.join("model.onnx");
        let tokenizer_path = config.model_dir.join("tokenizer.json");

        if !model_path.exists() {
            return Err(Error::EmbeddingError(format!(
                "ONNX model not found at {}",
                model_path.display()
            )));
        }
        if !tokenizer_path.exists() {
            return Err(Error::EmbeddingError(format!(
                "Tokenizer not found at {}",
                tokenizer_path.display()
            )));
        }

        let mut builder = Session::builder()
            .map_err(|e| {
                Error::EmbeddingError(format!("Failed to create ONNX session builder: {e}"))
            })?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| Error::EmbeddingError(format!("Failed to set optimization level: {e}")))?;

        if config.num_threads > 0 {
            builder = builder
                .with_intra_threads(config.num_threads)
                .map_err(|e| Error::EmbeddingError(format!("Failed to set thread count: {e}")))?;
        }

        let session = builder.commit_from_file(&model_path).map_err(|e| {
            Error::EmbeddingError(format!(
                "Failed to load ONNX model from {}: {e}",
                model_path.display()
            ))
        })?;

        let tokenizer = tokenizers::from_file(&tokenizer_path).map_err(|e| {
            Error::EmbeddingError(format!(
                "Failed to load tokenizer from {}: {e}",
                tokenizer_path.display()
            ))
        })?;
        let encode = encode_options(&tokenizer, config.max_seq_length);

        tracing::info!(
            model = %model_path.display(),
            dim = config.embedding_dim,
            max_seq = config.max_seq_length,
            "ONNX embedding provider loaded"
        );

        let label = config.model_name.clone().unwrap_or_else(|| {
            config
                .model_dir
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "unknown".to_string())
        });
        // Before anything is embedded: a model whose name says it marks a query
        // differently, left configured as symmetric, is refused here rather
        // than allowed to write a space it will later be searched against with
        // the wrong marking. The label is what we have to go on — the caller's
        // `model_name`, or the directory.
        check_marking_is_decided(&label, &config.prefixes)?;

        // The label alone does NOT identify the model: the conventional
        // `model_dir` is `models/embedding`, so swapping the model files in
        // place (e.g. all-MiniLM-L6-v2 -> paraphrase-multilingual-MiniLM-L12-v2,
        // both 384-dim) leaves the label — and therefore `name()` — unchanged.
        // Downstream, `name()` is what a stored vector space is pinned to, and
        // an unnoticed swap silently invalidates every vector already indexed
        // without tripping the dimension check. So fold in a fingerprint of the
        // bytes actually loaded.
        //
        // The marking convention is in there for the same reason: vectors
        // written with `"passage: "` in front of them and searched with a
        // query marked some other way sit in different regions of the space,
        // and that is a defect in the DATA — it outlives the deployment that
        // caused it.
        let name = match model_fingerprint(&model_path) {
            Ok(fp) => format!("onnx:{label}@{fp}/{}", config.prefixes.recipe()),
            // A fingerprint failure must not stop a provider that otherwise
            // loaded: degrade to the unpinned name and say so, since the
            // vector-space guard downstream is only as good as this string.
            Err(e) => {
                tracing::warn!(
                    model = %model_path.display(),
                    error = %e,
                    "could not fingerprint the ONNX model; \
                     the reported name cannot distinguish a model swap in place"
                );
                format!("onnx:{label}/{}", config.prefixes.recipe())
            }
        };
        Ok(Self {
            inner: Arc::new(Inner {
                session: Mutex::new(session),
                tokenizer,
                encode,
                config,
            }),
            name,
        })
    }

    /// Attention-masked mean pooling over the sequence dimension.
    ///
    /// For each sample in the batch:
    ///   embedding[d] = sum(hidden[t][d] * mask[t]) / sum(mask[t])
    fn mean_pool(
        hidden_states: &[f32],
        attention_mask: &[i64],
        batch: usize,
        seq_len: usize,
        dim: usize,
    ) -> Vec<Vec<f32>> {
        let mut results = Vec::with_capacity(batch);

        for b in 0..batch {
            let mut embedding = vec![0.0f32; dim];
            let mut mask_sum = 0.0f32;

            for t in 0..seq_len {
                let mask_val = attention_mask[b * seq_len + t] as f32;
                if mask_val > 0.0 {
                    mask_sum += mask_val;
                    let offset = (b * seq_len + t) * dim;
                    for d in 0..dim {
                        embedding[d] += hidden_states[offset + d] * mask_val;
                    }
                }
            }

            // Divide by mask sum (avoid division by zero)
            if mask_sum > 0.0 {
                for v in &mut embedding {
                    *v /= mask_sum;
                }
            }

            results.push(embedding);
        }

        results
    }

    /// L2-normalize an embedding vector in-place.
    fn l2_normalize(embedding: &mut [f32]) {
        let norm: f32 = embedding.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in embedding.iter_mut() {
                *v /= norm;
            }
        }
    }
}

impl Inner {
    /// Run inference on a batch of texts (synchronous, CPU-bound).
    fn infer_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let (input_ids, attention_mask, token_type_ids, batch, seq_len) =
            tokenize_batch(&self.tokenizer, &self.encode, texts)?;

        // Create ONNX input tensors [batch, seq_len]
        let shape = vec![batch as i64, seq_len as i64];

        let ids_tensor = OrtValue::from_array((shape.clone(), input_ids)).map_err(|e| {
            Error::EmbeddingError(format!("Failed to create input_ids tensor: {e}"))
        })?;
        let mask_tensor =
            OrtValue::from_array((shape.clone(), attention_mask.clone())).map_err(|e| {
                Error::EmbeddingError(format!("Failed to create attention_mask tensor: {e}"))
            })?;
        let type_tensor = OrtValue::from_array((shape, token_type_ids)).map_err(|e| {
            Error::EmbeddingError(format!("Failed to create token_type_ids tensor: {e}"))
        })?;

        // Run ONNX inference
        let mut session = self
            .session
            .lock()
            .map_err(|e| Error::EmbeddingError(format!("Session lock poisoned: {e}")))?;
        let outputs = session
            .run(ort::inputs![
                "input_ids" => ids_tensor,
                "attention_mask" => mask_tensor,
                "token_type_ids" => type_tensor
            ])
            .map_err(|e| Error::EmbeddingError(format!("ONNX inference failed: {e}")))?;

        // Extract last_hidden_state: [batch, seq_len, hidden_dim]
        let output_value = outputs
            .get("last_hidden_state")
            .ok_or_else(|| {
                // Fall back to first output
                outputs
                    .iter()
                    .next()
                    .map(|(name, _)| name.to_string())
                    .ok_or_else(|| {
                        Error::EmbeddingError("No output tensor found in ONNX model".to_string())
                    })
            })
            .or_else(|res| match res {
                Ok(name) => outputs.get(&name).ok_or_else(|| {
                    Error::EmbeddingError("Failed to get output tensor".to_string())
                }),
                Err(e) => Err(e),
            })?;

        let (tensor_shape, tensor_data) = output_value
            .try_extract_tensor::<f32>()
            .map_err(|e| Error::EmbeddingError(format!("Failed to extract output tensor: {e}")))?;

        // Shape derefs to &[i64]
        let shape_dims: &[i64] = tensor_shape;
        if shape_dims.len() != 3 {
            return Err(Error::EmbeddingError(format!(
                "Expected 3D output tensor [batch, seq, dim], got shape {:?}",
                shape_dims
            )));
        }

        let out_batch = shape_dims[0] as usize;
        let out_seq = shape_dims[1] as usize;
        let out_dim = shape_dims[2] as usize;

        if out_batch != batch {
            return Err(Error::EmbeddingError(format!(
                "Output batch size mismatch: expected {batch}, got {out_batch}"
            )));
        }
        let expected_dim = self.config.embedding_dim;
        if out_dim != expected_dim {
            return Err(Error::EmbeddingError(format!(
                "Output dimension mismatch: expected {expected_dim}, got {out_dim}"
            )));
        }

        let hidden_states: Vec<f32> = tensor_data.to_vec();

        // Mean pool with attention mask
        let mut embeddings = OnnxEmbeddingProvider::mean_pool(
            &hidden_states,
            &attention_mask,
            batch,
            out_seq,
            out_dim,
        );

        // L2-normalize each embedding
        for emb in &mut embeddings {
            OnnxEmbeddingProvider::l2_normalize(emb);
        }

        Ok(embeddings)
    }
}

/// Encode options that truncate at `max_seq_length`, or at the tokenizer's own
/// limit if `tokenizer.json` declares a shorter one.
///
/// The tokenizer reserves room for the special tokens, so a long text keeps its
/// end-of-sequence token. Slicing the ids by hand after encoding dropped it
/// whenever `max_seq_length` was below the tokenizer's own truncation, or the
/// tokenizer had none: the model then pooled a sequence shaped unlike any it
/// was trained on. The shorter limit wins because the file's limit is the
/// model's: the crate default (256) must not lengthen a 128-token model's input.
fn encode_options(tokenizer: &Tokenizer, max_seq_length: usize) -> EncodeOptions {
    let params = match tokenizer.get_truncation() {
        Some(own) => own
            .clone()
            .with_max_length(own.max_length.min(max_seq_length)),
        None => TruncationParams::new(max_seq_length),
    };
    EncodeOptions::default().with_truncation(params)
}

/// Tokenize a batch of texts, returning padded (input_ids, attention_mask, token_type_ids).
///
/// All tensors are `[batch, max_len]` with i64 dtype (BERT ONNX expectation).
/// Truncation is in `options` (see [`encode_options`]); padding positions are
/// masked out, so their id never reaches a pooled position.
#[allow(clippy::type_complexity)]
fn tokenize_batch(
    tokenizer: &Tokenizer,
    options: &EncodeOptions,
    texts: &[String],
) -> Result<(Vec<i64>, Vec<i64>, Vec<i64>, usize, usize)> {
    let mut encodings = Vec::with_capacity(texts.len());
    for text in texts {
        let encoding = tokenizer
            .encode(text.as_str(), options)
            .wait()
            .map_err(|e| Error::EmbeddingError(format!("Tokenizer encode failed: {e}")))?
            .pop()
            .ok_or_else(|| Error::EmbeddingError("Tokenizer returned no encoding".to_string()))?;
        encodings.push(encoding);
    }

    let max_len = encodings.iter().map(|e| e.len()).max().unwrap_or(1).max(1);
    let batch = encodings.len();
    let mut input_ids = Vec::with_capacity(batch * max_len);
    let mut attention_mask = Vec::with_capacity(batch * max_len);
    let mut token_type_ids = Vec::with_capacity(batch * max_len);

    for enc in &encodings {
        let len = enc.ids().len();
        input_ids.extend(enc.ids().iter().map(|&v| v as i64));
        // Absent means every position is real, and of the first segment.
        match enc.attention_mask() {
            Some(mask) => attention_mask.extend(mask.iter().map(|&v| v as i64)),
            None => attention_mask.extend(std::iter::repeat_n(1i64, len)),
        }
        match enc.type_ids() {
            Some(types) => token_type_ids.extend(types.iter().map(|&v| v as i64)),
            None => token_type_ids.extend(std::iter::repeat_n(0i64, len)),
        }
        for _ in len..max_len {
            input_ids.push(0i64);
            attention_mask.push(0i64);
            token_type_ids.push(0i64);
        }
    }

    Ok((input_ids, attention_mask, token_type_ids, batch, max_len))
}

#[async_trait]
impl EmbeddingProvider for OnnxEmbeddingProvider {
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        // A model that marks a query differently cannot be handed a batch
        // with no purpose. There is no safe default: marking them all as
        // passages embeds queries in the wrong region, and marking none
        // throws away what the model was trained on. Both are silent, so this
        // refuses — and it refuses on the first call after someone configures
        // such a model, while they are still looking.
        if let Prefixes::PerPurpose { .. } = self.inner.config.prefixes {
            return Err(Error::Permanent(format!(
                "{} marks a query differently from a document, so `embed` cannot \
                 know what to do with these texts. Call `embed_for(texts, \
                 Purpose::Document)` or `embed_for(texts, Purpose::Query)`. If \
                 your own code already marks them, configure the provider with \
                 `Prefixes::CallerApplies`",
                self.name
            )));
        }
        self.infer(texts).await
    }

    async fn embed_for(&self, texts: &[String], purpose: Purpose) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        // `apply` refuses a text that already carries the prefix, which is
        // what a product marking its own texts AND a provider configured to
        // mark them produces.
        let marked = self.inner.config.prefixes.apply(texts, purpose)?;
        self.infer(&marked).await
    }

    fn dims(&self) -> usize {
        self.inner.config.embedding_dim
    }

    fn name(&self) -> &str {
        &self.name
    }
}

impl OnnxEmbeddingProvider {
    /// Tokenize and run the model, in batches, off the async workers.
    async fn infer(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        // Process in batches to limit memory usage
        let mut all_embeddings = Vec::with_capacity(texts.len());

        for chunk in texts.chunks(self.inner.config.batch_size) {
            let inner = Arc::clone(&self.inner);
            let batch_texts: Vec<String> = chunk.to_vec();
            // CPU-bound: on the blocking pool, never on an async worker.
            let embeddings = tokio::task::spawn_blocking(move || inner.infer_batch(&batch_texts))
                .await
                .map_err(|e| Error::EmbeddingError(format!("ONNX inference task failed: {e}")))??;
            all_embeddings.extend(embeddings);
        }

        Ok(all_embeddings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// Path to the model directory (shared with kumbukumbu-asmis).
    fn model_dir() -> PathBuf {
        if let Ok(dir) = std::env::var("KUMBUKUMBU_EMBEDDING_MODEL_DIR") {
            return PathBuf::from(dir);
        }
        // Try several known locations
        let candidates = [
            PathBuf::from("/workspace/_KUMBUKUMBU/kumbukumbu-asmis/models/embedding"),
            PathBuf::from("../../../kumbukumbu-asmis/models/embedding"),
        ];
        for p in &candidates {
            if p.join("model.onnx").exists() && p.join("tokenizer.json").exists() {
                return p.clone();
            }
        }
        // Fallback — tests will fail with a clear message
        candidates[0].clone()
    }

    fn has_ort_runtime() -> bool {
        // Check if ORT dynamic library is available
        std::env::var("ORT_DYLIB_PATH").is_ok()
            || Path::new("/usr/lib/libonnxruntime.so").exists()
            || Path::new("/usr/local/lib/libonnxruntime.so").exists()
    }

    #[test]
    fn test_config_defaults() {
        let config = OnnxEmbeddingConfig::default();
        assert_eq!(config.max_seq_length, 256);
        assert_eq!(config.batch_size, 32);
        assert_eq!(config.num_threads, 0);
    }

    #[test]
    fn test_embedding_dim_is_configurable() {
        // Default is the shipped all-MiniLM-L6-v2 dimension...
        assert_eq!(
            OnnxEmbeddingConfig::default().embedding_dim,
            DEFAULT_ONNX_EMBEDDING_DIM
        );
        assert_eq!(DEFAULT_ONNX_EMBEDDING_DIM, 384);
        // ...but a different local model can override it.
        let cfg = OnnxEmbeddingConfig {
            embedding_dim: 768,
            ..Default::default()
        };
        assert_eq!(cfg.embedding_dim, 768);
    }

    /// Write `bytes` to a uniquely-named scratch file and return its path.
    fn scratch_file(tag: &str, bytes: &[u8]) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "kk-embeddings-fingerprint-{}-{}.bin",
            tag,
            std::process::id()
        ));
        std::fs::write(&path, bytes).expect("scratch file is writable");
        path
    }

    /// The property the vector-space guard depends on: swapping the model bytes
    /// at an unchanged path must change the fingerprint. Same-length content is
    /// the hard case — a length-only check would pass it.
    #[test]
    fn fingerprint_changes_when_the_bytes_change_at_the_same_path() {
        let path = scratch_file("swap", &vec![b'A'; 4096]);
        let before = model_fingerprint(&path).expect("fingerprint of the first model");

        std::fs::write(&path, vec![b'B'; 4096]).expect("model swapped in place");
        let after = model_fingerprint(&path).expect("fingerprint of the second model");

        assert_ne!(
            before, after,
            "a model swap in place must be visible in the fingerprint"
        );
        std::fs::remove_file(&path).ok();
    }

    /// Same bytes, repeated calls, distinct processes: the value is persisted and
    /// compared later, so it must not drift.
    #[test]
    fn fingerprint_is_stable_for_identical_content() {
        let a = scratch_file("stable-a", b"identical model bytes");
        let b = scratch_file("stable-b", b"identical model bytes");

        let fa = model_fingerprint(&a).expect("fingerprint a");
        assert_eq!(fa, model_fingerprint(&a).expect("fingerprint a again"));
        assert_eq!(fa, model_fingerprint(&b).expect("fingerprint b"));

        std::fs::remove_file(&a).ok();
        std::fs::remove_file(&b).ok();
    }

    /// Files shorter than one edge window must not panic on the tail read.
    #[test]
    fn fingerprint_handles_files_smaller_than_the_edge_window() {
        let tiny = scratch_file("tiny", b"x");
        let empty = scratch_file("empty", b"");

        assert!(model_fingerprint(&tiny).is_ok());
        assert!(model_fingerprint(&empty).is_ok());
        assert_ne!(
            model_fingerprint(&tiny).unwrap(),
            model_fingerprint(&empty).unwrap(),
            "length alone must still separate these"
        );

        std::fs::remove_file(&tiny).ok();
        std::fs::remove_file(&empty).ok();
    }

    #[test]
    fn test_missing_model_dir() {
        let config = OnnxEmbeddingConfig {
            model_dir: PathBuf::from("/nonexistent/path"),
            ..Default::default()
        };
        let result = OnnxEmbeddingProvider::new(config);
        assert!(result.is_err());
        let err_msg = format!("{}", result.unwrap_err());
        assert!(err_msg.contains("not found"), "Error: {err_msg}");
    }

    #[test]
    fn test_l2_normalize() {
        let mut v = vec![3.0, 4.0];
        OnnxEmbeddingProvider::l2_normalize(&mut v);
        assert!((v[0] - 0.6).abs() < 1e-6);
        assert!((v[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn test_l2_normalize_zero() {
        let mut v = vec![0.0, 0.0, 0.0];
        OnnxEmbeddingProvider::l2_normalize(&mut v);
        assert_eq!(v, vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_mean_pool_basic() {
        // batch=1, seq_len=2, dim=3
        // hidden_states: [[1,2,3], [4,5,6]]
        // attention_mask: [1, 1]
        // expected: [(1+4)/2, (2+5)/2, (3+6)/2] = [2.5, 3.5, 4.5]
        let hidden = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mask = vec![1i64, 1];
        let result = OnnxEmbeddingProvider::mean_pool(&hidden, &mask, 1, 2, 3);
        assert_eq!(result.len(), 1);
        assert!((result[0][0] - 2.5).abs() < 1e-6);
        assert!((result[0][1] - 3.5).abs() < 1e-6);
        assert!((result[0][2] - 4.5).abs() < 1e-6);
    }

    #[test]
    fn test_mean_pool_with_padding() {
        // batch=1, seq_len=3, dim=2
        // hidden_states: [[1,2], [3,4], [99,99]]  (last is padding)
        // attention_mask: [1, 1, 0]
        // expected: [(1+3)/2, (2+4)/2] = [2.0, 3.0]
        let hidden = vec![1.0, 2.0, 3.0, 4.0, 99.0, 99.0];
        let mask = vec![1i64, 1, 0];
        let result = OnnxEmbeddingProvider::mean_pool(&hidden, &mask, 1, 3, 2);
        assert_eq!(result.len(), 1);
        assert!((result[0][0] - 2.0).abs() < 1e-6);
        assert!((result[0][1] - 3.0).abs() < 1e-6);
    }

    #[tokio::test]
    #[ignore = "requires ORT runtime library and model files"]
    async fn test_onnx_embed_single() {
        if !has_ort_runtime() {
            eprintln!("Skipping: ORT runtime not available");
            return;
        }

        let config = OnnxEmbeddingConfig {
            model_dir: model_dir(),
            ..Default::default()
        };
        let provider = OnnxEmbeddingProvider::new(config).expect("Failed to load model");

        let texts = vec!["Hello world".to_string()];
        let embeddings = provider.embed(&texts).await.expect("Embedding failed");

        assert_eq!(embeddings.len(), 1);
        assert_eq!(embeddings[0].len(), DEFAULT_ONNX_EMBEDDING_DIM);

        // Should be L2-normalized (norm ≈ 1.0)
        let norm: f32 = embeddings[0].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "Norm = {norm}, expected ~1.0");
    }

    #[tokio::test]
    #[ignore = "requires ORT runtime library and model files"]
    async fn test_onnx_embed_batch() {
        if !has_ort_runtime() {
            return;
        }

        let config = OnnxEmbeddingConfig {
            model_dir: model_dir(),
            ..Default::default()
        };
        let provider = OnnxEmbeddingProvider::new(config).expect("Failed to load model");

        let texts = vec![
            "The cat sat on the mat".to_string(),
            "Machine learning is fascinating".to_string(),
            "Rust is a systems programming language".to_string(),
        ];
        let embeddings = provider
            .embed(&texts)
            .await
            .expect("Batch embedding failed");

        assert_eq!(embeddings.len(), 3);
        for emb in &embeddings {
            assert_eq!(emb.len(), DEFAULT_ONNX_EMBEDDING_DIM);
        }

        // Semantically similar texts should have higher cosine similarity
        // than dissimilar ones (basic sanity check)
    }

    /// A tokenizer with `[CLS] … [SEP]` around every text, as a BERT-family
    /// `tokenizer.json` has, and `truncation` as given — written as such a
    /// file, which is the form this crate loads.
    fn bracketing_tokenizer(truncation: &str) -> Tokenizer {
        let special = |id: u32, content: &str| {
            format!(
                r#"{{"id":{id},"content":"{content}","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}"#
            )
        };
        let json = format!(
            r#"{{"version":"1.0","truncation":{truncation},"padding":null,
            "added_tokens":[{},{},{}],
            "normalizer":null,"pre_tokenizer":{{"type":"Whitespace"}},
            "post_processor":{{"type":"TemplateProcessing",
              "single":[{{"SpecialToken":{{"id":"[CLS]","type_id":0}}}},{{"Sequence":{{"id":"A","type_id":0}}}},{{"SpecialToken":{{"id":"[SEP]","type_id":0}}}}],
              "pair":[{{"SpecialToken":{{"id":"[CLS]","type_id":0}}}},{{"Sequence":{{"id":"A","type_id":0}}}},{{"SpecialToken":{{"id":"[SEP]","type_id":0}}}},{{"Sequence":{{"id":"B","type_id":1}}}},{{"SpecialToken":{{"id":"[SEP]","type_id":1}}}}],
              "special_tokens":{{"[CLS]":{{"id":"[CLS]","ids":[1],"tokens":["[CLS]"]}},"[SEP]":{{"id":"[SEP]","ids":[2],"tokens":["[SEP]"]}}}}}},
            "decoder":null,
            "model":{{"type":"WordLevel","vocab":{{"[UNK]":0,"[CLS]":1,"[SEP]":2,"word":3}},"unk_token":"[UNK]"}}}}"#,
            special(0, "[UNK]"),
            special(1, "[CLS]"),
            special(2, "[SEP]"),
        );
        tokenizers::from_str(&json).expect("word-level tokenizer")
    }

    /// A text longer than `max_seq_length` keeps its end token: the model was
    /// trained on sequences that always end with it.
    #[test]
    fn a_truncated_text_keeps_its_end_token() {
        let tokenizer = bracketing_tokenizer("null");
        let options = encode_options(&tokenizer, 8);
        let long = vec!["word"; 50].join(" ");

        let (ids, mask, _, batch, len) =
            tokenize_batch(&tokenizer, &options, &[long, "word".to_string()]).expect("tokenized");

        assert_eq!((batch, len), (2, 8));
        assert_eq!(ids[0], 1, "starts with [CLS]");
        assert_eq!(ids[7], 2, "ends with [SEP], not with the content");
        // The short text is padded and its padding masked out.
        assert_eq!(&ids[8..11], &[1, 3, 2]);
        assert_eq!(&mask[8..16], &[1, 1, 1, 0, 0, 0, 0, 0]);
    }

    /// A limit in `tokenizer.json` shorter than `max_seq_length` is kept: it
    /// is the model's, and the crate default must not lengthen it.
    #[test]
    fn the_tokenizer_own_shorter_limit_is_kept() {
        let tokenizer = bracketing_tokenizer(
            r#"{"direction":"Right","max_length":6,"strategy":"LongestFirst","stride":0}"#,
        );
        let options = encode_options(&tokenizer, 256);
        let long = vec!["word"; 50].join(" ");

        let (ids, _, _, _, len) = tokenize_batch(&tokenizer, &options, &[long]).expect("tokenized");

        assert_eq!(len, 6);
        assert_eq!(ids[5], 2, "still ends with [SEP]");
    }

    /// Inference must not occupy the async worker: on a runtime with ONE
    /// worker, a ticking task keeps ticking while a large batch is embedded.
    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    #[ignore = "requires ORT runtime library and model files"]
    async fn inference_leaves_the_async_worker_free() {
        // Unguarded, `Session::builder()` deadlocks against an old dylib.
        if !has_ort_runtime() {
            return;
        }
        let provider = Arc::new(
            OnnxEmbeddingProvider::new(OnnxEmbeddingConfig {
                model_dir: model_dir(),
                ..Default::default()
            })
            .expect("Failed to load model"),
        );

        let ticks = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let ticker = {
            let ticks = Arc::clone(&ticks);
            tokio::spawn(async move {
                let mut every = tokio::time::interval(std::time::Duration::from_millis(10));
                // A blocked worker must show as missing ticks, not as a burst
                // of catch-up ticks once it is free again.
                every.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                loop {
                    every.tick().await;
                    ticks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            })
        };
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        let before = ticks.load(std::sync::atomic::Ordering::Relaxed);

        let texts: Vec<String> = (0..200)
            .map(|i| format!("sentence number {i} about pumps, tanks and valves"))
            .collect();
        let started = std::time::Instant::now();
        // Spawned, so the call runs on the runtime's one worker as a request
        // handler's would; the test body itself runs on a thread of its own.
        tokio::spawn(async move { provider.embed(&texts).await })
            .await
            .expect("embed task")
            .expect("embedded");
        let elapsed = started.elapsed();
        let during = ticks.load(std::sync::atomic::Ordering::Relaxed) - before;
        ticker.abort();

        // At least half the ticks the call's duration allows.
        let expected = (elapsed.as_millis() / 10) as usize;
        assert!(
            during * 2 >= expected,
            "{during} ticks in {elapsed:?}: the worker was blocked"
        );
    }

    #[tokio::test]
    #[ignore = "requires ORT runtime library and model files"]
    async fn test_onnx_embed_empty() {
        if !has_ort_runtime() {
            return;
        }

        let config = OnnxEmbeddingConfig {
            model_dir: model_dir(),
            ..Default::default()
        };
        let provider = OnnxEmbeddingProvider::new(config).expect("Failed to load model");

        let texts: Vec<String> = vec![];
        let embeddings = provider.embed(&texts).await.expect("Empty embed failed");
        assert!(embeddings.is_empty());
    }
}
