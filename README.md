# kumbukumbu-embeddings

Embedding providers behind one trait. Local ONNX models, OpenAI-compatible
services and Google Gemini, with caching, retry and rate limiting. It is the
embedding layer of [kumbukumbu-asmis](https://github.com/kionowo/kumbukumbu-asmis)
(memory) and [kumbukumbu-rag](https://github.com/kionowo/kumbukumbu-rag)
(retrieval), which both build on it.

```rust
use kumbukumbu_embeddings::{Backend, EmbeddingProvider, Provider, Selection};

// The configuration, here as a lookup; `Selection::from_env` reads the process
// environment instead.
let config = |name: &str| match name {
    "APP_EMBEDDING_PROVIDER" => Some("mistral".to_string()),
    "MISTRAL_API_KEY" => Some("your-key".to_string()),
    _ => None,
};
let selection = Selection::from_lookup("APP_EMBEDDING", config)?;
assert_eq!(selection.backend, Backend::Remote(Provider::Mistral));

let provider = selection.build()?; // nothing is sent until you embed
assert_eq!(provider.dims(), 1024);
# Ok::<(), kumbukumbu_embeddings::Error>(())
```

## Using it

```bash
cargo add kumbukumbu-embeddings
```

It needs Rust 1.90 or newer. For a revision that is not released, take it from
the repository:

```toml
kumbukumbu-embeddings = { git = "https://github.com/kionowo/kumbukumbu-embeddings", rev = "<commit>", version = "0.1.0" }
```

## Choosing a backend

`Selection` reads the choice from the environment under a prefix `P` of your
choosing and builds the provider. kumbukumbu-asmis reads it under
`KUMBUKUMBU_ASMIS_EMBEDDING`, kumbukumbu-rag under `KUMBUKUMBU_RAG_EMBEDDING`;
both accept the same names.

| `P_PROVIDER` | Protocol | Default model | Dimensions | Key |
|---|---|---|---|---|
| `local` (default) | ONNX on this machine | the model in `P_MODEL_PATH` | `P_LOCAL_DIMENSION` (384) | none |
| `openai` | OpenAI | `text-embedding-3-small` | 1536 | `OPENAI_API_KEY` |
| `google` (`gemini`) | Gemini native (`batchEmbedContents`) | `gemini-embedding-001` | 3072 | `GEMINI_API_KEY` |
| `mistral` | OpenAI | `mistral-embed` | 1024 | `MISTRAL_API_KEY` |
| `voyage` | OpenAI | `voyage-3` | 1024 | `VOYAGE_API_KEY` |
| `ollama`, `lmstudio`, `vllm`, `tei` | OpenAI, on loopback by default | none: set `P_MODEL` | none: set `P_DIMENSION` | none |
| `compatible` | OpenAI, at `P_BASE_URL` | none: set `P_MODEL` | none: set `P_DIMENSION` | optional |

| Variable | Meaning |
|---|---|
| `P_MODEL` | Remote model; the service's default when unset |
| `P_API_KEY` | Key; when unset, the vendor's variable above. Another vendor's key never stands in. |
| `P_BASE_URL` | Overrides the service's URL; required for `compatible` |
| `P_DIMENSION` | Remote vector size; required when the table does not know the model |
| `P_PRIVATE_HOSTS` | Comma-separated hosts the key may reach over plain `http://` |
| `P_MODEL_PATH` | Local model directory (`model.onnx` + `tokenizer.json`) |
| `P_LOCAL_DIMENSION`, `P_MAX_SEQ_LENGTH`, `P_BATCH_SIZE` | Local model's size, sequence length and batch |

An unknown name is refused, never read as a default. So is a hosted service
without its key, a model whose size is unknown, or a key that would travel in
clear. Changing provider changes the vector space: vectors from two models are
not comparable, and `space` says whether stored vectors still match the model
writing to them.

Google is the one service on another protocol. It goes through the same
client (`Protocol::Gemini`): truncation, batching, retry, quota and the size
check are shared, and only the request and the response differ. It is told
whether a text is a query or a document (`taskType`), except
`gemini-embedding-2`, which refuses that field, and asked for `P_DIMENSION`
(`outputDimensionality`; Google recommends 768, 1536 or 3072, the default).
pgvector indexes at most 2000 dimensions, so a Postgres store wants 1536.

## Dependencies

`cargo audit --deny warnings` gates every change: an unmaintained, yanked or
unsound crate fails the build. One is accepted, in `rust/.cargo/audit.toml`
with its reason: `fxhash` (RUSTSEC-2025-0057), unmaintained but with no known
vulnerability, which `tokenizers` 1.0 needs to load a `tokenizer.json`. The 0.x
line it replaced carried two such crates, `paste` and `number_prefix`.

Moving to `tokenizers` 1.x was checked against the real `tokenizer.json` of
paraphrase-multilingual-MiniLM-L12-v2: 228 texts in 13 scripts, with emoji,
decomposed Unicode and truncation at 128, give the same token ids, attention
masks and type ids as under 0.20, so the vectors are the same.

## The OpenAI provider

- **Retries and the request quota count HTTP requests.** One `embed` sends one
  request per `batch_size` chunk. Use `OpenAIEmbeddingConfig::with_retry` and
  `with_request_quota`, not a wrapper around the provider: a wrapper retries
  the whole call, re-sending chunks that had already succeeded.
- **The API key is never sent in clear.** A `base_url` in `http://` is refused
  unless its host is loopback or declared with `allow_plain_http_host` (a local
  model server, a private proxy). Call `check_transport()` at start-up to
  refuse a bad URL there rather than at the first embedding.

## ONNX Runtime

`ort` is declared as `>=2.0.0-rc.11, <2.0.0-rc.13`, with `load-dynamic`.
rc.13 refuses libonnxruntime 1.25 when it loads it, and rc.14 and later do not
compile against this crate: `Session::builder()` gained a required argument.

The runtime library has its own trap. Against `libonnxruntime <= 1.23`, `ort`
**deadlocks** instead of returning an error; the dylib must be **>= 1.25**.
Point `ort` at a good one with `ORT_DYLIB_PATH=/path/to/libonnxruntime.so`.

**Intel Macs**: Microsoft publishes no such version for them, and neither does
Homebrew, so the local provider needs an ONNX Runtime built from source there.
The remote providers work.

Inference runs on tokio's blocking pool, so `embed` must be called inside a
tokio runtime. `max_seq_length` is the model's sequence length, special tokens
included: 256 for all-MiniLM-L6-v2, 128 for paraphrase-multilingual-MiniLM-L12-v2.

The tests on a real model are `#[ignore]`d; CI runs them on Linux
(Intel/AMD and ARM), Windows and Apple Silicon. To run them:

```bash
KUMBUKUMBU_EMBEDDING_MODEL_DIR=/path/to/model-dir \
ORT_DYLIB_PATH=/path/to/libonnxruntime.so \
  cargo test --all-features --lib -- --ignored --test-threads=1
```
