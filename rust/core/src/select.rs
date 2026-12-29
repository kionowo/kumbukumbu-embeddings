//! Choose the embedding backend from configuration.
//!
//! Both engines used to read their own variables and assemble their own
//! provider: kumbukumbu-asmis knew OpenAI and local, kumbukumbu-rag knew local only. The
//! choice is read here once, from one set of names under the engine's prefix,
//! and every engine gets the same backends — local ONNX by default, or any
//! service [`Provider`] names.
//!
//! Under a prefix `P` (e.g. `KUMBUKUMBU_RAG_EMBEDDING`):
//!
//! | Variable | Meaning |
//! |---|---|
//! | `P_PROVIDER` | `local` (default) or a [`Provider`] name: `openai`, `google`, `mistral`, `voyage`, `ollama`, `lmstudio`, `vllm`, `tei`, `compatible` |
//! | `P_MODEL` | Remote model; defaults to the service's own default when it has one |
//! | `P_API_KEY` | Key; falls back to the vendor's variable (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `MISTRAL_API_KEY`, `VOYAGE_API_KEY`) |
//! | `P_BASE_URL` | Overrides the service's URL; required for `compatible` |
//! | `P_DIMENSION` | Remote output size; required when the table does not know the model |
//! | `P_PRIVATE_HOSTS` | Comma-separated hosts the key may reach over plain `http://` |
//! | `P_MODEL_PATH` | Local model directory (`model.onnx` + `tokenizer.json`) |
//! | `P_LOCAL_DIMENSION` | Local output size (default 384) |
//! | `P_MAX_SEQ_LENGTH` | Local sequence length in tokens |
//! | `P_BATCH_SIZE` | Local inference batch size |

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use crate::{
    EmbeddingProvider, Error, OnnxEmbeddingConfig, OnnxEmbeddingProvider, OpenAIEmbeddingConfig,
    OpenAIEmbeddingProvider, Provider, Result,
};

/// Where the vectors come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// The ONNX model on this machine. No key, no network.
    Local,
    /// A service speaking the OpenAI embeddings shape.
    Remote(Provider),
}

impl Backend {
    /// Parse a configured name. Empty means [`Backend::Local`]; an unknown name
    /// is refused rather than read as a default, which would send a key to a
    /// vendor nobody named.
    pub fn from_name(name: &str) -> Result<Self> {
        let n = name.trim().to_ascii_lowercase();
        if n.is_empty() || n == "local" || n == "onnx" {
            return Ok(Backend::Local);
        }
        Provider::from_name(&n).map(Backend::Remote).ok_or_else(|| {
            Error::Permanent(format!(
                "unknown embedding provider {name:?}; known: local, {}",
                Provider::known_names().join(", ")
            ))
        })
    }
}

/// The backend and everything needed to build it, read from configuration.
///
/// The fields are public so an engine can honour a legacy variable name
/// after reading; building stays [`Selection::build`]'s.
#[derive(Clone)]
pub struct Selection {
    pub backend: Backend,
    pub model: Option<String>,
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub dims: Option<usize>,
    pub plain_http_hosts: Vec<String>,
    pub local: OnnxEmbeddingConfig,
    /// The prefix the values were read under, so errors name the variable.
    pub prefix: String,
}

impl fmt::Debug for Selection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Selection")
            .field("backend", &self.backend)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("base_url", &self.base_url)
            .field("dims", &self.dims)
            .field("plain_http_hosts", &self.plain_http_hosts)
            .field("local", &self.local)
            .finish()
    }
}

impl Selection {
    /// Every suffix [`Self::from_lookup`] reads under its prefix, for a caller
    /// that lists or documents the variables (kumbukumbu-rag's deployment-guide check).
    /// Besides these, a hosted provider's own key variable is read.
    pub const VARIABLES: &'static [&'static str] = &[
        "PROVIDER",
        "MODEL",
        "API_KEY",
        "BASE_URL",
        "DIMENSION",
        "PRIVATE_HOSTS",
        "MODEL_PATH",
        "LOCAL_DIMENSION",
        "MAX_SEQ_LENGTH",
        "BATCH_SIZE",
    ];

    /// Read the selection from the process environment under `prefix`.
    pub fn from_env(prefix: &str) -> Result<Self> {
        Self::from_lookup(prefix, |name| std::env::var(name).ok())
    }

    /// Read the selection through `lookup`, which answers a variable name with
    /// its value. Blank values count as unset.
    pub fn from_lookup(prefix: &str, lookup: impl Fn(&str) -> Option<String>) -> Result<Self> {
        let get = |suffix: &str| {
            lookup(&format!("{prefix}_{suffix}"))
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        let number = |suffix: &str| -> Result<Option<usize>> {
            match get(suffix) {
                None => Ok(None),
                Some(v) => match v.parse::<usize>() {
                    Ok(n) if n > 0 => Ok(Some(n)),
                    _ => Err(Error::Permanent(format!(
                        "{prefix}_{suffix}={v:?} is not a positive whole number"
                    ))),
                },
            }
        };

        let backend = Backend::from_name(&get("PROVIDER").unwrap_or_default())?;
        let api_key = get("API_KEY").or_else(|| match backend {
            Backend::Remote(p) => p
                .key_env()
                .and_then(&lookup)
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty()),
            Backend::Local => None,
        });

        let mut local = OnnxEmbeddingConfig::default();
        if let Some(dir) = get("MODEL_PATH") {
            local.model_dir = PathBuf::from(dir);
        }
        if let Some(n) = number("LOCAL_DIMENSION")? {
            local.embedding_dim = n;
        }
        if let Some(n) = number("MAX_SEQ_LENGTH")? {
            local.max_seq_length = n;
        }
        if let Some(n) = number("BATCH_SIZE")? {
            local.batch_size = n;
        }

        Ok(Self {
            backend,
            model: get("MODEL"),
            api_key,
            base_url: get("BASE_URL"),
            dims: number("DIMENSION")?,
            plain_http_hosts: get("PRIVATE_HOSTS")
                .map(|v| split_hosts(&v))
                .unwrap_or_default(),
            local,
            prefix: prefix.to_string(),
        })
    }

    /// The remote client's configuration, `None` for [`Backend::Local`].
    ///
    /// Refuses what cannot work rather than guessing: a vendor without its
    /// key, a self-hosted service without a model, a model whose size the
    /// table does not know, a key that would travel in clear.
    pub fn remote_config(&self) -> Result<Option<OpenAIEmbeddingConfig>> {
        let Backend::Remote(provider) = self.backend else {
            return Ok(None);
        };
        let p = &self.prefix;
        let name = provider.as_str();
        let api_key = match (&self.api_key, provider.key_env()) {
            (Some(key), _) => key.clone(),
            (None, Some(var)) => {
                let own = format!("{p}_API_KEY");
                let set = if own == var {
                    own
                } else {
                    format!("{var} or {own}")
                };
                return Err(Error::Permanent(format!(
                    "embedding provider {name} needs an API key: set {set}"
                )));
            }
            // Self-hosted servers usually take none.
            (None, None) => String::new(),
        };
        let model = self
            .model
            .clone()
            .or_else(|| provider.default_model().map(str::to_string))
            .ok_or_else(|| {
                Error::Permanent(format!(
                    "{name} serves whatever model its operator loaded: name it with {p}_MODEL"
                ))
            })?;
        let base_url = self
            .base_url
            .clone()
            .or_else(|| provider.base_url().map(str::to_string))
            .ok_or_else(|| {
                Error::Permanent(format!("{name} has no known URL: set {p}_BASE_URL"))
            })?;
        let dims = self.dims.or_else(|| provider.dims(&model)).ok_or_else(|| {
            Error::Permanent(format!(
                "the size of {model}'s vectors on {name} is not known here and will not be \
                 guessed: set {p}_DIMENSION from the model's documentation"
            ))
        })?;

        let mut config = OpenAIEmbeddingConfig::new(base_url, model, api_key, dims);
        config.protocol = provider.protocol();
        for host in &self.plain_http_hosts {
            config = config.allow_plain_http_host(host);
        }
        config
            .check_transport()
            .map_err(|e| Error::Permanent(format!("{p}_BASE_URL: {e}")))?;
        Ok(Some(config))
    }

    /// Build the provider with the clients' own defaults (no cache, no
    /// retry). An engine with its own policy takes [`Self::remote_config`]
    /// and wraps it instead.
    pub fn build(&self) -> Result<Arc<dyn EmbeddingProvider>> {
        match self.remote_config()? {
            Some(config) => Ok(Arc::new(OpenAIEmbeddingProvider::new(config))),
            None => Ok(Arc::new(OnnxEmbeddingProvider::new(self.local.clone())?)),
        }
    }
}

/// Split a comma-separated host list, dropping blanks.
pub fn split_hosts(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|h| !h.is_empty())
        .map(str::to_string)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    const P: &str = "KK_TEST_EMBEDDING";

    fn read(vars: &[(&str, &str)]) -> Result<Selection> {
        let map: HashMap<String, String> = vars
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        Selection::from_lookup(P, move |k| map.get(k).cloned())
    }

    fn err(r: Result<impl fmt::Debug>) -> String {
        format!("{}", r.expect_err("expected a refusal"))
    }

    #[test]
    fn nothing_set_is_local() {
        let s = read(&[]).unwrap();
        assert_eq!(s.backend, Backend::Local);
        assert!(s.remote_config().unwrap().is_none());
    }

    #[test]
    fn an_unknown_name_is_refused_with_the_known_ones() {
        let e = err(read(&[("KK_TEST_EMBEDDING_PROVIDER", "cohere")]));
        assert!(
            e.contains("cohere") && e.contains("local") && e.contains("voyage"),
            "{e}"
        );
    }

    #[test]
    fn each_vendor_reads_its_own_key_and_takes_its_defaults() {
        for (name, var, url, dims) in [
            ("openai", "OPENAI_API_KEY", "https://api.openai.com", 1536),
            (
                "google",
                "GEMINI_API_KEY",
                "https://generativelanguage.googleapis.com",
                3072,
            ),
            ("mistral", "MISTRAL_API_KEY", "https://api.mistral.ai", 1024),
            ("voyage", "VOYAGE_API_KEY", "https://api.voyageai.com", 1024),
        ] {
            let s = read(&[("KK_TEST_EMBEDDING_PROVIDER", name), (var, "k-test")]).unwrap();
            let c = s.remote_config().unwrap().unwrap();
            assert_eq!((c.base_url.as_str(), c.dims), (url, dims), "{name}");
            assert_eq!(c.api_key, "k-test");
        }
    }

    #[test]
    fn a_vendor_key_does_not_leak_to_another_vendor() {
        let s = read(&[
            ("KK_TEST_EMBEDDING_PROVIDER", "mistral"),
            ("OPENAI_API_KEY", "k-openai"),
        ])
        .unwrap();
        let e = err(s.remote_config());
        assert!(
            e.contains("MISTRAL_API_KEY") && e.contains("KK_TEST_EMBEDDING_API_KEY"),
            "{e}"
        );
    }

    #[test]
    fn the_prefixed_key_wins_over_the_vendor_one() {
        let s = read(&[
            ("KK_TEST_EMBEDDING_PROVIDER", "voyage"),
            ("KK_TEST_EMBEDDING_API_KEY", "k-mine"),
            ("VOYAGE_API_KEY", "k-vendor"),
        ])
        .unwrap();
        assert_eq!(s.remote_config().unwrap().unwrap().api_key, "k-mine");
    }

    #[test]
    fn self_hosted_needs_a_model_and_its_size_but_no_key() {
        let base = [("KK_TEST_EMBEDDING_PROVIDER", "ollama")];
        assert!(err(read(&base).unwrap().remote_config()).contains("KK_TEST_EMBEDDING_MODEL"));
        let s = read(&[base[0], ("KK_TEST_EMBEDDING_MODEL", "nomic-embed-text")]).unwrap();
        assert!(err(s.remote_config()).contains("KK_TEST_EMBEDDING_DIMENSION"));
        let s = read(&[
            base[0],
            ("KK_TEST_EMBEDDING_MODEL", "nomic-embed-text"),
            ("KK_TEST_EMBEDDING_DIMENSION", "768"),
        ])
        .unwrap();
        let c = s.remote_config().unwrap().unwrap();
        assert_eq!(
            (c.base_url.as_str(), c.dims),
            ("http://localhost:11434", 768)
        );
        assert!(c.api_key.is_empty());
    }

    #[test]
    fn compatible_needs_a_url_and_plain_http_needs_a_declared_host() {
        let base = [
            ("KK_TEST_EMBEDDING_PROVIDER", "compatible"),
            ("KK_TEST_EMBEDDING_MODEL", "m"),
            ("KK_TEST_EMBEDDING_DIMENSION", "512"),
        ];
        assert!(err(read(&base).unwrap().remote_config()).contains("KK_TEST_EMBEDDING_BASE_URL"));
        let mut vars = base.to_vec();
        vars.push(("KK_TEST_EMBEDDING_BASE_URL", "http://gpu.internal:9000"));
        assert!(err(read(&vars).unwrap().remote_config()).contains("KK_TEST_EMBEDDING_BASE_URL"));
        vars.push(("KK_TEST_EMBEDDING_PRIVATE_HOSTS", " other , gpu.internal "));
        assert!(read(&vars).unwrap().remote_config().is_ok());
    }

    #[test]
    fn local_settings_are_read_and_bad_numbers_refused() {
        let s = read(&[
            ("KK_TEST_EMBEDDING_MODEL_PATH", "/models/x"),
            ("KK_TEST_EMBEDDING_LOCAL_DIMENSION", "768"),
            ("KK_TEST_EMBEDDING_MAX_SEQ_LENGTH", "128"),
            ("KK_TEST_EMBEDDING_BATCH_SIZE", "8"),
        ])
        .unwrap();
        assert_eq!(s.local.model_dir, PathBuf::from("/models/x"));
        assert_eq!(
            (
                s.local.embedding_dim,
                s.local.max_seq_length,
                s.local.batch_size
            ),
            (768, 128, 8)
        );
        let e = err(read(&[("KK_TEST_EMBEDDING_MAX_SEQ_LENGTH", "0")]));
        assert!(e.contains("KK_TEST_EMBEDDING_MAX_SEQ_LENGTH"), "{e}");
    }

    #[test]
    fn variables_lists_exactly_what_is_read() {
        let asked = std::cell::RefCell::new(std::collections::BTreeSet::new());
        Selection::from_lookup(P, |k| {
            asked.borrow_mut().insert(k.to_string());
            (k == "KK_TEST_EMBEDDING_PROVIDER").then(|| "mistral".to_string())
        })
        .unwrap();
        let expected: std::collections::BTreeSet<String> = Selection::VARIABLES
            .iter()
            .map(|s| format!("{P}_{s}"))
            .chain(["MISTRAL_API_KEY".to_string()])
            .collect();
        assert_eq!(asked.into_inner(), expected);
    }

    #[test]
    fn the_key_never_reaches_debug() {
        let s = read(&[
            ("KK_TEST_EMBEDDING_PROVIDER", "openai"),
            ("OPENAI_API_KEY", "sk-secret-value"),
        ])
        .unwrap();
        assert!(!format!("{s:?}").contains("sk-secret-value"));
    }
}
