//! Named embedding services: the ones that speak the OpenAI shape, and Google,
//! which speaks its own ([`Protocol::Gemini`]).
//!
//! [`OpenAIEmbeddingProvider`](crate::OpenAIEmbeddingProvider) was never
//! OpenAI-only: it posts `{base_url}/v1/embeddings` with a bearer token and
//! `{"model", "input"}`, and reads back `{"data": [{"embedding": …}]}`. Mistral,
//! Voyage and the self-hosted servers (Ollama, LM Studio, vLLM,
//! text-embeddings-inference) speak exactly that, so choosing between them is a
//! URL and a model — not a new provider.
//!
//! What this module adds is the one thing a user should not have to look up:
//! **how many dimensions a model returns**. Get it wrong and the crate refuses
//! the first response, which is loud and recoverable; but nobody should be
//! consulting a vendor's page to fill in a number our own table already knows.
//!
//! Two rules kept this table honest, and they are different rules:
//!
//! * **A dimension is only here if it was verified.** A wrong one is a build
//!   that fails on its first call, and an unverified one is a guess wearing a
//!   constant's clothes. A model we do not know is refused with a message
//!   telling the caller to pass the number themselves.
//! * **A base URL is a convention, and overridable.** A self-hosted server
//!   listens where its operator put it. A wrong URL fails with a refused
//!   connection — loud, immediate, nothing silently wrong — so a conventional
//!   default costs little and saves the common case.
//!
//! OpenRouter is deliberately absent: it was not confirmed to serve embeddings
//! at all, and [`Provider::Compatible`] covers anything this list does not.

/// How a remote service is spoken to. One client
/// ([`OpenAIEmbeddingProvider`](crate::OpenAIEmbeddingProvider)) speaks both:
/// truncation, batching, retry, quota, the transport check and the size check
/// are the same; only the URL, the credential header, the body and the
/// response differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Protocol {
    /// `POST {base}/v1/embeddings`, bearer token, `{"model", "input"}`.
    #[default]
    OpenAI,
    /// `POST {base}/v1beta/models/{model}:batchEmbedContents`, `x-goog-api-key`,
    /// `{"requests": [{"model", "content": {"parts": [{"text"}]}, "taskType"}]}`.
    Gemini,
}

/// A service that serves the OpenAI embeddings shape, or (Google) its own.
///
/// `#[non_exhaustive]` so adding a service later is not a breaking change for
/// anyone matching on it.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    /// OpenAI itself.
    OpenAI,
    /// Google's Gemini API, on its own protocol ([`Protocol::Gemini`]).
    Google,
    /// Mistral's hosted embeddings.
    Mistral,
    /// Voyage AI's hosted embeddings.
    Voyage,
    /// Ollama, on the machine the caller runs it on.
    Ollama,
    /// LM Studio's local server.
    LmStudio,
    /// vLLM serving an embedding model.
    Vllm,
    /// Hugging Face text-embeddings-inference.
    TextEmbeddingsInference,
    /// Anything else that serves `{base_url}/v1/embeddings`: the caller gives
    /// the URL, the model and the dimensions, and this crate asserts nothing.
    Compatible,
}

impl Provider {
    /// The spelling a configuration file uses, lowercase and hyphen-free where
    /// a name has spaces. `Compatible` has none: a caller reaching for it is
    /// already supplying a URL, so there is nothing to name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Provider::OpenAI => "openai",
            Provider::Google => "google",
            Provider::Mistral => "mistral",
            Provider::Voyage => "voyage",
            Provider::Ollama => "ollama",
            Provider::LmStudio => "lmstudio",
            Provider::Vllm => "vllm",
            Provider::TextEmbeddingsInference => "tei",
            Provider::Compatible => "compatible",
        }
    }

    /// Parse the spelling a configuration file carries.
    ///
    /// Case and surrounding space are forgiven because this reads an
    /// environment variable, where both arrive by accident. An unknown name is
    /// `None` rather than a silent fallback to OpenAI: falling back would send
    /// a key to a vendor the operator did not name.
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "openai" => Some(Provider::OpenAI),
            "google" | "gemini" => Some(Provider::Google),
            "mistral" => Some(Provider::Mistral),
            "voyage" | "voyageai" => Some(Provider::Voyage),
            "ollama" => Some(Provider::Ollama),
            "lmstudio" | "lm-studio" => Some(Provider::LmStudio),
            "vllm" => Some(Provider::Vllm),
            "tei" | "text-embeddings-inference" => Some(Provider::TextEmbeddingsInference),
            "compatible" => Some(Provider::Compatible),
            _ => None,
        }
    }

    /// Every name [`from_name`](Self::from_name) accepts, for an error message
    /// that tells the operator what they could have written.
    pub fn known_names() -> &'static [&'static str] {
        &[
            "openai",
            "google",
            "mistral",
            "voyage",
            "ollama",
            "lmstudio",
            "vllm",
            "tei",
            "compatible",
        ]
    }

    /// Where the service listens, without the `/v1/embeddings` the provider
    /// appends. `None` for [`Provider::Compatible`], which has no convention.
    ///
    /// The local ones are `http://`, and deliberately: they are loopback, which
    /// the provider's plain-http check already allows without the operator
    /// declaring anything.
    pub fn base_url(&self) -> Option<&'static str> {
        match self {
            Provider::OpenAI => Some("https://api.openai.com"),
            Provider::Google => Some("https://generativelanguage.googleapis.com"),
            Provider::Mistral => Some("https://api.mistral.ai"),
            Provider::Voyage => Some("https://api.voyageai.com"),
            Provider::Ollama => Some("http://localhost:11434"),
            Provider::LmStudio => Some("http://localhost:1234"),
            Provider::Vllm => Some("http://localhost:8000"),
            Provider::TextEmbeddingsInference => Some("http://localhost:8080"),
            Provider::Compatible => None,
        }
    }

    /// The model to use when the caller names none.
    ///
    /// `None` for every self-hosted service: it serves whatever model its
    /// operator loaded, and this crate inventing one would pick wrong.
    pub fn default_model(&self) -> Option<&'static str> {
        match self {
            Provider::OpenAI => Some("text-embedding-3-small"),
            Provider::Google => Some("gemini-embedding-001"),
            Provider::Mistral => Some("mistral-embed"),
            Provider::Voyage => Some("voyage-3"),
            Provider::Ollama
            | Provider::LmStudio
            | Provider::Vllm
            | Provider::TextEmbeddingsInference
            | Provider::Compatible => None,
        }
    }

    /// The wire protocol the service speaks.
    pub fn protocol(&self) -> Protocol {
        match self {
            Provider::Google => Protocol::Gemini,
            _ => Protocol::OpenAI,
        }
    }

    /// The environment variable the vendor's own tools read the key from.
    ///
    /// `None` for every self-hosted service: it usually takes no key, and when
    /// it does, the operator names the variable.
    pub fn key_env(&self) -> Option<&'static str> {
        match self {
            Provider::OpenAI => Some("OPENAI_API_KEY"),
            Provider::Google => Some("GEMINI_API_KEY"),
            Provider::Mistral => Some("MISTRAL_API_KEY"),
            Provider::Voyage => Some("VOYAGE_API_KEY"),
            Provider::Ollama
            | Provider::LmStudio
            | Provider::Vllm
            | Provider::TextEmbeddingsInference
            | Provider::Compatible => None,
        }
    }

    /// How many dimensions `model` returns on this service, when this crate
    /// knows — and `None` when it does not, so the caller is asked rather than
    /// guessed at.
    ///
    /// Several of these models can be asked for a shorter vector
    /// (Voyage's `output_dimension`, Mistral's `-dim256-`/`-dim128-` variants).
    /// The value here is what the service returns when nothing is asked for,
    /// which is what this crate sends.
    pub fn dims(&self, model: &str) -> Option<usize> {
        match (self, model) {
            (Provider::OpenAI, "text-embedding-3-small") => Some(1536),
            (Provider::OpenAI, "text-embedding-3-large") => Some(3072),
            (Provider::OpenAI, "text-embedding-ada-002") => Some(1536),

            // Both return 3072 when no `outputDimensionality` is sent.
            (Provider::Google, "gemini-embedding-001") => Some(3072),
            (Provider::Google, "gemini-embedding-2") => Some(3072),

            (Provider::Mistral, "mistral-embed") => Some(1024),
            (Provider::Mistral, "mistral-embed-dim256-2510") => Some(256),
            (Provider::Mistral, "mistral-embed-dim128-2510") => Some(128),

            (Provider::Voyage, "voyage-3") => Some(1024),

            // Self-hosted: the model is the operator's and so is its size.
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_known_name_parses_back_to_itself() {
        for name in Provider::known_names() {
            let parsed = Provider::from_name(name)
                .unwrap_or_else(|| panic!("{name} is advertised but does not parse"));
            assert_eq!(parsed.as_str(), *name, "{name} does not round-trip");
        }
    }

    #[test]
    fn a_name_nobody_declared_is_refused_rather_than_defaulted() {
        // Falling back to OpenAI would send the operator's key to a vendor
        // they did not name.
        assert_eq!(Provider::from_name("mistralai"), None);
        assert_eq!(Provider::from_name(""), None);
    }

    #[test]
    fn case_and_space_are_forgiven_because_this_reads_an_env_var() {
        assert_eq!(Provider::from_name(" Mistral\n"), Some(Provider::Mistral));
        assert_eq!(Provider::from_name("LM-Studio"), Some(Provider::LmStudio));
    }

    #[test]
    fn a_hosted_provider_knows_its_default_model_and_that_models_size() {
        for p in [Provider::OpenAI, Provider::Mistral, Provider::Voyage] {
            let model = p
                .default_model()
                .unwrap_or_else(|| panic!("{} has no default model", p.as_str()));
            assert!(
                p.dims(model).is_some(),
                "{} defaults to {model}, whose dimensions are not in the table — \
                 a default nobody can construct from",
                p.as_str()
            );
            assert!(p.base_url().is_some(), "{} has no base URL", p.as_str());
        }
    }

    #[test]
    fn a_self_hosted_provider_claims_no_model_and_no_size() {
        // It serves what its operator loaded. Inventing either would be a
        // number that looks measured and is not.
        for p in [
            Provider::Ollama,
            Provider::LmStudio,
            Provider::Vllm,
            Provider::TextEmbeddingsInference,
        ] {
            assert_eq!(p.default_model(), None, "{}", p.as_str());
            assert_eq!(p.dims("whatever-they-pulled"), None, "{}", p.as_str());
            assert!(
                p.base_url().is_some(),
                "{} has no conventional URL",
                p.as_str()
            );
        }
    }

    #[test]
    fn the_base_url_carries_no_version_path() {
        // The provider appends `/v1/embeddings`. A base URL that already ended
        // in `/v1` would ask for `/v1/v1/embeddings`.
        for name in Provider::known_names() {
            let p = Provider::from_name(name).unwrap();
            if let Some(url) = p.base_url() {
                assert!(
                    !url.ends_with("/v1") && !url.ends_with('/'),
                    "{name}: {url} ends in a path the provider appends to"
                );
            }
        }
    }

    #[test]
    fn compatible_asserts_nothing() {
        assert_eq!(Provider::Compatible.base_url(), None);
        assert_eq!(Provider::Compatible.default_model(), None);
        assert_eq!(Provider::Compatible.dims("anything"), None);
    }
}
