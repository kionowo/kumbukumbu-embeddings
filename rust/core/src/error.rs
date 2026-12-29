//! Error type for the embeddings crate.
//!
//! Two variants, because a retry policy has to tell them apart: a failure the
//! same request may not meet again (a network blip, a 5xx, a timeout), and one
//! it will (a wrong key, a wrong model, a wrong `dims`). Consumers (kumbukumbu-asmis,
//! kumbukumbu-rag) convert this into their own error enums with a `From` impl on their
//! side, keeping this crate free of their vocabularies.

/// Errors raised while producing embeddings.
///
/// `#[non_exhaustive]`: a variant added later is not a breaking change, and a
/// consumer matching on it keeps a wildcard arm.
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A failure that may not recur: transport error, timeout, 5xx, a model
    /// or tokenizer that could not be loaded. Retried by `RetryingProvider`.
    #[error("{0}")]
    EmbeddingError(String),
    /// A failure the same request will meet again — a 4xx other than 408 and
    /// 429, or a response of the wrong count or dimension. Never retried:
    /// sending a wrong key three more times only spends the quota.
    #[error("{0}")]
    Permanent(String),
}

impl Error {
    /// Whether retrying the same request cannot help.
    pub fn is_permanent(&self) -> bool {
        matches!(self, Error::Permanent(_))
    }
}

/// Convenience result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;
