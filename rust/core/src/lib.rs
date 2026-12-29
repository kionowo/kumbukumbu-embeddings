//! Shared embedding layer for the Kumbukumbu products.
//!
//! One pluggable [`EmbeddingProvider`] trait with the backends both
//! kumbukumbu-asmis (memory) and kumbukumbu-rag (retrieval) need, so the ONNX/BERT pipeline,
//! the OpenAI client and the cache live in ONE place instead of being
//! reimplemented on each side:
//!
//! - [`OpenAIEmbeddingProvider`] — OpenAI-compatible embeddings API
//! - [`OnnxEmbeddingProvider`] — local ONNX Runtime models (BERT + mean-pool)
//! - [`CachedEmbeddingProvider`] — in-memory cache wrapping any provider
//!
//! [`Provider`] names the services that speak the OpenAI shape — Mistral,
//! Voyage, Ollama, LM Studio, vLLM, text-embeddings-inference — so choosing
//! one is a name in a configuration file rather than a new provider here.
//! [`Selection`] reads that name and builds the provider, the one place the
//! engines' `*_EMBEDDING_PROVIDER` is interpreted.
//!
//! The trait is the union of what the two callers used: kumbukumbu-rag's batch
//! [`EmbeddingProvider::embed`] plus a default single-text
//! [`EmbeddingProvider::embed_one`] (kumbukumbu-asmis's old `create_embedding`), so
//! neither loses an API.

// The README's examples are doctests, so the first code a reader copies
// compiles. The repository's file, not the package's copy: on a Windows
// checkout without symlinks, rust/core/README.md is a one-line path.
#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
struct ReadmeDoctests;

mod cache;
mod error;
pub mod onnx;
mod openai;
mod provider;
mod purpose;
mod ratelimit;
mod retry;
mod select;
pub mod space;

use async_trait::async_trait;

pub use cache::{CacheConfig, CachedEmbeddingProvider};
pub use error::{Error, Result};
pub use onnx::{
    OnnxEmbeddingConfig, OnnxEmbeddingProvider, DEFAULT_ONNX_EMBEDDING_DIM,
    DEFAULT_ONNX_MAX_SEQ_LENGTH,
};
pub use openai::{OpenAIEmbeddingConfig, OpenAIEmbeddingProvider};
pub use provider::{Protocol, Provider};
pub use purpose::{Prefixes, Purpose};
pub use ratelimit::{RateLimitedProvider, RequestQuota};
pub use retry::{RetryConfig, RetryingProvider};
pub use select::{split_hosts, Backend, Selection};
// `space::decide` reads better than a bare `decide` at the root; the types
// come up so a caller can name a verdict without the path.
pub use space::{SpaceMismatch, SpaceVerdict};

use std::sync::Arc;

/// Blanket impl so an `Arc<dyn EmbeddingProvider>` is itself an
/// `EmbeddingProvider`. This is what lets callers compose wrappers dynamically
/// — e.g. add a rate-limiter only when configured — by threading the chain
/// through a single `Arc<dyn EmbeddingProvider>` handle.
#[async_trait]
impl<T: EmbeddingProvider + ?Sized> EmbeddingProvider for Arc<T> {
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        (**self).embed(texts).await
    }
    async fn embed_one(&self, text: &str) -> Result<Vec<f32>> {
        (**self).embed_one(text).await
    }
    // Forwarded, not left to the trait's default: the default would call
    // `Arc`'s own `embed`, which forwards to the inner provider's `embed` and
    // never reaches its `embed_for`. The purpose would vanish at the handle.
    async fn embed_for(&self, texts: &[String], purpose: Purpose) -> Result<Vec<Vec<f32>>> {
        (**self).embed_for(texts, purpose).await
    }
    async fn embed_one_for(&self, text: &str, purpose: Purpose) -> Result<Vec<f32>> {
        (**self).embed_one_for(text, purpose).await
    }
    fn dims(&self) -> usize {
        (**self).dims()
    }
    fn name(&self) -> &str {
        (**self).name()
    }
}

/// A source of text embeddings.
///
/// Implementations must be thread-safe (`Send + Sync`) and handle empty input
/// gracefully. `embed` preserves input order and returns one `Vec<f32>` of
/// length [`dims`](EmbeddingProvider::dims) per input.
#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    /// Embed a batch of texts. Empty input returns empty output (not an error);
    /// output order matches input order; every vector has length `dims()`.
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;

    /// Dimensionality of the vectors `embed` returns.
    fn dims(&self) -> usize;

    /// Human-readable provider name for logs/metrics
    /// (e.g. `"text-embedding-3-small"`).
    fn name(&self) -> &str;

    /// Embed a single text. Default implementation calls [`Self::embed`] with a
    /// one-element batch — the old kumbukumbu-asmis `create_embedding`, preserved so
    /// single-text callers need no batching boilerplate. Providers with a
    /// cheaper single path may override it.
    async fn embed_one(&self, text: &str) -> Result<Vec<f32>> {
        let batch = [text.to_string()];
        let mut out = self.embed(&batch).await?;
        out.pop().ok_or_else(|| {
            Error::EmbeddingError("provider returned no embedding for one input".to_string())
        })
    }

    /// Embed a batch, saying what the texts are for.
    ///
    /// The default ignores the purpose and calls [`embed`](Self::embed), which
    /// is the right answer for a model that treats a query and a document
    /// alike — OpenAI's, Mistral's, all-MiniLM. That default is also why this
    /// could be added without breaking a single implementation.
    ///
    /// A provider whose model marks them differently overrides this. Every
    /// wrapper in this crate forwards it, because the default would otherwise
    /// route through the wrapper's own `embed` and lose the purpose on the way
    /// in.
    async fn embed_for(&self, texts: &[String], purpose: Purpose) -> Result<Vec<Vec<f32>>> {
        let _ = purpose;
        self.embed(texts).await
    }

    /// One text, for a stated purpose.
    async fn embed_one_for(&self, text: &str, purpose: Purpose) -> Result<Vec<f32>> {
        let batch = [text.to_string()];
        let mut out = self.embed_for(&batch, purpose).await?;
        out.pop().ok_or_else(|| {
            Error::EmbeddingError("provider returned no embedding for one input".to_string())
        })
    }
}
