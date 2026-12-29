//! Rate limits: a request quota, and a wrapper that applies one per call.
//!
//! [`RequestQuota`] is a token bucket counted in REQUESTS. Where one call
//! makes several requests — `OpenAIEmbeddingProvider::embed` sends one per
//! batch chunk — the quota belongs where the request is made:
//! `OpenAIEmbeddingConfig::with_request_quota`. [`RateLimitedProvider`]
//! counts CALLS of `embed`/`embed_one`, which is the request rate only for a
//! provider that makes one request per call.

use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use governor::{
    clock::DefaultClock,
    state::{InMemoryState, NotKeyed},
    Quota, RateLimiter,
};

use crate::{EmbeddingProvider, Error, Purpose, Result};

type DirectLimiter = RateLimiter<NotKeyed, InMemoryState, DefaultClock>;

/// A token bucket: at most `n` requests per period, refilled evenly.
#[derive(Clone)]
pub struct RequestQuota {
    limiter: Arc<DirectLimiter>,
}

impl std::fmt::Debug for RequestQuota {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RequestQuota").finish_non_exhaustive()
    }
}

impl RequestQuota {
    /// At most `per_minute` requests per minute.
    ///
    /// Zero is refused rather than accepted: a zero quota can admit nothing,
    /// and it is how a configuration file most often writes "no limit" — the
    /// caller should pass no quota for that.
    pub fn per_minute(per_minute: u32) -> Result<Self> {
        let n = nonzero(per_minute)?;
        Ok(Self::from_quota(Quota::per_minute(n)))
    }

    /// At most `n` requests per `period`, a burst of `n` then one every
    /// `period / n`.
    pub fn per_period(n: u32, period: Duration) -> Result<Self> {
        let burst = nonzero(n)?;
        let quota = Quota::with_period(period / n)
            .ok_or_else(|| Error::Permanent("rate-limit period must be > 0".into()))?
            .allow_burst(burst);
        Ok(Self::from_quota(quota))
    }

    fn from_quota(quota: Quota) -> Self {
        Self {
            limiter: Arc::new(RateLimiter::direct(quota)),
        }
    }

    /// Wait until one request may be sent.
    pub async fn acquire(&self) {
        self.limiter.until_ready().await;
    }
}

fn nonzero(n: u32) -> Result<NonZeroU32> {
    NonZeroU32::new(n).ok_or_else(|| {
        Error::Permanent(
            "rate limit must be > 0: a zero quota admits nothing; pass no limit instead".into(),
        )
    })
}

/// Wraps a provider and takes one token of its quota per CALL.
///
/// The right wrapper for a provider that makes one request per call. For
/// `OpenAIEmbeddingProvider`, which batches, put the quota on its config
/// (`with_request_quota`): one call there can be many requests.
pub struct RateLimitedProvider<P: EmbeddingProvider> {
    inner: P,
    quota: RequestQuota,
}

impl<P: EmbeddingProvider> RateLimitedProvider<P> {
    /// Allow at most `per_minute` calls per minute. Zero is an error.
    pub fn per_minute(inner: P, per_minute: u32) -> Result<Self> {
        Ok(Self::with_quota(
            inner,
            RequestQuota::per_minute(per_minute)?,
        ))
    }

    /// Gate calls through an existing quota.
    pub fn with_quota(inner: P, quota: RequestQuota) -> Self {
        Self { inner, quota }
    }
}

#[async_trait]
impl<P: EmbeddingProvider> EmbeddingProvider for RateLimitedProvider<P> {
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.quota.acquire().await;
        self.inner.embed(texts).await
    }

    async fn embed_one(&self, text: &str) -> Result<Vec<f32>> {
        self.quota.acquire().await;
        self.inner.embed_one(text).await
    }

    // Forwarded rather than left to the trait's default: the gated call must be the one that marks the texts.
    // The default would call this wrapper's `embed`, which reaches the inner
    // provider's `embed` and never its `embed_for`.
    async fn embed_for(&self, texts: &[String], purpose: Purpose) -> Result<Vec<Vec<f32>>> {
        self.quota.acquire().await;
        self.inner.embed_for(texts, purpose).await
    }

    fn dims(&self) -> usize {
        self.inner.dims()
    }

    fn name(&self) -> &str {
        self.inner.name()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Unit;

    #[async_trait]
    impl EmbeddingProvider for Unit {
        async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| vec![0.0]).collect())
        }
        fn dims(&self) -> usize {
            1
        }
        fn name(&self) -> &str {
            "unit"
        }
    }

    #[test]
    fn a_zero_quota_is_an_error_not_a_panic() {
        assert!(RequestQuota::per_minute(0).unwrap_err().is_permanent());
        assert!(RequestQuota::per_period(0, Duration::from_secs(1)).is_err());
        assert!(RateLimitedProvider::per_minute(Unit, 0).is_err());
        assert!(RateLimitedProvider::per_minute(Unit, 60).is_ok());
    }
}
