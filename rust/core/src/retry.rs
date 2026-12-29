//! Retry wrapper: re-run a provider's calls with exponential backoff.
//!
//! Composable over any [`EmbeddingProvider`] that makes ONE request per call,
//! so transient failures (network blips, 5xx, timeouts) are retried without the
//! provider itself knowing about retries. A [`crate::Error::Permanent`] failure
//! (a wrong key, a wrong model) is returned at once. Local providers usually
//! don't need it.
//!
//! Not for [`crate::OpenAIEmbeddingProvider`]: one `embed` sends one request
//! per batch chunk, so retrying the call re-sent, and paid again for, every
//! chunk that had already succeeded. It retries each request itself
//! (`OpenAIEmbeddingConfig::with_retry`), with the same policy.

use std::time::Duration;

use async_trait::async_trait;
use tokio::time::sleep;

use crate::{EmbeddingProvider, Purpose, Result};

/// Backoff policy for [`RetryingProvider`].
#[derive(Debug, Clone)]
pub struct RetryConfig {
    /// Number of RETRIES after the first attempt (so total attempts = 1 + this).
    pub max_retries: u32,
    /// Delay before the first retry; doubles each attempt, capped at `max_delay`.
    pub base_delay: Duration,
    /// Upper bound on the backoff delay.
    pub max_delay: Duration,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retries: 3,
            base_delay: Duration::from_millis(200),
            max_delay: Duration::from_secs(5),
        }
    }
}

/// Wraps a provider and retries its calls with exponential backoff.
pub struct RetryingProvider<P: EmbeddingProvider> {
    inner: P,
    config: RetryConfig,
}

impl<P: EmbeddingProvider> RetryingProvider<P> {
    pub fn new(inner: P, config: RetryConfig) -> Self {
        Self { inner, config }
    }

    /// Wrap with the default backoff policy.
    pub fn with_defaults(inner: P) -> Self {
        Self::new(inner, RetryConfig::default())
    }

    async fn retry<T, F, Fut>(&self, op: F) -> Result<T>
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = Result<T>>,
    {
        retry_with(&self.config, op).await
    }
}

/// Run `op` under `config`: up to `1 + max_retries` attempts, a permanent
/// failure returned at once. Shared by [`RetryingProvider`] and the OpenAI
/// provider's per-request retry, so the two policies cannot drift.
pub(crate) async fn retry_with<T, F, Fut>(config: &RetryConfig, mut op: F) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T>>,
{
    let mut last = None;
    for attempt in 0..=config.max_retries {
        match op().await {
            Ok(v) => return Ok(v),
            // The same request will fail the same way: not retried.
            Err(e) if e.is_permanent() => return Err(e),
            Err(e) => {
                last = Some(e);
                if attempt < config.max_retries {
                    sleep(delay(config, attempt)).await;
                }
            }
        }
    }
    Err(last.expect("loop runs at least once"))
}

/// `base_delay * 2^attempt`, capped at `max_delay` without overflowing.
///
/// The cap used to be applied after the arithmetic: `2u32.pow(32)`
/// overflowed at `max_retries >= 32`, a panic in debug and a wrapped
/// delay in release, from a number read out of a config file.
fn delay(config: &RetryConfig, attempt: u32) -> Duration {
    let factor = 1u32.checked_shl(attempt.min(31)).unwrap_or(u32::MAX);
    config
        .base_delay
        .checked_mul(factor)
        .unwrap_or(config.max_delay)
        .min(config.max_delay)
}

#[async_trait]
impl<P: EmbeddingProvider> EmbeddingProvider for RetryingProvider<P> {
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.retry(|| self.inner.embed(texts)).await
    }

    async fn embed_one(&self, text: &str) -> Result<Vec<f32>> {
        self.retry(|| self.inner.embed_one(text)).await
    }

    // Forwarded rather than left to the trait's default: the retried call must be the one that marks the texts.
    // The default would call this wrapper's `embed`, which reaches the inner
    // provider's `embed` and never its `embed_for`.
    async fn embed_for(&self, texts: &[String], purpose: Purpose) -> Result<Vec<Vec<f32>>> {
        self.retry(|| self.inner.embed_for(texts, purpose)).await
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
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc;

    struct Flaky {
        fail_first: u32,
        calls: Arc<AtomicU32>,
    }

    #[async_trait]
    impl EmbeddingProvider for Flaky {
        async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if n < self.fail_first {
                return Err(crate::Error::EmbeddingError("transient".into()));
            }
            Ok(texts.iter().map(|_| vec![1.0]).collect())
        }
        fn dims(&self) -> usize {
            1
        }
        fn name(&self) -> &str {
            "flaky"
        }
    }

    #[tokio::test]
    async fn test_retries_then_succeeds() {
        let calls = Arc::new(AtomicU32::new(0));
        let p = RetryingProvider::new(
            Flaky {
                fail_first: 2,
                calls: calls.clone(),
            },
            RetryConfig {
                max_retries: 3,
                base_delay: Duration::from_millis(1),
                max_delay: Duration::from_millis(2),
            },
        );
        let out = p.embed(&["x".into()]).await.unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 3); // 2 failures + 1 success
    }

    struct Refused {
        calls: Arc<AtomicU32>,
    }

    #[async_trait]
    impl EmbeddingProvider for Refused {
        async fn embed(&self, _texts: &[String]) -> Result<Vec<Vec<f32>>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(crate::Error::Permanent("401: invalid api key".into()))
        }
        fn dims(&self) -> usize {
            1
        }
        fn name(&self) -> &str {
            "refused"
        }
    }

    #[tokio::test]
    async fn a_permanent_failure_is_not_retried() {
        let calls = Arc::new(AtomicU32::new(0));
        let p = RetryingProvider::new(
            Refused {
                calls: calls.clone(),
            },
            RetryConfig {
                max_retries: 5,
                base_delay: Duration::from_millis(1),
                max_delay: Duration::from_millis(2),
            },
        );
        assert!(p.embed(&["x".into()]).await.unwrap_err().is_permanent());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn forty_retries_complete_with_delays_capped() {
        let calls = Arc::new(AtomicU32::new(0));
        let config = RetryConfig {
            max_retries: 40,
            base_delay: Duration::from_millis(1),
            max_delay: Duration::from_millis(2),
        };
        let p = RetryingProvider::new(
            Flaky {
                fail_first: 99,
                calls: calls.clone(),
            },
            config.clone(),
        );
        for attempt in [0, 31, 32, 39, u32::MAX] {
            assert!(
                delay(&config, attempt) <= config.max_delay,
                "attempt {attempt}"
            );
        }
        let started = std::time::Instant::now();
        assert!(p.embed(&["x".into()]).await.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 41);
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[tokio::test]
    async fn test_gives_up_after_max_retries() {
        let calls = Arc::new(AtomicU32::new(0));
        let p = RetryingProvider::new(
            Flaky {
                fail_first: 99,
                calls: calls.clone(),
            },
            RetryConfig {
                max_retries: 2,
                base_delay: Duration::from_millis(1),
                max_delay: Duration::from_millis(2),
            },
        );
        assert!(p.embed(&["x".into()]).await.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 3); // 1 + 2 retries
    }
}
