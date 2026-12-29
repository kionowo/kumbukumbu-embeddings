//! Caching wrapper backed by a moka TTL cache.
//!
//! Memoises embeddings keyed by exact input text, with a bounded capacity and a
//! time-to-live (moka handles eviction). Bounded — not an unbounded HashMap —
//! and shared by the embedding consumers rather than kept private to one.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use moka::future::Cache;

use crate::{EmbeddingProvider, Purpose, Result};

/// What an entry is keyed by: the text, and what it was embedded FOR.
///
/// The purpose has to be in the key. This wrapper sits over any provider, and
/// over one that marks a query differently from a document the same text has
/// two different vectors — so a single-keyed cache would hand a query the
/// document's vector, which is the silent retrieval loss this crate refuses
/// elsewhere. `None` is the unstated path, `embed` with no purpose given.
///
/// The cost is one `String` clone per lookup, where the old key borrowed. Set
/// against an HTTP request or an ONNX inference it does not register, and a
/// provider that treats both alike simply keeps the same text under two keys.
type CacheKey = (Option<Purpose>, String);

/// Capacity/TTL policy for [`CachedEmbeddingProvider`].
#[derive(Debug, Clone)]
pub struct CacheConfig {
    /// Maximum number of cached embeddings before eviction.
    pub max_capacity: u64,
    /// How long an entry stays valid.
    pub ttl: Duration,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            max_capacity: 10_000,
            ttl: Duration::from_secs(3600),
        }
    }
}

/// Wraps a provider with a moka TTL cache keyed by exact input text.
pub struct CachedEmbeddingProvider<P: EmbeddingProvider> {
    inner: P,
    cache: Cache<CacheKey, Vec<f32>>,
}

impl<P: EmbeddingProvider> CachedEmbeddingProvider<P> {
    /// Wrap with the default cache policy (10k entries, 1h TTL).
    pub fn new(inner: P) -> Self {
        Self::with_config(inner, CacheConfig::default())
    }

    pub fn with_config(inner: P, config: CacheConfig) -> Self {
        let cache = Cache::builder()
            .max_capacity(config.max_capacity)
            .time_to_live(config.ttl)
            .build();
        Self { inner, cache }
    }
}

#[async_trait]
impl<P: EmbeddingProvider> EmbeddingProvider for CachedEmbeddingProvider<P> {
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed_keyed(texts, None).await
    }

    async fn embed_for(&self, texts: &[String], purpose: Purpose) -> Result<Vec<Vec<f32>>> {
        self.embed_keyed(texts, Some(purpose)).await
    }

    async fn embed_one(&self, text: &str) -> Result<Vec<f32>> {
        self.embed_one_keyed(text, None).await
    }

    async fn embed_one_for(&self, text: &str, purpose: Purpose) -> Result<Vec<f32>> {
        self.embed_one_keyed(text, Some(purpose)).await
    }

    fn dims(&self) -> usize {
        self.inner.dims()
    }

    fn name(&self) -> &str {
        self.inner.name()
    }
}

impl<P: EmbeddingProvider> CachedEmbeddingProvider<P> {
    async fn embed_keyed(
        &self,
        texts: &[String],
        purpose: Option<Purpose>,
    ) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        // Classify hits/misses, preserving input order. A text that occurs
        // twice is computed once: `embed(&["a", "a"])` sent "a" twice in one
        // batch, paid for twice.
        let mut to_compute = Vec::new();
        let mut computing: HashMap<&String, usize> = HashMap::new();
        let mut positions = Vec::with_capacity(texts.len());
        for (idx, text) in texts.iter().enumerate() {
            if let Some(&p) = computing.get(text) {
                positions.push((idx, Some(p), None));
            } else if let Some(vec) = self.cache.get(&(purpose, text.clone())).await {
                positions.push((idx, None, Some(vec)));
            } else {
                let p = to_compute.len();
                to_compute.push(text.clone());
                computing.insert(text, p);
                positions.push((idx, Some(p), None));
            }
        }

        // Compute the misses in one batch, then populate the cache.
        let computed = if to_compute.is_empty() {
            Vec::new()
        } else {
            let c = match purpose {
                None => self.inner.embed(&to_compute).await?,
                Some(p) => self.inner.embed_for(&to_compute, p).await?,
            };
            if c.len() != to_compute.len() {
                return Err(crate::Error::EmbeddingError(format!(
                    "CachedEmbeddingProvider inner length mismatch: expected {}, got {}",
                    to_compute.len(),
                    c.len()
                )));
            }
            for (text, emb) in to_compute.iter().zip(c.iter()) {
                self.cache
                    .insert((purpose, text.clone()), emb.clone())
                    .await;
            }
            c
        };

        // Reassemble in input order.
        let mut out = vec![Vec::new(); texts.len()];
        for (idx, compute_idx, cached) in positions {
            out[idx] = match (cached, compute_idx) {
                (Some(v), _) => v,
                (None, Some(ci)) => computed[ci].clone(),
                (None, None) => {
                    return Err(crate::Error::EmbeddingError(
                        "Internal caching error".to_string(),
                    ))
                }
            };
        }
        Ok(out)
    }

    async fn embed_one_keyed(&self, text: &str, purpose: Option<Purpose>) -> Result<Vec<f32>> {
        // One computation per key however many callers miss at once. A plain
        // get-then-insert let fifty concurrent misses for one text make fifty
        // provider calls, each with its own rate-limit token.
        self.cache
            .try_get_with((purpose, text.to_string()), async {
                match purpose {
                    None => self.inner.embed_one(text).await,
                    Some(p) => self.inner.embed_one_for(text, p).await,
                }
            })
            .await
            .map_err(|shared| Arc::try_unwrap(shared).unwrap_or_else(|e| (*e).clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc;

    struct Counting {
        calls: Arc<AtomicU32>,
    }

    #[async_trait]
    impl EmbeddingProvider for Counting {
        async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            self.calls.fetch_add(texts.len() as u32, Ordering::SeqCst);
            Ok(texts.iter().map(|t| vec![t.len() as f32]).collect())
        }
        fn dims(&self) -> usize {
            1
        }
        fn name(&self) -> &str {
            "counting"
        }
    }

    #[tokio::test]
    async fn test_second_call_hits_cache() {
        let calls = Arc::new(AtomicU32::new(0));
        let cached = CachedEmbeddingProvider::new(Counting {
            calls: calls.clone(),
        });
        let texts = vec!["hello".to_string(), "world".to_string()];
        let r1 = cached.embed(&texts).await.unwrap();
        assert_eq!(r1[0][0], 5.0);
        assert_eq!(r1[1][0], 5.0);
        // both computed once -> 2 inner calls
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        // moka is eventually consistent: force pending writes to land so
        // the next lookup deterministically sees them.
        cached.cache.run_pending_tasks().await;
        cached.embed(&texts).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2); // all cached
    }

    struct Slow {
        calls: Arc<AtomicU32>,
    }

    #[async_trait]
    impl EmbeddingProvider for Slow {
        async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(50)).await;
            Ok(texts.iter().map(|_| vec![1.0]).collect())
        }
        fn dims(&self) -> usize {
            1
        }
        fn name(&self) -> &str {
            "slow"
        }
    }

    #[tokio::test]
    async fn concurrent_misses_for_one_text_make_one_call() {
        let calls = Arc::new(AtomicU32::new(0));
        let cached = Arc::new(CachedEmbeddingProvider::new(Slow {
            calls: calls.clone(),
        }));
        let handles: Vec<_> = (0..20)
            .map(|_| {
                let c = cached.clone();
                tokio::spawn(async move { c.embed_one("same text").await })
            })
            .collect();
        for h in handles {
            assert_eq!(h.await.unwrap().unwrap(), vec![1.0]);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_text_repeated_in_one_batch_is_computed_once() {
        let calls = Arc::new(AtomicU32::new(0));
        let cached = CachedEmbeddingProvider::new(Counting {
            calls: calls.clone(),
        });
        let out = cached
            .embed(&["a".to_string(), "bb".to_string(), "a".to_string()])
            .await
            .unwrap();
        assert_eq!(out, vec![vec![1.0], vec![2.0], vec![1.0]]);
        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "\"a\" and \"bb\", once each"
        );
    }

    #[tokio::test]
    async fn test_embed_one_is_cached() {
        let calls = Arc::new(AtomicU32::new(0));
        let cached = CachedEmbeddingProvider::new(Counting {
            calls: calls.clone(),
        });
        assert_eq!(cached.embed_one("abcd").await.unwrap(), vec![4.0]);
        cached.cache.run_pending_tasks().await;
        assert_eq!(cached.embed_one("abcd").await.unwrap(), vec![4.0]);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}
