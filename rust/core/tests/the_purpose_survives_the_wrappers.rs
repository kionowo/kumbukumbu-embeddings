//! A stated purpose has to reach the provider through every wrapper.
//!
//! `embed_for` has a default implementation, which is what let it be added
//! without breaking anyone — and which is also the trap. A wrapper that does
//! not override it gets the default, the default calls the WRAPPER's `embed`,
//! and that reaches the inner provider's `embed`, never its `embed_for`. The
//! purpose is dropped at the first wrapper, silently, and the vectors come out
//! unmarked.
//!
//! Nothing about a vector says which marking made it, so a test that only
//! checked shapes would pass. These check the marking arrived.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use kumbukumbu_embeddings::{
    CachedEmbeddingProvider, EmbeddingProvider, Purpose, RateLimitedProvider, Result,
    RetryingProvider,
};

/// Returns a vector that says which purpose it was asked for, and records the
/// calls so a dropped purpose is visible either way.
struct Recording {
    seen: Arc<Mutex<Vec<Option<Purpose>>>>,
}

impl Recording {
    fn new() -> (Self, Arc<Mutex<Vec<Option<Purpose>>>>) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                seen: Arc::clone(&seen),
            },
            seen,
        )
    }
}

/// What a vector carries, so a test can read the marking back out of it.
const UNSTATED: f32 = 0.0;
const AS_DOCUMENT: f32 = 1.0;
const AS_QUERY: f32 = 2.0;

#[async_trait]
impl EmbeddingProvider for Recording {
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.seen.lock().unwrap().push(None);
        Ok(texts.iter().map(|_| vec![UNSTATED]).collect())
    }

    async fn embed_for(&self, texts: &[String], purpose: Purpose) -> Result<Vec<Vec<f32>>> {
        self.seen.lock().unwrap().push(Some(purpose));
        // `Purpose` is `#[non_exhaustive]`, so a crate outside this one needs
        // the wildcard — which is the point of marking it so.
        let marker = match purpose {
            Purpose::Document => AS_DOCUMENT,
            Purpose::Query => AS_QUERY,
            _ => -1.0,
        };
        Ok(texts.iter().map(|_| vec![marker]).collect())
    }

    fn dims(&self) -> usize {
        1
    }

    fn name(&self) -> &str {
        "recording"
    }
}

fn one(text: &str) -> Vec<String> {
    vec![text.to_string()]
}

#[tokio::test]
async fn an_arc_handle_does_not_drop_the_purpose() {
    // The blanket impl on `Arc<T>` is the likeliest place to lose it: every
    // composed chain in this crate is threaded through one.
    let (provider, seen) = Recording::new();
    let handle: Arc<dyn EmbeddingProvider> = Arc::new(provider);

    let out = handle.embed_for(&one("x"), Purpose::Query).await.unwrap();

    assert_eq!(out[0][0], AS_QUERY, "the Arc handle lost the purpose");
    assert_eq!(*seen.lock().unwrap(), vec![Some(Purpose::Query)]);
}

#[tokio::test]
async fn the_retry_wrapper_does_not_drop_the_purpose() {
    let (provider, seen) = Recording::new();
    let wrapped = RetryingProvider::with_defaults(provider);

    let out = wrapped.embed_for(&one("x"), Purpose::Query).await.unwrap();

    assert_eq!(out[0][0], AS_QUERY, "the retry wrapper lost the purpose");
    assert_eq!(*seen.lock().unwrap(), vec![Some(Purpose::Query)]);
}

#[tokio::test]
async fn the_rate_limiter_does_not_drop_the_purpose() {
    let (provider, seen) = Recording::new();
    let wrapped = RateLimitedProvider::per_minute(provider, 600).unwrap();

    let out = wrapped
        .embed_for(&one("x"), Purpose::Document)
        .await
        .unwrap();

    assert_eq!(out[0][0], AS_DOCUMENT, "the rate limiter lost the purpose");
    assert_eq!(*seen.lock().unwrap(), vec![Some(Purpose::Document)]);
}

#[tokio::test]
async fn the_cache_does_not_drop_the_purpose() {
    let (provider, seen) = Recording::new();
    let wrapped = CachedEmbeddingProvider::new(provider);

    let out = wrapped.embed_for(&one("x"), Purpose::Query).await.unwrap();

    assert_eq!(out[0][0], AS_QUERY, "the cache lost the purpose");
    assert_eq!(*seen.lock().unwrap(), vec![Some(Purpose::Query)]);
}

#[tokio::test]
async fn the_cache_does_not_serve_a_document_vector_to_a_query() {
    // The same text, embedded for two purposes, is two different vectors on a
    // model that marks them. A cache keyed by the text alone would hand the
    // second caller the first one's answer — and it would look like a hit.
    let (provider, seen) = Recording::new();
    let cached = CachedEmbeddingProvider::new(provider);

    let as_doc = cached
        .embed_for(&one("the cat"), Purpose::Document)
        .await
        .unwrap();
    let as_query = cached
        .embed_for(&one("the cat"), Purpose::Query)
        .await
        .unwrap();

    assert_eq!(as_doc[0][0], AS_DOCUMENT);
    assert_eq!(
        as_query[0][0], AS_QUERY,
        "the query got the document's vector"
    );
    assert_eq!(
        *seen.lock().unwrap(),
        vec![Some(Purpose::Document), Some(Purpose::Query)],
        "both purposes should have reached the provider"
    );
}

#[tokio::test]
async fn the_cache_still_caches_within_one_purpose() {
    // The key gained a field; it must not have lost its job.
    let (provider, seen) = Recording::new();
    let cached = CachedEmbeddingProvider::new(provider);

    for _ in 0..3 {
        let out = cached
            .embed_for(&one("the cat"), Purpose::Query)
            .await
            .unwrap();
        assert_eq!(out[0][0], AS_QUERY);
    }

    assert_eq!(
        seen.lock().unwrap().len(),
        1,
        "three identical calls reached the provider more than once"
    );
}

#[tokio::test]
async fn the_whole_stack_carries_the_purpose() {
    // The shape a consumer actually builds: base, retry, quota, cache, each
    // behind an `Arc<dyn …>` handle.
    let (provider, seen) = Recording::new();
    let base: Arc<dyn EmbeddingProvider> = Arc::new(provider);
    let retried: Arc<dyn EmbeddingProvider> = Arc::new(RetryingProvider::with_defaults(base));
    let gated: Arc<dyn EmbeddingProvider> =
        Arc::new(RateLimitedProvider::per_minute(retried, 600).unwrap());
    let cached: Arc<dyn EmbeddingProvider> = Arc::new(CachedEmbeddingProvider::new(gated));

    let out = cached.embed_for(&one("x"), Purpose::Query).await.unwrap();

    assert_eq!(
        out[0][0], AS_QUERY,
        "four wrappers deep, the purpose did not arrive"
    );
    assert_eq!(*seen.lock().unwrap(), vec![Some(Purpose::Query)]);
}

#[tokio::test]
async fn embed_one_for_also_carries_it_through_the_stack() {
    let (provider, seen) = Recording::new();
    let base: Arc<dyn EmbeddingProvider> = Arc::new(provider);
    let cached: Arc<dyn EmbeddingProvider> = Arc::new(CachedEmbeddingProvider::new(base));

    let out = cached.embed_one_for("x", Purpose::Document).await.unwrap();

    assert_eq!(out[0], AS_DOCUMENT);
    assert_eq!(*seen.lock().unwrap(), vec![Some(Purpose::Document)]);
}

#[tokio::test]
async fn an_unstated_purpose_still_reaches_the_plain_path() {
    // `embed` must keep working untouched: that is what made adding all of
    // this a non-breaking change.
    let (provider, seen) = Recording::new();
    let cached = CachedEmbeddingProvider::new(provider);

    let out = cached.embed(&one("x")).await.unwrap();

    assert_eq!(out[0][0], UNSTATED);
    assert_eq!(*seen.lock().unwrap(), vec![None]);
}
