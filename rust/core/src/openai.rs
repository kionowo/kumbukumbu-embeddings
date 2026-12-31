//! OpenAI-compatible embeddings provider.
//!
//! Handles what a base remote provider needs: per-request timeout, batching to
//! a max chunk size, and truncation of over-long inputs. Caching is NOT here —
//! it is a composable wrapper (`CachedEmbeddingProvider`).
//!
//! The request quota and the retry ARE here, both optional
//! (`with_request_quota`, `with_retry`): one `embed` sends one request per
//! batch chunk, so only this provider sees requests. A wrapper around it counts
//! calls: a 6 000-text call is 188 requests on one quota token, and a retry of
//! the call re-sends every chunk that had already succeeded. A retried request
//! takes its own quota token, since it is one more request.
//!
//! The API key travels as a bearer token, so a `base_url` in plain `http://`
//! is refused unless its host is a loopback address or one the caller named
//! with `allow_plain_http_host` (a local model server, a private proxy).

use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::retry::retry_with;
use crate::{EmbeddingProvider, Error, RequestQuota, Result, RetryConfig};
use crate::{Protocol, Provider, Purpose};

/// Configuration for the OpenAI embedding provider.
///
/// `Debug` is written by hand: it holds the API key, and a derived `Debug`
/// printed it wherever the config, or anything holding it, was logged.
#[derive(Clone)]
pub struct OpenAIEmbeddingConfig {
    /// Base URL for the OpenAI-compatible API (default: `https://api.openai.com`).
    pub base_url: String,
    /// Embedding model name, e.g. "text-embedding-3-small".
    pub model: String,
    /// API key for authentication.
    pub api_key: String,
    /// Expected embedding dimensionality (validated against the response).
    pub dims: usize,
    /// Per-request timeout.
    pub timeout: Duration,
    /// Max number of inputs sent in a single API request.
    pub batch_size: usize,
    /// Inputs longer than this (in chars) are truncated before sending.
    pub max_text_length: usize,
    /// Requests per period, taken once per HTTP request (one per batch chunk).
    pub request_quota: Option<RequestQuota>,
    /// Backoff applied to each HTTP request; `None` sends each once.
    pub retry: Option<RetryConfig>,
    /// Hosts the key may be sent to over plain `http://`, besides loopback.
    pub plain_http_hosts: Vec<String>,
    /// The wire protocol; set from the [`Provider`] by `for_provider_model`.
    pub protocol: Protocol,
}

/// `url` without the `user:password@` it may hold.
pub(crate) fn without_login(url: &str) -> std::borrow::Cow<'_, str> {
    let start = url.find("://").map_or(0, |at| at + 3);
    let end = url[start..]
        .find(['/', '?', '#'])
        .map_or(url.len(), |at| start + at);
    match url[start..end].rfind('@') {
        Some(at) => format!("{}{}", &url[..start], &url[start + at + 1..]).into(),
        None => url.into(),
    }
}

impl fmt::Debug for OpenAIEmbeddingConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAIEmbeddingConfig")
            .field("base_url", &without_login(&self.base_url))
            .field("model", &self.model)
            .field("api_key", &"<redacted>")
            .field("dims", &self.dims)
            .field("timeout", &self.timeout)
            .field("batch_size", &self.batch_size)
            .field("max_text_length", &self.max_text_length)
            .field("request_quota", &self.request_quota.is_some())
            .field("retry", &self.retry)
            .field("plain_http_hosts", &self.plain_http_hosts)
            .field("protocol", &self.protocol)
            .finish()
    }
}

impl OpenAIEmbeddingConfig {
    /// Construct with sensible defaults for timeout/batch/truncation.
    pub fn new(
        base_url: impl Into<String>,
        model: impl Into<String>,
        api_key: impl Into<String>,
        dims: usize,
    ) -> Self {
        Self {
            base_url: base_url.into(),
            model: model.into(),
            api_key: api_key.into(),
            dims,
            timeout: Duration::from_secs(30),
            batch_size: 32,
            max_text_length: 8192,
            request_quota: None,
            retry: None,
            plain_http_hosts: Vec::new(),
            protocol: Protocol::OpenAI,
        }
    }

    /// Configure for a named service, at its default model.
    ///
    /// `Provider::Mistral` and a key is the whole of it: the URL, the model and
    /// the dimensions come from [`Provider`]. Refused for a self-hosted service,
    /// which serves whatever model its operator loaded and therefore has no
    /// default to offer.
    pub fn for_provider(provider: Provider, api_key: impl Into<String>) -> Result<Self> {
        let model = provider.default_model().ok_or_else(|| {
            Error::Permanent(format!(
                "{} serves whatever model its operator loaded, so there is no default \
                 to pick: name one with `for_provider_model`, or use `new` to give the \
                 URL, the model and the dimensions yourself",
                provider.as_str()
            ))
        })?;
        Self::for_provider_model(provider, model, api_key)
    }

    /// Configure for a named model on a named service.
    ///
    /// Refused when this crate does not know that model's dimensions, rather
    /// than guessing: a guessed dimension is a number that looks measured, and
    /// the one place it would surface is the first response, as a mismatch the
    /// caller then has to interpret. Pass the number to [`Self::new`] instead.
    pub fn for_provider_model(
        provider: Provider,
        model: impl Into<String>,
        api_key: impl Into<String>,
    ) -> Result<Self> {
        let model = model.into();
        let base_url = provider.base_url().ok_or_else(|| {
            Error::Permanent(
                "Provider::Compatible names no URL by design: use `new` with the one \
                 your service listens on"
                    .to_string(),
            )
        })?;
        let dims = provider.dims(&model).ok_or_else(|| {
            Error::Permanent(format!(
                "this crate does not know how many dimensions {model} returns on {}, \
                 and will not guess. Use `new(\"{base_url}\", \"{model}\", key, dims)` \
                 with the number from the model's own documentation",
                provider.as_str()
            ))
        })?;
        let mut config = Self::new(base_url, model, api_key, dims);
        config.protocol = provider.protocol();
        Ok(config)
    }

    /// Retry each HTTP request under `retry`: transient failures only, a
    /// permanent one (a 4xx, a wrong dimension) returned at once.
    pub fn with_retry(mut self, retry: RetryConfig) -> Self {
        self.retry = Some(retry);
        self
    }

    /// Allow the key to travel over plain `http://` to `host`, a server on a
    /// private network the operator trusts. Loopback needs no declaration.
    pub fn allow_plain_http_host(mut self, host: impl Into<String>) -> Self {
        self.plain_http_hosts.push(host.into().to_ascii_lowercase());
        self
    }

    /// Refuse a `base_url` the key must not be sent to: not a URL, or plain
    /// `http://` to a host that is neither loopback nor declared. Checked
    /// before every request; a caller may also call it at start-up, to refuse
    /// the configuration there rather than at the first embedding.
    pub fn check_transport(&self) -> Result<()> {
        let url = reqwest::Url::parse(&self.base_url).map_err(|e| {
            Error::Permanent(format!(
                "OpenAI base URL {:?} is not a URL: {e}",
                without_login(&self.base_url)
            ))
        })?;
        match url.scheme() {
            "https" => Ok(()),
            "http" => {
                let host = url
                    .host_str()
                    .unwrap_or("")
                    .trim_start_matches('[')
                    .trim_end_matches(']')
                    .to_ascii_lowercase();
                let loopback = host == "localhost"
                    || host
                        .parse::<std::net::IpAddr>()
                        .is_ok_and(|ip| ip.is_loopback());
                let private = !host.is_empty()
                    && (loopback || self.plain_http_hosts.iter().any(|h| h == &host));
                if private {
                    Ok(())
                } else {
                    Err(Error::Permanent(format!(
                        "refusing to send the API key in clear to {}: use https, or declare \
                         the host with allow_plain_http_host",
                        url.host_str().unwrap_or("<no host>")
                    )))
                }
            }
            other => Err(Error::Permanent(format!(
                "OpenAI base URL scheme {other:?} is not supported"
            ))),
        }
    }

    /// Take one token of `quota` before every HTTP request this provider sends.
    pub fn with_request_quota(mut self, quota: RequestQuota) -> Self {
        self.request_quota = Some(quota);
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }
    pub fn with_max_text_length(mut self, max_text_length: usize) -> Self {
        self.max_text_length = max_text_length;
        self
    }
}

#[derive(Clone)]
pub struct OpenAIEmbeddingProvider {
    client: reqwest::Client,
    config: OpenAIEmbeddingConfig,
    /// What [`EmbeddingProvider::name`] reports: the recipe, not the model.
    ///
    /// The model alone does not identify a vector space. `mistral-embed`
    /// served by Mistral and the same name served by a proxy or a local
    /// stand-in are different spaces, and two deployments pointing at
    /// different `dims` are too. The ONNX provider has folded a fingerprint
    /// into its name for exactly this reason; this side was reporting
    /// `self.config.model` and nothing else.
    name: String,
}

impl fmt::Debug for OpenAIEmbeddingProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The config's own Debug, which redacts the key.
        f.debug_struct("OpenAIEmbeddingProvider")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl OpenAIEmbeddingProvider {
    pub fn new(config: OpenAIEmbeddingConfig) -> Self {
        // The base URL is in there because it is what distinguishes one
        // service from another serving the same model name. Without the login
        // it may hold (`https://user:password@proxy`): a name reaches the logs,
        // and the record kept of a vector space.
        let name = format!(
            "remote:{}/{}@{}",
            without_login(&config.base_url).trim_end_matches('/'),
            config.model,
            config.dims
        );
        Self {
            // A redirect is not followed: reqwest would repeat Gemini's
            // `x-goog-api-key`, and the texts, to whatever host it names.
            client: reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .expect("the TLS backend starts"),
            config,
            name,
        }
    }

    fn truncate(&self, text: &str) -> String {
        if text.chars().count() <= self.config.max_text_length {
            text.to_string()
        } else {
            text.chars().take(self.config.max_text_length).collect()
        }
    }

    /// One chunk, under the configured retry. Each attempt is one request,
    /// and takes its own quota token.
    async fn embed_chunk(
        &self,
        chunk: &[String],
        purpose: Option<Purpose>,
    ) -> Result<Vec<Vec<f32>>> {
        match &self.config.retry {
            Some(retry) => retry_with(retry, || self.send_chunk(chunk, purpose)).await,
            None => self.send_chunk(chunk, purpose).await,
        }
    }

    /// The request for one chunk, on the configured protocol.
    fn request(&self, chunk: &[String], purpose: Option<Purpose>) -> reqwest::RequestBuilder {
        let base = self.config.base_url.trim_end_matches('/');
        match self.config.protocol {
            Protocol::OpenAI => self
                .client
                .post(format!("{base}/v1/embeddings"))
                .bearer_auth(&self.config.api_key)
                .json(&OpenAIEmbeddingRequest {
                    model: self.config.model.clone(),
                    input: chunk.to_vec(),
                }),
            Protocol::Gemini => {
                let model = format!("models/{}", self.config.model);
                // gemini-embedding-2 refuses taskType (it marks the purpose
                // in the text instead); the others take it.
                let task_type = purpose
                    .filter(|_| !self.config.model.starts_with("gemini-embedding-2"))
                    .map(|p| match p {
                        Purpose::Query => "RETRIEVAL_QUERY",
                        Purpose::Document => "RETRIEVAL_DOCUMENT",
                    });
                let requests = chunk
                    .iter()
                    .map(|text| GeminiRequest {
                        model: model.clone(),
                        content: GeminiContent {
                            parts: vec![GeminiPart { text: text.clone() }],
                        },
                        task_type,
                        output_dimensionality: self.config.dims,
                    })
                    .collect();
                self.client
                    .post(format!("{base}/v1beta/{model}:batchEmbedContents"))
                    .header("x-goog-api-key", &self.config.api_key)
                    .json(&GeminiBatchRequest { requests })
            }
        }
    }

    /// The vectors out of a response body, on the configured protocol.
    fn vectors(&self, value: Value) -> Result<Vec<Vec<f32>>> {
        let invalid = |e: serde_json::Error| {
            Error::EmbeddingError(format!("Invalid embeddings payload: {e}"))
        };
        Ok(match self.config.protocol {
            Protocol::OpenAI => {
                let mut data = serde_json::from_value::<OpenAIEmbeddingResponse>(value)
                    .map_err(invalid)?
                    .data;
                // Each vector names its input. A server that answers them in
                // another order would otherwise give one text another's vector.
                data.sort_by_key(|d| d.index);
                data.into_iter().map(|d| d.embedding).collect()
            }
            Protocol::Gemini => serde_json::from_value::<GeminiBatchResponse>(value)
                .map_err(invalid)?
                .embeddings
                .into_iter()
                .map(|e| e.values)
                .collect(),
        })
    }

    /// One API request for a single chunk (already truncated, <= batch_size).
    ///
    /// Failures are sorted for the retry policy: transport errors, timeouts,
    /// 5xx, 408 and 429 may pass; any other 4xx, and a response of the wrong
    /// count or dimension, will not — a wrong key, model or `dims` is
    /// `Error::Permanent`.
    async fn send_chunk(
        &self,
        chunk: &[String],
        purpose: Option<Purpose>,
    ) -> Result<Vec<Vec<f32>>> {
        self.config.check_transport()?;
        if let Some(quota) = &self.config.request_quota {
            quota.acquire().await;
        }
        let resp = self
            .request(chunk, purpose)
            .timeout(self.config.timeout)
            .send()
            .await
            .map_err(|e| {
                Error::EmbeddingError(format!("{} embeddings request failed: {e}", self.name))
            })?;

        let status = resp.status();
        if status.is_redirection() {
            let to = resp.headers().get(reqwest::header::LOCATION);
            let to = to.and_then(|to| to.to_str().ok()).unwrap_or("elsewhere");
            return Err(Error::Permanent(format!(
                "{} redirects to {to}: use that address as the base URL",
                self.name
            )));
        }
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            let message = format!(
                "{} embeddings API error (status {status}): {body}",
                self.name
            );
            let passing = status.is_server_error()
                || status == reqwest::StatusCode::TOO_MANY_REQUESTS
                || status == reqwest::StatusCode::REQUEST_TIMEOUT;
            return Err(if passing {
                Error::EmbeddingError(message)
            } else {
                Error::Permanent(message)
            });
        }
        let value = resp.json::<Value>().await.map_err(|e| {
            Error::EmbeddingError(format!("Failed to parse embeddings response: {e}"))
        })?;

        let vectors = self.vectors(value)?;
        if vectors.len() != chunk.len() {
            return Err(Error::Permanent(format!(
                "Embedding count mismatch: expected {}, got {}",
                chunk.len(),
                vectors.len()
            )));
        }
        if let Some(v) = vectors.iter().find(|v| v.len() != self.config.dims) {
            return Err(Error::Permanent(format!(
                "Embedding dimension mismatch: expected {}, got {}",
                self.config.dims,
                v.len()
            )));
        }
        Ok(vectors)
    }

    async fn embed_with(
        &self,
        texts: &[String],
        purpose: Option<Purpose>,
    ) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let clean: Vec<String> = texts.iter().map(|t| self.truncate(t)).collect();
        let mut out = Vec::with_capacity(clean.len());
        for chunk in clean.chunks(self.config.batch_size.max(1)) {
            out.extend(self.embed_chunk(chunk, purpose).await?);
        }
        Ok(out)
    }
}

#[derive(Debug, Serialize)]
struct OpenAIEmbeddingRequest {
    model: String,
    input: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAIEmbeddingResponse {
    data: Vec<OpenAIEmbeddingData>,
}

#[derive(Debug, Deserialize)]
struct OpenAIEmbeddingData {
    /// The input it is the vector of. A server that leaves it out keeps the order.
    #[serde(default)]
    index: usize,
    embedding: Vec<f32>,
}

#[derive(Debug, Serialize)]
struct GeminiBatchRequest {
    requests: Vec<GeminiRequest>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct GeminiRequest {
    model: String,
    content: GeminiContent,
    #[serde(skip_serializing_if = "Option::is_none")]
    task_type: Option<&'static str>,
    /// Always sent: the configured `dims` is what the response is checked
    /// against, and Gemini serves 128 to 3072 — 1536 fits pgvector's index.
    output_dimensionality: usize,
}

#[derive(Debug, Serialize)]
struct GeminiContent {
    parts: Vec<GeminiPart>,
}

#[derive(Debug, Serialize)]
struct GeminiPart {
    text: String,
}

#[derive(Debug, Deserialize)]
struct GeminiBatchResponse {
    embeddings: Vec<GeminiEmbedding>,
}

#[derive(Debug, Deserialize)]
struct GeminiEmbedding {
    values: Vec<f32>,
}

#[async_trait]
impl EmbeddingProvider for OpenAIEmbeddingProvider {
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed_with(texts, None).await
    }

    /// Gemini is told the purpose (`taskType`); the OpenAI shape has no field
    /// for it and is sent the same request either way.
    async fn embed_for(&self, texts: &[String], purpose: Purpose) -> Result<Vec<Vec<f32>>> {
        self.embed_with(texts, Some(purpose)).await
    }

    fn dims(&self) -> usize {
        self.config.dims
    }

    fn name(&self) -> &str {
        &self.name
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    /// A one-route OpenAI stand-in: answers every request with `status`, and an
    /// embedding of `dims` per input, counting requests.
    async fn server(status: u16, dims: usize) -> (String, Arc<AtomicUsize>) {
        server_with(dims, move |_| status).await
    }

    /// The same, answering request number `n` (from 0) with `status_of(n)`.
    async fn server_with(
        dims: usize,
        status_of: impl Fn(usize) -> u16 + Send + Sync + Copy + 'static,
    ) -> (String, Arc<AtomicUsize>) {
        let (url, requests, _) = serve(dims, status_of).await;
        (url, requests)
    }

    /// Every request received, as (lowercased head, JSON body).
    type Seen = Arc<std::sync::Mutex<Vec<(String, Value)>>>;

    /// The stand-in itself. It answers in the shape it was asked in: a
    /// Gemini batch (`requests`) gets `embeddings[].values`, anything else the
    /// OpenAI `data[].embedding`.
    async fn serve(
        dims: usize,
        status_of: impl Fn(usize) -> u16 + Send + Sync + Copy + 'static,
    ) -> (String, Arc<AtomicUsize>, Seen) {
        let seen: Seen = Default::default();
        let recorded = seen.clone();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let requests = Arc::new(AtomicUsize::new(0));
        let counted = requests.clone();
        tokio::spawn(async move {
            loop {
                let (mut sock, _) = listener.accept().await.unwrap();
                let counted = counted.clone();
                let recorded = recorded.clone();
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    let body_start = loop {
                        let n = sock.read(&mut tmp).await.unwrap();
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break i + 4;
                        }
                    };
                    let head = String::from_utf8_lossy(&buf[..body_start]).to_lowercase();
                    let len: usize = head
                        .lines()
                        .find_map(|l| l.strip_prefix("content-length:"))
                        .map(|v| v.trim().parse().unwrap())
                        .unwrap_or(0);
                    while buf.len() < body_start + len {
                        let n = sock.read(&mut tmp).await.unwrap();
                        buf.extend_from_slice(&tmp[..n]);
                    }
                    let status = status_of(counted.fetch_add(1, Ordering::SeqCst));
                    let request: Value = serde_json::from_slice(&buf[body_start..]).unwrap();
                    recorded
                        .lock()
                        .unwrap()
                        .push((head.clone(), request.clone()));
                    let gemini = request.get("requests").is_some();
                    let inputs = request[if gemini { "requests" } else { "input" }]
                        .as_array()
                        .map_or(0, |a| a.len());
                    let body = if status == 200 && gemini {
                        let data: Vec<Value> = (0..inputs)
                            .map(|_| serde_json::json!({"values": vec![0.5f32; dims]}))
                            .collect();
                        serde_json::json!({ "embeddings": data }).to_string()
                    } else if status == 200 {
                        let data: Vec<Value> = (0..inputs)
                            .map(|_| serde_json::json!({"embedding": vec![0.5f32; dims]}))
                            .collect();
                        serde_json::json!({ "data": data }).to_string()
                    } else {
                        serde_json::json!({"error": {"message": "refused"}}).to_string()
                    };
                    let reply = format!(
                        "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    sock.write_all(reply.as_bytes()).await.unwrap();
                });
            }
        });
        (format!("http://{addr}"), requests, seen)
    }

    #[tokio::test]
    async fn google_is_spoken_to_on_its_own_protocol_and_told_the_purpose() {
        let (url, _, seen) = serve(3072, |_| 200).await;
        let mut config =
            OpenAIEmbeddingConfig::for_provider(Provider::Google, "g-key").expect("known");
        assert_eq!(
            (config.model.as_str(), config.dims),
            ("gemini-embedding-001", 3072)
        );
        config.base_url = url;
        let provider = OpenAIEmbeddingProvider::new(config.with_batch_size(2));

        let out = provider.embed_for(&texts(3), Purpose::Query).await.unwrap();
        assert_eq!((out.len(), out[0].len()), (3, 3072));
        provider.embed(&texts(1)).await.unwrap();

        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 3, "3 texts at batch 2, then 1: three requests");
        let (head, body) = &seen[0];
        assert!(
            head.starts_with("post /v1beta/models/gemini-embedding-001:batchembedcontents "),
            "{head}"
        );
        assert!(head.contains("x-goog-api-key: g-key") && !head.contains("authorization"));
        let first = &body["requests"][0];
        assert_eq!(first["model"], "models/gemini-embedding-001");
        assert_eq!(first["content"]["parts"][0]["text"], "text 0");
        assert_eq!(first["taskType"], "RETRIEVAL_QUERY");
        assert_eq!(first["outputDimensionality"], 3072);
        assert!(
            seen[2].1["requests"][0].get("taskType").is_none(),
            "no purpose, no taskType"
        );
    }

    #[tokio::test]
    async fn gemini_embedding_2_is_not_sent_a_task_type_it_refuses() {
        let (url, _, seen) = serve(3072, |_| 200).await;
        let mut config =
            OpenAIEmbeddingConfig::for_provider_model(Provider::Google, "gemini-embedding-2", "k")
                .unwrap();
        config.base_url = url;
        OpenAIEmbeddingProvider::new(config)
            .embed_for(&texts(1), Purpose::Document)
            .await
            .unwrap();
        assert!(seen.lock().unwrap()[0].1["requests"][0]
            .get("taskType")
            .is_none());
    }

    fn texts(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("text {i}")).collect()
    }

    #[test]
    fn a_named_provider_fills_in_the_url_the_model_and_the_size() {
        let c = OpenAIEmbeddingConfig::for_provider(Provider::Mistral, "k")
            .expect("Mistral has a default model and this crate knows its size");

        assert_eq!(c.base_url, "https://api.mistral.ai");
        assert_eq!(c.model, "mistral-embed");
        assert_eq!(c.dims, 1024);
    }

    #[test]
    fn a_self_hosted_provider_is_refused_a_default_rather_than_given_one() {
        // It serves whatever its operator loaded. The refusal has to say what
        // to do instead, or it is just a wall.
        let refused = OpenAIEmbeddingConfig::for_provider(Provider::Ollama, "k")
            .expect_err("Ollama has no default model to offer");
        let said = refused.to_string();

        assert!(said.contains("for_provider_model"), "{said}");
        assert!(
            matches!(refused, Error::Permanent(_)),
            "a configuration refusal does not improve on a retry"
        );
    }

    #[test]
    fn an_unknown_model_is_refused_rather_than_guessed_at() {
        let refused =
            OpenAIEmbeddingConfig::for_provider_model(Provider::Mistral, "mistral-embed-v9", "k")
                .expect_err("this crate does not know that model");
        let said = refused.to_string();

        assert!(said.contains("will not guess"), "{said}");
        assert!(said.contains("mistral-embed-v9"), "{said}");
    }

    #[test]
    fn the_api_key_never_reaches_debug() {
        let config = OpenAIEmbeddingConfig::new(
            "https://api.openai.com",
            "text-embedding-3-small",
            "sk-test-SHOULD-NOT-APPEAR",
            1536,
        );
        let printed = format!("{:?}", config);
        assert!(!printed.contains("sk-test-SHOULD-NOT-APPEAR"), "{printed}");
        assert!(!printed.contains("sk-"), "{printed}");
        assert!(printed.contains("<redacted>") && printed.contains("text-embedding-3-small"));

        let provider = format!("{:?}", OpenAIEmbeddingProvider::new(config));
        assert!(!provider.contains("sk-"), "{provider}");
    }

    #[tokio::test]
    async fn the_quota_counts_requests_not_calls() {
        // 2 per 400 ms: a burst of 2, then one token every 200 ms. A batch of 4
        // texts at batch_size 1 is 4 requests, so the call waits at least one
        // full refill interval. (2 per minute is the same rule over 30 s.)
        let (url, requests) = server(200, 3).await;
        let provider = OpenAIEmbeddingProvider::new(
            OpenAIEmbeddingConfig::new(url, "m", "k", 3)
                .with_batch_size(1)
                .with_request_quota(
                    RequestQuota::per_period(2, Duration::from_millis(400)).unwrap(),
                ),
        );

        let started = std::time::Instant::now();
        let out = provider.embed(&texts(4)).await.unwrap();

        assert_eq!(out.len(), 4);
        assert_eq!(requests.load(Ordering::SeqCst), 4, "one request per chunk");
        assert!(
            started.elapsed() >= Duration::from_millis(200),
            "{:?}",
            started.elapsed()
        );
    }

    #[tokio::test]
    async fn a_client_error_is_permanent_and_a_server_error_is_not() {
        for (status, permanent) in [(401, true), (404, true), (429, false), (503, false)] {
            let (url, _) = server(status, 3).await;
            let provider =
                OpenAIEmbeddingProvider::new(OpenAIEmbeddingConfig::new(url, "m", "k", 3));
            let err = provider.embed(&texts(1)).await.unwrap_err();
            assert_eq!(err.is_permanent(), permanent, "status {status}: {err}");
        }
    }

    #[test]
    fn a_vector_goes_to_the_text_it_was_made_of() {
        let provider =
            OpenAIEmbeddingProvider::new(OpenAIEmbeddingConfig::new("https://x", "m", "k", 1));
        let item = |index: usize, v: f32| serde_json::json!({"index": index, "embedding": [v]});
        let answer = serde_json::json!({"data": [item(2, 2.0), item(0, 0.0), item(1, 1.0)]});
        assert_eq!(
            provider.vectors(answer).unwrap(),
            [vec![0.0], vec![1.0], vec![2.0]]
        );
        // Without an index, in the order given.
        let answer = serde_json::json!({"data": [{"embedding": [5.0]}, {"embedding": [4.0]}]});
        assert_eq!(provider.vectors(answer).unwrap(), [vec![5.0], vec![4.0]]);
    }

    #[test]
    fn a_login_in_the_url_is_in_no_name_and_no_log() {
        let config =
            OpenAIEmbeddingConfig::new("https://user:p%40ss@proxy.example/v?a=@b", "m", "k", 1);
        assert!(!format!("{config:?}").contains("p%40ss"));
        let provider = OpenAIEmbeddingProvider::new(config);
        assert_eq!(provider.name(), "remote:https://proxy.example/v?a=@b/m@1");
        for plain in ["https://api.openai.com", "http://h/a@b", "not a url", ""] {
            assert_eq!(without_login(plain), plain);
        }
    }

    #[tokio::test]
    async fn a_redirect_does_not_carry_the_key_away() {
        let (elsewhere, reached, _) = serve(3072, |_| 200).await;
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let to = elsewhere.clone();
        tokio::spawn(async move {
            loop {
                let (mut sock, _) = listener.accept().await.unwrap();
                let _ = sock.read(&mut [0u8; 4096]).await;
                let answer = format!(
                    "HTTP/1.1 307 Temporary Redirect\r\nlocation: {to}\r\n\
                     content-length: 0\r\nconnection: close\r\n\r\n"
                );
                let _ = sock.write_all(answer.as_bytes()).await;
            }
        });
        let mut config = OpenAIEmbeddingConfig::for_provider_model(
            Provider::Google,
            "gemini-embedding-001",
            "k",
        )
        .unwrap();
        config.base_url = url;
        let refused = OpenAIEmbeddingProvider::new(config)
            .embed(&texts(1))
            .await
            .unwrap_err();
        assert_eq!(reached.load(Ordering::SeqCst), 0);
        assert!(refused.is_permanent(), "{refused}");
        assert!(refused.to_string().contains(&elsewhere), "{refused}");
    }

    fn quick_retry() -> RetryConfig {
        RetryConfig {
            max_retries: 3,
            base_delay: Duration::from_millis(1),
            max_delay: Duration::from_millis(5),
        }
    }

    /// One 503 on the third of four chunks costs one more request, not a
    /// replay of the two chunks that had already been embedded.
    #[tokio::test]
    async fn a_failed_chunk_is_retried_alone() {
        let (url, requests) = server_with(3, |n| if n == 2 { 503 } else { 200 }).await;
        let provider = OpenAIEmbeddingProvider::new(
            OpenAIEmbeddingConfig::new(url, "m", "k", 3)
                .with_batch_size(1)
                .with_retry(quick_retry()),
        );

        let out = provider.embed(&texts(4)).await.unwrap();

        assert_eq!(out.len(), 4);
        assert_eq!(requests.load(Ordering::SeqCst), 5, "4 chunks + 1 retry");
    }

    /// A retried request is one more request: it waits for its own token.
    #[tokio::test]
    async fn a_retried_request_takes_its_own_quota_token() {
        // 2 per 400 ms: two texts at batch 1, the first refused once, is three
        // requests, so the third waits a refill interval.
        let (url, requests) = server_with(3, |n| if n == 0 { 503 } else { 200 }).await;
        let provider = OpenAIEmbeddingProvider::new(
            OpenAIEmbeddingConfig::new(url, "m", "k", 3)
                .with_batch_size(1)
                .with_retry(quick_retry())
                .with_request_quota(
                    RequestQuota::per_period(2, Duration::from_millis(400)).unwrap(),
                ),
        );

        let started = std::time::Instant::now();
        provider.embed(&texts(2)).await.unwrap();

        assert_eq!(requests.load(Ordering::SeqCst), 3);
        assert!(
            started.elapsed() >= Duration::from_millis(150),
            "{:?}",
            started.elapsed()
        );
    }

    /// A permanent failure is not retried, chunk by chunk either.
    #[tokio::test]
    async fn a_permanent_failure_is_sent_once() {
        let (url, requests) = server(401, 3).await;
        let provider = OpenAIEmbeddingProvider::new(
            OpenAIEmbeddingConfig::new(url, "m", "k", 3).with_retry(quick_retry()),
        );
        assert!(provider.embed(&texts(3)).await.unwrap_err().is_permanent());
        assert_eq!(requests.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn the_key_is_not_sent_in_clear_to_a_public_host() {
        let config = OpenAIEmbeddingConfig::new("http://example.invalid", "m", "k", 3);
        assert!(config.check_transport().unwrap_err().is_permanent());
        // Refused before any connection: example.invalid does not resolve, so
        // reaching the network would fail with a transient error instead.
        let err = OpenAIEmbeddingProvider::new(config.clone())
            .embed(&texts(1))
            .await
            .unwrap_err();
        assert!(err.is_permanent(), "{err}");
        assert!(err.to_string().contains("in clear"), "{err}");

        // Declared private, or loopback, or https: allowed.
        assert!(config
            .allow_plain_http_host("Example.Invalid")
            .check_transport()
            .is_ok());
        for ok in [
            "https://api.openai.com",
            "http://localhost:11434",
            "http://127.0.0.1:8080",
            "http://[::1]:8080",
        ] {
            let config = OpenAIEmbeddingConfig::new(ok, "m", "k", 3);
            assert!(config.check_transport().is_ok(), "{ok}");
        }
        for bad in ["http://10.0.0.5", "ftp://api.openai.com", "not a url"] {
            let config = OpenAIEmbeddingConfig::new(bad, "m", "k", 3);
            assert!(config.check_transport().is_err(), "{bad}");
        }
    }

    #[tokio::test]
    async fn a_wrong_dimension_is_permanent() {
        let (url, _) = server(200, 5).await;
        let provider = OpenAIEmbeddingProvider::new(OpenAIEmbeddingConfig::new(url, "m", "k", 3));
        assert!(provider.embed(&texts(1)).await.unwrap_err().is_permanent());
    }
}
