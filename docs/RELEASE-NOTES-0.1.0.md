# kumbukumbu-embeddings 0.1.0

First public release.

- `EmbeddingProvider`: one trait for every backend, with a query/document
  `Purpose` for models that mark the two differently.
- Local inference with ONNX Runtime (`OnnxEmbeddingProvider`): BERT-style
  models, attention-masked mean pooling, L2 normalisation. Needs
  libonnxruntime 1.25 or newer.
- One remote client (`OpenAIEmbeddingProvider`) for the OpenAI shape (OpenAI,
  Mistral, Voyage, Ollama, LM Studio, vLLM, text-embeddings-inference, any
  compatible server) and for Google Gemini's own protocol.
- `Selection`: the backend chosen from configuration, one set of variable
  names under a prefix; unknown names, missing keys, unknown vector sizes and
  keys sent in clear are refused.
- `CachedEmbeddingProvider`, per-request retry and request quota.
- `space`: decide whether stored vectors still match the model writing to
  them.

Minimum supported Rust: 1.90. tokenizers 1.x.
