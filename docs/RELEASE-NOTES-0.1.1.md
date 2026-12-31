# kumbukumbu-embeddings 0.1.1

**Security: a redirect is no longer followed.** With Google Gemini, 0.1.0 repeated
the API key to whatever address the configured one redirected to. A redirect is
now an error that names the new address. Nothing else changes in an application.

- The documentation of the crate is shorter and describes the crate alone.
- The README says which ONNX Runtime an Intel Mac needs.
- The local provider is tested on a real model, on Linux (Intel/AMD and ARM),
  Windows and Apple Silicon.

Minimum supported Rust: 1.90.
