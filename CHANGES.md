# Implementation changes

## 2026-12-14

- Implemented the Streamlit customer-support interface, including conversation history, backend status, reset control, and user-safe failure messages.
- Implemented a typed vLLM OpenAI API client with a system prompt, health check, request timeout, and response validation.
- Added `compose.yaml`: it starts vLLM with the existing `models/lora` adapter and starts Streamlit only after vLLM becomes healthy.
- Added a production-oriented Streamlit Dockerfile and `.env.example` for standalone UI use.
- Completed reusable automatic evaluation and human-review output tooling.
- Corrected package imports, output-directory creation, model CPU dtype handling, and training scripts so final adapters/tokenizers are persisted to `models/lora` and `models/qlora`.
- Added unit coverage for vLLM message formation and response parsing.

The old `composer.yaml` is empty and unused; Docker Compose discovers `compose.yaml`.
