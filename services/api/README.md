# Brain Backend

## Purpose

This directory contains a provider-style HTTP adapter for Brain. One API key authenticates a trusted host service. The host authenticates end users and sends each user's opaque ID so Brain can use its existing owner scope. There is no billing, credit balance, or credit-based usage limit.

## Evidence and model boundary

- `braincore/` is the active Python lab runtime. `runtime/` is a separate Rust CLI prototype (`0.1.8`); this API is an adapter around that CLI.
- The runtime accepts `brain-session-event-v5` NDJSON. Its effort values are `low`, `medium`, `high`, `extra`, and `max`; omitted effort defaults to `medium`.
- The runtime manifest reports `loran_model.status = weights_not_present`. The current Rust runtime does not load Loran weights.
- The trained v1 ONNX scorer is an experimental artifact whose synthetic label is reproduced by a fixed rule. A separate utility checkpoint is development-only; the candidate-level v2 trainer has no promotion-eligible checkpoint because suitable counterfactual outcomes are missing.
- Research proposes future Loran candidates as strategy/effort pairs, with quality and resource outcomes measured separately. The host supplies the allowed candidates and must validate any selected candidate.

## API

- `GET /healthz` returns operational status and aggregate counters.
- `GET /v1/models` requires a Bearer API key.
- `POST /v1/chat/completions` requires a Bearer API key and accepts text chat messages, `user`, `effort_level`, `priority`, and `stream`.
- `user` is a stable opaque ID supplied by the host after its own authentication. Do not send email addresses or names.
- `effort_level` is `low`, `medium`, `high`, `extra`, or `max`; default is `medium`. These are the existing runtime profiles.
- `priority` is `high`, `normal`, or `low`; default is `normal`. Priority order is strict and requests are FIFO within each level. Sustained high priority can delay lower levels.
- The queue is bounded. If it is full or a request waits more than 60 seconds, the API responds with HTTP 503 and `Retry-After`. This is overload protection, not a usage or credit limit.
- `usage` reports provider token counts only when every completed model stage supplies them. Otherwise it is `null`; Brain does not invent a tokenizer estimate. No charges are calculated or applied.
- `stream=true` streams runtime progress and then the completed assistant response. The current model client returns complete text, so content is not streamed token by token yet.

The API advertises `brain-runtime`, not `loran`. The current Brain runtime uses a configured language backend; it is not the Loran model. Loran remains an optional future policy adapter after its artifact and quality gates pass.

## Local run

Install `requirements.txt`, set `BRAIN_API_KEY` and the runtime configuration, then run `python -m services.api.main` from the Brain root. Set `BRAIN_RUNTIME_BIN` to the compiled Linux runtime; in the workspace checkout the default points to `local/build-artifacts/brain/rust-target/release/brain`, while a standalone Brain clone defaults to `runtime/rust/target/release/brain`. The current CLI also needs a configured `BRAIN_MODEL_PROVIDER` and `BRAIN_MODEL_ID`; remote providers need their own server-side `BRAIN_MODEL_API_KEY`.

## Capacity and deployment limits

The service uses one Uvicorn process, a configurable asynchronous worker pool (`BRAIN_API_WORKERS`, default 2), a bounded priority queue (`BRAIN_API_QUEUE_CAPACITY`, default 128), a 60-second queue wait timeout, and a 300-second execution timeout. Each accepted request starts a runtime CLI process, so model initialization limits throughput. These settings are backpressure controls, not proof of capacity. Measure CPU, RAM, latency, and provider quota before increasing workers.

Before horizontal scaling, replace the per-request CLI lifecycle with a warmed shared inference service and provide shared queue and storage semantics. The current runtime uses local SQLite and process-local session state; multiple instances do not yet provide shared session continuity.

No credentials or model weights belong in this directory. Keep machine-local material under ignored `local/`; configure deployment secrets through the host's secret environment settings.
