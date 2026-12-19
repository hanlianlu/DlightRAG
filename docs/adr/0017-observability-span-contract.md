# Observability span contract

## Status

Accepted and implemented. The only `observability` keys are operational (destination, process identity, sampling): the vocabulary is code, and the contract is one registry plus its tests. Where the traces go and how usage is counted is decided in [ADR 0040](0040-observability-lands-in-clickstack.md); what may leave the process is decided in [ADR 0039](0039-observability-is-always-on-and-the-seam-masks-private-data.md).

## Context

Traces are a product surface, not a by-product: observations are grouped into traces by the OpenTelemetry context, and every dashboard, evaluator, and saved filter targets observation *names*. Three problems made the names unusable as an API:

- **Names carried model ids** (`llm_<model>`, `embed_<model>`, `rerank/<model>`). Swapping a model renamed the operation and silently broke every aggregate. The model is already an attribute of its own.
- **Retired names lived on** with no version marker, so old and new naming shared one bucket.
- **The tree did not hold.** The Run's root span was opened *before* the agent branch, so the loop, its Turns, and their provider calls ran outside it and an agent Run produced a trace of dangling provider calls; ingestion's per-chunk calls did not nest under their batch; and no production call site passed `session_id` at all.

## Decision

- **A closed, typed span vocabulary.** `engine/ai/telemetry.py` owns `SpanName`, `SpanType`, and `SPAN_TYPES`; the exporter derives every observation's kind from that registry, which the composition root hands it as constructor data (`span_types=SPAN_TYPES`), so a call site cannot disagree with the registry and cannot restate a kind. Names are verb-first and free of dynamic values (no model, workspace, Run, document, or strategy). [Observability](../observability.md) publishes the table.
- **One unit of work owns one root, opened where the work is executed.** The Answer Run's root, `run-answer`, is the claimed Run's executor (`application/answer/execution/executor.py`) — inside the worker that owns the lease, wrapping deferral, recovery, and settlement — not the HTTP request that admitted it; a Child Run is driven inside its parent's trace. The Retrieval Run's root, `run-retrieval`, is its executor (`application/retrieval/execution.py`), and ingestion opens `ingest-documents` in the ingestion engine. Tools are `execute-agent-tool` observations nested under the agent observation that requested them, with one `generate-agent-turn` per model call in the loop, so per-step reasoning and cost stay visible. Startup capability probes and the sweep that resumes interrupted ingestion are not units of work and open no observation, and the exporter runs on a tracer provider of its own, so no span another library opens can parent an observation.
- **Attribution is applied once, at the boundary, by the seam.** `Telemetry.trace(session_id, user_id)` carries the Agent Session and the owner to every observation opened inside its scope; no call site threads ids and no span restates them.
- **Redaction is a property of the seam.** The classifier of ADR 0039 runs when an observation opens and when it updates, so a span cannot leak a query or an answer by updating later.
- **Deployment identity is explicit.** The exporter's resource carries `service.name`, `service.version` (the `release`, defaulting to the running package version) and `deployment.environment.name`, so two deployments and two releases never share a bucket.
- **The vocabulary is enforced, not documented.** `tests/unit/test_observability.py` fails when an observed name is not a registered literal (a name built by f-string, or `observe` reached through an alias, is refused), when a registered name is unused, when a registered kind disagrees with the table in `docs/observability.md`, when code other than the registry maps a name to a kind, when the composition root stops handing the registry to the exporter, and when a Run root is opened without exactly one trace attribution scope.

## Considered options

- **Keep model ids in names and filter by model elsewhere.** Rejected: the model is already an attribute on `generation` (`gen_ai.request.model`), and a name that changes with configuration cannot be an aggregate key or an evaluator target.
- **Name spans after the Tool, workspace, or Run (`search_knowledge_base`, `run-abc123`).** Rejected: cardinality explodes and every dashboard fragments. Tool identity is `gen_ai.tool.name` and metadata on `execute-agent-tool`.
- **Open the Run root in the HTTP request so the trace starts at admission.** Rejected: the Run outlives the request by design (durable worker, leases, deferral), so a request-scoped root closes before the work it claims to describe — exactly the dangling-parent failure above.
- **Let a generic exception mapping own the trace level.** Rejected: `RunCancellationObserved` and `LeaseLostError` are terminal outcomes a caller asked for, so an observation that reports its own `level` first keeps it and is not re-labelled `ERROR`.
- **Forward an unrecognized provider usage dialect verbatim.** Rejected: a price table keys on the usage buckets a span carries, so arbitrary keys produce silently empty usage instead of a diagnosable gap; an unrecognized dialect contributes no usage attribute.
- **Let each call site decide its own observation kind.** Rejected: it is how one operation ended up as both `llm_*` and `agent_model_turn` with different kinds, and rerank as a `span` that carried a model.

## Consequences

- A new observation costs one registry entry and one row in the table of `docs/observability.md`; the contract tests refuse the cases listed above.
- Reviews start at one tree per Run: the trace table shows the question and the answer because the root carries them, and a session view replays a conversation in order.
- Cost and latency keep their model dimension without keeping it in a name, so a model swap changes an attribute rather than an aggregate key.
- Deployments are separable by `environment` and `release`.
- Model work LightRAG performs outside any root (the entity and relation rebuild after a delete that other documents share) has no ambient parent and surfaces as a trace of its own: it is exported rather than dropped, because it is real spend a reviewer would otherwise never see. Closing that gap is a library-side change, not a naming one.
