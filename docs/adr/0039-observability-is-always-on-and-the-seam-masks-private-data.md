# ADR 0039 — Always-On Observability, Privacy Masking, Span Contract, and Step Provenance

**Domain**: Models, Policies & Observability

## Status

Accepted and implemented. Always-on OTLP observability to ClickStack with in-process privacy masking, a
closed typed span contract, durable per-step `call` provenance on Session entries, and bounded,
edge-masked model reasoning surfaces are live.

## Context

Durable Runs ([ADR 0007](0007-unified-durable-runs-and-execution-lanes.md)) need three visibility planes, none
of which may leak credentials, host paths or protected Skill text: operator telemetry (always on, masked in
process, one root per unit of work, tokens counted once), durable per-step provenance (which model and
parameters produced each entry, without raw prompts or keys), and an owner's reasoning trace (live and
retrospective, without changing stored transcripts or exposing provider thoughts to machine APIs).

## Decision

### 1. Always-On Seam and In-Process Privacy Masking

- **No capture switch**: there is no privacy or capture boolean; settings are operational only, and omitting
  `otlp_endpoint` installs no-op telemetry.
- **One in-process classifier**: every exported observation, log and exception is masked inside the process
  (credentials redacted, home paths digested, binary media omitted, unknown types failing closed, prose and
  tool arguments bounded). Masking is by keys and shapes, not text meaning.
- **Fault isolation**: bounded queues drop rather than block, a failed exporter degrades to no-op, outages log
  once, and the browser SDK masks all text and inputs.

Classes, bounds and settings are in [Observability](../observability.md).

### 2. Closed Span Contract and ClickStack OTLP Export

- **Closed span vocabulary**: `engine/ai/telemetry.py` owns the verb-first `SpanName` and `SpanType` registry
  (no model, workspace, Run or tool names in them), checked against
  [Observability](../observability.md) by a test.
- **Single root, isolated provider**: each unit of work opens its root inside execution (`run-answer`,
  `run-retrieval`, `ingest-documents`); startup probes and sweeps open none. The tracer provider is private, so
  FastAPI and MCP spans never pollute product traces.
- **ClickStack over OTLP/HTTP, one count per token**: input tokens include cache reads, a cache-read subset is
  reported where supported, output includes reasoning, provider charges are forwarded and DlightRAG has no
  price table. Owner erasure reaches ClickHouse.

### 3. Durable Step Provenance (`call` Record)

Every Assistant and Compaction entry, parent and Child, carries an optional allowlisted `call` object written in
the entry's transaction: model role, provider, model, endpoint fingerprint (never a URL), API family, Connection
id (never a key or tag), effective parameters and an options digest with secret-shaped keys removed, queue and
duration milliseconds, and SHA-256 digests of system, tools and request text (never the text). Recovery, Plan
digests and usage totals ignore it, client transcripts omit it, and operator and consented exports keep it.

### 4. Bounded, Edge-Masked Model Reasoning Surface

- **Stored whole, shown on two owner surfaces**: provider reasoning is kept in entries, events and consented
  exports, never in ClickStack. The Run's owner sees it, through the protected-Skill reader gate
  ([ADR 0046](0046-a-skills-documents-are-its-authors-to-publish.md)), live (`reasoning` events of the root
  agent, cleared at settlement) and in the retrospective transcript (bounded to 4,000 characters per message).
- **Excluded**: REST/MCP transcript tails, search and public Child status carry none.

## Consequences & Boundaries

- **Operational guarantees**: each Run yields one masked trace tree with per-provider token counts; each stored
  model step has verifiable provenance free of credentials; owners see reasoning only through the reader gate.
- **Trade-offs and limits**: secrets typed into ordinary prose remain bounded exportable text; auxiliary calls
  that write no entry (extraction, rerank, embeddings) have spans but no `call` record; long reasoning is cut in
  the transcript view while stored whole.
- **Non-goals**: collector-side redaction, price tables, prompt management or LLM-judge features in ClickStack,
  live child reasoning in the parent chat, and storing masked reasoning.
