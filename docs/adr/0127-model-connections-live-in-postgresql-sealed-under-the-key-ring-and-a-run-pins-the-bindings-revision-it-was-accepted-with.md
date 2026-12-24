# ADR 0127 — Model Connections, Key-Ring Sealing, Provider Wires, and Agent Effort

**Domain**: Models, Policies & Observability

## Status

Accepted and implemented. Configuration ownership boundaries, key-ring-sealed PostgreSQL Model
Connections, CAS-versioned Model Bindings with per-Run pinning and history pruning, Web key-pool
rotation, stateless provider wires (`chat_completion`, `response`, `interactions`), and caller-chosen
agent effort are live.

## Context

DlightRAG serves single-operator Compose stacks and multi-tenant scaled deployments. Endpoints,
credentials and role assignments must change live across API, MCP and worker processes, while durable Runs
([ADR 0007](0007-unified-durable-runs-and-execution-lanes.md)) recover onto the exact model, wire and effort
they were accepted with, and provider wires and reasoning ladders stay stateless under local Session authority
([ADR 0019](0019-turn-accurate-forking-and-the-carry-point.md)).

## Decision

### 1. Configuration Ownership and Deployment Bindings

Every effective setting has one owner; deployment manifests never restate YAML defaults, and unknown keys
fail startup via `extra="forbid"`:

| Configuration Store | Owned Settings | Notes |
|---|---|---|
| `config.yaml` | Non-secret product behavior and process settings (`models.max_concurrency`, `models.lightrag`, `models.endpoint_policy`) | Mounted read-only (Compose `configs` / K8s ConfigMap) |
| `.env` / Secret Store | Bootstrap & process-to-process secrets (`PostgreSQL`, `access.*`, sandbox API key per [ADR 0122](0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md), OTLP headers, mailbox/blob/MinerU keys) and topology overrides (`DLIGHTRAG_*`) | Never holds model or Web provider keys/endpoints |
| `connection-keyring.json` | Deployment AES-256-GCM key ring | Created by first writer; mounted & backed up apart from DB |
| PostgreSQL | Model Connections, Model Bindings revisions, Model Catalogue overlays | Live cluster-wide propagation via `pg_notify` |

- **Endpoint policy**: `models.endpoint_policy` (`require_https`, `allow_private_hosts` in
  `engine/endpoint_policy.py`) resolves hostnames and blocks non-public addresses and numeric shorthands
  unless allow-listed. Model clients never follow HTTP redirects.

### 2. Model Connections and Key-Ring Sealing

- **Deployment-wide Connections**: one account at one immutable `base_url` per Connection, `active`, `retired`
  (kept for pinned Runs) or `revoked` (secret erased at once), identified in reads by a key tag, never the key.
- **Sealed secrets**: up to 16 keys and headers are AES-256-GCM encrypted under the deployment key ring, bound
  to the Connection and secret version, and write-only on every API. Credential headers are for OpenAI and
  Anthropic only.
- **Rotation**: a rotation broadcasts over `pg_notify` and reaches in-flight Runs on their next call; a periodic
  maintenance re-seals every ring consumer under the active ring key (Model and Personal Connections
  [ADR 0012](0012-personal-connections-and-hot-plug.md), Agent Accounts [ADR 0032](0032-the-agent-browser.md),
  Web Push [ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)).

### 3. Immutable Model Bindings, CAS Head, Validation, and History Pruning

- **Typed document**: chat default and roles (`extract`, `keyword`, `query`, `vlm`, each a full assignment or
  `inherit`), embedding, rerank and Web search and extract chains; engine defaults are written into the
  revision, and `model_kwargs` may hold no secret.
- **Immutable revisions, CAS head**: revisions are keyed by digest, a singleton head moves by compare-and-set
  under the catalogue's advisory lock, changes broadcast with periodic resynchronization, and every mutation is
  audited.
- **Pruning**: administrators with `models.manage` may delete unused non-head revisions; a revision pinned by a
  queued or running Run is refused (409 `bindings_revision_in_use`) or skipped.
- **Publish gate, no override**: schema and active Connections, then catalogue reasoning levels, then embedding
  baselines, then a live check (30s) of every new Connection use and Web pool key.
- **Surfaces and seed**: Settings → Models, REST `/models/*` and `dlightrag-models`; a first-start
  `model-seed.yaml` applies once when no head exists and is then deleted.
- **Per-Run pinning**: Runs pin the revision at acceptance and Children inherit it. Credentials are never
  pinned, so revocation ends the next call as `model_connection_revoked` (a Web chain skips the revoked
  position instead). Embeddings are pinned by stored vectors: changing embedding model or dimension needs
  writers stopped and `dlightrag-rebuild-vdb`.

[Configuration](../configuration.md) and [Operations](../operations.md) own the procedures.

### 4. Web Provider Key-Pool Rotation

- **One pool per Web Connection**: its keys lease least-recently-used, cool for a minute on a `401`, `402` or
  `429`, and probe once when all cool.
- **Chain transparency**: each provider is one chain entry to the model; the chain falls back only when a whole
  pool is exhausted, and says so.

### 5. Explicit Provider Wires (`ApiFamily`)

Endpoint identity resolves catalogue capacity (`ModelProfile` overlay > built-in > permissive fallback),
while `ModelInvocationFingerprint` adds `api_family` to gate native replay and capability caches.
Provider failures never trigger silent cross-family retries or capability drops:

| `ApiFamily` | Allowed Providers | Stateless Contract & Replay | Specific Rules |
|---|---|---|---|
| `chat_completion` (default) | `openai`, `anthropic` | Canonical message projection; tool-result images in trailing user message | Anthropic keeps native provider implementation, whose Messages API takes no sampling parameter: it rejects `temperature` |
| `response` | `openai` only | `store=false`, `background=false`, `truncation="disabled"`; finalized native items replay verbatim for matching fingerprint | No `previous_response_id`, hosted tools, or remote compaction; tool-result images inside `function_call_output` |
| `interactions` | `gemini` only (mandatory) | `store=false`; signed thought/output/call steps replay verbatim for matching fingerprint | No `generateContent`; assembled from stream deltas; `thinking_level` (`minimal`..`xhigh`, no `off`, uncatalogued capped at `high`); rejects `temperature` and request headers; folds `thoughts_tokens` into `completion_tokens` |

`store=false` minimizes ordinary remote state and is never reported as a Zero Data Retention claim.
Cross-identity continuations drop opaque `provider_state` and reconstruct from canonical text and tool
calls; malformed same-identity replay fails explicitly.

### 6. Caller-Chosen Agent Effort

- **Scoped request**: `effort` (`low`, `high`, `max`) is stored in the Run's input, part of the idempotency
  fingerprint and replayed on recovery. It re-levels only the Run's answering role; Child roles keep their
  configured levels.
- **Ceiling and offer**: the Agent and Children are capped by the Run's pinned ceiling
  ([ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)); unsupported levels clamp
  downward without reaching `off`, and only levels a caller can get are offered
  ([Interfaces](../interfaces.md#request-fields)).

## Consequences & Boundaries

- **Operational guarantees**: Live model switches and key rotations propagate cluster-wide without
  restarts or draining active Runs; plaintext provider keys never enter `config.yaml`, `.env`, Run rows,
  or trace exports; provider failures never silently downgrade API Family, tools, reasoning, or privacy.
- **Trade-offs and limits**: Losing `connection-keyring.json` renders sealed Connections unreadable
  (`sealed_unreadable`) until keys are re-entered; revocation propagation is bounded by `pg_notify` or
  one resynchronization interval rather than a per-call DB read; in-flight older-revision LightRAG calls
  may hit LLM cache entries tagged with the new head's identity.
- **Non-goals**: Per-tenant/BYOK model bindings, built-in model proxy gateways, server-side provider
  conversation state, contractual ZDR attestation, and propagating caller effort to Child Sessions.
