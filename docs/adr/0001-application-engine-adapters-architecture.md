# ADR 0001 — Application, Engine, Adapters, and Harness Layering

**Domain**: Architecture & Storage

## Status

Accepted and implemented. Four unidirectional code zones, a private composition root, the product-neutral agent harness, the in-process Agent Module contract, and typed source-neutral Evidence govern the source layout and every Answer Run.

## Context

DlightRAG serves retrieval, corpus management, schedules, goals and agentic answers from one codebase and
exports a domain-neutral open-source core. Three pressures shape the boundaries:

1. **Short request paths without collapsed ownership**: transports reach product use cases without persistence
   drivers, protocol frameworks or retrieval internals bleeding across layers.
2. **One agent core**: every Answer runs on one durable kernel, not separate retrieval-only and agentic
   pipelines. Evidence is citable, run-scoped material whatever its origin, without `engine/agent` and
   `engine/rag` importing each other.
3. **Composable capabilities without shared-code switches**: each capability pins its state at the door,
   declares its tools and prompts, and binds per Run.

## Decision

### 1. Four Code Zones and One Dependency Direction

The installable codebase exposes four visible zones plus one private composition root (`_compose.py`):

```text
Inbound Adapters (HTTP / MCP) -> Application -> Modules -> Engine
                                      \_____________________^
```

- **Adapters** implement inbound protocols (HTTP, MCP) and narrow outbound ports (PostgreSQL, OpenSandbox,
  Playwright pool, observability). Inbound adapters call Application facades, never execution internals.
- **Application** owns use cases (including `application/answer`), authorization, projections, configuration,
  lifecycle and health. It is the one public in-process Python facade (REST is the remote one) and imports no
  concrete persistence or transport adapter.
- **Modules** (`agent_modules/<name>/`) hold the capabilities a Run may hold. A Module imports Engine and
  `dlightrag_memory` only; only the corpus Module imports `engine.rag`.
- **Engine** is the agent harness (`engine/agent`) and the sibling libraries; nothing under `engine` imports
  Application, Modules or Adapters.
- **Composition root** (`_compose.py`) wires adapters into Application, builds the ordered Module registry and
  leaves the request path. [Architecture](../architecture.md) owns the layer map.

### 2. Engine Ownership DAG and Harness Split

Engine owners form an explicit DAG rather than a flat utility layer:

| Engine Owner | Allowed Engine Dependencies | Ownership |
|---|---|---|
| `engine/ai`, `engine/markdown` | Neutral leaves only | Provider clients, message/capacity models, Markdown grammar |
| `engine/rag`, `engine/web_sources`, `engine/documents` | `engine/ai` + neutral leaves | LightRAG corpus composition; Exa/Tavily/DeepSeek clients; PDF/Office/HTML/CSV conversion |
| `engine/evidence` | `engine/ai`, `engine/markdown` + neutral leaves | Source-neutral `EvidenceItem`, `EvidenceLedger`, citations, `public_contexts` |
| `engine/runtime` | Neutral leaves only (`dependencies`, `sources`, `public_http`, `network_admission`) | Storage-neutral `RunRuntime`, generic envelopes, narrow `SessionRepository` Protocol |
| `engine/agent` | `engine/ai`, `engine/runtime`, `engine/evidence`, `engine/web_sources`, `engine/documents` + neutral leaves | Agent harness (never imports `engine/rag`, `dlightrag_memory`, or `lightrag`) |

Inside `engine/agent`, one internal rule keeps the kernel pure:

- **Kernel** (`session`, `tools`, `environment`, `context`, `tool_content`, `inquiry`, Skills): pure agent loop, contracts, and local tools; imports nothing from `engine/agent/run`, `engine/runtime`, or `engine/evidence`. Code with no Run asks a model through it ([ADR 0135](0135-a-question-asked-outside-a-run-goes-through-an-inquiry-on-the-kernels-own-loop.md)).
- **Run layer** (`engine/agent/run`): the `Module` contract and composer (`contract.py`, `composer.py`, `wrappers.py`, `bindings.py`), Run execution building blocks (`execution/`, `lanes.py`), Child Sessions (`children/`), effects host (`effects.py`), `RunOrchestrator` (taking a `RequestContextFactory` Protocol), and Run substrate (Resource registry, browsing ports/leases, Agentspace, history/compaction, session notes, continuation handles, attachment replay, image budget, and execution settings).
- **Neutral naming**: harness classes use product-neutral names, while persisted and public data keep
  `RunKind = "answer"`, error kinds and span names.

### 3. Typed, Source-Neutral Evidence

`engine/evidence` owns citable, run-scoped source material from every producer:

- **`EvidenceItem`** is a frozen passage or graph item carrying a producer-typed source, page, relevance and
  lineage (workspace and Child). Image pixels stay run-local and are never persisted.
- **`EvidenceLedger`** admits items, assigns citation numbers, renders excerpts, merges Child state and records
  which sources a Skill's source-access file names; `engine/evidence/citations` owns citations.
- **One public projection**: `public_contexts` writes the public `contexts` row for both `/retrieve` and
  Answer results; the corpus Module translates retrieval results, so retrieval stays a library.
- **Fail-closed schema pin**: prepared inputs pin `EVIDENCE_SCHEMA_REVISION`; a mismatch is refused before any
  durable read as `incompatible_answer_run`.

### 4. Agent Modules as In-Process Composition

Capabilities join a Run through one `Module` contract, registered as one explicit ordered tuple in
`_compose.py`; registry order is tool order, and Skills stands last so the Child exclusion sentence, checked at
startup, reads cleanly. A Module admits at the door (pinning its state), declares its tools and prompt sections,
and binds them per Run for parent and Child alike without acquiring resources; it may resolve per-attempt state,
close what it used and own a process part. A Run whose pins cannot be held is refused as incompatible before any
model call. The Run's substrate (Resources, Agentspace, spills, ledgers, Child Sessions, compaction, steering)
belongs to every Run and is no Module. [Architecture](../architecture.md#agent-modules) owns the contract.

### 5. One Kind of Run on One Durable Kernel

Answer is a use case in `application/answer` whose executor composes the harness's parts and drives them;
the harness holds no template executor. Every Answer runs as one durable Agent Operation on
`AgentSessionRuntime`, and the caller chooses effort, not Run kind:

- **Pinned Plan**: `AgentRunPlan` (schema version 4) pins tool definitions, model roles and profiles, prompt and
  context policy revisions, provider and compaction attempt limits and steer/follow-up queue bounds
  ([ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)). A missing or mismatched
  Plan settles as `incompatible_answer_run`.
- **Typed failure mapping**: kernel errors end the Operation without faulting the Session and map to public
  error kinds; transient provider and database failures defer the Run.
- **Compaction boundaries**: cut only at turn questions or tool exchanges, never between a call and its result;
  a provider context overflow retries with shorter tails up to the attempt limit before failing.

## Consequences & Boundaries

- **Automated gates**: import-linter contracts in `pyproject.toml`, wheel verification
  (`scripts/verify_workspace_wheels.py`), fresh-interpreter probes, tool-order snapshots and scripted Answer
  goldens (updated with `DLIGHTRAG_UPDATE_GOLDENS=1`) enforce the direction and wire parity.
- **Non-goals**: Modules are in-process composition inside one operator-built image, not a plugin platform
  (no discovery, version negotiation, isolation, hot loading or dependency solver). A shared template executor
  waits for a second kind of agent Run.
- **Unfrozen boundaries**: REST paths, storage schemas, configuration keys, and execution state machines are owned by their dedicated ADRs ([ADR 0007](0007-unified-durable-runs-and-execution-lanes.md), [ADR 0008](0008-lightrag-owned-corpus-storage-composition.md), [ADR 0010](0010-separate-run-blob-plane-from-operational-state.md), [ADR 0015](0015-prompt-prefix-stability-and-cache-anchored-accounting.md), [ADR 0122](0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)) and evolve independently within this DAG.
