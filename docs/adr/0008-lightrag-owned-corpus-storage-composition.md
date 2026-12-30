# ADR 0008 — Corpus Storage, Document Consistency, Workspaces, and MinerU Packaging

**Domain**: Architecture & Storage

## Status

Accepted and implemented. LightRAG owns the fixed PostgreSQL corpus storage quartet, DlightRAG enforces a fail-closed Product Document visibility barrier and creator-scoped Workspace authority, Workspace and Agentspace remain strictly separated vocabularies, and the host MinerU sidecar manager ships as a host-neutral workspace development package.

## Context

Corpus management spans LightRAG indexing, DlightRAG projections (metadata, BM25 labels, visual fusion,
source locators), multi-user access rules and an out-of-process parser (MinerU). Without clear boundaries a
second storage abstraction would duplicate upstream contracts; reporting success when LightRAG returns would
leave documents partly visible or partly deleted; private workspaces would seem to need a membership model;
"Workspace" for both the corpus scope and the agent's files would make destructive UI ambiguous; and MinerU
managed by ad-hoc shell scripts could not be tested.

## Decision

### 1. LightRAG-Owned Fixed Corpus Storage Composition

The corpus storage quartet is fixed and declared once (`adapters/postgres/corpus/lightrag_storage.py`):

- `PGKVStorage`
- `PGVectorStorage`
- `PGTableGraphStorage` (never AGE or `PGGraphStorage`)
- `PGDocStatusStorage`

Startup confirms registration via LightRAG's `verify_storage_implementation()`. Resolved DlightRAG deployment bindings explicitly take precedence over inherited LightRAG environment variables; unset bindings preserve upstream defaults.

- **Writer vs. reader lifecycle**: Writer processes use LightRAG's public storage lifecycle; reader processes (`service_role='reader'`) attach read-only PostgreSQL pools issuing no DDL.
- **Narrow product ownership**: DlightRAG owns metadata governance/filtering, BM25 labels, visual fusion, source locators, federation, authorization projections, and composite mutation completion. Database provisioning, backups, capacity, and blue-green PostgreSQL migration remain operator/infrastructure responsibilities.

### 2. Product Document Consistency Unit and Visibility Barrier

A Product Document spans LightRAG state, DlightRAG projections, and corpus files (originals, thumbnails, parser sidecars kept under `deployment.working_dir` on a deployment-provided shared POSIX volume — never in the Run Blob Plane of [ADR 0010](0010-separate-run-blob-plane-from-operational-state.md)):

- **Idempotent composite mutations**: `ingest`, `replace`, `delete`, `retry`, `reset` and `delete_workspace`
  are durable Corpus Mutation Runs ([ADR 0007](0007-unified-durable-runs-and-execution-lanes.md)) with stable
  `track_id` identities and checkpoints. One succeeds only after LightRAG's public contract, the required
  projections and the requested file effects complete. DlightRAG never mutates LightRAG internals, and
  ingestion into the same LightRAG Workspace from outside it is unsupported.
- **Fail-closed visibility**: every direct document surface (chunk retrieval, BM25, direct visual hits,
  metadata search, schema and counts, file listings, downloads and visual reads) exposes a document only when
  `_dlightrag_finalization_complete` is `true`. Unscoped ANN and BM25 searches rank a bounded over-fetch
  window against this predicate, preferring lost recall to leaked unfinished documents.
- **Delete, replace and retry**:
  - `delete` and `replace` hide the old document before the first destructive LightRAG call and restore it only
    on proven pre-write rejection. Upstream `success` or `not_found` completes the LightRAG leg; an ambiguous
    partial deletion leaves the Run `running` with `phase=waiting_for_repair`, without a worker slot, keeping
    the Workspace mutation barrier until it is resumed or superseded by an administrator-confirmed Corpus Reset
    or Workspace Delete.
  - `replace` stages at a Run-exclusive path, requires confirmed upstream deletion, enqueues with `track_id` and
    removes files only after deletion succeeds.
  - `retry` reconciles by `track_id`: a processed document reruns only its missing projections; a `FAILED` one is
    deleted through the public per-document call and re-enqueued from its retained source.

### 3. Workspace Creator Authority

- **Creator grant**: the workspace registry records an opaque `created_by` (absent for deployment-registered
  workspaces such as `default`). Under Access Rules a creator holds `CREATOR_ACTIONS` (read, ingest, metadata
  update, file delete, `workspace.reset`, `workspace.delete`) besides what matching rules grant. Creating
  workspaces, deployment-wide actions and operator storage facts stay rule-governed.
- **Run history isolation**: a Corpus Mutation Run stays visible to its submitter after workspace deletion, and
  a creator-owned workspace shows others only its current creator's Runs, so a reused id inherits no history.
  Cancel and resume need current write authority. Workspace ids are deployment-wide and duplicates are refused.

### 4. Strict Vocabulary Separation: Workspace vs. Agentspace

- **Workspace** (工作区) names only the authorized corpus scope. **Agentspace**, one word kept in English in
  both locales, names only the agent's durable per-conversation files, carried across Runs with a snapshot per
  Run.
- Reader surfaces and agentspace-owned declarations say `Agentspace`; corpus code and the Files panel say
  `Workspace`. `tests/contracts/test_agentspace_vocabulary.py` and `frontend/agentspace.structure.test.ts` reject
  cross-vocabulary declarations and duplicate `frontend/api/` exports.
- Persisted and wire names keep `workspace`, to avoid breaking migrations, clients or prompt-cache prefixes
  ([ADR 0015](0015-prompt-prefix-stability-and-cache-anchored-accounting.md)): the
  `dlightrag_session_workspace_*` tables and `agent_workspace_epoch`, the
  `/web/api/conversations/{id}/workspace/*` routes, `answer.agent.workspace_root`, the `agent_workspace` and
  `workspace_integrity_error` ids, `dlightrag-workspace-audit`, and model-facing prompts and Skills.

### 5. Component Tiers and the MinerU Workspace Package

Code placement follows ownership and host-neutrality rather than process topology ("sidecar" is a topology, never a tier):

| Tier | Location | Ownership & Verification Rule |
|---|---|---|
| Owned host-neutral packages | `packages/<name>` | Python wheel distributions; import-linter forbids `dlightrag`, sibling packages, `lightrag`, `fastapi`; versioned in lockstep and verified by `scripts/verify_workspace_wheels.py` |
| Product code | `src/dlightrag/`, built `frontend/` | Application, Modules, Engine, Adapters, browser UI |
| Out-of-process components | `postgres/`, `agent-browser/`, `chart-render/` | External runtimes or non-Python executables on `PATH`; each carries an explicit version-pin gate |

`packages/mineru` (`dlightrag-mineru`) is a stdlib-only, POSIX-only (macOS launchd, Linux/WSL2 `systemd --user`) **development dependency** excluded from the container image (`uv sync --frozen --no-dev`). Only `dlightrag.engine.rag.corpus.mineru_title_aided` may import it (`mineru-is-a-host-tool`).

- `dlightrag-mineru install` derives the MinerU version range from the pinned LightRAG client source without
  importing it, and builds a Python 3.13 service venv with the runtime guards and a launcher that `exec`s
  MinerU, so launchd or systemd supervise MinerU itself. There is no Gradio WebUI.
- The live `.env.mineru` sits at the project root and a read error fails loudly. Model dialect resolution stays
  in `dlightrag-mineru-title-aided`, which calls the package's atomic mode-`0600` `~/mineru.json` writer. The
  [package README](../../packages/mineru/README.md) holds the commands.

## Consequences & Boundaries

- **Convergence and safety**: Delete convergence and phase-boundary recovery are verified by `runtime-pg` and `runtime-faults` gates. Projection failures produce failed Runs with full per-document details, never successful partial states.
- **Boundaries**: DlightRAG adds no cross-pod read/write snapshot gate around upstream LightRAG graph mutations (normal queries follow LightRAG eventual consistency beyond the finalization barrier), no workspace membership/role model beyond creator grants plus Access Rules, and no `loginctl enable-linger` automation for Linux user services.
