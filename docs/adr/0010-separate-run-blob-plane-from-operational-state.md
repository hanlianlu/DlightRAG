# ADR 0010 — PostgreSQL Operational State, Blob Plane, and Owner Data Lifecycle

**Domain**: Architecture & Storage

## Status

Accepted and implemented for the PostgreSQL operational adapter family, PostgreSQL Run Blob Plane, per-owner Conversation Contribution consent, full-Session training dataset export, and the operator CLI (`dlightrag-owner-data`) for owner export, erasure, and package sweep. Future object-store Blob adapters and self-service DSR web surfaces remain unbuilt boundaries.

## Context

Operational State spans distinct domain authorities — Runs, Agent Sessions, Web Conversations, Profile Memory, Workspaces, Model Connections, Schedules, and Blob references — alongside large immutable Run bytes (attachments, fetched Web bodies, spills, Published Artifacts) that exhibit different scaling and backup characteristics from transactional rows. Hosting multiple owners further requires clear, enforceable contracts for three data-lifecycle flows:

1. Owner consent over whether conversations may be exported for model evaluation and training.
2. Reproducible, pseudonymized dataset generation that honors consent withdrawal automatically.
3. Complete, auditable data-subject export and erasure spanning relational tables, blobs, Agentspace/Skill directories, telemetry, and creator-owned Corpus Workspaces.

## Decision

### 1. Owner-Specific Semantic Operational Adapters

Each domain owner retains a narrow semantic persistence port (`RunStore`, `AgentSessionRepository`, `WebConversationStore`, `MemoryStore`, `WorkspaceCatalog`, etc.) rather than sharing a broad `OperationalBackend` or caller-facing CRUD/transaction interface.

- The private composition root selects one coherent Operational Adapter Family (currently PostgreSQL).
- Cross-owner atomicity is represented exclusively by narrow, purpose-built transaction seams (such as accepting a Web turn and its Run together), keeping database transactions private to concrete Adapters and preserving [ADR 0001](0001-application-engine-adapters-architecture.md)'s dependency DAG.

### 2. Separate Run Blob Plane from Operational State

A storage-neutral `RunBlobStore` persists and streams only DlightRAG-owned immutable Run bytes: Answer attachments, fetched Web resources, spills, and Published Artifact bytes. Corpus originals, thumbnails, and parser sidecars stay under `deployment.working_dir` ([ADR 0008](0008-lightrag-owned-corpus-storage-composition.md)).

- Operational State remains the sole authority for owner/run scope, digest, references, retention, and visibility; Run tables store references rather than byte payloads.
- The current implementation uses PostgreSQL chunked `BYTEA` (`PGRunBlobStore`, `dlightrag_blobs`, `dlightrag_blob_chunks`). Any future object-store adapter must durably stage complete bytes, verify digest and size before an Operational State transaction references them, clean unreferenced staging, and never act as an authorization authority.

### 3. Conversation Contribution Consent

Whether an owner's conversations may be exported for model evaluation and training is stored per owner in `dlightrag_privacy_settings` and controlled exclusively in Settings (`/web/api/privacy/settings`, `PUT` desired state, never replayed on lost connections):

- **Default on, immediate opt-out**: an owner with no stored row contributes, and no deployment setting
  inverts that. Turning it off stops future exports; turning it on again stamps the database clock, so
  conversations begun before never come back.
- **Session granularity**: a Run is eligible only if its owner contributes now and its Session began after the
  re-enable stamp, dated on the database clock so queueing and retention do not move it.
- **Orthogonal**: the switch governs only trace and dataset export, not observability
  ([ADR 0039](0039-observability-is-always-on-and-the-seam-masks-private-data.md)) or the `answer_feedback`
  policy ([ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)). There is no
  archive of deleted conversations.

### 4. Reproducible Full-Session Training Dataset Export

`scripts/export_traces.py --dataset DIR` writes a de-identified, byte-reproducible dataset split
deterministically into train and eval:

- **Whole consented Sessions, re-exported in full**: no incremental merge, so opting out removes an owner from
  the next dataset.
- **Episode records** carry the finished Run with its step provenance
  ([ADR 0039](0039-observability-is-always-on-and-the-seam-masks-private-data.md)), Session Notes, sources,
  snapshot digests, inherited ancestry, measured timings and raw feedback labels (no synthesized preference
  pairs), and omit provider state, token events, error messages and repeated passage text.
- **HMAC pseudonyms**: every product id is replaced under `DLIGHTRAG_EXPORT_KEY` (never exposed to
  sandboxes); free text is deliberately not scrubbed, and the datasheet says so.

The schema and command are in [Interfaces](../interfaces.md) and the datasheet.

### 5. Owner Data Export, Erasure, and Package Sweep

The operator CLI `dlightrag-owner-data` (`adapters/postgres/owner_data.py`) executes owner-scoped `export`, `erase`, and `sweep-expired` requests in one regional deployment, recording every outcome (`completed`, `refused`, `failed`) in the append-only audit ledger `dlightrag_owner_data_requests` (the one table `erase` retains) against a 30-day end-to-end promise (`_ERASE_PROMISE_DAYS`, covering active stores and backup horizon):

- **`export`** finds every owner-scoped table from the database schema (`erase` uses the same discovery) and
  writes rows, blobs, the owner's Skill files and a manifest, withholding credential columns and saying in the
  manifest what it omits.
- **`erase`** refuses while the owner has a queued or running Run. Otherwise it deletes all owner rows in one
  transaction (all or none), then Agentspace trees and Skills, then telemetry
  (`--no-telemetry` to skip), and submits a `delete_workspace` Run for each creator-owned Workspace
  ([ADR 0008](0008-lightrag-owned-corpus-storage-composition.md)), never issuing corpus SQL itself. A
  business deployment names the customer approval for corpora; others may keep them.
- **`sweep-expired`** removes export packages past their expiry. Every request is recorded in an audit table
  that `erase` retains, against a 30-day end-to-end promise.

Commands and retention are in [Operations](../operations.md) and [trust/retention](../trust/retention.md).

## Consequences & Boundaries

- **Zero-residue verification**: Integration tests (`tests/integration/test_owner_data_pg.py`) erase a seeded owner and scan every text, UUID, array, and JSON column across `information_schema` (`independent_residue`) plus filesystem roots, catching any newly added table that omits coverage.
- **Honest residuals and non-goals**: Already-exported dataset files outside the database are not recalled by opt-out or erasure; entries from a deleted parent conversation can still appear as `carried` context of a surviving fork. Erasure checks for active Runs at start rather than holding a per-owner admission block, so operators stop new submissions for the owner first; orphan sweeps reclaim any head tree staged during a race after seven days (halting if the database holds zero Sessions/Runs to prevent volume mismatch). Self-service DSR HTTP routes, signed time-limited export downloads, and legal-hold freezes remain deferred.
