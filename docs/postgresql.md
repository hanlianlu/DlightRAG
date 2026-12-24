# PostgreSQL

This document owns PostgreSQL version requirements, extensions, pool sizing, HNSW and BM25
tuning, schema ownership and migrations, the tables DlightRAG creates, the NOTIFY channels
and the service roles. Runtime ownership is in [architecture.md](architecture.md), config
fields in [configuration.md](configuration.md) and rebuild procedures in
[operations.md](operations.md).

The supported core storage is PostgreSQL 19 with:

- `pgvector` for vector search
- `pg_textsearch` for BM25
- `pg_jieba` for Chinese BM25 (the corpus `public.jiebacfg` profile and Profile Memory)
- `pg_trgm` for the filename-substring index on document metadata

Metadata filtering compares `LOWER(TRIM(...))` on both sides, over the built-in columns and
over any key of the `custom_metadata` JSONB column.

## Required Version

Startup requires PostgreSQL 19 or newer and checks the LightRAG API surface DlightRAG
uses (`lightrag-hku>=1.5.8`). DlightRAG carries no patches against LightRAG's PostgreSQL
layer.

Workspaces must not mix embedding models or dimensions after indexing. Publishing Model
Bindings that move the embedding to another model or `dim` than the stored vectors hold is
refused, because a query vector from another model retrieves the wrong chunks without an
error. The guard compares each workspace's embedding baseline, as LightRAG records it in its
configuration storage (`dlightrag_workspace_meta.embedding_model` is display metadata
and is not consulted), and the dimension of Profile Memory's vector column, which is created
once. Profile Memory may change model at its dimension. A change of model or dimension is
a vector rebuild ([Offline Vector Storage Rebuild](operations.md#offline-vector-storage-rebuild)),
not a publication.

The Compose stack builds `dlightrag-postgres:pg19` from `postgres/`: the official
`postgres:19` image plus pinned apt packages, nothing built from source. `pgvector` (1.0.0)
and `pg_textsearch` (1.6.1) come from PGDG; `pg_jieba` (2.0.1) from Pigsty's repository,
whose signing key is vendored in `postgres/apt/` and whose apt preference admits that one
package. The stack preloads `pg_textsearch,pg_jieba`, and `postgres/init.sql` creates the
four extensions when a data volume is first initialized. A new PostgreSQL major is a data
migration ([Upgrading PostgreSQL](operations.md#upgrading-postgresql)).

Vector storage defaults to `HALFVEC(dim)` with HNSW. Plain `HNSW` over `VECTOR(dim)` is an
explicit fallback for deployments that prefer full precision and have rebuilt indexes.

## Startup Recovery

A Compose PostgreSQL that restarts forever with `FATAL: bogus data in lock file` never
reached a database: an unclean shutdown of the Docker Desktop VM or the host left lock
files with their length but not their bytes. The data directory is otherwise intact and
needs no WAL recovery, but PostgreSQL refuses a lock file it cannot parse:

- the volume's `postmaster.pid` (`/var/lib/postgresql/<major>/docker/`), reported as
  `FATAL: bogus data in lock file "postmaster.pid": ""`, and
- `/var/run/postgresql/.s.PGSQL.5432.lock` in the container's own layer, reported the same
  way once the first is gone.

`docker logs` can be empty, because the same shutdown corrupts the log file:
`docker start -a dlightrag-postgres-1` prints the FATAL. `make postgres-recover` repairs
both: it takes the container out of its restart loop, backs up the volume's lock file under
`/tmp` and removes it when it carries no readable PID, recreates the container so the
socket lock goes with the old layer, and waits for the health check. It reads the data
volume only through the image's own tools and rebuilds nothing, so it is safe on a healthy
stack, where it reports and exits. A different FATAL, or one that repeats after the repair,
points at the data directory, which only the destructive
[full development reset](operations.md#full-development-reset) rebuilds. Running
`docker compose stop` before quitting Docker Desktop or restarting the host makes the
failure rare.

## External and Managed Endpoints

Keep the PostgreSQL password in `.env` locally or an orchestrator Secret. The bundled
Compose manifest sets `DLIGHTRAG_STORAGE__POSTGRES__HOST=postgres`, a name Compose
service discovery creates. For an external endpoint, give the non-secret connection fields
one owner: stable values under `storage.postgres` in `config.yaml`, or topology-created
values from the deployment manifest, not both
([Configuration](configuration.md#configuration-ownership), `.env.example`).

Each requirement is gated on its own:

| Requirement | If unavailable |
| --- | --- |
| PostgreSQL 19 | Hard stop, no fallback |
| `pg_trgm` | Hard stop: every corpus needs it |
| pgvector ≥ 0.7 | `storage.lightrag.vector_index_type: HNSW` |
| `pg_textsearch` | `corpus.retrieval.bm25_enabled: false` (vector-only) |
| `pg_jieba` | `corpus.retrieval.bm25_profiles` without a jieba profile |

`pg_textsearch` installs only on a server that preloads it, which managed providers rarely
allow, so preloading usually decides whether BM25 is available. Neither `pg_textsearch`
nor `pg_jieba` is a trusted extension, so only a superuser can create them.

Profile Memory needs neither to start: it creates `pg_textsearch`, then `pg_jieba`, where
the server allows (`pg_jieba` only with `pg_textsearch`) and logs a warning for what it
lacks. Without `pg_jieba` its Chinese BM25 index runs under `simple`; without
`pg_textsearch` a fact is recalled only when restated exactly or, with an embedding model
that has a calibrated relevance floor, by similarity. An extension installed later takes
effect as each process restarts, the writer first.

`CREATE EXTENSION IF NOT EXISTS` never updates an installed extension, so the writer also
runs `ALTER EXTENSION pg_textsearch UPDATE` at startup when the installed release is older
than the server's, and Profile Memory does the same in its own database. A refusal is a
logged warning, not a failed start
([Updating An Installed Extension](operations.md#updating-an-installed-extension)).

## Tuning Boundaries

- **Server-level settings** (`shared_buffers`, `work_mem`, `maintenance_work_mem`, WAL
  settings, preload libraries) belong to the PostgreSQL deployment. The Compose stack
  carries a single-node profile whose overrides are `COMPOSE_POSTGRES_SHARED_BUFFERS`,
  `COMPOSE_POSTGRES_WORK_MEM`, `COMPOSE_POSTGRES_MAINTENANCE_WORK_MEM`,
  `COMPOSE_POSTGRES_EFFECTIVE_CACHE_SIZE`, `COMPOSE_POSTGRES_MAX_CONNECTIONS` and
  `COMPOSE_POSTGRES_SHM_SIZE`, set in the shell or the `.env` beside `docker-compose.yml`.
  They are named `COMPOSE_*` because the application rejects unknown `DLIGHTRAG_*` names
  ([Configuration](configuration.md)).
- **`shared_buffers`** is 2 GB in that profile. Its pages stay taken once touched, however small the
  database, and the same Docker VM also runs the application, the sandboxes, the browsers and the
  observability stack: what PostgreSQL holds is missing there, and a VM out of memory kills whichever
  process it picks, PostgreSQL's included. Raise it with the corpus, to about a quarter of the VM's
  memory, and `effective_cache_size` (6 GB; it reserves nothing) with it.
- **Docker shared memory** is separate from PostgreSQL memory settings. The stack sets
  `shm_size: 8gb` so HNSW index builds have `/dev/shm` headroom; keep it in proportion to
  corpus size and concurrent index maintenance.
- **Session-level settings** belong to DlightRAG config:
  `storage.lightrag.hnsw_ef_search` becomes `hnsw.ef_search`, and
  `storage.postgres.session_settings` adds per-connection settings. Both apply to
  LightRAG's pool and to DlightRAG's `pg_pool`.

```yaml
storage:
  lightrag:
    hnsw_ef_search: 256
  postgres:
    session_settings:
      application_name: dlightrag
      statement_timeout: "60000"
    statement_cache_size: 256
    lightrag_pool_max_size: 16
    pool_min_size: 2
    pool_max_size: 16
    connection_retries: 10
    connection_retry_backoff: 3.0
    connection_retry_backoff_max: 30.0
    pool_close_timeout: 5.0
```

TLS settings are under `storage.postgres` (`ssl_mode`, `ssl_root_cert`, `ssl_cert`,
`ssl_key`, `ssl_crl`), typically through `DLIGHTRAG_STORAGE__POSTGRES__SSL_*` in `.env`.
Every connection DlightRAG opens takes endpoint, credentials and TLS context from one
adapter helper, and the same values are bridged to LightRAG's `POSTGRES_SSL_*` environment,
so a managed deployment needs no second SSL configuration.

Connection budgets:

- `storage.postgres.lightrag_pool_max_size` sizes LightRAG's backend pool (bridged to
  `POSTGRES_MAX_CONNECTIONS`).
- `storage.postgres.pool_min_size` / `pool_max_size` size DlightRAG's `pg_pool`
  ([PG Pool Architecture](#pg-pool-architecture)).
- Workspace writes hold dedicated write-gate connections, at most `pool_max_size` per
  process, outside both pools.
- The Compose profile's `max_connections` defaults to `80`.

Reserve `lightrag_pool_max_size + 2 × pool_max_size` connections per process (both pools
and the write gate), plus one for the notification hub and, in a writer, one for the
[vector-rebuild lock](operations.md#offline-vector-storage-rebuild). Multiply by the process
count and leave room for migrations, admin sessions and health checks under the server's
`max_connections`. At startup DlightRAG logs the pools-and-gate part against the server's
real `max_connections`; with `WEB_CONCURRENCY`, `UVICORN_WORKERS` or `GUNICORN_WORKERS`
set it multiplies by that count and warns when little headroom is left.

| Setting | Controls | First bottleneck |
|---|---|---|
| `storage.postgres.lightrag_pool_max_size` | LightRAG PostgreSQL connections | PostgreSQL `max_connections` |
| `storage.postgres.pool_max_size` | domain-pool and write-gate connections | PostgreSQL `max_connections` |
| `corpus.ingestion.pipeline.max_parallel_insert` | staged insert, vector and KG write workers | PostgreSQL writes and vector indexes |
| `corpus.ingestion.pipeline.max_parallel_parse_native` | native parser workers | CPU and file I/O |
| `corpus.ingestion.pipeline.max_parallel_parse_mineru` | external parser workers, MinerU route | parser service, CPU/GPU, OCR latency |
| `corpus.ingestion.pipeline.max_parallel_parse_docling` | external parser workers, Docling route | parser service, CPU/GPU, OCR latency |
| `corpus.ingestion.pipeline.max_parallel_analyze` | visual and multimodal analysis workers | VLM endpoint limits |
| `models.max_concurrency` | process-wide AI provider request concurrency | model endpoint throughput |
| `runtime.query.worker_concurrency` | Query-lane Runs executed per process | CPU and memory |
| `runtime.query.max_nonterminal_runs` | atomic deployment-wide Query-lane admission limit | backlog growth |
| `corpus.ingestion.pipeline.max_concurrency` | LightRAG pipeline LLM request concurrency | LLM endpoint limits |
| `models.lightrag.embedding_concurrency` | embedding request concurrency per workspace runtime | embedding endpoint and vector writes |

### Iterative index scans

pgvector 1.0 turns on iterative index scans for HNSW by default (`hnsw.iterative_scan` is
`strict_order`) and makes IVFFlat's default `ivfflat.probes` `sqrt(lists)`. With the scan
off, an HNSW index returns the `hnsw.ef_search` nearest rows it reaches and the query's
other conditions then discard some, so a hard filter returns fewer rows than its `LIMIT`.
With it on, the scan continues until the `LIMIT` is met or `hnsw.max_scan_tuples` (20,000)
tuples have been visited. The mode of each query ordered by vector distance:

| Query | Mode |
|---|---|
| Corpus chunk search with a metadata scope or visibility filter (`PGChunkVectorStore`) | `SET LOCAL hnsw.iterative_scan = 'relaxed_order'` and `hnsw.max_scan_tuples` set to the visibility window, in the query's own transaction; the distance condition sits outside a `MATERIALIZED` CTE |
| LightRAG's own vector queries | `SET LOCAL hnsw.iterative_scan = strict_order` (HNSW) or `ivfflat.iterative_scan = relaxed_order` (IVFFlat), with `hnsw.ef_search` raised to the query's top-k |
| Profile Memory's dense leg | the server's default, so an owner who holds few of the table's rows still gets the full top-K |

DlightRAG sets neither `hnsw.iterative_scan` nor `ivfflat.probes` on a database or role. A
deployment that sets `hnsw.iterative_scan = off` gives Profile Memory short results. An
indexed query with a distance condition in its `WHERE` can cost more under an iterative
scan; LightRAG's chunk, entity and relationship queries already set `strict_order`
themselves. IVFFlat is an explicit `vector_index_type`, not the default, and its higher
default `probes` trades scan cost for recall. pgvector 1.0 reads and writes indexes through
asynchronous I/O: `effective_io_concurrency` sets the read-ahead (the Compose profile uses
200 for SSD).

## Filtered BM25 Top-K

DlightRAG issues one pg_textsearch top-K scan per selected language profile. Defaults:
`corpus.retrieval.top_k: 40` (LightRAG graph and entity breadth), `chunk_top_k: 20` (text
candidates, the BM25 `LIMIT`) and `direct_visual_top_k: 20` (the visual leg).

The query filters by workspace and optionally language and metadata scope. Publication is a
separate predicate, `_dlightrag_finalization_complete IS TRUE`: without a user filter,
BM25 ranks a bounded over-fetch window with a correlated `EXISTS` and never materializes
the set of visible document ids. pg_textsearch seeds its scan limit from planner
selectivity; Compose sets the two server settings:

```text
pg_textsearch.filtered_seed=on
pg_textsearch.filtered_seed_margin=3.0
```

They change the work done, not the result. Override them with
`COMPOSE_POSTGRES_PG_TEXTSEARCH_FILTERED_SEED` and
`COMPOSE_POSTGRES_PG_TEXTSEARCH_FILTERED_SEED_MARGIN` only after comparing representative
`EXPLAIN (ANALYZE, BUFFERS)` plans and latency. An external deployment sets the equivalent
settings on its own server.

## pg_jieba Caveats

The image installs Pigsty's `postgresql-19-pg-jieba` 2.0.1, which fixes an out-of-bounds
write in `jieba_lextype` that crashed the server on jieba token-type listings
(`ts_token_type`, `ts_debug`, `\dF+ jiebacfg`). One upstream defect remains and is worked
around: each run of whitespace is indexed as its own lexeme, so a spaced query would match
nearly every chunk. Every query to a jieba index (`jiebacfg` or `jiebaqry`) replaces
whitespace runs with a full-width comma, which jieba drops as a stopword. Indexed
whitespace still counts toward document length, a small uniform bias in BM25 length
normalization.

## DlightRAG Schema Migrations

DlightRAG-owned tables are versioned in the ledger `dlightrag_schema_migrations`
(`scope`, `version`, `description`, `applied_at`); LightRAG's tables are managed by
LightRAG. The writer changes some LightRAG tables after LightRAG creates them (readers issue
no DDL):

- `LIGHTRAG_DOC_STATUS` gets the partial indexes
  `idx_dlightrag_file_panel_processed_updated_id` and
  `idx_dlightrag_file_panel_failed_updated_id` for the Files order
  `(workspace, updated_at DESC NULLS FIRST, id ASC)` of processed and failed documents;
- with BM25 enabled, `LIGHTRAG_DOC_CHUNKS` gets the `dlightrag_bm25_language` column and
  its indexes;
- `LIGHTRAG_DOC_CHUNKS` and LightRAG's chunk-vector table become workspace-partitioned
  parents.

`dlightrag_doc_metadata` holds the publication marker `_dlightrag_finalization_complete`
(non-null, false by default) with a partial index over visible documents, and a trigger
keeps `dlightrag_metadata_field_stats` counted over visible rows only.

### How migrations run

Each scope (`runs`, `web_conversations`, `connections`, `doc_metadata`, `promotion_jobs`,
`workspace_registry`, `model_catalogue`, `model_bindings`, `model_connections`, `notices`)
declares one `baseline`: the whole current schema as idempotent DDL. The tables of each are
in [Durable Run State](#durable-run-state) and
[Schema Scopes And Their Tables](#schema-scopes-and-their-tables).

- A writer ensures every scope at startup, under a per-scope advisory lock, runs each
  version the ledger lacks in one transaction and records it. Readers issue no DDL and
  require every declared version.
- A recorded version never re-runs. The ledger must be a prefix of the declared versions;
  an undeclared one is refused.
- A ledger row does not prove the schema, since an object can be dropped afterwards, so
  each scope declares the objects its revision needs (columns, keys, foreign keys, checks,
  indexes, guard triggers, partitioning). Both roles read them back from the catalog and
  refuse a database that lacks one, naming it.
- A table that declares its columns is also refused when it holds another one that is
  `NOT NULL` with no default: a column an earlier revision created and this one no longer
  writes.

To write a schema change, edit the scope's `baseline` in place with idempotent DDL and add
what the revision needs to the scope's requirements. A database created by an earlier
revision is then refused: a development deployment resets, and a deployment that keeps its
data alters the database by hand (below). `uv run scripts/reset_development.py --mode
docker` (or `--mode native`) resets, recreates the extensions and verifies the empty
database ([Full Development Reset](operations.md#full-development-reset)).

To see the state of a database:

```sql
SELECT scope, version, applied_at FROM dlightrag_schema_migrations ORDER BY scope, applied_at;
```

### Altering a live database by hand for an edited baseline

A baseline is edited in place, so a database an earlier revision created carries the same
ledger version and the changed DDL is not run again. The writer and the readers refuse it at
start and name what they found: a missing object (a column, a key, a check by its name, an index, a
table), or a column the revision does not declare that is `NOT NULL` with no default, so that
no insert could fill it. A deployment that keeps its data alters the database by hand, once,
before starting the new revision, with every process of the earlier one stopped first, since
a column dropped under a running earlier revision makes its next insert fail. Take a
[backup](operations.md#backup-and-moving-to-another-machine) first. A development deployment
may reset instead ([Full Development Reset](operations.md#full-development-reset)).

Add exactly what the start-up refusal names, in the shape the scope's current baseline
declares. A check whose name stayed and whose words changed is not found so. The statements
for a database an earlier release created are in
[Upgrading A Deployment That Keeps Its Data](upgrading.md#the-statements).

## Durable Run State

Every top-level Retrieval, Answer and Corpus Mutation is one durable Run
([RunRuntime](run-runtime.md)). The `runs` scope holds the Run lifecycle and what an
Answer Run's agent keeps; the other scopes are in
[Schema Scopes And Their Tables](#schema-scopes-and-their-tables).

| Table | Key | Holds |
| --- | --- | --- |
| `dlightrag_runs` | `(owner_id, run_id)`; `run_id` unique | kind, lane, submitter and access scope, submission key, status, retry and checkpoint, retention, cancellation, fenced lease, Prepared Input, Corpus Mutation handoff and repair state, result or terminal error |
| `dlightrag_run_events` | `(owner_id, run_id, event_sequence)` | gap-free executor events: `progress`, `token`, `reset`, tool and terminal |
| `dlightrag_corpus_mutation_windows` | `(run_id, window_number)` | each ingest window's document and chunk counts, recorded once so totals and promotion count it once |
| `dlightrag_blobs` | `(owner_id, digest)` | immutable content-addressed blob metadata |
| `dlightrag_blob_chunks` | `(owner_id, digest, chunk_index)` | the blob's bytes |
| `dlightrag_answer_run_artifacts` | `(owner_id, run_id, resource_id)` | ordered request attachments and Published Artifact bytes |
| `dlightrag_answer_artifact_attachments` | `(owner_id, run_id, relative_path)` | settled Root Artifact Attachments: label, raw digest and size, presentation, source files, Effect provenance, settlement order |
| `dlightrag_answer_run_routing` | `(owner_id, run_id)` | the Run's Agent Session and Lane, fork point, model fingerprints at acceptance, context policy revision |
| `dlightrag_agent_sessions` | `(owner_id, session_id)` | commit and Entry sequences, current Run owner and fencing epoch |
| `dlightrag_agent_session_entries` | `(owner_id, session_id, sequence)` | immutable parent-linked User, Assistant, ToolResult, Control and Compaction Entries, each naming its Run. An Assistant or Compaction Entry's payload holds a `call`: model, parameters, prompt digests and timings, and no prompt text, header, credential or URL ([ADR 0039](adr/0039-observability-is-always-on-and-the-seam-masks-private-data.md)). A User Entry's `origin` names one the owner did not write (`child_notification`) |
| `dlightrag_agent_session_registers` | `(owner_id, session_id, register_kind, register_key)` | exact-CAS Lane heads and state, OperationState, Plan metadata, request and tool snapshots, bounded inputs, Context Projection, Session fault |
| `dlightrag_answer_goals` | `(owner_id, session_id)` | the Session's one Goal: objective, phase (`active`, `paused`, `blocked` with reason, `complete`), round cap, rounds started, last changing Run. Writes move the revision they read; cascades with the Session ([ADR 0007](adr/0007-unified-durable-runs-and-execution-lanes.md)) |
| `dlightrag_schedules` | `(owner_id, schedule_id)` | a Schedule: prompt, workspaces, target and conversation, cadence with IANA zone, daily token ceiling, goal round cap, `active` / `paused` / `completed` with pause reason, `next_fire_at`, `changed_by` (`owner`, the Agent or `system`), the identity it acts as with its confirmation times, any check command with its check record and lease, external-trigger times, and `independent`, fixed at creation ([ADR 0007](adr/0007-unified-durable-runs-and-execution-lanes.md)). A partial index over active rows is the look's claim |
| `dlightrag_schedule_fires` | `(owner_id, fire_id)`; unique `(schedule_id, slot)` | one slot: state and reason, `origin` (clock, hand, external call or check command, with its `input_text`), the Run's `flag_message` and clock decision (`plan_kind`, `plan_at`, `plan_reason`), last start error, Run and conversation, and the count and last of missed slots. The unique slot lets any number of processes take it once. Cascades with the Schedule, trimmed to `schedules.fires_kept`; no foreign key to the Run |
| `dlightrag_owner_principals` | `(owner_id)` | the identity (user id, auth mode, claims) of the owner's latest human turn, under which the Agent's Schedules act ([ADR 0007](adr/0007-unified-durable-runs-and-execution-lanes.md) §3). Kept for one day, then not read and deleted by the next write; never written into a Run's input |
| `dlightrag_answer_session_notes` | `(owner_id, session_id, relative_path)` | the Session's notes, attributed to the writing Run |
| `dlightrag_answer_memory_settings` | `(owner_id)` | the Profile Memory switch (no row means on) and the invalidation `epoch` that turning it off and clearing memories move ([ADR 0045](adr/0045-profile-memory-is-maintained-per-session-and-owned-across-them.md)) |
| `dlightrag_session_memory_progress` | `(owner_id, session_id)` | one Session's Profile Memory pass: watermark, claim and expiry, planned writes, context floor, failures and `retry_after`. Cascades with the Session |
| `dlightrag_answer_feedback` | `(owner_id, run_id, agent, sequence)` | the owner's `up` or `down` on an assistant message the Run wrote; a `down` has reasons from a closed set or a note (up to 2000 characters), and judging again replaces the row. `agent` is `main` or a Child Session id. Cascades with the Run |
| `dlightrag_runtime_policies` | `(key)` | one JSON document per [Runtime Policy](interfaces.md#runtime-policies), replaced whole by an administrator's write, with who and when; a policy with no row holds its code default. Read by key on every request |
| `dlightrag_runtime_policy_changes` | `(change_id)` | one row per write: `key`, `changed_at`, `changed_by`, `previous`, `value`, written in the write's transaction and pruned to the newest 100 per policy, none older than 365 days. No `owner_id` |
| `dlightrag_answer_evidence` | `(owner_id, run_id, session_id, intent_id, result_ordinal)` | durable Evidence with content and locator digests, each row a document of one Evidence schema `revision`. The maintenance loop compacts a finished Run's rows: the newest per Session stays whole, others keep ids, metadata and digests but drop the text of uncited passages (`content_slimmed`). Rows of another revision are left whole |
| `dlightrag_answer_resources` | `(owner_id, run_id, resource_id)` | the Run's resources by `kind` (`evidence`, `fetched_blob`, `committed_spill`, `published_artifact`) with name, media type, capabilities, digests and producing Session, intent and result. Cascades with the Run |
| `dlightrag_answer_committed_spills` | `(owner_id, run_id, resource_id)` | digest and size of a tool output spilled to the Agentspace and committed. Cascades with the Run |
| `dlightrag_answer_workspace_inventory` | `(owner_id, run_id, relative_path)` | the Agentspace Inventory: entry type, mode, size, digest. Cascades with the Run |
| `dlightrag_session_workspace_heads` | `(owner_id, session_id, lane_id)` | which Run's committed tree is each Lane's head, moved by compare-and-set in a succeeded Run's terminal transaction. Cascades with the Session |
| `dlightrag_session_workspace_snapshots` | `(owner_id, session_id, run_id)` | each settled Run's tree manifest and parent; a Session keeps its newest (32 by default, the Runtime Policy `agentspace_retention`) and those its heads name. The files are under `answer.agent.workspace_root` |
| `dlightrag_session_work_heads` | `(owner_id, session_id)` | the Session's one live Run (`active_run_id`) and a revision, so a Session admits one live Run at a time |
| `dlightrag_answer_child_sessions` | parent Run + child Session id | parent, call and intent lineage, ContextSnapshot, depth, lease and epoch, plan, budget, tools, Host state, status and usage; a finished Run's Host state is cleared |
| `dlightrag_answer_child_operations` | parent Run + child Session + operation sequence | continuation Operations: idempotency, origin, status, cancellation origin, usage and outcome; a finished Run's outcomes are cleared |
| `dlightrag_answer_child_guidance` | parent Run + request id | `ask_parent` questions: expiry, reply origin, `pending` / `replied` / `expired` / `cancelled` |
| `dlightrag_agent_browser_leases` | `endpoint` | one row per configured browser endpoint and the Run holding it, if any; liveness follows the Run's lease ([Agent Browser](architecture.md#agent-browser)). `control_state` (`agent`, `human`) and `control_changed_at` say who drives |
| `dlightrag_agent_accounts` | `(owner_id, site)` | account id, email and username, the password envelope with its key ring key id, and registration, credential and last-login times; no clear password ([Agent Accounts](security.md#agent-accounts)) |
| `dlightrag_agent_account_settings` | `(owner_id)` | the owner's switch for new sign-ups (no row means on) ([Agent Accounts](retrieval-answer.md#agent-accounts-and-the-agent-mailbox)) |
| `dlightrag_privacy_settings` | `(owner_id)` | Conversation Contribution ([ADR 0010](adr/0010-separate-run-blob-plane-from-operational-state.md)): `contribute` (no row means on) and `contribute_since`, cleared when turned off (a check enforces it) and stamped by the database clock when turned on again. The trace export compares it with the start of a Run's Agent Session |
| `dlightrag_agent_controls` | Run + control sequence | ordered steer inbox for the parent Run or a child Session or Operation; origin `user` or `parent`; append before acknowledge; a worker reads at most 100 pending at a time |

`run_id` is a UUIDv7. `idx_dlightrag_runs_submission` makes a submission key unique per
Run kind and submitter, and a partial unique index allows one terminal event per Run. The
run-artifact join cascades from the Run and restricts deletion of the blob; deleting a Run
removes its events and references, and a blob is deleted only when no reference of its
owner is left. The claim paths share `idx_dlightrag_runs_claim`, Workspace mutation
eligibility also uses `idx_dlightrag_runs_mutation_fifo`, and an owner's
[active-run limit](run-runtime.md#admission-limits) counts through the partial index
`idx_dlightrag_runs_owner_active`. `idx_dlightrag_answer_run_routing_session` serves the
[Session Memory sweep](adr/0045-profile-memory-is-maintained-per-session-and-owned-across-them.md).
The claim-plan `EXPLAIN` output is part of the [load evidence](run-runtime.md#load-evidence).

A Web turn links to its Run by `(principal_id, answer_run_id)` with `ON DELETE CASCADE` and
holds only conversation order; request, answer, sources and uploads live in the Run.
Maintenance and retention work in bounded batches (retention with `SKIP LOCKED`), never
touch live Runs, and never move bytes around; what retention selects is in
[RunRuntime](run-runtime.md#retention). PostgreSQL's autovacuum reclaims space; no table
sets its own autovacuum parameters. The image runs with `default_toast_compression=lz4`.

## Schema Scopes And Their Tables

Every table DlightRAG creates belongs to one scope of the
[ledger](#dlightrag-schema-migrations); the `runs` scope is above. LightRAG's tables
(`lightrag_*`, `LIGHTRAG_DOC_*`) and its [graph tables](#graph-storage) are LightRAG's.
[Data Map](trust/data-map.md#postgresql-tables-by-data-class) lists the tables by data class.

### Web conversations (scope `web_conversations`)

Every table cascades from `web_conversations`; a turn cascades from its Run.

| Table | Key | Holds |
| --- | --- | --- |
| `web_conversations` | `(principal_id, conversation_id)` | title, Agent Session and Lane, `content_revision` (orders turns, commands, messages), forked-from, and wake state (`wake_since`, `refused_under`, `refused_run_id`) |
| `web_conversation_turns` | `(principal_id, conversation_id, turn_id)`; unique `(principal_id, conversation_id, turn_number)`, `(principal_id, submission_id)`, `(principal_id, answer_run_id)` | conversation order and the Run link. `quiet` marks a Schedule turn that told its owner nothing; `messages_read_through` the last message the Run took into context |
| `web_conversation_commands` | `(principal_id, conversation_id, command_id)`; unique `(principal_id, conversation_id, sequence)` | a command with no Run: name, input, result, `tone` (`success`, `error`), `result_data` |
| `web_conversation_messages` | `(principal_id, conversation_id, message_id)`; unique `(principal_id, conversation_id, sequence)` | messages between an owner's conversations ([ADR 0019](adr/0019-turn-accurate-forking-and-the-carry-point.md)): a `sent` and a `received` row, with the other conversation, sending Run, body, `wake` and `chain_step` |
| `web_conversation_queue` | `(principal_id, conversation_id, message_id)`; unique `(principal_id, conversation_id, position)` | words sent while a Run was live; its settlement merges them into one next-turn prompt. `policies` is what the reader was under |
| `web_conversation_goal_rounds` | `(principal_id, conversation_id)` | a goal's reserved, unstarted round: request id, prompt and digest, workspaces, goal id, revision and round, and, for a round a person's command made, `policies` and `timezone`. Deleted by the delivery that starts its Run |

### Connections (scope `connections`)

[Personal MCP Connections](personal-mcp-connections.md#durable-state) states what each holds.

| Table | Key | Holds |
| --- | --- | --- |
| `dlightrag_connection_heads` | `(owner_id, connection_id)` | the mutable head: label, enabled, `activation_epoch`, consent version, tombstone, endpoint headers, refresh claim and due time, last status |
| `dlightrag_connection_generations` | `(owner_id, connection_id, generation)` | an immutable generation: endpoint, Grant, catalogue and digests, server instructions |
| `dlightrag_connection_grants` | `(owner_id, grant_id)`; unique `(owner_id, connection_id, grant_id)` | a Credential Grant: `bearer`, `header` or `oauth`, audience digest, scopes, status, `secret_version`, envelope and key id |
| `dlightrag_answer_connection_pins` | `(owner_id, run_id, connection_id)` | the generation, epoch and digest a Run pinned; cascades with the Run and protects the generation from collection |
| `dlightrag_connection_oauth_flows` | `(flow_id)`; unique `state_hash` | the short-lived OAuth callback inbox with encrypted result and credentials |

### Corpus metadata (scopes `doc_metadata`, `workspace_registry`, `promotion_jobs`)

| Table | Key | Holds |
| --- | --- | --- |
| `dlightrag_doc_metadata` | `(workspace, doc_id)`; LIST-partitioned by `workspace`, with a shared DEFAULT child | one Product Document's metadata: filterable columns, `custom_metadata` and its search form `custom_metadata_search` (GIN `jsonb_path_ops`), `_dlightrag_finalization_complete`, source retrieval options, parser input hash |
| `dlightrag_metadata_field_stats` | `(workspace, field_id)` | visible documents per field, kept by a trigger |
| `dlightrag_workspace_meta` | `(workspace)` | a registered workspace: display name, creation embedding model (display only), ingest totals, storage tier (`shared`, `hot`), promotion state, write fence |
| `dlightrag_promotion_jobs` | `(job_id)`; one live job per workspace | promotion out of the DEFAULT partitions (`corpus.promotion`): `pending`, `promoting`, `done`, `failed`, attempts, lease, error, next retry. A failed job stays live, so a new row cannot skip its backoff |

### Models (scopes `model_catalogue`, `model_bindings`, `model_connections`)

| Table | Key | Holds |
| --- | --- | --- |
| `dlightrag_model_catalogue` | `(singleton)` | the runtime catalogue overlay with `sha256:` revision and publisher; publication wakes every process |
| `dlightrag_model_bindings_revisions` | `(revision)` | immutable Model Bindings documents with parent, publisher and time. A restore publishes an existing revision; an administrator may prune unused ones no in-flight Run pins |
| `dlightrag_model_bindings_head` | `(singleton)` | the revision in force, who moved it and when; no row before the first publication. A Run pins the head it was accepted with ([ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)) |
| `dlightrag_model_connections` | `(connection_id)` | a [Model Connection](security.md#model-connections): name, `base_url` (null for an SDK default, never changed), state (`active`, `retired`, `revoked`), `key_tag`, the secret envelope with key id and `secret_version`, `last_check` (time, outcome, latency, failure class). Checks: the three secret columns are all null or none, a revoked row has none, an active one has one. Rotation and revocation wake every process |
| `dlightrag_model_config_audit` | `(audit_id)` | who created, renamed, rotated, retired, revoked or checked a Connection, and when (`action`, `subject`, `secret_version`, outcome, bindings revisions); no secret or response |

### Notices and Web Push (scope `notices`)

| Table | Key | Holds |
| --- | --- | --- |
| `dlightrag_notices` | `(notice_id)`; one open Notice per `(audience, owner_id, key)` (`idx_dlightrag_notices_open_key`, `NULLS NOT DISTINCT`) | a [Notice](interfaces.md#notices) ([ADR 0042](adr/0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)): `audience` (`owner` or `deployment`), `type`, `key`, `severity` (`info`, `action`, `alert`), `params`, `target`, `opened_seq` (orders the inbox), opened and raised times, `occurrences`, `resolved_at`, `resolved_by`. Ids and parameters only, never model text. The sweep deletes resolved rows older than `retention_days` and unregistered types |
| `dlightrag_notice_reads` | `(notice_id, reader_owner_id)`, cascading from the Notice | a reader's `read_at`, which counts only from the Notice's `opened_at` |
| `dlightrag_push_vapid_key` | `(singleton)` | the VAPID P-256 pair: private PEM sealed (label `web-push-vapid`), `public_key` plain |
| `dlightrag_push_subscriptions` | `(subscription_id)`; unique `(owner_id, endpoint_hash)` | one browser subscription per device: endpoint and keys sealed (label `web-push-subscription`), `endpoint_hash`, principal, locale, origin, delivery and hourly-cap state, retries. Writers claim them every 15s with `FOR UPDATE SKIP LOCKED`; swept after 90 days without renewal; owner export withholds the envelope |



### Tables outside the ledger

| Table | Key | Holds |
| --- | --- | --- |
| `dlightrag_memory_records` | `(owner_id, memory_id)` | Profile Memory records: kind, body and normalized form (one active record per normalized body), origin, status (`active`, `superseded`, `forgotten`), `scope` (the Skill that learned it; none stands everywhere), BM25 language, embedding and fingerprint |
| `dlightrag_memory_operations` | `(owner_id, change_id)`; unique `(owner_id, idempotency_key)` | the operation journal: receipt, outcome (`changed`, `unchanged`, `conflict`), replaced records (read by Undo) |
| `dlightrag_owner_data_requests` | `(request_id)` | receipts of owner export, erasure and sweep: owner, operation, actor, outcome (`completed`, `refused`, `failed`), counts and what was left ([ADR 0010](adr/0010-separate-run-blob-plane-from-operational-state.md)) |

The two Profile Memory tables are the memory package's: a writer creates them (the
`embedding` column and HNSW index once an embedding is bound) and a reader verifies them.
The first owner-data operation creates the receipts table.

## Graph Storage

LightRAG's knowledge graph uses `PGTableGraphStorage`: two ordinary PostgreSQL
tables, no extension.

| Table | Key |
| --- | --- |
| `lightrag_graph_nodes` | `(workspace, namespace, id)` |
| `lightrag_graph_edges` | `(workspace, namespace, src_id, tgt_id)` |

Node and edge attributes live in a `properties JSONB` column, and traversal is
LightRAG's frontier-capped iterative breadth-first search over an index on
`(workspace, namespace, tgt_id)`. Edges are undirected: LightRAG canonicalizes
each pair in Python before writing, never with SQL `LEAST`/`GREATEST`, so
endpoint ordering cannot drift with the database collation.

Ordinary tables require no compiled graph extension,
`shared_preload_libraries` entry, or per-workspace schema DDL.

A writer creates the tables in `initialize()` under an advisory lock, so any
writer may be first; readers verify them without DDL. Workspace isolation is a
column, not a schema, so resetting a workspace is a `DELETE`, and orphaned
workspaces leave no schemas behind.

## PG Pool Architecture

Every DlightRAG process connects to the one endpoint `storage.postgres` names.
Both service roles target the **same primary endpoint**: a writer applies
DlightRAG schema migrations and mutates the corpus, and a reader still writes
DlightRAG operational state (see
[Service roles and shared artifacts](#service-roles-and-shared-artifacts)).
LightRAG's staged pipeline already supports ingest and query in the same writer
process; local query-while-ingest behavior should be tuned through
parser/analyze/insert/model concurrency before changing database topology.

DlightRAG uses two asyncpg pools:

| Pool | Owner | Purpose |
|---|---|---|
| LightRAG ClientManager pool | LightRAG | KV, vector, graph, doc status |
| `pg_pool` singleton | DlightRAG | Metadata index, BM25, workspace metadata, Runs, Web conversations, Connections, the model catalogue, and Profile Memory |

The dedicated DlightRAG pool avoids contention between LightRAG internals and
DlightRAG's own reads and writes. Both pools use the same endpoint, SSL
settings, and session-level PostgreSQL tuning; a reader's LightRAG pool also
runs with `default_transaction_read_only=on`.

Cross-process wake-ups use LISTEN/NOTIFY through one notification hub per
process. The hub holds one connection of its own, outside `pg_pool` but with its
session settings, LISTENs every channel declared in
`adapters/postgres/core/_channels.py` on it once, and fans each channel out to
its subscribers (however many are waiting); joining and leaving never touch the
connection. A payload is a wake hint, never authority: whoever it wakes re-reads
the rows it names. The channels are:

| Channel | Payload | Wakes |
| --- | --- | --- |
| `dlightrag_run_activity` | a digest of the Run | what waits on that Run's children, such as Answer child-guidance waits |
| `dlightrag_run_cancel` | a digest of the Run | every worker's cancel-pending rescan |
| `dlightrag_run_queued` | the Run's lane | idle workers, to claim queued Runs |
| `dlightrag_connections_changed` | the owner | the Connections refresh loops and the in-flight dispatch watchers |
| `dlightrag_connection_oauth` | the flow owner's worker id | that worker's OAuth callback wait |
| `dlightrag_model_catalogue_changed` | the published revision | every process's model catalogue reload |
| `dlightrag_model_bindings_changed` | the published bindings revision | every process's reading of the Model Bindings head |
| `dlightrag_model_connections_changed` | the Model Connection's id | every process's reading of that Connection's secret |

After every (re)connect, and after each
30-second keepalive passes, the hub tells every subscriber to re-read its
authoritative rows, and it tells a subscriber that joins a live hub once on its
own. A connection that is lost, or whose LISTENs or keepalive fail or outlast
five seconds, is terminated and replaced after one second, doubling with each
further loss up to 30 seconds until a connection passes a keepalive; a
subscriber that joins during that wait cuts it short. Since the hub
resynchronizes only while connected, a waiting child also re-reads its guidance
row every 30 seconds on its own, and an idle Connections refresh loop scans
again when its next refresh falls due and at least every 30 seconds. A
cancellation request's NOTIFY only wakes every process to rescan the
cancel-pending leases it holds, and a process starts claiming Runs only once
such a rescan after its channel went live has signalled everything it found,
however long after startup that is.

All concrete implementations live under `dlightrag.adapters.postgres`. RAG owns
the storage-neutral `WorkspaceCorpusBackend` bundle, `CorpusCoordination`, and
`CorpusMaintenanceStore` interfaces. Their PostgreSQL implementations own
version and extension checks,
initialization and pipeline-recovery advisory locks, read-only corpus attach,
workspace catalog cleanup, and readiness probing without exposing asyncpg
connections or exception classes to RAG, reset, Web, API, or MCP code.

## Service roles and shared artifacts

`deployment.service_role: reader` (or `DLIGHTRAG_DEPLOYMENT__SERVICE_ROLE=reader`) means
**corpus-read-only, not process-read-only**. A reader may create and execute
Retrieval and Answer Runs and may write DlightRAG operational state: Runs,
events, Artifacts, and Web conversations. Web is enabled on readers.

A reader:

- uses a **writable** DlightRAG domain session, while the LightRAG pool keeps
  `default_transaction_read_only=on` and the no-DDL attach path;
- **validates** the migrated domain and LightRAG schemas at startup and issues no
  DDL; a missing or incompatible schema fails startup with a diagnostic and
  serves no traffic, and a runtime schema mismatch answers HTTP 503;
- keeps the LightRAG LLM response cache disabled; and
- **refuses corpus writes at acceptance, before staging a byte**: it registers no
  corpus-mutation executor, so an upload, retry, delete, or reset is answered
  immediately with HTTP 503 and the remedy (send it to a writer) instead of a Run
  no process here can execute. Workspace creation, metadata updates, and
  runtime model-catalogue, Model Connection, and Model Bindings changes are refused the
  same way; a reader writes no first-start model seed and creates no key ring. Web's Files panel
  keeps its read surface: the file list, the failed list, and source download
  where the corpus root is mounted.

DlightRAG makes no physical-standby or read-endpoint promise: both roles use the
same primary endpoint. Read-replica routing would need a separate corpus endpoint
and is outside this design.

A domain session forced read-only fails `/ready` for both roles because both
write operational state. Startup order, probes, and homogeneous worker
requirements are in
[Operations](operations.md#runruntime-and-durable-query-and-corpus-mutation-runs).
