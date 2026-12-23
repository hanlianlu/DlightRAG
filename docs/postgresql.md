# PostgreSQL

This page is for operators deploying or tuning DlightRAG's database layer. It
owns PostgreSQL version requirements, extensions, pool sizing, HNSW tuning,
schema ownership and migrations, the tables DlightRAG creates, the NOTIFY
channels, and the service roles. Runtime ownership lives
in [architecture.md](architecture.md); config fields live in
[configuration.md](configuration.md); rebuild procedures live in
[operations.md](operations.md).

DlightRAG's supported core storage ecosystem is PostgreSQL 19 with:

- `pgvector` for vector search
- `pg_textsearch` for BM25
- `pg_jieba` for Chinese BM25: the corpus `public.jiebacfg` profile and
  Profile Memory
- `pg_trgm` for the filename-substring index on document metadata

Metadata filtering compares `LOWER(TRIM(...))` on both sides, over the built-in
columns and over any key of the `custom_metadata` JSONB column.

## Required Version

Startup requires PostgreSQL 19 or newer and checks the LightRAG API surface that
DlightRAG uses; the dependency floor is `lightrag-hku>=1.5.8`. DlightRAG carries
no patches against LightRAG's PostgreSQL layer. Workspaces should not mix
embedding models or dimensions after indexing. Publishing Model Bindings that move the
embedding to another model or `dim` than the stored vectors hold is refused, because a
query vector from another model retrieves the wrong chunks without an error: the guard
compares each workspace's embedding baseline, as LightRAG records it in its configuration
storage (`dlightrag_workspace_meta.embedding_model` is display metadata and is not
consulted), and the dimension of Profile Memory's vector column, which is created once.
Profile Memory may change model at its dimension. Changing either is a vector rebuild
([Offline Vector Storage Rebuild](operations.md#offline-vector-storage-rebuild)), not a
publication.

The checked-in Docker Compose stack builds `dlightrag-postgres:pg19` from the
local `postgres/` image definition: the official `postgres:19` image plus pinned
apt packages, with nothing built from source. `pgvector` (1.0.0) and
`pg_textsearch` (1.6.1) come from PGDG; `pg_jieba` (2.0.1) comes from Pigsty's
repository, whose signing key is vendored in `postgres/apt/` and whose apt
preference admits that one package and nothing else. The stack preloads
`pg_textsearch,pg_jieba`, and `postgres/init.sql` creates the four extensions
when a data volume is first initialized. Moving to a new PostgreSQL major is a
data migration: see [Upgrading PostgreSQL](operations.md#upgrading-postgresql).

Default vector storage is `HALFVEC(dim)` with HNSW. Plain `HNSW` over
`VECTOR(dim)` is available as an explicit fallback for deployments that prefer
full-precision storage and have rebuilt indexes accordingly.

## Startup Recovery

A Compose PostgreSQL that restarts forever with `FATAL: bogus data in lock file` never
reached a database: an unclean shutdown of the Docker Desktop VM, or of the host, left
the lock files it had just created on disk with their length but not their bytes, so
every byte of them reads as NUL. The data directory is otherwise intact — PostgreSQL
reports the previous shutdown time cleanly and needs no WAL recovery — but it refuses to
start on a lock file it cannot parse:

- the volume's `postmaster.pid` (`/var/lib/postgresql/<major>/docker/`), reported as
  `FATAL: bogus data in lock file "postmaster.pid": ""`, and
- `/var/run/postgresql/.s.PGSQL.5432.lock` in the container's own layer, reported the
  same way once the first one is gone.

`docker logs` can be empty at the same time, because the same shutdown corrupts the
container's log file: `docker start -a dlightrag-postgres-1` prints the FATAL.
`make postgres-recover` repairs both. It takes the container out of its restart loop,
backs up the volume's lock file under `/tmp` and removes it when it carries no readable
PID, recreates the container so the layer-held socket lock file goes with the old layer,
and waits for the health check. It reads the data volume only through the image's own
tools and rebuilds nothing, so it is safe on a healthy stack, where it reports and exits.
A different FATAL, or one PostgreSQL repeats after the repair, is not this failure: it
points at the data directory, which only the destructive [full development
reset](operations.md#full-development-reset) rebuilds.

Stopping the stack with `docker compose stop` before quitting Docker Desktop or
restarting the host makes the unclean shutdown behind this failure rare.

## External and Managed Endpoints

Keep the PostgreSQL password in `.env` locally or an orchestrator Secret. The
bundled Compose manifest owns `DLIGHTRAG_STORAGE__POSTGRES__HOST=postgres`
because that hostname is created by Compose service discovery; it inherits the
remaining non-secret local defaults. For an external or managed endpoint, choose
one owner for the non-secret connection fields: place stable values under
`storage.postgres` in the deployment's `config.yaml`, or inject topology-created
values from its deployment manifest. Do not duplicate them in both. See
[Configuration](configuration.md#configuration-ownership) and `.env.example`.

Each requirement is gated on its own, so missing one does not force the others
down:

| Requirement | If unavailable |
| --- | --- |
| PostgreSQL 19 | Hard stop, no fallback |
| `pg_trgm` | Hard stop: every corpus needs it |
| pgvector ≥ 0.7 | `storage.lightrag.vector_index_type: HNSW` |
| `pg_textsearch` | `corpus.retrieval.bm25_enabled: false` (vector-only) |
| `pg_jieba` | `corpus.retrieval.bm25_profiles` without a jieba profile |

`pg_textsearch` installs only on a server that preloads it, which managed
providers rarely allow, so preloading usually decides whether BM25 is available.
Neither `pg_textsearch` nor `pg_jieba` is a trusted extension, so only a
superuser can create them. Profile Memory never needs either to start: it
creates `pg_textsearch` and then `pg_jieba` where the server allows, skips
`pg_jieba` without `pg_textsearch`, and logs a warning for what it lacks.
Without `pg_jieba` its Chinese BM25 index runs under `simple`; without
`pg_textsearch` a fact is recalled only when restated exactly or, with an
embedding model that has a calibrated relevance floor, by similarity. An
extension installed later takes effect as each process restarts, the writer
first; running processes keep recalling with the index they found.

`CREATE EXTENSION IF NOT EXISTS` never updates an extension that is already installed,
so after an image moves `pg_textsearch` forward the writer also runs
`ALTER EXTENSION pg_textsearch UPDATE` at startup when the installed release is lower than
the one the server carries, and Profile Memory does the same in its own database. A refusal
(a role that does not own the extension) is a logged warning, not a failed start; see
[Updating An Installed Extension](operations.md#updating-an-installed-extension).

## Tuning Boundaries

DlightRAG splits PostgreSQL tuning into two layers:

- **Server-level settings** (`shared_buffers`, `work_mem`,
  `maintenance_work_mem`, WAL settings, preload libraries) belong to the
  PostgreSQL deployment. The checked-in Docker compose stack carries a local
  single-node profile; production deployments should tune these in their own
  Postgres configuration. The compose profile reads its overrides from
  `COMPOSE_POSTGRES_SHARED_BUFFERS`, `COMPOSE_POSTGRES_WORK_MEM`,
  `COMPOSE_POSTGRES_MAINTENANCE_WORK_MEM`, `COMPOSE_POSTGRES_EFFECTIVE_CACHE_SIZE`,
  `COMPOSE_POSTGRES_MAX_CONNECTIONS`, and `COMPOSE_POSTGRES_SHM_SIZE`, set in the
  shell or the `.env` beside `docker-compose.yml`. These Compose-only inputs use
  `COMPOSE_*` names because the application rejects unknown `DLIGHTRAG_*` names
  ([Configuration](configuration.md)).
- **Docker shared memory** is separate from PostgreSQL memory GUCs. The
  checked-in compose stack sets `shm_size: 8gb` so HNSW index builds and
  rebuilds have enough `/dev/shm` headroom. This should be kept in proportion
  to corpus size and concurrent index maintenance.
- **Session-level settings** belong to DlightRAG config.
  `storage.lightrag.hnsw_ef_search` becomes `hnsw.ef_search`, and
  `storage.postgres.session_settings` can add additional
  per-connection GUCs. DlightRAG applies the same session settings to both
  LightRAG's PostgreSQL pool and the DlightRAG domain-store `pg_pool`.

Example:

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

TLS settings live with the endpoint under `storage.postgres` (`ssl_mode`,
`ssl_root_cert`, `ssl_cert`, `ssl_key`, `ssl_crl`), typically through
`DLIGHTRAG_STORAGE__POSTGRES__SSL_*` in `.env`. Every connection DlightRAG opens
itself takes its endpoint, credentials, and TLS context from one adapter-core
helper, and DlightRAG bridges the same values to LightRAG's `POSTGRES_SSL_*`
environment whenever it builds a PostgreSQL corpus backend, so managed
PostgreSQL deployments need no second SSL configuration. Configuration only
holds the validated settings: constructing it builds no TLS context and does not
mutate LightRAG's process environment.

Connection budgets are split deliberately:

- `storage.postgres.lightrag_pool_max_size` controls LightRAG's PostgreSQL
  backend pool and is bridged to `POSTGRES_MAX_CONNECTIONS`.
- `storage.postgres.pool_min_size` / `storage.postgres.pool_max_size` control
  DlightRAG's domain pool, `pg_pool`
  ([PG Pool Architecture](#pg-pool-architecture)).
- Workspace writes hold dedicated write-gate connections, at most
  `pool_max_size` per process, outside both pools.
- Docker Compose defaults `max_connections` to `80` for the local profile.
  Production deployments should size the server limit from the number of
  DlightRAG processes and their connection budgets.

For one DlightRAG process, reserve
`lightrag_pool_max_size + 2 × pool_max_size` connections (both pools and the
write gate), plus the one the notification hub holds and, in a writer, the one
that holds its [vector-rebuild lock](operations.md#offline-vector-storage-rebuild). Multiply that by the
process count before comparing it with PostgreSQL `max_connections`, leaving
room for migrations, admin sessions, health checks, and managed-service
maintenance. At startup, DlightRAG logs the pools-and-gate part of this budget
against the connected server's real `max_connections`; when `WEB_CONCURRENCY`,
`UVICORN_WORKERS`, or `GUNICORN_WORKERS` is set, it multiplies by that count
and warns when the estimate leaves less than a small admin headroom.

Concurrency knobs affect different bottlenecks:

| Setting | Controls | First bottleneck |
|---|---|---|
| `storage.postgres.lightrag_pool_max_size` | LightRAG PostgreSQL connections | PostgreSQL `max_connections` |
| `storage.postgres.pool_max_size` | DlightRAG domain-pool and write-gate connections | PostgreSQL `max_connections` |
| `corpus.ingestion.pipeline.max_parallel_insert` | staged insert/vector/KG write workers | PostgreSQL writes and vector indexes |
| `corpus.ingestion.pipeline.max_parallel_parse_native` | native parser workers | CPU and file I/O |
| `corpus.ingestion.pipeline.max_parallel_parse_mineru` | External parser workers for the MinerU-compatible route | Parser service, CPU/GPU, OCR latency |
| `corpus.ingestion.pipeline.max_parallel_parse_docling` | External parser workers for the Docling route | Parser service, CPU/GPU, OCR latency |
| `corpus.ingestion.pipeline.max_parallel_analyze` | visual/multimodal analysis workers | VLM endpoint limits |
| `models.max_concurrency` | Process-wide AI provider request concurrency | model endpoint throughput |
| `runtime.query.worker_concurrency` | Query-lane runs executed per process | run throughput, CPU, and memory |
| `runtime.query.max_nonterminal_runs` | Atomic deployment-wide Query-lane nonterminal admission limit | durable backlog growth |
| `corpus.ingestion.pipeline.max_concurrency` | LightRAG pipeline LLM request concurrency | LLM endpoint limits |
| `models.lightrag.embedding_concurrency` | embedding request concurrency per workspace runtime | embedding endpoint and vector writes |

### Iterative index scans

pgvector 1.0 turns on iterative index scans for HNSW by default (`hnsw.iterative_scan` is `strict_order`; it was `off`
through 0.8) and makes IVFFlat's default `ivfflat.probes` `sqrt(lists)` (it was 1). With the scan off, an HNSW index hands
back the `hnsw.ef_search` nearest rows it reaches and the query's other conditions then discard some of them, so a query
that filters hard returns fewer rows than its `LIMIT`, or none. With it on, the scan goes on until the `LIMIT` is met or
`hnsw.max_scan_tuples` (20,000) tuples have been visited. What sets the mode in each query that orders by vector distance:

| Query | Mode |
|---|---|
| The corpus chunk search with a metadata scope or a visibility filter (`PGChunkVectorStore`) | `SET LOCAL hnsw.iterative_scan = 'relaxed_order'` and `hnsw.max_scan_tuples` set to the visibility window, in the query's own transaction; the distance condition sits outside a `MATERIALIZED` CTE |
| LightRAG's own vector queries | `SET LOCAL hnsw.iterative_scan = strict_order` for an HNSW index, `ivfflat.iterative_scan = relaxed_order` for IVFFlat, and an `hnsw.ef_search` raised to the query's top-k |
| Profile Memory's dense leg | nothing: it takes the server's default, so an owner who holds a minority of the table's rows gets the full top-K where `off` returned fewer |

A deployment keeps the server's defaults: nothing in DlightRAG sets `hnsw.iterative_scan` or `ivfflat.probes` on a database
or a role, and a deployment that sets `hnsw.iterative_scan = off` for its databases gives Profile Memory's dense leg back the
short results. pgvector 1.0 warns that a distance condition in the `WHERE` of an indexed query
(`WHERE embedding <-> q < r ORDER BY embedding <-> q LIMIT n`) can cost more with an iterative scan, because the Postgres
executor keeps scanning past the condition. That is the shape of LightRAG's own chunk, entity and relationship queries, which
already set `strict_order` themselves, so 1.0 changes nothing for them; DlightRAG's own queries put the condition outside a
`MATERIALIZED` CTE, as pgvector advises. IVFFlat is an explicit `vector_index_type`, not the default, and its new default
`probes` raises recall at the cost of scanning more lists.

pgvector 1.0 also reads and writes its indexes through asynchronous I/O. `effective_io_concurrency` sets how far ahead it reads:
the Compose profile sets it to 200 for SSD, and a deployment on other storage sets its own.

## Filtered BM25 Top-K

DlightRAG issues one explicit pg_textsearch top-K scan per selected language
profile. The checked-in retrieval defaults are:

- `corpus.retrieval.top_k: 40` for LightRAG graph/entity breadth;
- `corpus.retrieval.chunk_top_k: 20` for text candidates, including the BM25
  SQL `LIMIT`; and
- `corpus.retrieval.direct_visual_top_k: 20` for the independent visual leg.

The BM25 query filters by workspace and may additionally filter by language and
metadata scope before returning those 20 candidates. Publication is an
independent predicate: `_dlightrag_finalization_complete IS TRUE`. Without a
user filter, BM25 ranks a bounded over-fetch window and uses a correlated
metadata `EXISTS`; it never materializes the set of all visible document IDs.
pg_textsearch seeds its internal scan limit for this query shape from planner
selectivity, avoiding repeated score-and-filter passes for selective filters.
Compose sets the two server settings explicitly:

```text
pg_textsearch.filtered_seed=on
pg_textsearch.filtered_seed_margin=3.0
```

The SQL filter and `LIMIT` still determine the exact result, so these settings
change work performed, not result correctness. Override them with
`COMPOSE_POSTGRES_PG_TEXTSEARCH_FILTERED_SEED` and
`COMPOSE_POSTGRES_PG_TEXTSEARCH_FILTERED_SEED_MARGIN` only after comparing
representative `EXPLAIN (ANALYZE, BUFFERS)` plans and latency. External
PostgreSQL deployments should set the equivalent GUCs in their own server or
session configuration.

## pg_jieba Caveats

The image installs Pigsty's `postgresql-19-pg-jieba` 2.0.1 package, which vendors a
current cppjieba and fixes the out-of-bounds write in `jieba_lextype` that made
listing jieba token types (`ts_token_type`, `ts_debug`, `\dF+ jiebacfg`) crash the
server in the unpatched upstream v2.0.1. One upstream defect remains, which
DlightRAG works around rather than patches:

- **Whitespace becomes a term.** Each run of spaces, tabs, newlines, or
  ideographic spaces is indexed as its own lexeme, so a spaced query would match
  nearly every chunk through the space alone. Every query DlightRAG sends to a
  jieba index (`jiebacfg` or `jiebaqry`) replaces whitespace runs with a
  full-width comma, which
  jieba splits on and drops as a stopword: segmentation is unchanged and no
  whitespace term remains. Indexed whitespace still counts toward document
  length, a small uniform bias in BM25 length normalization.

## DlightRAG Schema Migrations

DlightRAG-owned PostgreSQL tables use `dlightrag_schema_migrations` as a small
ledger of the schema baseline each scope has applied. This applies to DlightRAG tables such as
`dlightrag_doc_metadata` and `dlightrag_workspace_meta`; LightRAG-owned tables
remain managed by LightRAG. A writer changes some of them only after LightRAG
has created them; readers issue no DDL:

- `LIGHTRAG_DOC_STATUS` gets the partial indexes
  `idx_dlightrag_file_panel_processed_updated_id` and
  `idx_dlightrag_file_panel_failed_updated_id`, which cover the bounded Files
  order `(workspace, updated_at DESC NULLS FIRST, id ASC)` for processed and
  failed documents;
- with BM25 enabled, `LIGHTRAG_DOC_CHUNKS` gets the `dlightrag_bm25_language`
  column and its indexes; and
- `LIGHTRAG_DOC_CHUNKS` and LightRAG's chunk-vector table become
  workspace-partitioned parents.

`dlightrag_doc_metadata` holds the publication marker
`_dlightrag_finalization_complete`, non-null and false by default, with a
partial index over visible documents. A trigger keeps
`dlightrag_metadata_field_stats`, the planner's field statistics, counted over
visible rows only through every insert, update, marker change, and delete.

Each scope (`runs`, `web_conversations`, `connections`, `doc_metadata`,
`promotion_jobs`, `workspace_registry`, `model_catalogue`, `model_bindings`,
`model_connections`, `notices`) declares one `baseline`
version: the whole current schema as idempotent DDL. The tables of each are in
[Durable Run State](#durable-run-state) and
[Schema Scopes And Their Tables](#schema-scopes-and-their-tables).
A writer ensures each baseline on startup
and records it in the ledger; readers validate the same version without issuing
DDL. There is no upgrade path. A ledger version the running revision does not
declare, which is every database an earlier revision created, is incompatible
before any DDL runs: both roles refuse to start, and the remedy is a full
development reset. A ledger version alone does not prove a schema, since it
survives an object dropped afterwards, so each scope also declares the objects its
revision needs (columns, keys, foreign keys, checks, indexes, guard triggers, and the partitioning of a partitioned table).
Readers read each one back from the catalog, and writers do the same after
applying the baseline, refusing a database that lacks one. Run
`uv run scripts/reset_development.py --mode docker` (or `--mode native`) to
perform that reset; it also recreates the required PostgreSQL extensions and
verifies the empty database. See
[operations.md](operations.md#full-development-reset).

### Altering a live database by hand for an edited baseline

A baseline is edited in place, so a database an earlier revision created carries the same ledger version: the baseline's
DDL is not run again. The start-up check refuses such a database in two ways, and the writer and the readers both name what
they found: an object the revision requires is missing (a column, a key, a check, an index, a table), or a table that
declares its columns holds one the revision does not declare, which is `NOT NULL` with no default, so that no insert of the
revision could fill it (a column an edited baseline dropped). A deployment that keeps its data alters the database by hand,
once, before it starts the new revision, with every process of the earlier revision stopped first, since a column dropped under a
running earlier revision makes its next insert fail; a development deployment may reset instead
([Full development reset](operations.md#full-development-reset)). Each section below is for a database that lacks what its
statements add, and the sections run in the order given: a statement that says it follows others needs them first.


#### Profile Memory's `scope` column

Profile Memory's two tables are the memory package's own: it creates them and never upgrades them in place, and both
roles refuse a database that lacks a column the revision needs.
[ADR 0133](adr/0133-an-experience-carries-the-skill-it-was-learned-in-and-stands-only-where-that-skill-is-loaded.md)
adds `scope` to `dlightrag_memory_records`. A deployment that keeps its memories runs this once, before it starts
the new revision; every existing record then has no scope and is recalled as before:

```sql
ALTER TABLE dlightrag_memory_records ADD COLUMN IF NOT EXISTS scope TEXT;
```

#### What a Schedule's Fires keep of their Runs

[ADR 0103](adr/0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md) Decisions 14 and 15 and
[ADR 0131](adr/0131-what-needs-the-owner-is-a-typed-notice-kept-in-postgresql-shown-in-the-web-and-pushed-to-their-devices.md)
Decision 16 have a Fire keep the line its Run told its owner (`dlightrag_schedule_fires.flag_message`). A database an
earlier revision created is refused at start until the columns exist; a deployment that keeps its data runs this once, before
it starts the new revision (the Fires that exist read no line):

```sql
BEGIN;
ALTER TABLE dlightrag_schedule_fires ADD COLUMN IF NOT EXISTS flag_message TEXT;
ALTER TABLE dlightrag_schedule_fires
    ADD CONSTRAINT dlightrag_schedule_fires_flag_check
    CHECK (flag_message IS NULL OR char_length(flag_message) BETWEEN 1 AND 200);
ALTER TABLE dlightrag_schedules ADD COLUMN IF NOT EXISTS change_reason TEXT;
ALTER TABLE dlightrag_schedules
    ADD CONSTRAINT dlightrag_schedules_change_reason_check
    CHECK (change_reason IS NULL OR char_length(change_reason) BETWEEN 1 AND 200);
ALTER TABLE dlightrag_schedule_fires
    ADD COLUMN IF NOT EXISTS plan_kind   TEXT,
    ADD COLUMN IF NOT EXISTS plan_at     TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS plan_reason TEXT;
ALTER TABLE dlightrag_schedule_fires
    ADD CONSTRAINT dlightrag_schedule_fires_plan_check
    CHECK ((plan_kind IS NULL) = (plan_reason IS NULL)
           AND (plan_kind IS NULL OR plan_kind IN ('next', 'recurrence', 'paused', 'ended'))
           AND (plan_reason IS NULL OR char_length(plan_reason) BETWEEN 1 AND 200));
COMMIT;
```

The second half is ADR 0103 Decision 15: the line a Fire's own Run gave for moving its Schedule's next look, pausing it or ending
it, kept on the Schedule (`change_reason`) and on the Fire (`plan_*`).

ADR 0103 Decisions 17 and 18 give a Schedule a check command and the record of its checks (`check_*` on `dlightrag_schedules`),
and a Fire what started it (the clock, the owner's hand, an external call or a check) and the text a check printed or an external
call carried (`origin` and `input_text`, in place of the boolean `manual`), a state of its own for
a check that failed (`check_failed`), and a kind of plan for a change of the command (`check`). A deployment that keeps its data runs
this once, after the statements above and before it starts the revision (a Fire the owner asked for becomes origin `manual`, every
other `clock`; no Schedule carries a command yet; a Fire an earlier revision made from the REST route stays `manual`):

```sql
BEGIN;
ALTER TABLE dlightrag_schedules
    ADD COLUMN IF NOT EXISTS check_command     TEXT,
    ADD COLUMN IF NOT EXISTS check_failures    INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS check_at          TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS check_result      TEXT,
    ADD COLUMN IF NOT EXISTS check_note        TEXT,
    ADD COLUMN IF NOT EXISTS check_day         DATE,
    ADD COLUMN IF NOT EXISTS check_count       INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS check_held        TEXT,
    ADD COLUMN IF NOT EXISTS check_held_at     TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS check_lease_until TIMESTAMPTZ;
ALTER TABLE dlightrag_schedules
    ADD CONSTRAINT dlightrag_schedules_check_command_check
    CHECK (check_command IS NULL
           OR (char_length(check_command) BETWEEN 1 AND 2000
               AND target = 'same_conversation' AND mode = 'research'
               AND cron IS NOT NULL AND goal_max_rounds IS NULL));
ALTER TABLE dlightrag_schedules
    ADD CONSTRAINT dlightrag_schedules_check_log_check
    CHECK (check_failures >= 0 AND check_count >= 0
           AND (check_result IS NULL
                OR check_result IN ('quiet', 'started', 'held', 'failed', 'skipped'))
           AND (check_note IS NULL OR char_length(check_note) <= 2000)
           AND (check_held IS NULL OR char_length(check_held) <= 16000));
ALTER TABLE dlightrag_schedule_fires
    ADD COLUMN IF NOT EXISTS origin     TEXT NOT NULL DEFAULT 'clock',
    ADD COLUMN IF NOT EXISTS input_text TEXT;
UPDATE dlightrag_schedule_fires SET origin = 'manual' WHERE manual;
ALTER TABLE dlightrag_schedule_fires DROP COLUMN manual;
ALTER TABLE dlightrag_schedule_fires
    ADD CONSTRAINT dlightrag_schedule_fires_origin_check
    CHECK (origin IN ('clock', 'manual', 'external', 'check')),
    ADD CONSTRAINT dlightrag_schedule_fires_input_check
    CHECK (input_text IS NULL OR char_length(input_text) BETWEEN 1 AND 16000);
ALTER TABLE dlightrag_schedule_fires DROP CONSTRAINT dlightrag_schedule_fires_state_check;
ALTER TABLE dlightrag_schedule_fires
    ADD CONSTRAINT dlightrag_schedule_fires_state_check
    CHECK (state IN ('pending', 'started', 'succeeded', 'failed', 'cancelled', 'refused',
                     'skipped_busy', 'skipped_limit', 'missed', 'check_failed'));
ALTER TABLE dlightrag_schedule_fires DROP CONSTRAINT dlightrag_schedule_fires_plan_check;
ALTER TABLE dlightrag_schedule_fires
    ADD CONSTRAINT dlightrag_schedule_fires_plan_check
    CHECK ((plan_kind IS NULL) = (plan_reason IS NULL)
           AND (plan_kind IS NULL
                OR plan_kind IN ('next', 'recurrence', 'paused', 'ended', 'check'))
           AND (plan_reason IS NULL OR char_length(plan_reason) BETWEEN 1 AND 200));
COMMIT;
```

The same Decisions give the Schedule the sandbox time its checks use (`check_seconds`, with the day it counts
in `check_day`), the day its owner was told the daily limit was reached (`check_capped_day`), whether the check streak is what
paused it (`check_paused`, so the owner is told in the right words), the Schedule's own record of when it was last triggered
from outside (`external_triggers`, an array kept to the last hour, which the limit on outside calls counts, since Fires are
trimmed), a bound on the reason a platform pause keeps, and a kind of plan for a recurrence and a check command set in one call
(`watch`). A deployment that keeps its data runs this once, after the statements above and before it starts the revision (a
pause reason longer than the bound is cut to it; nothing else is rewritten):

```sql
BEGIN;
ALTER TABLE dlightrag_schedules
    ADD COLUMN IF NOT EXISTS check_seconds     INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS check_capped_day  DATE,
    ADD COLUMN IF NOT EXISTS check_paused      BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS external_triggers TIMESTAMPTZ[] NOT NULL DEFAULT '{}';
ALTER TABLE dlightrag_schedules DROP CONSTRAINT dlightrag_schedules_check_log_check;
ALTER TABLE dlightrag_schedules
    ADD CONSTRAINT dlightrag_schedules_check_log_check
    CHECK (check_failures >= 0 AND check_count >= 0 AND check_seconds >= 0
           AND (check_result IS NULL
                OR check_result IN ('quiet', 'started', 'held', 'failed', 'skipped'))
           AND (check_note IS NULL OR char_length(check_note) <= 2000)
           AND (check_held IS NULL OR char_length(check_held) <= 16000));
UPDATE dlightrag_schedules SET pause_reason = left(pause_reason, 500)
    WHERE char_length(pause_reason) > 500;
ALTER TABLE dlightrag_schedules
    ADD CONSTRAINT dlightrag_schedules_pause_reason_check
    CHECK (pause_reason IS NULL OR char_length(pause_reason) <= 500),
    ADD CONSTRAINT dlightrag_schedules_triggers_check
    CHECK (cardinality(external_triggers) <= 100);
ALTER TABLE dlightrag_schedule_fires DROP CONSTRAINT dlightrag_schedule_fires_plan_check;
ALTER TABLE dlightrag_schedule_fires
    ADD CONSTRAINT dlightrag_schedule_fires_plan_check
    CHECK ((plan_kind IS NULL) = (plan_reason IS NULL)
           AND (plan_kind IS NULL
                OR plan_kind IN ('next', 'recurrence', 'paused', 'ended', 'check', 'watch'))
           AND (plan_reason IS NULL OR char_length(plan_reason) BETWEEN 1 AND 200));
COMMIT;
```

#### Messages between an owner's conversations

[ADR 0019](adr/0019-turn-accurate-forking-and-the-carry-point.md) keeps each message one conversation's Agent sends another of the
same owner in `web_conversation_messages`, two rows to a message (one in each record), ordered by the counter turns and commands
share. A database an earlier revision created is refused at start until the table exists; a deployment that keeps its data
runs this once, before it starts the new revision (the statements are the baseline's own DDL, in
`adapters/postgres/web/conversation_messages.py`):

```sql
BEGIN;
CREATE TABLE IF NOT EXISTS web_conversation_messages (
    principal_id TEXT NOT NULL,
    conversation_id UUID NOT NULL,
    message_id UUID NOT NULL,
    sequence BIGINT NOT NULL,
    direction TEXT NOT NULL,
    other_conversation_id UUID,
    other_title TEXT,
    sender_run_id UUID,
    body TEXT NOT NULL,
    wake BOOLEAN NOT NULL,
    chain_step INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (principal_id, conversation_id, message_id),
    UNIQUE (principal_id, conversation_id, sequence),
    FOREIGN KEY (principal_id, conversation_id)
      REFERENCES web_conversations (principal_id, conversation_id)
      ON DELETE CASCADE,
    CONSTRAINT web_conversation_messages_direction_check
      CHECK (direction IN ('received', 'sent')),
    CONSTRAINT web_conversation_messages_body_check
      CHECK (char_length(body) BETWEEN 1 AND 20000),
    CONSTRAINT web_conversation_messages_step_check CHECK (chain_step >= 0)
);
CREATE INDEX IF NOT EXISTS idx_web_conversation_messages_wake
    ON web_conversation_messages (principal_id, created_at DESC)
    WHERE wake AND direction = 'received';
COMMIT;
```

No other conversation is changed: no existing conversation has a message, and a turn reads none until one arrives (the column that keeps how far a turn read is added just below).

#### What a Run's accepted input keeps of the Runtime Policies

[ADR 0042](adr/0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md) has every acceptance keep the three
Runtime Policy values it was accepted under (`policies`: `effort_ceiling`, `active_run_limit`, `sandbox_egress`) in the
Run's accepted input, which outlives its execution, and has a Run nobody submits (a queued message, a goal's next round, a
turn a message woke) take the values of the newest Run of its conversation. `policies.standing` is what the access rules
looked at of the person the Run was accepted for (the claims the rules name and when the person confirmed them, as
`{"auth_mode": "jwt", "claims": {...}, "confirmed_at": "<ISO 8601 time>"}`; `{}` where the deployment has no access
rules), so that such a Run asks the rules again with no one present; it is trusted on them for
`standing.max_age_days` after `confirmed_at`, and a standing that says no time is read as too old. This changes
the contents of a JSON column and no structure, so no statement is needed. Runs an earlier revision accepted have no
`policies` (or have it without `standing`), and a conversation whose newest Run is one starts nothing on its own until a
person's turn is accepted in it: the reader's queued words stay queued, a goal's round stays pending and a message is
delivered without waking. A deployment that would rather not wait for the first turn can give such a conversation's newest
Run the values it wants by hand (its owner's own rules read for them, which only an administrator can know), for example:

```sql
UPDATE dlightrag_runs SET accepted_input_json = jsonb_set(
    accepted_input_json, '{policies}',
    '{"effort_ceiling": "max", "active_run_limit": null, "sandbox_egress": "open",
      "standing": {"auth_mode": "jwt", "claims": {"groups": ["finance"]},
                   "confirmed_at": "2026-12-19T09:00:00+00:00"}}'::jsonb)
WHERE owner_id = '<owner id>' AND run_id = '<the conversation''s newest Run>';
```

A deployment whose three policies have no rules (only their defaults) and which has no access rules can give every such
conversation the defaults at once, writing the values its defaults state (the ones below are the built-in defaults). The
statement touches only the newest Run of a conversation that has no complete record, and keeps what an old record has:

```sql
UPDATE dlightrag_runs AS run SET accepted_input_json = jsonb_set(
    run.accepted_input_json, '{policies}',
    COALESCE(run.accepted_input_json -> 'policies',
             '{"effort_ceiling": "max", "active_run_limit": null, "sandbox_egress": "open"}'::jsonb)
    || '{"standing": {}}'::jsonb)
FROM web_conversation_turns AS turn
WHERE turn.principal_id = run.owner_id AND turn.answer_run_id = run.run_id
  AND turn.turn_number = (
      SELECT max(newest.turn_number) FROM web_conversation_turns AS newest
      WHERE newest.principal_id = turn.principal_id AND newest.conversation_id = turn.conversation_id
  )
  AND run.accepted_input_json IS NOT NULL
  AND jsonb_typeof(run.accepted_input_json #> '{policies,standing}') IS DISTINCT FROM 'object';
```

Where a policy has rules, or the deployment has access rules, the same statement would give the group the default or an
empty standing, which no rule would then read: leave those conversations to their next person's turn, or write each one's
values by hand.

#### Which messages a turn read

[ADR 0019](adr/0019-turn-accurate-forking-and-the-carry-point.md) has a Run take in the messages that came to its conversation
after the last Run of it that read some and finished, and keeps how far each Run read on its own turn
(`web_conversation_turns.messages_read_through`, the largest `sequence` of the block it was given, null where a turn read none),
so a Run that failed or was cancelled does not use messages up and no message is read by two Runs. A deployment that keeps its data
runs this once, before it starts the revision. The second statement gives every turn the window of received messages between
the turn before it and itself, so a conversation's next Run reads what arrived after its newest turn and no message a
turn has already been shown is shown again:

```sql
BEGIN;
ALTER TABLE web_conversation_turns ADD COLUMN IF NOT EXISTS messages_read_through BIGINT;
UPDATE web_conversation_turns AS turn SET messages_read_through = window_of.through
FROM (
    SELECT t.principal_id, t.conversation_id, t.turn_number, max(m.sequence) AS through
    FROM web_conversation_turns AS t
    JOIN web_conversation_messages AS m
      ON m.principal_id = t.principal_id AND m.conversation_id = t.conversation_id
     AND m.direction = 'received' AND m.sequence < t.turn_number
     AND m.sequence > COALESCE((
         SELECT max(earlier.turn_number) FROM web_conversation_turns AS earlier
         WHERE earlier.principal_id = t.principal_id AND earlier.conversation_id = t.conversation_id
           AND earlier.turn_number < t.turn_number), 0)
    GROUP BY t.principal_id, t.conversation_id, t.turn_number
) AS window_of
WHERE turn.principal_id = window_of.principal_id AND turn.conversation_id = window_of.conversation_id
  AND turn.turn_number = window_of.turn_number AND turn.messages_read_through IS NULL;
COMMIT;
```

A new hourly limit needs no statement: `conversation_messages.wake_per_conversation_per_hour` is a field of a Runtime Policy document
that falls back to its default of 12 where the stored one does not name it.

#### Whether a Schedule's Runs are independent

[ADR 0103](adr/0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md) Decision 19 lets a Schedule be made
independent of its owner's other conversations, which is fixed when it is made (`dlightrag_schedules.independent`, written only
by the insert). A deployment that keeps its data runs this once, before it starts the revision; every Schedule it holds keeps
starting Runs that are not independent:

```sql
BEGIN;
ALTER TABLE dlightrag_schedules ADD COLUMN IF NOT EXISTS independent BOOLEAN NOT NULL DEFAULT FALSE;
COMMIT;
```

#### Whether a turn told its owner nothing

[ADR 0103](adr/0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md) Decision 16 keeps on a turn that
the Schedule's Run which it holds told its owner nothing (`web_conversation_turns.quiet`), decided when the Run settles, so it
does not change when the Schedule's Fires are trimmed. A deployment that keeps its data runs this once, before it starts the
revision; the second statement marks the turns of the Runs the clock started whose Fire carries no line for the owner, so a
conversation's history reads as it did:

```sql
BEGIN;
ALTER TABLE web_conversation_turns ADD COLUMN IF NOT EXISTS quiet BOOLEAN NOT NULL DEFAULT FALSE;
UPDATE web_conversation_turns AS turn SET quiet = TRUE
FROM dlightrag_runs AS run, dlightrag_schedule_fires AS fire, dlightrag_schedules AS schedule
WHERE run.owner_id = turn.principal_id AND run.run_id = turn.answer_run_id AND run.status = 'succeeded'
  AND fire.owner_id = turn.principal_id AND fire.run_id = turn.answer_run_id
  AND fire.origin = 'clock' AND fire.flag_message IS NULL
  AND schedule.owner_id = fire.owner_id AND schedule.schedule_id = fire.schedule_id
  AND schedule.target = 'same_conversation' AND schedule.mode = 'research'
  AND schedule.goal_max_rounds IS NULL;
COMMIT;
```

#### The routing row and the Schedule hold no mode

There is one kind of Answer Run: the routing row of `dlightrag_answer_run_routing` holds no mode (`requested_mode`,
`valid_modes` and `resolved_mode` are not columns), and `dlightrag_schedules` has no `mode`
([ADR 0124](adr/0124-the-agent-is-the-core-one-kernel-runs-every-answer-capabilities-join-a-run-as-modules-and-evidence-is-typed-and-source-neutral.md),
[ADR 0103](adr/0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md)). A database an earlier revision created
still holds those columns, `NOT NULL` with no default, so it is refused at start (the writer and the readers name
`dlightrag_schedules.mode`, `dlightrag_answer_run_routing.requested_mode` and `valid_modes`) until it is altered. A deployment that
keeps its data stops every process of the earlier revision first (a column dropped under one makes its next acceptance and its next
Schedule insert fail), and runs this once, after the statements above that it lacks and before it starts the new revision. The
statements drop the three columns of the
routing row with their checks, and the Schedule's `mode` with its check and the two checks that named it, stating those two
without it; a Schedule that ran in the removed mode is an ordinary Schedule from then on:

```sql
BEGIN;

-- What an Answer Run records of where it runs holds no mode: not the one it was asked for, the ones
-- it might resolve to, or the one it did.
ALTER TABLE dlightrag_answer_run_routing
    DROP CONSTRAINT dlightrag_answer_run_routing_requested_check,
    DROP CONSTRAINT dlightrag_answer_run_routing_valid_check,
    DROP CONSTRAINT dlightrag_answer_run_routing_resolved_check,
    DROP COLUMN requested_mode,
    DROP COLUMN valid_modes,
    DROP COLUMN resolved_mode;

-- A Schedule has no mode: the two checks that named it are stated without it. A Schedule that ran in
-- the removed mode is an ordinary Schedule from here on.
ALTER TABLE dlightrag_schedules
    DROP CONSTRAINT dlightrag_schedules_mode_check,
    DROP CONSTRAINT dlightrag_schedules_goal_check,
    DROP CONSTRAINT dlightrag_schedules_check_command_check,
    DROP COLUMN mode;
ALTER TABLE dlightrag_schedules
    ADD CONSTRAINT dlightrag_schedules_goal_check
        CHECK (goal_max_rounds IS NULL OR goal_max_rounds >= 1),
    ADD CONSTRAINT dlightrag_schedules_check_command_check
        CHECK (check_command IS NULL
               OR (char_length(check_command) BETWEEN 1 AND 2000
                   AND target = 'same_conversation'
                   AND cron IS NOT NULL AND goal_max_rounds IS NULL));

COMMIT;
```

#### The error kinds are lower case

Every error kind is `lower_snake_case`; the ten Answer kinds the previous release sent in upper case changed, and
[Operations](operations.md#upgrading-from-the-previous-release) lists them. This changes the contents of text columns and one
JSON column and no structure. The places that stored a kind are:

- `dlightrag_runs.error_kind`, and beside it the `kind` in the `payload` of the failed Run's terminal `error` event in
  `dlightrag_run_events`. A trigger refuses an `error` event whose kind is not its Run's, so the Run is converted first, in the
  same transaction as its events;
- `error_kind` in the `params` of a `schedule.fire_failed` Notice, which the Web shows as written;
- two text columns that name a kind in a sentence: a failed Fire's `reason` in `dlightrag_schedule_fires`, which begins with
  it (`<kind> <message>`), and the `blocked_reason` in `dlightrag_answer_goals` of a goal a failed round stopped (`the goal
  round failed (<kind>); resume to retry`).

The statements convert the old names exactly, the ten and `UNSUPPORTED_RESOURCE_CAPABILITY`, which a development build of this
release spelled so, and nothing else; run again they change nothing. The lower-case kinds the previous release sent stay as
they are:

```sql
BEGIN;

CREATE TEMPORARY TABLE error_kind_respelling (
    old_kind TEXT PRIMARY KEY,
    new_kind TEXT NOT NULL
) ON COMMIT DROP;
INSERT INTO error_kind_respelling (old_kind, new_kind) VALUES
    ('CURRENT_IMAGES_UNSUPPORTED', 'current_images_unsupported'),
    ('CURRENT_IMAGE_LIMIT_EXCEEDED', 'current_image_limit_exceeded'),
    ('ANSWER_IMAGE_CAPABILITY_UNKNOWN', 'answer_image_capability_unknown'),
    ('ANSWER_INPUT_OVERFLOW', 'answer_input_overflow'),
    ('UNSUPPORTED_RESOURCE_CAPABILITY', 'unsupported_resource_capability'),
    ('ANSWER_RESOURCE_INVALID', 'answer_resource_invalid'),
    ('UNSUPPORTED_ATTACHMENT_TYPE', 'unsupported_attachment_type'),
    ('ANSWER_OUTPUT_TRUNCATED', 'answer_output_truncated'),
    ('ANSWER_CONTEXT_OVERFLOW', 'answer_context_overflow'),
    ('ANSWER_COMPACTION_FAILED', 'answer_compaction_failed'),
    ('ANSWER_STREAM_FAILED', 'answer_stream_failed');

-- The Run first: the trigger on its events compares an error event with it.
UPDATE dlightrag_runs AS run
SET error_kind = respelled.new_kind
FROM error_kind_respelling AS respelled
WHERE run.error_kind = respelled.old_kind;

UPDATE dlightrag_run_events AS event
SET payload = jsonb_set(event.payload, '{kind}', to_jsonb(respelled.new_kind))
FROM error_kind_respelling AS respelled
WHERE event.event_type = 'error' AND event.payload ->> 'kind' = respelled.old_kind;

UPDATE dlightrag_notices AS notice
SET params = jsonb_set(notice.params, '{error_kind}', to_jsonb(respelled.new_kind))
FROM error_kind_respelling AS respelled
WHERE notice.type = 'schedule.fire_failed' AND notice.params ->> 'error_kind' = respelled.old_kind;

UPDATE dlightrag_schedule_fires AS fire
SET reason = respelled.new_kind || substr(fire.reason, length(respelled.old_kind) + 1)
FROM error_kind_respelling AS respelled
WHERE fire.state = 'failed'
  AND (fire.reason = respelled.old_kind OR starts_with(fire.reason, respelled.old_kind || ' '));

UPDATE dlightrag_answer_goals AS goal
SET blocked_reason = 'the goal round failed (' || respelled.new_kind || ')'
        || substr(goal.blocked_reason, length('the goal round failed (' || respelled.old_kind || ')') + 1)
FROM error_kind_respelling AS respelled
WHERE starts_with(goal.blocked_reason, 'the goal round failed (' || respelled.old_kind || ')');

COMMIT;
```

What the statements leave as it was written, and how it is read:

- The Entries of a Session: a Tool result that quoted a blocked goal's reason, or the conversation that read it, is immutable
  and nothing rewrites it. No code parses the sentence, and a model reads it as prose.
- A failed Run's `error_message` (and the same `message` in its `error` event, which the trigger holds equal to it): the two image
  refusals' messages began with a bracketed tag, `[ANSWER_IMAGE_CAPABILITY_UNKNOWN]` or `[IMAGES_NOT_SUPPORTED_BY_MODEL]`, which
  are now `[answer_image_capability_unknown]` and `[images_not_supported_by_model]`. A message is shown as it was stored, and no
  client reads the tag: it reads `error_kind`.
- The observing stack's spans and log records, in which the same kinds are the `dlightrag.error.kind` attribute and
  `error.type`. They age out with the stack's TTL (seven days as shipped), and an alert or a saved filter there that names an
  old kind must follow.

#### The history of a Runtime Policy's changes

[ADR 0042](adr/0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md) keeps every write of a Runtime Policy in
`dlightrag_runtime_policy_changes`. The baseline of the `runs` scope is edited in place, so a database an earlier revision
created is refused at start until the table exists; a deployment that keeps its data runs this once, before it starts the new
revision (the statement is the baseline's own DDL, in `adapters/postgres/runtime/run_store.py`). `previous` is the document the
change replaced: the stored one, or the code default where the policy held none (never written, or restored to its default).
A policy that already holds a document keeps it, so the first change recorded of it has that document as its `previous`; one that
holds none records the code default. `value` is the document the change wrote, or `NULL` where it restored the default, which
deletes the stored document so the policy follows the code from then on:

```sql
CREATE TABLE IF NOT EXISTS dlightrag_runtime_policy_changes (
    change_id  BIGINT      GENERATED ALWAYS AS IDENTITY,
    key        TEXT        NOT NULL,
    changed_at TIMESTAMPTZ NOT NULL,
    changed_by TEXT        NOT NULL,
    previous   JSONB,
    value      JSONB,
    PRIMARY KEY (change_id),
    CONSTRAINT dlightrag_runtime_policy_changes_key_check CHECK (length(key) BETWEEN 1 AND 64),
    CONSTRAINT dlightrag_runtime_policy_changes_previous_check
        CHECK (previous IS NULL OR jsonb_typeof(previous) = 'object'),
    CONSTRAINT dlightrag_runtime_policy_changes_value_check
        CHECK (value IS NULL OR jsonb_typeof(value) = 'object')
);
```

A database that already has the table from an earlier revision of this release (its `value` column not null) is altered:

```sql
BEGIN;
ALTER TABLE dlightrag_runtime_policy_changes ALTER COLUMN value DROP NOT NULL;
ALTER TABLE dlightrag_runtime_policy_changes DROP CONSTRAINT dlightrag_runtime_policy_changes_value_check;
ALTER TABLE dlightrag_runtime_policy_changes
    ADD CONSTRAINT dlightrag_runtime_policy_changes_value_check
    CHECK (value IS NULL OR jsonb_typeof(value) = 'object');
COMMIT;
```

Nothing else is altered: `dlightrag_runtime_policies` keeps its columns, and a policy that holds a document keeps it. The table is the
deployment's record and not an owner's (no `owner_id`), so an owner export and erase do not touch it.

#### What waits in a conversation, and what was refused

[ADR 0042](adr/0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md) accepts a turn nobody submits under the
narrower of what its conversation recorded and what the person or Run that triggered it is now. What a person was under when
they queued words, or made a goal's round, is kept with it (`policies`), and the zone of the browser that made the round
(`timezone`). The conversation row keeps when its oldest wake began to wait (`wake_since`, set by the message that asks for a turn
and cleared by the turn that follows it, so the sweep reads an index of the conversations that have one instead of every wake
message ever sent), and what the access rules refused of what waits there (`refused_under`, the rules and the age in force, and
`refused_run_id`, the newest Run then), which a look skips until the rules, the newest Run or what waits changes and which says
the owner was told. A database that has these tables from an earlier revision runs this once, before it starts the new revision
with every process of the earlier one stopped; the backfill sets `wake_since` from the messages that are waiting:

```sql
BEGIN;
ALTER TABLE web_conversations
    ADD COLUMN IF NOT EXISTS wake_since TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS refused_run_id UUID,
    ADD COLUMN IF NOT EXISTS refused_under TEXT;
CREATE INDEX IF NOT EXISTS idx_web_conversations_wake_waiting
    ON web_conversations (principal_id, wake_since, conversation_id) WHERE wake_since IS NOT NULL;
ALTER TABLE web_conversation_queue
    ADD COLUMN IF NOT EXISTS policies JSONB,
    ADD CONSTRAINT web_conversation_queue_policies_check
    CHECK (policies IS NULL OR jsonb_typeof(policies) = 'object');
ALTER TABLE web_conversation_goal_rounds
    ADD COLUMN IF NOT EXISTS policies JSONB,
    ADD COLUMN IF NOT EXISTS timezone TEXT,
    ADD CONSTRAINT web_conversation_goal_rounds_policies_check
    CHECK (policies IS NULL OR jsonb_typeof(policies) = 'object');
UPDATE web_conversations AS c
SET wake_since = pending.since
FROM (
    SELECT m.principal_id, m.conversation_id, min(m.created_at) AS since
    FROM web_conversation_messages AS m
    WHERE m.direction = 'received' AND m.wake
      AND m.sequence > COALESCE((
          SELECT max(t.turn_number) FROM web_conversation_turns AS t
          WHERE t.principal_id = m.principal_id AND t.conversation_id = m.conversation_id
      ), 0)
      AND NOT COALESCE((
          SELECT COALESCE(run.accepted_input_json, run.prepared_input_json) ->> 'independent' = 'true'
          FROM web_conversation_turns AS turn
          JOIN dlightrag_runs AS run
            ON run.owner_id = turn.principal_id AND run.run_id = turn.answer_run_id
          WHERE turn.principal_id = m.principal_id AND turn.conversation_id = m.conversation_id
          ORDER BY turn.turn_number DESC
          LIMIT 1
      ), FALSE)
    GROUP BY m.principal_id, m.conversation_id
) AS pending
WHERE c.principal_id = pending.principal_id AND c.conversation_id = pending.conversation_id;
COMMIT;
```

Words queued and rounds held before the statement have no `policies`: they are accepted under the conversation's record alone, as before.
A conversation begun independent reads no message and is never woken by one, so it has no `wake_since`, and the backfill leaves it out.

#### A Fire skipped for an identity nobody confirmed

A Fire a stale identity keeps from starting ends `skipped_standing` and pauses nothing ([ADR 0103](adr/0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md)). A
database that has the Fires table from an earlier revision allows the state before it starts the new revision:

```sql
BEGIN;
ALTER TABLE dlightrag_schedule_fires DROP CONSTRAINT dlightrag_schedule_fires_state_check;
ALTER TABLE dlightrag_schedule_fires
    ADD CONSTRAINT dlightrag_schedule_fires_state_check
    CHECK (state IN ('pending', 'started', 'succeeded', 'failed', 'cancelled', 'refused',
                     'skipped_busy', 'skipped_limit', 'skipped_standing', 'missed', 'check_failed'));
COMMIT;
```

#### The pgvector and pg_textsearch releases of the image

The image carries pgvector 1.0.0 and pg_textsearch 1.6.1 ([Required Version](#required-version)), and `postgres/init.sql`
creates both at those releases in the first database of a new data volume. A database an earlier image created keeps the SQL
objects of the releases it was created under (pgvector 0.8.7, pg_textsearch 1.6.0): a rebuilt image replaces only the shared
libraries, and `CREATE EXTENSION IF NOT EXISTS` never updates an extension that exists. The new libraries read the old objects
as they are, so the update can follow the restart. A writer updates both extensions itself at its next start
([Updating An Installed Extension](operations.md#updating-an-installed-extension)), which is all a deployment whose role owns
them needs. The steps below are for a deployment that wants the versions in place and checked before any process starts, an
endpoint whose role does not own the extensions (the writer then logs `stays at X while the server carries Y` and starts), and
a database only Profile Memory's own stack uses (its setup updates `pg_textsearch` but never `pgvector`). They run once per
database, with every process of the application stopped, before the new revision starts:

1. Rebuild the image and recreate the database container, which restarts PostgreSQL on the new libraries. Every stack that uses
   the `dlightrag-postgres:pg19` image is recreated the same way: Profile Memory's own stack
   (`packages/memory/compose.yaml`) takes `-f packages/memory/compose.yaml` on both commands.

   ```bash
   docker compose build postgres
   docker compose up -d --no-deps postgres
   ```

2. List the databases of the cluster, and check which of them hold the extensions (`\dx` in each):

   ```bash
   docker compose exec -T postgres sh -c 'psql -U "$POSTGRES_USER" -d postgres -Atc "SELECT datname FROM pg_database WHERE datallowconn AND NOT datistemplate"'
   ```

3. In each database that has them, run the two updates. The database `POSTGRES_DB` names is the application's; a database of
   another name takes `-d <name>`. A database that lacks one of the extensions has nothing to update for it, and the statement
   for it fails with `extension "…" does not exist`:

   ```bash
   docker compose exec -T postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1' <<'SQL'
   ALTER EXTENSION vector UPDATE;
   ALTER EXTENSION pg_textsearch UPDATE;
   SELECT extname, extversion FROM pg_extension WHERE extname IN ('vector', 'pg_textsearch', 'pg_jieba', 'pg_trgm') ORDER BY extname;
   SQL
   ```

   The result reads `pg_textsearch | 1.6.1` and `vector | 1.0.0`, with `pg_jieba` and `pg_trgm` as they were. `ALTER EXTENSION
   pg_textsearch UPDATE` refuses to run unless the library is in `shared_preload_libraries`. The two statements are independent
   and either may run first.

Neither update needs a `REINDEX`. pg_textsearch 1.6.1 says so, pgvector's 1.0 notes name none, and the update scripts only add a
function each (`vector_dims(sparsevec)`, `bm25_get_current_score(internal)`): an HNSW index built under 0.8.7 and a BM25 index
built under 1.6.0 answer under the new libraries as they stand, with the same rows and scores. pg_textsearch 1.6.1 corrects the
ranking of an ordered scan that reuses a BM25 score under a correlated filter or row-level security, the scoring of a scan
that runs while `VACUUM` reclaims segment pages, and parallel builds of partial expression indexes. An index damaged under
an earlier release by the bugs 1.6.0 fixed (a parallel build on a table with HOT updates, an interrupted `VACUUM`) is not
repaired by an update: `REINDEX` it.

pgvector's new defaults ([Iterative index scans](#iterative-index-scans)) take effect when the new library starts, in step 1,
not at the `ALTER EXTENSION`. Neither extension has a script that goes back to an earlier release: once step 3 has run, or a
writer has started on the new image, the way back is the backup taken before the upgrade
([Backup](operations.md#backup-and-moving-to-another-machine)); before either, the previous image on the same volume reads the
database as it was.

## Durable Run State

Every top-level Retrieval, Answer, and Corpus Mutation is one durable Run
([RunRuntime](run-runtime.md)). The `runs` migration scope holds the common Run lifecycle
and what an Answer Run's agent keeps, separated from it: routing, Sessions and their
transcripts, control, children, Evidence and resources, blob references, Goals, Schedules
and their Fires, Agent Accounts, and the settings of Runtime Policies, privacy and Profile
Memory. The tables of the other scopes are in
[Schema Scopes And Their Tables](#schema-scopes-and-their-tables).

| Table | Key | Holds |
| --- | --- | --- |
| `dlightrag_runs` | `(owner_id, run_id)` plus globally unique `run_id` | kind, lane, submitter/access scope, submission key, status, retry/checkpoint, retention, cancellation, fenced lease, Prepared Input, Corpus Mutation handoff/repair state, result or terminal error |
| `dlightrag_run_events` | `(owner_id, run_id, event_sequence)` | gap-free executor-owned events, including Answer `progress` / `token` / `reset` / tool / terminal events |
| `dlightrag_corpus_mutation_windows` | `(run_id, window_number)` | each ingest window's document and chunk counts, recorded once so workspace totals and promotion count it once |
| `dlightrag_blobs` | `(owner_id, digest)` | immutable content-addressed blob metadata within one owner |
| `dlightrag_blob_chunks` | `(owner_id, digest, chunk_index)` | the blob's bytes, in ordered chunks |
| `dlightrag_answer_run_artifacts` | `(owner_id, run_id, resource_id)` | ordered request attachments and Published Artifact bytes |
| `dlightrag_answer_artifact_attachments` | `(owner_id, run_id, relative_path)` | settled Root Artifact Attachment authority: label, raw digest/size, presentation, the files the root was built from, Effect provenance, and settlement order |
| `dlightrag_answer_run_routing` | `(owner_id, run_id)` | the Run's canonical Agent Session/Lane mapping, its fork point, the fingerprints of the models it was accepted with and its context policy revision |
| `dlightrag_agent_sessions` | `(owner_id, session_id)` | Session commit sequence, Entry sequence, current run owner and fencing epoch |
| `dlightrag_agent_session_entries` | `(owner_id, session_id, sequence)` | immutable parent-linked User/Assistant/ToolResult/Control/Compaction Entries, each naming the Run that wrote it, which the writer states. An Assistant or Compaction Entry's payload also holds a `call`, written in the same transaction: the model, parameters, prompt digests and timings (how long it waited for a model slot and how long it took) of the model call that made it, and no prompt text, option, header, credential or URL ([ADR 0043](adr/0043-a-step-records-the-model-parameters-and-prompt-digests-it-ran-on.md)). A User Entry's payload names its `origin` when the owner did not write it: `child_notification` marks a Child's settled result or guidance question that the Run handed its agent as the next input |
| `dlightrag_agent_session_registers` | `(owner_id, session_id, register_kind, register_key)` | exact-CAS Lane heads/state, total OperationState, Plan metadata, request/tool snapshots, bounded inputs, Context Projection, and the Session fault |
| `dlightrag_answer_goals` | `(owner_id, session_id)` | the Agent Session's one current Goal: objective, phase (`active`, `paused`, `blocked` with its reason, or `complete`), a positive-integer round cap with no product ceiling, and rounds started, and the Run that last changed it (empty when a human goal command wrote the row). Every write moves the revision it read, so a round driver and a human turn cannot overwrite each other; the row cascades with its Session ([ADR 0077](adr/0077-goal-mode-continues-automatically-and-pause-stops-the-running-round.md)) |
| `dlightrag_schedules` | `(owner_id, schedule_id)` | one owner's Schedule ([ADR 0103](adr/0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md)): its prompt, workspaces, target and conversation, cadence (a five-field recurrence or one instant, with its IANA zone), daily token ceiling, the round cap of a goal Schedule (null for any other), `active` / `paused` / `completed` state with the pause reason, and `next_fire_at`; whether the owner, the Agent or the deployment itself (`system`) last made, edited or resumed it (`changed_by`, a check allows only those three); and the identity (user id, auth mode, claims) it acts as, which is its owner when a Run starts or the Fire is refused, with when its owner last confirmed it and when the Schedule last resumed. A Schedule that carries a check command also holds it (`check_command`, which the table's own check allows only on a recurring, `same_conversation` Schedule that starts no goal), the record of its checks (the latest one's time, result and note, the day's count and sandbox seconds, the day the owner was told the limit was reached, the failures in a row and whether they paused it), the output waiting for a Run to be allowed to start, and the lease (`check_lease_until`) that keeps the look from claiming it while a check runs, taken again by the check it was handed. It also keeps when it was last triggered from outside (`external_triggers`, the last hour), which the limit on outside calls counts. Whether every Run it starts is independent of the owner's other conversations (`independent`) is fixed when it is made, and no statement of the table changes it. A partial index over the active rows is the look's claim |
| `dlightrag_schedule_fires` | `(owner_id, fire_id)`, unique `(schedule_id, slot)` | what one slot did: its state and reason, what started it (`origin`: the clock, the owner's hand, an external call or a check command, whose printed text or the call's text it keeps as `input_text`), the line its Run told its owner (`flag_message`) and what its Run decided about the Schedule's clock (`plan_kind`, `plan_at`, `plan_reason`), the last error that stopped an attempt to start it, the Run and conversation it started, and for a gap of missed slots their count and last one. The unique slot is what lets any number of processes look and take a slot once. Fires cascade with their Schedule and are trimmed to `schedules.fires_kept`; the Run is linked by id with no foreign key, since a Run is pruned by its own retention |
| `dlightrag_owner_principals` | `(owner_id)` | the identity the Agent's Schedules act under ([ADR 0103](adr/0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md) Decision 12): the user id, auth mode and claims of the caller of the owner's latest human turn, with when it was last kept (`updated_at`), which is when that turn presented the identity and is the time a Schedule the Agent or the deployment makes on it carries as its own confirmation (`principal_stamped_at`). One row per owner, replaced by each such turn rather than appended. Acceptance writes it for a turn the Agent's Schedule tools are offered in, never into a Run's input; a scheduled fire, a goal round and a turn with no caller leave it as it was. A record older than a day (one constant, not a setting, for both) is not read, so the Agent acts under none, and each write also deletes every other owner's record older than a day in the same statement: the table holds the day's latest turns and no more |
| `dlightrag_answer_session_notes` | `(owner_id, session_id, relative_path)` | the Agent Session's notes, attributed to the Run that wrote each |
| `dlightrag_answer_memory_settings` | `(owner_id)` | the owner's Profile Memory switch (`enabled`, which an owner with no row has on) and the invalidation `epoch`, which turning the switch off and the owner's clearing of their memories move; a pass reads both before every batch ([ADR 0045](adr/0045-profile-memory-is-maintained-per-session-and-owned-across-them.md)) |
| `dlightrag_session_memory_progress` | `(owner_id, session_id)` | one Session's Profile Memory pass: the watermark it has read through, the claim that holds it (holder and expiry), the planned writes it resumes from (`plan_from`, `plan_through`, `plan_writes`, the Run that planned them), the context floor, and the failure count with `retry_after` that back it off. Cascades with the Session ([ADR 0045](adr/0045-profile-memory-is-maintained-per-session-and-owned-across-them.md)) |
| `dlightrag_answer_feedback` | `(owner_id, run_id, agent, sequence)` | one owner's judgement of one answered message: `up` or `down`, and for a `down` the reasons it gives (from a closed set) or the words of its note — at least one of the two, which the table's own check holds it to — the note being up to 2000 characters, with when it was first given and last changed. `agent` is `main` or a Child Session id and `sequence` the message's own place in that Session, which never moves, so judging again replaces the row. A row is written only for an assistant message the Run itself wrote, checked in the statement that writes it, and cascades with its Run |
| `dlightrag_runtime_policies` | `(key)` | one JSON document per [Runtime Policy](interfaces.md#runtime-policies), replaced whole by the administrator's last write, with who wrote it and when. The key is one the application registers and the table only requires an object under a key of 1-64 characters; the application owns what each document holds. A policy with no row holds its code default. A request reads its row by key every time, so no process caches one and none is told of a change |
| `dlightrag_runtime_policy_changes` | `(change_id)` | one row per write of a Runtime Policy: its `key`, `changed_at` (equal to the row's `updated_at` after it), `changed_by` (the caller's user id), `previous` (the document the write replaced, the code default for the first write; null if none was given) and `value` (the document it left). Written in the transaction of the write it records, and pruned by it to the policy's newest 100 changes and none older than 365 days. It has no `owner_id`: the deployment's record |
| `dlightrag_answer_evidence` | `(owner_id, run_id, session_id, intent_id, result_ordinal)` | atomic durable Evidence: each result's content and locator with their digests; a Tool settlement stores the Session's Evidence ledger only when it changed, and recovery reads the latest snapshot. The maintenance loop compacts a finished Run's Evidence in place: the newest row of each Session stays whole, and every other row keeps its chunk ids, source metadata and digests while dropping the passage text of chunks the answer did not cite (what it cited is what its stored result records: the chunk ids in each source's and each Artifact source's `cited_chunk_ids`), and `content_slimmed` names the rows that lost it. A slimmed passage keeps its place with its `text` set to the empty string, so the payload a reader loads stays a document of its revision that the Evidence codec reads. A row is a document of one Evidence schema revision (its `revision` key, pinned into every accepted Answer Run); the sweep reads only rows of the current revision, so a Run accepted under another is never a candidate, is left whole, and goes with its Run |
| `dlightrag_answer_resources` | `(owner_id, run_id, resource_id)` | the resources a Run holds, by `kind`: `evidence`, `fetched_blob`, `committed_spill`, or `published_artifact`, with the safe name, media type and capabilities each states, the blob and locator digests the kind needs, and the Session, intent and result that produced it; a `fetched_blob` row whose `resource_kind` capability is `attachment_occurrence` is a retained exact attachment occurrence (`idx_answer_attachment_occurrence`). Cascades with the Run |
| `dlightrag_answer_committed_spills` | `(owner_id, run_id, resource_id)` | the digest and size of a tool output spilled to the Agentspace and committed, with the Session and intent that wrote it; the resource row of kind `committed_spill` names it. Cascades with the Run |
| `dlightrag_answer_workspace_inventory` | `(owner_id, run_id, relative_path)` | the Agentspace Inventory: each path's entry type, mode, size and content digest. A rescan writes it in two statements that delete removed paths and rewrite only changed rows. Cascades with the Run |
| `dlightrag_session_workspace_heads` | `(owner_id, session_id, lane_id)` | which Run's committed tree is the head of each Lane of a Session: the head Run, the manifest digest and a revision. The terminal transaction of a succeeded Run moves it by compare-and-set on the head that Run read, so a failed or cancelled Run never moves it. Cascades with the Session |
| `dlightrag_session_workspace_snapshots` | `(owner_id, session_id, run_id)` | the manifest of the tree each settled Run left, with its parent Run, written in that Run's terminal transaction. A Session keeps its newest 32 and the ones its heads name: history enough to fork from, not a backup. The trees themselves are files under `answer.agent.workspace_root`, not rows. Cascades with the Session |
| `dlightrag_session_work_heads` | `(owner_id, session_id)` | the Session's one live Run (`active_run_id`, null when none) and a revision. The Run is admitted in the transaction that links its conversation turn and released by its terminal transition, so a Session admits one live Run at a time and a settlement and an acceptance cannot both believe the Session is theirs |
| `dlightrag_answer_child_sessions` | parent run + child Session id | parent/call/intent lineage, ContextSnapshot, depth, independent lease/epoch, pinned plan/budget/tools/Host state, status and usage; the maintenance loop clears a finished Run's Host state, which no reader surfaces and no control can reach once the Run is over |
| `dlightrag_answer_child_operations` | parent run + child Session + operation sequence | same-Session continuation Operations, idempotency, origin, status, cancellation origin, usage/outcome; the maintenance loop clears a finished Run's operation outcomes the same way, since a retry cannot reach them |
| `dlightrag_answer_child_guidance` | parent run + request id | correlated `ask_parent` questions, expiry, reply origin, and status `pending` / `replied` / `expired` / `cancelled` |
| `dlightrag_agent_browser_leases` | `endpoint` | one row per configured Agent Browser endpoint, registered at first use, with the Run (owner, run, lease owner, fencing epoch) that holds it or none, and no expiry of its own; whether a held row is live follows the Run's lease ([Agent Browser](architecture.md#agent-browser)). `control_state` (`agent` or `human`) and `control_changed_at` say who drives the leased browser and since when, written on a handover only |
| `dlightrag_agent_accounts` | `(owner_id, site)` | one row per owner and site: the account id its envelope is bound to, its email and username (one of them at least), and the password's envelope with the id of the key ring key that sealed it, so a retired key's count shows what is left to re-seal, with when it was registered (kept by a reset), when its credentials last changed, and when a login last filled its password; no password in clear and no Run's Child account ([Agent Accounts](security.md#agent-accounts)) |
| `dlightrag_agent_account_settings` | `(owner_id)` | the owner's switch for the Agent's new sign-ups, which an owner with no row has on ([Agent Accounts](retrieval-answer.md#agent-accounts-and-the-agent-mailbox)) |
| `dlightrag_privacy_settings` | `(owner_id)` | the owner's Conversation Contribution ([ADR 0041](adr/0041-a-conversation-improves-the-product-only-when-its-owner-asked.md)): whether their conversations may be used to evaluate and train models, and when a post-opt-out re-enable began. An owner with no row is contributing by default (`contribute = TRUE`, `contribute_since = NULL`). A check (`contribute OR contribute_since IS NULL`) refuses an off row that still carries a moment, so turning it off clears the moment and turning it back on begins a new cutoff. One statement decides the moment from the stored row, reading the database's clock as it writes (`clock_timestamp()`, not the start of its transaction, so a turn-on that waited behind a turn-off is dated after it). The trace export left-joins this table and compares any non-null `contribute_since` with the start of a Run's Agent Session: the earlier of `dlightrag_agent_sessions.created_at` and the earliest `created_at` among the Runs whose `dlightrag_answer_run_routing.agent_session_id` is that Session |
| `dlightrag_agent_controls` | run + control sequence | ordered steer inbox for the parent Run or a targeted child Session/Operation; origin `user` or `parent`; append-before-ack; a worker locks and reads at most 100 pending controls at a time, in sequence order |

Every pass of the maintenance loop is a bounded SQL batch that a finished
Run waits out for the configured grace, so live Runs are never touched, and each
pass drops data no reader needs rather than moving bytes around: what a finished
Run's Evidence log no longer grounds, and the working state its children ran on.
Reusing and returning the space a table churns is PostgreSQL's own job, through
autovacuum, which neither pass duplicates. The image also runs with
`default_toast_compression=lz4`, which stores the same text slightly smaller than
pglz and compresses several times faster. When a table vacuums, and how much dead
space it holds between runs, is PostgreSQL's to decide: no table here carries its
own autovacuum settings.

Independent critique reuses those Child Session, Operation, control, and
guidance rows.

`run_id` is a UUIDv7. The unique index `idx_dlightrag_runs_submission` makes a
submission key unique per Run kind and submitter, and a partial unique index
allows exactly one terminal event per run. The run-artifact join carries
`ON DELETE CASCADE` to the run and `ON DELETE RESTRICT` to the blob, so linking
a digest takes the key-share lock that serializes against cleanup. Deleting a
run removes its events and references, never shared bytes; a blob is deleted
only once no reference for that owner survives. The Query and Corpus Mutation
claim paths share the bounded `idx_dlightrag_runs_claim` index; Workspace
mutation eligibility also uses `idx_dlightrag_runs_mutation_fifo`, and event
reconnect uses the event primary key. An owner's [active-run
limit](run-runtime.md#admission-limits) counts that owner's queued and running Answers
through `idx_dlightrag_runs_owner_active`, a partial index on `(owner_id)` over
`run_kind = 'answer' AND status IN ('queued', 'running')`: the count runs under the
lane's acceptance lock, and without the index it walks the lane's active rows, or the
owner's whole history, which in a deployment with one owner is the whole table.
`idx_dlightrag_answer_run_routing_session` on `(owner_id, agent_session_id)` finds a Session's
Answer Runs by the Session, which the [Session Memory sweep](adr/0045-profile-memory-is-maintained-per-session-and-owned-across-them.md)
asks of each Session whose pass is behind (its newest succeeded Run, and whether any is live).
The claim-plan `EXPLAIN` output is part of the [load evidence](run-runtime.md#load-evidence).

Web conversation turns link to a run with `(principal_id, answer_run_id)` and
`ON DELETE CASCADE`. The turn carries conversation order and the run link only:
request content, answer text, sources, and uploaded bytes all live in the run, so
nothing about one answer is stored twice.

Retention prunes these rows in bounded `SKIP LOCKED` batches; row locks,
cascades, Session reference checks, and the run-artifact/blob foreign key
serialize pruning against new references, and conversation deletion follows the
same Run-first lock order. What retention selects, and when, is in
[RunRuntime](run-runtime.md#retention).

## Schema Scopes And Their Tables

Every table DlightRAG creates belongs to one migration scope of the
[ledger](#dlightrag-schema-migrations); the `runs` scope's tables are in
[Durable Run State](#durable-run-state). The tables of the others follow, by scope.
LightRAG's own tables (`lightrag_*`, `LIGHTRAG_DOC_*`) and its graph tables
([Graph Storage](#graph-storage)) are LightRAG's. [Data Map](trust/data-map.md#postgresql-tables-by-data-class)
lists the tables by the class of data they hold.

### Web conversations (scope `web_conversations`)

Every table cascades from `web_conversations`, and a turn cascades from its Run.

| Table | Key | Holds |
| --- | --- | --- |
| `web_conversations` | `(principal_id, conversation_id)` | one conversation of one owner: its title, the Agent Session and Lane it is (`agent_session_id`, `agent_lane_id`: a conversation is its Session from creation), the `content_revision` counter that orders its turns, commands and messages, and the conversation it was forked from. `wake_since` is when the oldest message that asked for a turn began to wait (null when none does), and `refused_under` and `refused_run_id` say what the access rules refused of what waits there, under which rules and with which newest Run |
| `web_conversation_turns` | `(principal_id, conversation_id, turn_id)`; unique `(principal_id, conversation_id, turn_number)`, `(principal_id, submission_id)` and `(principal_id, answer_run_id)` | conversation order and the link to the Run, and nothing else: request content, answer text, sources and uploaded bytes live in the Run. `quiet` marks the turn of a Schedule's Run that told its owner nothing, and `messages_read_through` is the largest message `sequence` the turn's Run took into its context |
| `web_conversation_commands` | `(principal_id, conversation_id, command_id)`; unique `(principal_id, conversation_id, sequence)` | a command a person ran in the conversation, with no Run behind it: its name, its input, the server's canonical result with its `tone` (`success` or `error`) and the result's structured `result_data`. Its `sequence` comes from the `content_revision` counter, as a turn's `turn_number` does |
| `web_conversation_messages` | `(principal_id, conversation_id, message_id)`; unique `(principal_id, conversation_id, sequence)` | the messages one conversation's Agent sends another of the same owner ([ADR 0019](adr/0019-turn-accurate-forking-and-the-carry-point.md)): two rows to a message, one `received` in the target's record and one `sent` in the sender's, with the other conversation, the sending Run, the body, whether it asks for a turn (`wake`) and its `chain_step` in a chain of wakes. A partial index over received wakes finds the conversations a message woke |
| `web_conversation_queue` | `(principal_id, conversation_id, message_id)`; unique `(principal_id, conversation_id, position)` | the words a reader sent while a Run was live. A queued message is not a transcript event and starts no Run: the live Run's settlement coerces the queue into one next-turn prompt. The unique `position` is what makes a reorder a permutation rather than a duplicate or a loss. `policies` is what the reader was under when they queued it |
| `web_conversation_goal_rounds` | `(principal_id, conversation_id)` | a goal's next round, reserved and not yet started: the request id, the prompt and its digest, the workspaces, and the goal's id, revision and round it was reserved at. A round a person's command made (a resume, a first round the limit held) also keeps what they were under (`policies`) and their browser's zone (`timezone`). The delivery that starts the Run deletes exactly the row it read, in the transaction that creates the Run and its turn |

### Connections (scope `connections`)

[Personal MCP Connections](personal-mcp-connections.md#durable-state) states what each holds.

| Table | Key | Holds |
| --- | --- | --- |
| `dlightrag_connection_heads` | `(owner_id, connection_id)` | the mutable head of a Connection: label, enabled state, `activation_epoch`, consent version, tombstone, stated endpoint headers, the refresh claim and due time, and the last observed status |
| `dlightrag_connection_generations` | `(owner_id, connection_id, generation)` | an immutable published generation: endpoint, Grant, catalogue and their digests, and the server's instructions |
| `dlightrag_connection_grants` | `(owner_id, grant_id)`; unique `(owner_id, connection_id, grant_id)` | a Credential Grant: its kind (`bearer`, `header`, `oauth`), audience digest, consented scopes, status, `secret_version`, and the credential's envelope with the id of the key ring key that sealed it |
| `dlightrag_answer_connection_pins` | `(owner_id, run_id, connection_id)` | the generation, activation epoch and catalogue digest a Run pinned; cascades with the Run and keeps collection from deleting a pinned generation |
| `dlightrag_connection_oauth_flows` | `(flow_id)`; unique `state_hash` | a short-lived OAuth callback inbox, with the encrypted callback result and credentials |

### Corpus metadata (scopes `doc_metadata`, `workspace_registry`, `promotion_jobs`)

| Table | Key | Holds |
| --- | --- | --- |
| `dlightrag_doc_metadata` | `(workspace, doc_id)`; LIST-partitioned by `workspace`, with a shared DEFAULT child | one Product Document's metadata: the built-in filterable columns, `custom_metadata` with its canonical search form `custom_metadata_search` (GIN `jsonb_path_ops`), the publication marker `_dlightrag_finalization_complete`, the source retrieval options and the parser input hash. A trigram index serves the filename-substring filter, and a partial index covers visible documents |
| `dlightrag_metadata_field_stats` | `(workspace, field_id)` | how many visible documents carry each field, kept by the trigger on `dlightrag_doc_metadata`; the planner's field statistics |
| `dlightrag_workspace_meta` | `(workspace)` | one row per registered workspace: display name, the embedding model it was created with (display metadata), ingest totals counted once per window, its storage tier (`shared` or `hot`), the promotion state with its last error, retry count and next retry, and the write fence (owner and expiry) |
| `dlightrag_promotion_jobs` | `(job_id)`; one live job per workspace | the promotion of a workspace out of the shared DEFAULT partitions into dedicated partitions of every retrieval-critical parent (`corpus.promotion`): state (`pending`, `promoting`, `done`, `failed`), attempts, the lease (owner, generation, expiry), the last error and the next retry. A failed job stays live, so a fresh row cannot bypass its backoff |

### Models (scopes `model_catalogue`, `model_bindings`, `model_connections`)

| Table | Key | Holds |
| --- | --- | --- |
| `dlightrag_model_catalogue` | `(singleton)` | the one active runtime model-catalogue overlay (a JSON array) with its `sha256:` revision and who published it; a publication wakes every process (`dlightrag_model_catalogue_changed`) |
| `dlightrag_model_bindings_revisions` | `(revision)` | one immutable Model Bindings document per `sha256:` revision, with its parent revision, who published it and when. A restore publishes a revision that exists and leaves it as it was written; unused non-head revisions not pinned by an in-flight Run may be actively deleted or pruned by an administrator |
| `dlightrag_model_bindings_head` | `(singleton)` | the revision in force, referencing the revisions table, with who moved it and when. A fresh deployment has no row until its first publication, and a publication wakes every process (`dlightrag_model_bindings_changed`). A Run pins the head it was accepted with ([ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)) |
| `dlightrag_model_connections` | `(connection_id)` | one row per [Model Connection](security.md#model-connections): its name, its `base_url` (null for an SDK's own endpoint, and never changed), its state (`active`, `retired`, `revoked`), the digits of its first key that tell keys apart (`key_tag`), and its secret as one envelope with the id of the key ring key that sealed it and the `secret_version` it is bound to, so a retired key's count shows what is left to re-seal. Checks hold that the three secret columns are all null or none is, and that a revoked row holds none and an active one holds one. Rotation and revocation move the version and wake every process (`dlightrag_model_connections_changed`, payload the id); `last_check` holds the time, outcome, latency and failure class of the last test call, never a response |
| `dlightrag_model_config_audit` | `(audit_id)` | who created, renamed, rotated, retired, revoked or checked a Model Connection, and when: `action`, `subject` (the Connection's id), the `secret_version` it left, the outcome of any check, and the bindings revisions a later change moves between. It holds no secret, key tag or response, and each row is written in the transaction of the change it records |

### Notices and Web Push (scope `notices`)

| Table | Key | Holds |
| --- | --- | --- |
| `dlightrag_notices` | `(notice_id)`; one open Notice per `(audience, owner_id, key)` (partial unique index `idx_dlightrag_notices_open_key`, `NULLS NOT DISTINCT`) | one [Notice](interfaces.md#notices) ([ADR 0131](adr/0131-what-needs-the-owner-is-a-typed-notice-kept-in-postgresql-shown-in-the-web-and-pushed-to-their-devices.md)): its `audience` (`owner`, with `owner_id`, or `deployment`, with none), registered `type`, dedupe `key`, `severity` (`info`, `action`, `alert`), the typed `params` and internal `target` as JSON, `opened_seq` (from the sequence `dlightrag_notices_opened_seq`; it orders the inbox and moves only when a Notice opens or reopens), `opened_at`, `first_raised_at`, `last_raised_at`, the count of `occurrences`, and, once resolved, `resolved_at` and `resolved_by` (null where the producer resolved it, the reader's id where they marked it Done). It holds ids and parameters only, never model text or secrets. The sweep deletes resolved rows older than the Runtime Policy's `retention_days` and rows of types the revision does not register |
| `dlightrag_notice_reads` | `(notice_id, reader_owner_id)`, cascading from the Notice | one reader's receipt for one Notice: `read_at`, which counts only while it is not before the Notice's `opened_at`, so a reopened Notice is unread again. A reader of a deployment Notice keeps a receipt of their own; an owner's erasure removes the receipts they hold on anyone's Notices (index `idx_dlightrag_notice_reads_reader`) |
| `dlightrag_push_vapid_key` | `(singleton)` (`CHECK (singleton)`) | one-row VAPID P-256 key pair for Web Push ([ADR 0131](adr/0131-what-needs-the-owner-is-a-typed-notice-kept-in-postgresql-shown-in-the-web-and-pushed-to-their-devices.md)): the private PEM is sealed under `CredentialCipher` with label `web-push-vapid` and re-sealed by key ring maintenance; the URL-safe base64 `public_key` is plain and exposed in Web bootstrap while push is enabled |
| `dlightrag_push_subscriptions` | `(subscription_id)`; unique `(owner_id, endpoint_hash)` | one browser Web Push subscription per device: endpoint and `p256dh`/`auth` keys sealed under label `web-push-subscription` bound to `subscription_id`, with plain SHA-256 `endpoint_hash` for owner-scoped uniqueness, stored `principal`, `locale`, `origin`, `delivered_seq`, hourly cap window (`window_started_at`, `sent_in_window`), and retry state (`failures`, `next_attempt_at`). Claimed by writers every 15s with `FOR UPDATE SKIP LOCKED`, swept after 90 days without renewal, and covered by ADR 0049 owner export (with `envelope` withheld) and erasure |



### Tables outside the ledger

| Table | Key | Holds |
| --- | --- | --- |
| `dlightrag_memory_records` | `(owner_id, memory_id)` | the owner's Profile Memory records: kind, body and its normalized form (one active record per normalized body), origin, status (`active`, `superseded`, `forgotten`), the Skill a record was learned in (`scope`), where it alone stands; a record with none stands everywhere, its BM25 language, and the `embedding` and its fingerprint when an embedding is bound |
| `dlightrag_memory_operations` | `(owner_id, change_id)`; unique `(owner_id, idempotency_key)` | Profile Memory's operation journal: each change's receipt, outcome (`changed`, `unchanged`, `conflict`) and the records it replaced, which Undo reads |
| `dlightrag_owner_data_requests` | `(request_id)` | the receipt of each owner export, erasure and sweep: the owner, the operation, who ran it, its outcome (`completed`, `refused`, `failed`), what it counted and what it left in place ([ADR 0049](adr/0049-owner-export-and-erasure.md)) |

Profile Memory's two tables are the memory package's own: it creates them on a writer
(the `embedding` column and its HNSW index only once an embedding is bound), and a reader
only verifies them. The receipts table is created by the first owner-data operation.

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
