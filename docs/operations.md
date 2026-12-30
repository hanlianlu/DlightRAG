# Operations

This document owns maintenance and recovery runbooks. PostgreSQL tuning is in
[PostgreSQL](postgresql.md); fields and defaults are in
[Configuration](configuration.md), with the
[configuration ownership and container contract](configuration.md#container-and-kubernetes-contract).

## Runbooks by task

| I want to | Section |
|---|---|
| Erase and rebuild my development environment | [Full Development Reset](#full-development-reset) |
| Back up the deployment, or move it to another machine | [Backup And Moving To Another Machine](#backup-and-moving-to-another-machine) |
| Back up to an external disk whenever it is connected | [Backup To An External Disk](#backup-to-an-external-disk) |
| Recover a PostgreSQL container that will not start | [PostgreSQL startup recovery](postgresql.md#startup-recovery) |
| Upgrade a deployment that keeps its data | [Upgrading](upgrading.md) |
| Diagnose or size Run workers and mutation lanes | [RunRuntime And Durable Query And Corpus Mutation Runs](#runruntime-and-durable-query-and-corpus-mutation-runs) |
| Cut a release | [Release Distribution](#release-distribution) |
| Update a dependency or a pinned image | [Updating Dependencies](#updating-dependencies) |
| Move to a new PostgreSQL major | [Upgrading PostgreSQL](#upgrading-postgresql) |
| Render a chart or an HTML report | [Agent Chart Rendering](#agent-chart-rendering) |
| Install, run, or switch a parser | [Parser Services](#parser-services) |
| Run the Agent's sandbox service, or move its volumes to their fixed names | [Agent Sandbox Service](#agent-sandbox-service) |
| Deploy for many owners on Kubernetes with Kata | [SaaS Deployment](#saas-deployment) |
| Run the Agent Browser pool | [Agent Browser Pool](#agent-browser-pool) |
| Retry or clean up a failed ingestion | [Product Document Finalization And Failed Ingestion Cleanup](#product-document-finalization-and-failed-ingestion-cleanup) |
| Rebuild BM25 | [Workspace BM25 Rebuild](#workspace-bm25-rebuild) |
| Rebuild vectors offline | [Offline Vector Storage Rebuild](#offline-vector-storage-rebuild) |
| Set a deployment's models from a file | [Model Configuration](#model-configuration) |
| Rotate the key ring | [Key Ring Rotation](#key-ring-rotation) |
| Debug the Agent Mailbox | [Agent Mailbox](#agent-mailbox) |
| Tell the administrators something, or replace the Web Push key | [Telling The Administrators Something](#telling-the-administrators-something) |
| Bring up the ClickStack stack | [Local ClickStack Observability](#local-clickstack-observability) |

## Full Development Reset

`scripts/reset_development.py` erases the complete development environment:
PostgreSQL data and migration ledger, LightRAG corpus, graph, vector and status data,
DlightRAG Runs, answers and Web state, and local runtime and corpus files. REST, Web
and MCP do not expose it.

```bash
# Read-only previews; safe while services run.
uv run scripts/reset_development.py --mode docker --dry-run
uv run scripts/reset_development.py --mode native --dry-run

# Docker: remove the database, working-directory and Agentspace volumes, start only
# empty PostgreSQL, verify extensions.
uv run scripts/reset_development.py --mode docker
# or
make dev-reset

# Native: replace the dedicated database public schema and empty working files.
uv run scripts/reset_development.py --mode native
```

An interactive run asks for the exact database name; `--yes` skips that prompt and no
target validation. Native mode refuses a non-loopback host unless `--allow-remote-reset`,
and other database sessions unless `--force-disconnect`. A Docker reset leaves the API,
MCP, readers and writers stopped: start one writer by itself so that it creates the
baseline schema.

The Docker reset deletes three volumes by their Compose keys (`postgres_data`,
`dlightrag_data`, `dlightrag_agent_workspaces`, the last being
`<project>-agentspaces` in Docker) after force-removing the Run sandboxes and egress
sidecars that mount them. It keeps every other volume of the project,
`dlightrag_owner_skills` among them. Do not run `docker compose down -v` on a
deployment whose volumes you want to keep: it deletes them all.


Rebuilding the PostgreSQL image does not change an existing data volume, because
`postgres/init.sql` creates the extensions only in a new one. A moved `pg_textsearch` or
`pgvector` pin is applied by the writer at its next start
([Updating An Installed Extension](#updating-an-installed-extension)); after a moved
`pg_jieba` pin, run the Docker reset.

`scripts/reset_workspace.py` is different: it resets authorized Corpus Workspaces through
Reset Runs of an application it starts itself.

## Backup And Moving To Another Machine

Git carries the code, the documentation and `config.yaml`. What the Docker Compose
deployment learns while it runs is outside git, and `make backup` and `make restore`
carry it:

| What | Where it lives | In a backup |
|---|---|---|
| Code, docs, `config.yaml`, `docker-compose.yml` | git | no: clone the repository |
| Secrets (`.env`) | the checkout, ignored by git | **no**: move it by hand |
| Database: conversations, accounts, Runs, the corpus's graph, vectors and status | volume `postgres_data` (`dlightrag_postgres_data`) | `postgres_data.dump` (`pg_dump`, custom format) |
| Working directory: corpus files, Web state, and the key ring `connection-keyring.json` | volume `dlightrag_data` | `dlightrag_data.tar.gz` |
| Agent workspaces | volume `dlightrag_agent_workspaces` (`dlightrag-agentspaces`) | `dlightrag_agent_workspaces.tar.gz` |
| Owner Skills | volume `dlightrag_owner_skills` (`dlightrag-owner-skills`) | `dlightrag_owner_skills.tar.gz` |
| Global Skills | host directory `~/.dlightrag/skills` (`COMPOSE_GLOBAL_SKILLS_DIR`) | no: copy it by hand if you use it |
| Images, the ClickStack telemetry stack | Docker | no: built again; telemetry starts empty |


The key ring seals every Model Connection key, Personal Connection Grant, Agent Account
password and the Web Push key pair and subscriptions
([Model Connections](security.md#model-connections), [Web Push](security.md#web-push-notices)).
It is kept out of the database, so database backups hold nothing that opens them.
`make backup` writes it (in the working-directory tarball) beside the database dump: keep
a backup folder as secret as `.env`, or take `connection-keyring.json` out of the tarball
and store it apart from the dump.

A database restored **without** the ring keeps its Connections but cannot open them:
every one reads `sealed_unreadable` (`/health` says `models: sealed_unreadable`) and Runs
that need a model defer until an administrator enters the keys again, in Settings or with
`dlightrag-models apply`. Web Push sends nothing until
`dlightrag-notices rotate-push-key` replaces its key pair ([Web Push](#web-push)).
Restore the ring from the same backup as the database, or use the ring file of any
machine that serves it.

### Taking A Backup

```bash
make backup
```

It reads the running stack and never rebuilds, restarts or stops a container. It writes
`~/dlightrag-backups/<UTC date and time>/` (for example `2026-11-28T0852Z`), readable
only by you, with each file above and a `manifest.txt` of SHA-256 sums and sizes. The
folder appears only when every file is written. The database dump is one consistent
snapshot; each volume is read on its own, and a file a Run changes while `tar` reads it
is reported, so take the backup while no Run is going for a clean cut.

| Variable | Effect |
|---|---|
| `BACKUP_ROOT` | the parent folder |
| `BACKUP_KEEP=N` | keep the newest N backups and delete older ones; by default all are kept |
| `BACKUP_EXCLUDE_KEYRING=1` | leave the key ring out of the working-directory tarball, and say so in the manifest |

Nothing schedules a backup.

### Backup To An External Disk

```bash
make backup-disk BACKUP_DISK_VOLUME_NAME="My Disk"
```

`scripts/backup-to-disk.sh` checks that `diskutil` reports the volume mounted at its
mount point under the name given, that the target folder is inside that volume, and that
there is at least `BACKUP_DISK_MIN_FREE_GB` free. It then runs `scripts/backup.sh` with
`BACKUP_ROOT` set to `<disk>/DlightRAGBackup`, `BACKUP_KEEP` set to `BACKUP_DISK_KEEP`
and `BACKUP_EXCLUDE_KEYRING=1`. The running stack is needed, so Docker Desktop must be
running. The log is `<target folder>/backup.log`. Outside the target folder the script
removes only its own lock; inside it, only the backups `BACKUP_KEEP` retires and the
unfinished folder of an interrupted backup.

**The backup on the disk has no key ring**, because an external disk is carried about and
is usually not encrypted; `manifest.txt` says so. `make restore` restores it like any
other and ends by saying what is missing: the Connections read `sealed_unreadable` until
an administrator enters the keys again, or the ring file from a `make backup` folder is
put back into the working directory. `BACKUP_DISK_WITH_KEYRING=1` includes the ring, for
a disk you keep as safe as `.env`.

A volume tarball can pass 4 GB, which FAT32 cannot store; APFS, Mac OS Extended and
exFAT can.

#### The agent on a Mac

The agent is a LaunchAgent with `StartOnMount`: launchd starts `backup-to-disk.sh --auto`
each time any volume mounts, and nothing is scheduled.

| The disk | Last success | Result |
|---|---|---|
| mounted | `BACKUP_DISK_EVERY_DAYS` (7) or more days ago, or none yet | back up |
| mounted | less than that | exit quietly: no log, no notification |
| not connected, or another volume | more than `BACKUP_DISK_OVERDUE_DAYS` (10) days ago | one notification a day: "DlightRAG backup is overdue - connect the disk" |
| not connected, or another volume | newer, or none yet | exit quietly |

A backup that fails posts one notification a day that names the log, and is tried again
at the next mount. The time of the last success is kept in `state` both on the disk and
in `~/Library/Application Support/DlightRAGBackup/` (the newer counts), so the overdue
check works while the disk is away. A disk that stays connected starts nothing by itself
until the next mount. `make backup-disk` ignores the interval.

Install it from the main checkout (a linked worktree is refused), with the disk's volume
name as Finder shows it:

```bash
scripts/macos/install-backup-agent.sh "My Disk"
```

It copies `scripts/backup-to-disk.sh` to `~/Library/Application Support/DlightRAGBackup/`
(launchd runs that copy, which reads `scripts/backup.sh` from the checkout), builds and
ad-hoc signs the launcher `backup-launcher` beside it, and writes and loads
`~/Library/LaunchAgents/io.dlightrag.backup-to-disk.plist`. Run it again after the
scripts change or the checkout moves. A `COMPOSE_PROJECT_NAME` set at that time is passed
to the backup.

**One authorization by hand is required.** macOS blocks the agent from writing to a
removable volume until the launcher is allowed: System Settings › Privacy & Security ›
Full Disk Access, click +, press Cmd-Shift-G, enter
`~/Library/Application Support/DlightRAGBackup/`, choose `backup-launcher`, and switch
it on. The grant covers this one program and what it starts, not `/bin/bash`. The
installer rebuilds the launcher only when `scripts/macos/backup-launcher.swift` changed,
and says so; a rebuilt launcher needs the grant again. Without the grant the backup fails
with "Operation not permitted".

To run the agent once with the disk connected (it backs up if one is due), and to see the
last success and the logs:

```bash
launchctl kickstart "gui/$(id -u)/io.dlightrag.backup-to-disk"
cat ~/Library/Application\ Support/DlightRAGBackup/state          # epoch= and time= are the last success
tail ~/Library/Application\ Support/DlightRAGBackup/auto.log      # the notifications posted
tail ~/Library/Application\ Support/DlightRAGBackup/launchd.log   # what launchd captured from the script
tail "/Volumes/My Disk/DlightRAGBackup/backup.log"                # the backups' own log
```

To uninstall (the backups on the disk stay; also remove the launcher from Full Disk Access):

```bash
launchctl bootout "gui/$(id -u)/io.dlightrag.backup-to-disk"
rm ~/Library/LaunchAgents/io.dlightrag.backup-to-disk.plist
rm -r ~/Library/Application\ Support/DlightRAGBackup     # the launcher, the script copy, the state and the logs
```

The agent is macOS only. Elsewhere run `make backup-disk` by hand with the disk mounted,
and set `BACKUP_DISK_MOUNT` if it is not `/Volumes/<volume name>`.

| Variable | Default | Meaning |
|---|---|---|
| `BACKUP_DISK_VOLUME_NAME` | none: required | the disk's volume name; the agent's plist carries it |
| `BACKUP_DISK_MOUNT` | `/Volumes/<volume name>` | where the disk mounts |
| `BACKUP_DISK_DIR` | `<mount>/DlightRAGBackup` | the target folder; must be inside the mount |
| `BACKUP_DISK_EVERY_DAYS` | `7` | the agent backs up once the last success is this old |
| `BACKUP_DISK_OVERDUE_DAYS` | `10` | the overdue notification starts after this many days |
| `BACKUP_DISK_KEEP` | `2` | backups kept on the disk (at least 1) |
| `BACKUP_DISK_MIN_FREE_GB` | `20` | refuse when the volume has less free space; set it above the size of one backup |
| `BACKUP_DISK_WITH_KEYRING` | `0` | `1` puts the key ring into the backup |
| `BACKUP_DISK_STATE_DIR` | `~/Library/Application Support/DlightRAGBackup` | this machine's state, lock and logs |
| `BACKUP_DISK_CHECKOUT` | the checkout the script is in | the checkout whose `scripts/backup.sh` runs; the agent's plist carries it |
| `BACKUP_DISK_NOTIFY_CMD` | a macOS notification | an executable that takes the message, for tests |

### Moving To Another Machine

1. On the old machine: `make backup`.
2. Copy the backup folder to the new machine (an external disk, or `scp -r`). Move `.env`
   on its own, through a password manager or an encrypted transfer. A backup from
   [`make backup-disk`](#backup-to-an-external-disk) has no key ring: bring
   `connection-keyring.json` from a `make backup` folder, or enter the keys again after
   the restore.
3. On the new machine install Docker Desktop and clone the repository into a folder named
   `DlightRAG`. Compose derives the project name, and with it most volume names, from
   the folder name; with another folder name set `COMPOSE_PROJECT_NAME=dlightrag` for
   `make restore` and for every `docker compose` command.
4. Put `.env` in the checkout's root, then `docker compose build`.
5. Before the first `docker compose up`: `make restore BACKUP=/path/to/2026-11-28T0852Z`.
6. `docker compose up -d`, and check the Web.
7. Once the new machine works, stop the old one (`docker compose stop`): two stacks
   running at once would both fire the Schedules.

`make restore` checks every file against the manifest and stops at the first mismatch. It
refuses a volume that a running container uses, and one that already holds data unless
`FORCE=1`, which empties it first; it names every refusal before changing anything. It
creates the volumes with Compose's labels, and restores the database through a temporary
PostgreSQL container that initializes the volume with the user, password and database from
`.env`.

To test a backup, restore it under a throwaway project name (no underscore; `make restore`
refuses one), then remove those volumes by name. Every volume is named from the project,
so a throwaway project never reaches the live stack's volumes.

```bash
COMPOSE_PROJECT_NAME=dlightrag-restoretest make restore BACKUP=$HOME/dlightrag-backups/2026-11-28T0852Z
docker volume ls -q | grep '^dlightrag-restoretest[_-]' | xargs docker volume rm
```

## RunRuntime And Durable Query And Corpus Mutation Runs

- Start a writer before readers: the writer creates the schema and readers only validate
  it. Workers sharing a database must run the same
  `answer.agent.execution_environment`, Answer policy, `answer.agent.connections` policy
  and `answer.agent.browser` endpoints (the pool's leases are shared), use the same
  sandbox service (`answer.agent.sandbox.url`) and mount the volumes it mounts into
  sandboxes. The Model Bindings are one publication in PostgreSQL that every process
  follows ([Model Configuration](#model-configuration)).
- Shared mounts, capacity, and recovery after a crash or shutdown are in
  [Workers And Scaling](run-runtime.md#workers-and-scaling). Monitor `dlightrag_runs`,
  `dlightrag_run_events`, `dlightrag_blobs` and `dlightrag_blob_chunks` beside the
  [admission limits](run-runtime.md#admission-limits).
- Route traffic with `GET /ready`; use `GET /health` for liveness and degradation
  ([Interfaces](interfaces.md#health-and-errors)). A corpus or provider outage does not
  remove readiness: acceptance continues up to the lane's limit and accepted Runs defer.
  A default workspace that cannot be built because corpus storage, the model provider
  (its image embedding probe) or the parser is briefly unavailable starts the process with
  that component degraded; any other failure refuses to start.
- A database of an earlier schema revision is refused by the writer and every reader
  before any DDL runs, naming what is missing or left over. Use the
  [full development reset](#full-development-reset), or for a deployment that keeps its
  data the statements in [PostgreSQL](postgresql.md#dlightrag-schema-migrations).
- A process whose Run cancellation listener is not ready within 30 seconds of startup
  (LISTEN or the first cancel-pending rescan keeps failing) reports not ready with
  `cancellation_listener` degraded, claims no Run, and becomes ready without a restart once
  the listener works.

`make validate-runtime` runs the RunRuntime failure matrix (`runtime-faults`, needs a
reachable PostgreSQL), the PostgreSQL convergence gate (`runtime-pg`) and the
[load campaign](run-runtime.md#load-evidence), with fake models and no external parser.

Retention needs no cron ([RunRuntime](run-runtime.md#retention)).

`dlightrag-workspace-audit` reports, without deleting, what the hourly orphan sweep
judges: Run roots whose Run row is gone, Session head trees whose Session row is gone
(whatever their age; the sweep waits a week), and Corpus Run stages past their one-day
grace whose Run row is gone. Where the database holds no row of a kind beside trees on the
volume, it says the two may not belong together, which the sweep checks before removing
anything. `--root` audits an Agentspace path an earlier configuration left behind and
`--sample` bounds each listing. With execution `disabled` and no root named, only Corpus
Run stages are read.

## Updating Dependencies

Dependabot opens weekly pull requests for the frontend's npm tree, the chart renderer's and
GitHub Actions. Every other version is a deliberate upgrade: change the source of truth,
then run the gate that compares the copies. A root-level component outside the Python lock
needs such a gate
([ADR 0008](adr/0008-lightrag-owned-corpus-storage-composition.md) §5).

| Plane | Source of truth | How to move it | Gate |
|---|---|---|---|
| Python: the root distribution and the three workspace packages | `pyproject.toml` pins plus `uv.lock` | `uv lock --upgrade`, or `--upgrade-package <name>`; then `make sync-dev` | `make platform-check`, `make ci` |
| Frontend npm | `frontend/package.json` and its lock | the Dependabot pull request, or `npm --prefix frontend update` | `make frontend-ci`, `make frontend-audit` |
| Chart renderer npm | `chart-render/package.json` and its lock | the Dependabot pull request, or `npm --prefix chart-render install echarts@latest` | `make chart-render-test` |
| Agent Browser | one Playwright version: `playwright==` in `pyproject.toml`, `ARG PLAYWRIGHT_VERSION` in `agent-browser/browser/Dockerfile`, the server's `package.json`, and the `dlightrag-agent-browser:<version>` image tag in `docker-compose.yml`; `uv.lock` and `package-lock.json` are generated | change all four, rebuild the pool image and restart the pool with the application (a server refuses a client of another major or minor version with HTTP 428) | `make platform-check` |
| Agent sandbox service | one OpenSandbox release: the `opensandbox==` pin in `pyproject.toml` and the `opensandbox/server`, `execd` and `egress` image tags (`release-<version>`) in `docker-compose.yml` | change them together, `uv lock --upgrade-package opensandbox`, `docker compose up -d opensandbox` | `make platform-check` |
| Base images and toolchains | `Dockerfile` (`python:`, `node:`, `rust:`, `UV_VERSION`, `RESVG_VERSION`, `RIPGREP_VERSION`, `FD_VERSION` with per-architecture SHA-256 digests), `postgres/Dockerfile` (the `postgres:` tag and three extension `ARG`s; a new major is [a data migration](#upgrading-postgresql)), the image tags in `packages/observability/compose.yaml` | edit and rebuild; a moved `pgvector` or `pg_textsearch` is then [updated in each database](#updating-an-installed-extension) | `make ci-full` for PostgreSQL, `make hyperdx-up` for the stack |
| MinerU sidecar | the pinned LightRAG client decides the range; `.env.mineru` overrides either end | `make mineru-install`, then `make mineru-service-start` | `curl http://127.0.0.1:8210/health` |

A release is separate ([Release Distribution](#release-distribution)).

### Updating An Installed Extension

A rebuilt `dlightrag-postgres` image replaces only the shared libraries, and
`CREATE EXTENSION IF NOT EXISTS` never updates an installed extension. At startup the
writer therefore runs `ALTER EXTENSION <name> UPDATE` for `pg_textsearch` and `pgvector`
when the installed version is lower than the one the server carries. Profile Memory's setup
does the same for `pg_textsearch` in its own database; a database that only Profile
Memory's own stack uses takes the `pgvector` statement by hand. The new library reads the
old objects, neither update needs a `REINDEX`, and neither has a way back except the backup
taken before.

`ALTER EXTENSION` for `pg_textsearch` needs it in `shared_preload_libraries`. A release
whose notes say the index format changed also needs `dlightrag-rebuild-bm25`
([Workspace BM25 Rebuild](#workspace-bm25-rebuild)).

A refused update (a role that does not own the extension) is logged once as
`PostgreSQL extension <name> stays at X while the server carries Y` and startup goes on.
Run it as the extension's owner in each database that has it:

```sql
SELECT name, installed_version, default_version FROM pg_available_extensions WHERE name IN ('pg_textsearch', 'vector');
ALTER EXTENSION pg_textsearch UPDATE;
ALTER EXTENSION vector UPDATE;
```

### Upgrading PostgreSQL

A new PostgreSQL major is a data migration: the data directory is tied to the major that
wrote it, at `/var/lib/postgresql/<major>/docker` in the `postgres_data` volume, so the new
image starts an empty cluster beside the old one. Move the data by dump and restore, not
`pg_upgrade`: the image carries one major's binaries, and a restore rebuilds every index
under the new extension libraries and glibc collation.

1. Stop every client, after any long job in the API container has finished (never kill one;
   `docker top dlightrag-dlightrag-api-1 -eo pid,etime,args` lists them):

   ```bash
   docker compose stop dlightrag-api dlightrag-mcp dlightrag-reader
   ```

2. Dump the whole cluster (every database and role, with password hashes) from the old
   server, still running, into a file only you can read:

   ```bash
   (umask 077 && mkdir -p ~/dlightrag-backups && docker compose exec -T postgres \
     sh -c 'pg_dumpall -U "$POSTGRES_USER"' \
     > ~/dlightrag-backups/postgres-dumpall-$(date -u +%Y%m%dT%H%M%SZ).sql)
   ```

3. Check out the change that moves `postgres/Dockerfile`, `REQUIRED_POSTGRES_MAJOR` and the
   `dlightrag-postgres:pg<major>` tag, then start the new server. It creates an empty
   cluster with the `.env` user, password and database and runs `init.sql`. `.env` must
   still hold the old database's password: the dump restores the old password hash.

   ```bash
   docker compose build postgres
   docker compose up -d --no-deps postgres
   ```

4. Restore. The only expected error is that the bootstrap role already exists:

   ```bash
   docker compose exec -T postgres sh -c 'psql -U "$POSTGRES_USER" -d postgres -c "DROP DATABASE \"$POSTGRES_DB\" WITH (FORCE)"'
   docker compose exec -T postgres sh -c 'psql -U "$POSTGRES_USER" -d postgres -q' < ~/dlightrag-backups/postgres-dumpall-<stamp>.sql
   docker compose exec -T postgres sh -c 'vacuumdb -U "$POSTGRES_USER" --all --analyze-in-stages'
   ```

   The restore builds every BM25 index under the new `pg_textsearch` and `pg_jieba`, and no
   table stores a `tsvector`, so `dlightrag-rebuild-bm25` is not needed.

5. Compare `SELECT version()`, the versions in `pg_extension` and row counts of the main
   tables with the old server, then `docker compose up -d` and `make backup`.

6. To roll back, check out the previous commit and `docker compose up -d --build`. Once the
   new server has proved itself, delete the old cluster:

   ```bash
   docker compose exec postgres rm -rf /var/lib/postgresql/<old major>
   ```

The memory package's stack (`packages/memory/compose.yaml`, volume `memory_pg_data`) moves
the same way, with `-f packages/memory/compose.yaml` on every command.

## Release Distribution

DlightRAG ships as a repository: a deployment clones it and runs Compose or a native
process, or adds the clone as an editable path dependency. No workflow publishes a package
or an image; Compose and CI build `dlightrag-postgres:pg19` from `postgres/`, and `v*`
tags only mark releases on GitHub.

```bash
make release VERSION=2.2.0                        # writes, re-locks, and checks the contract
make release VERSION=2.2.0 ARGS=--dry-run         # say what would be written
make release VERSION=2.3.0 ARGS="--commit --tag"
make release VERSION=0.1.0 ARGS=--allow-downgrade # a deliberate reset
```

The version lives in four manifests — `pyproject.toml` (with the
`dlightrag-memory==` and `dlightrag-observability==` pins),
`packages/memory/pyproject.toml`, `packages/mineru/pyproject.toml`, and
`packages/observability/pyproject.toml`.
Everything else derives it: each workspace runtime reads its installed distribution,
the frontend names no version, and `uv.lock` follows the pins. A release stages those
four files and the lock and nothing else, so work in progress stays uncommitted; a
version reset is allowed only when it says so.

The `# DlightRAG 2.0 canonical configuration` line in `config.yaml` names the config
schema, not the product version, and no release rewrites it. Tagging and the GitHub Release
are manual: the tag is `v<version>` on main (`ARGS=--tag` makes it).

`make release-check` holds the version contract. `make platform-check` holds the pins and
configuration every deployment depends on (the Playwright and OpenSandbox pins, the parser
defaults [Configuration](configuration.md#parser-sidecars) documents, the canonical Agent
defaults in `config.yaml`), and `make ci` runs it on every push. `make workspace-wheels`
checks that the built wheels install; it distributes nothing.

## Agent Chart Rendering

The built-in [`charts`](../src/dlightrag/engine/agent/builtin_skills/charts/SKILL.md)
Skill pipes an Apache ECharts option to `echarts-render`, which writes a PNG (ECharts draws
SVG with the image's `node`, `resvg` rasterizes it with Noto Sans SC); `--svg` adds a
vector file and `--html` a self-contained interactive page. `html-report`
(the built-in `interactive-html` Skill holds its fragment contract and examples) turns an
HTML fragment with one JSON block per chart into one self-contained report that needs no
network. Its build refuses what the Artifact sandbox refuses (remote URLs, frames, forms,
`localStorage`, `fetch`), warns about a chart without title, unit and source, too many
series and boilerplate, and `--preview DIR` draws every chart at 360 and 900 px, again at one
non-default state of each slicer, for the author to check. Each report carries its fragment, which
`html-report source report.html src.html` writes back byte for byte
([ADR 0038](adr/0038-an-interactive-report-is-built-by-a-toolkit.md)). Both commands run in
the Agent's sandbox. Without `resvg` and the fonts, `html-report` still builds and
`echarts-render` stops.

Both commands load the same `palette.json` and `theme.js`, in the product's Mineral
palette; an option picks `"palette": "highlight"`, `"sequential"` or `"diverging"`, and
colours an author writes win. The default categorical palette has eight colours, of which
the first six stay distinguishable under colour-vision deficiency, so the build warns above
six series. `tests/unit/test_chart_palette.py` pins these properties.

The image adds, under `/usr/local`:

| Path | Content |
|---|---|
| `bin/echarts-render`, `bin/html-report` | Symlinks to `lib/echarts-render/echarts_render.py` and `html_report.py` |
| `lib/echarts-render/` | The toolkit from `chart-render/`: the two commands, `ssr.cjs`, the shared `theme.js`, `theme.json` and `palette.json`, the report runtime in `report/` (`core.js`, `runtime.js`, `report.css` and `preview.cjs`), `echarts.min.js`, and the ECharts and zrender licenses |
| `bin/resvg` | The upstream resvg CLI, built from its crates.io release; the licenses of resvg and of every crate its locked build used are in `share/doc/resvg/`, one directory per crate |
| `share/fonts/dlightrag/` | The font set: Noto Sans SC, JP and KR Regular and Bold for those scripts, Source Sans 3 Regular, Bold, Italic and Bold-Italic for Latin, and both OFL-1.1 licenses |

The fonts cover Latin (Source Sans 3 carries what the CJK faces lack), Chinese, Japanese
and Korean, and not emoji, Arabic, Hebrew, Thai or Devanagari; `echarts-render` names the
characters no font has. `resvg` gives one text element one family, so use one script per
chart text field.

The pins to bump are `RESVG_VERSION` and the `rust:` builder tag in the `Dockerfile` (the
tag must meet the crate's minimum Rust version; add the resvg archive's `sha256` in
`scripts/install-chart-tools.sh`), `echarts` in `chart-render/package.json` (then
`npm install --package-lock-only` there), and `NOTO_CJK` and `SOURCE_SANS` with their twelve
`sha256` checksums (`scripts/install-fonts.sh` reads them from the `Dockerfile`).

After a bump, build the image: its smoke tests run as `app` and fail the build on a missing
node, ECharts, `resvg`, font or runtime file, or a glyph a language needs; CI builds no
image. Then render a bar, a horizontal bar with long Chinese category names and a line
chart, build the three examples and look at the PNGs. `resvg` exits 0 after dropping text
it cannot match to a font, so `echarts-render` treats its `No match for` warning as a
failure.

CI runs the toolkit's tests without the image: `make chart-render-install` installs ECharts,
and on Linux x86_64 `scripts/install-chart-tools.sh` installs `resvg` and the fonts at the
`Dockerfile`'s pins (CI points `FONTS_DIR` at them). On a development machine without them the PNG tests skip; under `CI`
they fail. `make fonts` installs the font set alone on any platform into
`.chart-tools/fonts/dlightrag` and prints the export line, which a native process needs to
embed CJK text in a PDF (`fpdf2`'s built-in fonts are Latin-1).

## Parser Services

The parser block is configured under [Parser Sidecars](configuration.md#parser-sidecars).
The host-side MinerU manager (installer, launcher, service units) is the
[`dlightrag-mineru`](../packages/mineru/README.md) package; copy its template once with
`cp packages/mineru/.env.example .env.mineru`.

```bash
make mineru-install
make mineru-service-install
make mineru-service-status
make mineru-service-logs
make mineru-service-stop
```

`make mineru-api` runs it in the foreground where a background user service is unavailable
(containers, Linux without systemd); the tool runs on macOS, Linux and WSL2. MinerU title
correction is best-effort: each provider attempt is bounded by
`MINERU_TITLE_AIDED_ATTEMPT_TIMEOUT_SECONDS` (default 60) and stops after
`MINERU_TITLE_AIDED_MAX_ATTEMPTS` (default 2), then parsing continues without corrected
title levels. Set overrides in `.env.mineru` and restart. `make mineru-title-aided` stores
in `~/mineru.json` the request fields that turn reasoning off at the title model's endpoint;
re-run it after changing the endpoint or model.

Optional Compose Docling CPU:

```bash
docker compose --profile docling up -d
```

Point the [`docling` block](configuration.md#docling) at it. It publishes only
`127.0.0.1:5001`; do not run it beside a host Docling service on the same port.
Independently managed Docling endpoints are also supported.

When the parser is unreachable (its host name does not resolve, the connection is refused,
reset or dropped, a timeout expires, or it answers HTTP 408, 425, 429, 500, 502, 503, 504,
520-524 or 529), the document records `Document parser is temporarily unavailable` and the
client error is logged as a warning. Only the status and the kind of transport failure
decide this, never error text. Every other failure keeps LightRAG's message: a 4xx
rejection, a failed conversion, an exhausted polling budget or download deadline, an
oversized or malformed result bundle, and a misconfigured endpoint (a certificate that
fails verification, or https to a plain-HTTP service).

- **A document failure** leaves the document failed; retry it as
  [below](#product-document-finalization-and-failed-ingestion-cleanup) once fixed.
- **A parser outage** defers the Corpus Mutation. The Run first settles every document it
  attempted and publishes each ready one, then defers with backoff, and `GET /health`
  reports `parser` degraded. On resume, ready documents stay and every other document is
  retried, including one that failed for its own reason. A retry Run does the same. The
  eleventh deferral fails the Run as `dependency_unavailable`, which also bounds a document
  that crashes the parser every time.

## Agent Sandbox Service

Every Agent process (`bash`, Skill scripts, the search tools' `rg` and `fd`) and a
Schedule's check command run in a sandbox that an OpenSandbox server creates, one per Run,
from the application's image
([ADR 0122](adr/0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)).
The Compose stack runs that server as `opensandbox`, configured inline in
`docker-compose.yml`, and binds its address into `dlightrag-api`, `dlightrag-mcp` and
`dlightrag-reader` ([fields](configuration.md#agent); what a sandbox sees and reaches is in
[Security](security.md#answer-resources-and-execution)). With
`answer.agent.execution_environment: disabled` there are no sandboxes and no path or `bash`
tools.

- **API key.** Set `DLIGHTRAG_ANSWER__AGENT__SANDBOX__API_KEY` in `.env`
  (`openssl rand -hex 32`); the application and the service both use it, Compose refuses to
  start without it, and it does not belong in `config.yaml`.
- **The Docker socket.** The service holds `/var/run/docker.sock`, which makes it root on
  the host. Its port is published on `127.0.0.1:8090`. Each sandbox's `execd` is published
  on one host address: loopback, right on Docker Desktop. On Linux set
  `OPENSANDBOX_PUBLISH_HOST` in `.env` to the docker0 gateway
  (`docker network inspect bridge -f '{{(index .IPAM.Config 0).Gateway}}'`)
  ([the trade-off](security.md#answer-resources-and-execution)).
- **The image.** Sandboxes are created from `dlightrag:local`, so `docker compose build`
  is the only build step: the image has `rg`, `fd`, `uv`, `curl` and the application's
  interpreter, packages and chart commands. The venv is read-only and has no `pip`; a Run installs a
  library with `uv` into its workspace, which needs egress to the package index
  ([Egress](#egress)). A source checkout needs `rg` and `fd` on `PATH` for the `grep` and
  `find` tool tests: `scripts/install-search-tools.sh` on Linux, `brew install ripgrep fd`
  elsewhere. Those tests skip without them locally and fail under `CI`.
- **Health.** `docker compose ps` shows the service healthy when its `/health` answers. The
  application does not probe it: `GET /health` reports `agent_sandbox` degraded while a Run
  is deferred on it, and `agent_shell_confinement` (`opensandbox:docker`)
  ([what it reports](interfaces.md#health-and-errors)). With the service down a Run's first
  process defers the Run, and the eleventh outage fails it as `dependency_unavailable`.
- **Cleanup.** `docker ps --filter label=opensandbox.io/id` lists sandboxes. The executor
  kills a Run's sandbox when the Run settles, a sweep kills those whose Run holds no live
  lease, and `answer.agent.sandbox.ttl_seconds` ends one with no process running or called
  for that long.
- **A Schedule's check** runs in a sandbox marked `holder: check`, ended by the check itself
  or by the TTL; the sweep leaves it alone. Each runs at most
  `schedules.check_timeout_seconds`, and one Schedule may use
  `schedules.max_check_minutes_per_day` ([fields](configuration.md#schedules)). A check the
  service cannot serve is skipped and made again at the next slot.
- **Hardening.** Each process logs once, for the first sandbox it opens, which in-sandbox
  layers hold: a warning `Sandbox hardening is not what the image asks for …` when an
  expected one does not ([layers](security.md#answer-resources-and-execution)).
- **Resources.** A sandbox is limited to `sandbox.cpu`, `sandbox.memory` and 4096 processes.
  The Docker runtime sets no swap limit (Docker lets a sandbox swap as much again as its
  memory limit) and accepts but does not enforce a disk quota; the Agentspace quota is the
  application's own check.

### Volume Names

A sandbox mounts subdirectories of the application's volumes, and the service accepts only
lowercase letters, digits and hyphens in a volume name, so these are named
`<project>-<suffix>` (`COMPOSE_PROJECT_NAME`, or the checkout's directory name). A project
name with an underscore or uppercase letter is refused at application start. Compose passes
each mounted name as `DLIGHTRAG_ANSWER__AGENT__SANDBOX__STORAGE__<NAME>_VOLUME`
(`…__AGENTSPACES_VOLUME`). The owner Skills volume is named the same way but no sandbox
mounts it: a Run's Skills are copied into its Agentspace. For the default project:

| Compose key | Docker name |
|---|---|
| `dlightrag_agent_workspaces` | `dlightrag-agentspaces` |
| `dlightrag_owner_skills` | `dlightrag-owner-skills` |

A deployment from before the sandbox service holds its data in volumes named
`<project>_<key>` (such as `dlightrag_dlightrag_agent_workspaces`). After `make backup`
and with the stack stopped, copy each into the new volume once:

```bash
docker run --rm -v OLD_NAME:/from -v NEW_NAME:/to alpine cp -a /from/. /to/
```

Keep the earlier volumes until the stack has run from the new ones and the Agentspaces and
Skills read correctly.

## SaaS Deployment

The SaaS shape serves many owners: the application, the sandbox service and every sandbox
run on Kubernetes, and each sandbox is a pod in a Kata VM with its own kernel
([ADR 0122](adr/0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)).
No code path differs from the single-operator stack; configuration does. The shape was run
in a nested VM on a Mac, not on production hardware.

| | Single operator (Compose) | SaaS (Kubernetes) |
|---|---|---|
| Access | `auth_mode: none`, ports on loopback | `auth_mode: jwt` ([Security](security.md#authentication-modes)) |
| Workers | one process per role | as many replicas as load needs, sharing PostgreSQL |
| Sandbox service | the `opensandbox` Compose service, Docker runtime | OpenSandbox's charts, Kubernetes runtime, `[secure_runtime]` Kata |
| What holds a sandbox | a container on the host's kernel | a Kata VM per sandbox |
| Agentspace storage | named volume, a `subPath` per Run epoch | `ReadWriteMany` PVC, a `subPath` per Run epoch |
| Egress | `open` profile over the non-public floor | `allowlist` profile, the floor, and an operator overlay in the egress image |
| `execd` access | a token the application makes for each sandbox | a token the server signs (`[execd] auth_signing_key_file`) |
| `GET /health` `agent_shell_confinement` | `opensandbox:docker` | `opensandbox:kubernetes+kata` |

The application's settings ([fields](configuration.md#agent)):

```yaml
access:
  auth_mode: jwt                     # with the issuer's keys; Security has the fields
answer:
  agent:
    execution_environment: sandbox
    sandbox:
      url: http://opensandbox-server.opensandbox-system.svc.cluster.local
      image: registry.example.com/dlightrag:1.2.3   # the application's own image and tag
      runtime: kubernetes
      secure_runtime: kata
      storage:
        backend: volume
        agentspaces_volume: agentspaces          # a PVC in the sandbox namespace
      egress_allow: [pypi.org, files.pythonhosted.org]
```

The sandbox API key is `DLIGHTRAG_ANSWER__AGENT__SANDBOX__API_KEY` from an orchestrator
Secret, and the application's processes drop `DLIGHTRAG_ACCESS__ALLOW_INSECURE_NO_AUTH`.

### Kata Nodes

Kata needs `/dev/kvm`: bare metal, or instances with nested virtualization. Install it with
the `kata-deploy` chart at a pinned version (4.4.0 was verified), enabling a shim the nodes'
architecture supports (`qemu` on arm64 and amd64, also `clh` on amd64) and naming an enabled
shim as the chart's default, without which the install job fails. The chart creates a
RuntimeClass per shim (`kata-qemu`). Each sandbox is a VM, so size nodes for Kata's
overhead on top of `answer.agent.sandbox.cpu` and `memory`.

### The Sandbox Service

Install OpenSandbox from a checkout of its `release-1.3.1` tag, following its
[Kubernetes guide](https://github.com/opensandbox-group/OpenSandbox/blob/release-1.3.1/docs/deployment/index.md):
the `base`, `controller` and `server` charts. The `ingress-gateway` chart, which upstream
calls required, is needed only by an application outside the cluster: one inside reaches
each sandbox's `execd` at its pod address with `[ingress] mode = "direct"`, the chart's
default. The server configuration (the chart's `configToml`) differs from Compose's in these
tables:

```toml
[server]
max_sandbox_timeout_seconds = 3600   # at least answer.agent.sandbox.ttl_seconds

[runtime]
type = "kubernetes"
execd_image = "opensandbox/execd:release-1.3.1"

[kubernetes]
namespace = "opensandbox"            # where sandbox pods run; not the application's namespace

[secure_runtime]
type = "kata"
k8s_runtime_class = "kata-qemu"

[egress]
image = "registry.example.com/dlightrag-egress:release-1.3.1"   # see Egress below
mode = "dns+nft"

[execd]
auth_signing_key_file = "/var/run/secrets/opensandbox/execd-signing/keys.json"
```

- **API key.** Give the server the application's key as `OPENSANDBOX_SERVER_API_KEY` from a
  Secret (`server.env`), not `api_key` in the TOML.
- **Kata.** The server refuses to start without the RuntimeClass. It refuses gVisor together
  with a network policy, and every sandbox has one.
- **`execd` tokens.** Put `{"active": "v1", "keys": {"v1": "<openssl rand -base64 32>"}}` in
  a Secret under `keys.json` and name it in `server.execdAuth.existingSecret`. The server
  signs each sandbox's token and hands the application the header; the application sends no
  token of its own. To rotate, add a key, make it active, and keep the old one for one TTL.
- **One replica.** The server runs as one replica; a Run that cannot reach it defers. A
  sandbox is a BatchSandbox object of the controller, not a process of the server.
- **The image.** Push the application's image where nodes pull from, name the tag the
  application runs, and pre-pull it on every node (about 3 GB): the server answers a create
  only once the pod runs, and the application waits 60 seconds. A later create defers the
  Run and its pod lives until the next sweep or its TTL. Measure create-to-first-command on
  production nodes before go-live: in the nested test VM a Kata cold start exceeded 60
  seconds.

### Storage

Agentspaces need a `ReadWriteMany` volume (NFS, CephFS or a cloud file service) that every
worker and sandbox mounts. A PVC belongs to one namespace, so the sandbox namespace has a
claim named `answer.agent.sandbox.storage.agentspaces_volume` and the application's
namespace its own claim on the same file system (with static provisioning, two
PersistentVolumes naming the same export). The application mounts it at
`answer.agent.workspace_root` (default `/home/app/.dlightrag/agent_workspaces`), and each
sandbox gets its Run's epoch directory by `subPath` at the same path.


A missing claim is a refusal, never an empty volume. The application creates every
`subPath` directory as uid 1000 before creating the sandbox, so the file system must let
uid 1000 create directories. Every worker must see the same operator-global and owner Skills
trees (`answer.agent.skills_root`, `answer.agent.owner_skills_root`); a sandbox gets a copy
of the Skills a Run activates in `skills/<name>/` of its Agentspace, so they need no
sandbox-side volume.

### Egress

- **The Run profile.** Set the `sandbox_egress`
  [Runtime Policy](interfaces.md#runtime-policies) to `allowlist`, and
  `answer.agent.sandbox.egress_allow` to the domains Skills need, apex and subdomain names
  each listed (`pypi.org` and `files.pythonhosted.org` for `uv` installs). Every other name
  answers NXDOMAIN and every other address is dropped. The non-public floor is in every
  policy.
- **The operator overlay.** Build the egress image from `opensandbox/egress:release-1.3.1`
  with two files in `/var/egress/rules/` and name it in `[egress] image`: `deny.always` (the
  cluster's Pod, Service and node ranges plus the non-public floor) and
  `reachable.ports.cap` (the TCP ports sandboxes may reach: `53`, `80`, `443`). The sidecar
  evaluates them ahead of every Run policy. A rule change is a new image and reaches new
  sandboxes only
  ([upstream guide](https://github.com/opensandbox-group/OpenSandbox/blob/release-1.3.1/docs/guides/network-security.md)).
- **Ingress to sandboxes.** A NetworkPolicy in the sandbox namespace admits only the
  application's and the sandbox service's namespaces, so no other pod reaches a sandbox's
  `execd` port. A pod that just started may be refused for a few seconds while the network
  plugin learns its address.

### Workers

Run as many replicas of each role as the load needs; they share PostgreSQL, configuration,
the sandbox service and the RWX claims
([RunRuntime](#runruntime-and-durable-query-and-corpus-mutation-runs)). Every worker's sweep
kills the `agent-run` sandboxes whose Run holds no live lease at the sandbox's epoch, so a
dead worker's sandboxes last no longer than the next sweep, with the TTL behind it.

### OpenSandbox 1.3.1

The server, `execd` and egress images and the `opensandbox` SDK move together
(`scripts/verify_release_contract.py`). Behaviour of this release an operator meets:

- invalid requests answer 400 `SANDBOX::INVALID_PARAMETER`; a sandbox that cannot be
  scheduled for its platform answers 400 `POD_PLATFORM_UNSCHEDULABLE` at once;
- a failed Kubernetes sandbox carries the pod's reason (`PodFailed`, `PodDisrupted`, a
  kubelet reason) in `status.reason`; the adapter reads only `status.state` (anything but
  `Running` or `Pending` is gone);
- a proxied request to an unreachable pod fails after 10 seconds with 502;
- the egress sidecar is default-deny when its policy file is empty or unreadable and
  refuses a policy body over 1 MiB with 400;
- on Docker, proxy and network-policy routes of a stopped or paused container answer 409
  `DOCKER::SANDBOX_NOT_RUNNING`, which the adapter reads as gone.

## Agent Browser Pool

The Agent Browser ([ADR 0032](adr/0032-the-agent-browser.md)) is a pool of Playwright
containers plus one Squid proxy. The Compose stack runs the members its `members=N`
declares, two by default (`agent-browser-1`, `agent-browser-2`), one headed member
(`agent-browser-headed`) and `agent-browser-egress`, and binds their addresses into
`dlightrag-api`, `dlightrag-mcp` and `dlightrag-reader`
([fields](configuration.md#agent-browser); the boundary is in
[Security](security.md#agent-browser-boundary)). No service waits for them: a render or a
first `navigate` with no browser up fails as `unreachable` and the Run goes on.

```bash
# From the repository root, so the seccomp profile path in docker-compose.yml resolves.
docker compose up -d --build $(docker compose config --services | grep '^agent-browser-')
docker compose ps
docker compose logs agent-browser-egress
```

- **Check.** `GET /health` is no check of the pool
  ([what it reports](interfaces.md#health-and-errors)). A member is healthy when
  `docker compose ps` says so (its check asks the run-server for `/json`). Which Run holds
  which member:
  `SELECT endpoint, run_id, updated_at FROM dlightrag_agent_browser_leases`; a row holds
  its member only while that Run's lease is live
  ([when](architecture.md#agent-browser)). A destination the proxy refuses is `TCP_DENIED`
  in its log.
- **Size.** A Run holds a member while it renders or has an Agent Page open, and for
  `idle_release_seconds` after the last ends. An Agent Page stays open until its Session
  ends, so the pool's size bounds how many Runs use a browser at once across all Query
  workers. With every member held, a render or first `navigate` waits `lease_wait_seconds`
  and fails as `busy`; add members when that is frequent. Each member is capped at
  `COMPOSE_AGENT_BROWSER_MEM_LIMIT` (default `2g`) and 1024 processes.
- **The headed member.** `agent-browser-headed` is the same image under a display server
  (Xvfb), a second run-server on port 3001, outside the `members=N` count. It is listed in
  both `endpoints` and `headed_endpoints` and is leased only to a Run whose agent asks for a
  headed browser (`navigate` with `headed`), to read a page that refuses a headless one, so
  it stays free while headless members are all held. A deployment whose members are all
  headed is refused at start; one with no `headed_endpoints` refuses the request as not
  configured.
- **Resizing.** Change `members=N` in `docker-compose.yml`, run
  `uv run python scripts/agent_browser_pool.py` (it writes the three `agent-browser-pool`
  blocks: a service per member on its own internal network, the networks
  `agent-browser-egress`, `dlightrag-api`, `dlightrag-mcp` and `dlightrag-reader`
  join, and the `endpoints` binding;
  [why members never share a network](security.md#agent-browser-boundary)), then
  `docker compose up -d --remove-orphans` with the deployment's `--profile` flags (a service
  whose profile is left out keeps its old endpoints).
  `tests/unit/test_compose_agent_browser_pool.py` fails when the blocks disagree with
  `members=N`.
- **Upgrading.** The `playwright` package and the pool image are one version
  ([Updating Dependencies](#updating-dependencies)).
- **Troubleshooting.** The application logs `Agent Browser connect failed` at ERROR with the
  endpoint and error type, never a page URL.
  - `unreachable`: the member is down, the endpoint misspelled, the application service is
    not on the member's network, or versions differ (HTTP 428). The lease store
    (PostgreSQL) can also be the unreachable one; the log then says
    `Agent Browser lease store failed`.
  - `busy`: every member is held. Wait for a Run to finish, or for a dead worker's lease to
    expire (about a minute).
  - A page that never loads: look for `TCP_DENIED` in the proxy log. Private destinations
    and ports other than 80 and 443 are refused by design.
  - `unreachable` for every healthy member, typically logged as `TargetClosedError`:
    Chromium exited as it launched, usually because its sandbox cannot start
    (`Chromium sandboxing failed`; the application logs only the type). The host restricts
    unprivileged user namespaces (Ubuntu 24.04:
    `kernel.apparmor_restrict_unprivileged_userns=1`) or the runtime ignores the seccomp
    profile. Relax the host (CI runs
    `sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0`), or set
    `answer.agent.browser.chromium_sandbox: false` and restart the processes that run Query
    workers; the container and its network are then the only isolation
    ([why](security.md#agent-browser-boundary)).
  - A member that refuses to start: the seccomp path did not resolve because Compose ran
    outside the repository root.
- **Development.** `tests/integration/test_agent_browser_pg.py` runs a real
  `playwright run-server` with Chromium, `tests/integration/test_agent_browser_tool.py`
  drives the `browser` tool without a database, and
  `tests/integration/test_agent_browser_tool_pg.py` runs a Run through settlement, Child
  Sessions and recovery. Install Chromium with `uv run playwright install chromium` (Linux:
  `--with-deps`, and lift the user namespace restriction if the host has it).

### Live browser preview

The Inspector's `Live browser` dock shows the page a Run is driving and offers to take the
driving seat ([knobs](configuration.md#agent-browser);
[socket protocol](interfaces.md#web); [who may watch and drive](security.md#per-surface-front-doors)).

- A turn whose Run is browsing shows a browser glyph with the page's host; that indicator
  opens the dock, and nothing opens it by itself.
- Who drives: `SELECT endpoint, run_id, control_state, control_changed_at FROM
  dlightrag_agent_browser_leases WHERE run_id = '...'`. While a person holds the seat the
  agent's `browser` calls are refused as `taken_over`. The seat ends
  `answer.agent.browser.live.control_idle_seconds` after the last click or key, at most
  `session_seconds` in all; closing the dock hands it back, hiding the tab does not.
- Frames are captured only while a reader is subscribed. A reader that cannot keep up is
  stepped down: JPEG quality 70 → 52 → 45, then frame rate 24 → 15 → 10, and back up after
  two clear windows. Each rung is logged once, as
  `Live browser session stepped down to 15 fps at quality 45`, and the dock says why.
- A session ends with its lease (cancel, closed browser or expired lease). A Run with no
  lease, an unreachable browser, a session past its cap or nothing attached is shown as such
  (the last one as the last stored screenshot).
- The socket is `WS /web/api/runs/{run_id}/browser/live/frames`. A reverse proxy in front of
  the API must pass `Upgrade` and `Connection` for `/web`, keep the read timeout above
  `session_seconds`, not buffer responses, and be trusted for `X-Forwarded-Proto` (the
  `Origin` is checked). A heartbeat every 30 seconds of silence keeps a proxy that closes
  idle sockets (Cloudflare: about 100 seconds) from cutting it.

## Product Document Finalization And Failed Ingestion Cleanup

A LightRAG `processed` status does not publish a Product Document; only a true finalization
marker makes it visible
([visibility](retrieval-answer.md#product-document-visibility-and-metadata-in-filtering);
[how mutations set it](run-runtime.md#corpus-mutations)). A failure in metadata or source
finalization, BM25 labeling, required source/sidecar work or enabled visual fusion leaves
the marker false while LightRAG says `processed`. Re-ingest the same retained source to
replay the idempotent finalizers; never set the marker by hand. Documents written directly
through LightRAG stay excluded.

A retry, or an ingest resuming an unfinished document, fails it at once when it cannot be
replayed: `the source file is no longer available`, `source metadata incomplete` or
`source metadata invalid`. The document stays hidden; restore its source and retry, or
delete it. An upload or local source keeps its copy in
`<working_dir>/corpus/<workspace>/__local_sources__`.

Failed documents are not retried automatically. Inspect:

```bash
curl 'http://127.0.0.1:8100/files/failed?workspace=personel'
```

Retry every failed document whose source is still available with the configured parser:

```bash
curl -X POST http://127.0.0.1:8100/runs/corpus/retry \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: retry-personel-failed-1' \
  -d '{"workspace":"personel","selector":"all_retryable"}'
```

Or delete by filename:

```bash
curl -X POST http://127.0.0.1:8100/runs/corpus/delete \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: delete-personel-failed-1' \
  -d '{"workspace":"personel","filenames":["failed.pdf"]}'
```

Deletion hides the document first ([Delete](run-runtime.md#delete)), then removes its
status, full document, metadata, chunks, vectors, graph entries, source file and
`.parsed`/`.mineru_raw`/`.docling_raw` directories.

### Repairing An Ambiguous Mutation

If a Run reports `phase=waiting_for_repair`, do not submit a replacement mutation and do not
rewrite the Run row. Read `repair_reason` and `repair_remedy`, repair or verify LightRAG's
state, then resume the same Run as a caller that holds its action's permission:

```bash
curl -X POST http://127.0.0.1:8100/runs/$RUN_ID/resume
```

If repair is inappropriate, submit a Corpus Reset or Workspace Delete naming the waiting Run
as `supersedes_run_id`
([RunRuntime](run-runtime.md#cancellation-repair-and-supersession)).

## Workspace BM25 Rebuild

`dlightrag-rebuild-bm25` creates the configured pg_textsearch indexes and refreshes
`dlightrag_bm25_language` for existing chunks. It parses nothing, calls no model and
changes no vector or source. Run it after enabling BM25 on an existing corpus or changing
BM25 profiles, `k1` or `b`:

```bash
# Stop every API, MCP, ingest, and reader process using the workspace.
uv run dlightrag-rebuild-bm25 --yes

# With an explicit environment file:
uv run dlightrag-rebuild-bm25 --env-file /absolute/path/to/.env --yes
```

The role must be `writer` and BM25 enabled. Restart services only after completion.
`--batch-size N` bounds the label transactions. With BM25 enabled, a successful `chunks` or
`all` vector rebuild runs this too.

Both rebuild commands address `deployment.workspace` by its canonical id
(`deployment.workspace_id`), so the label `My Space` rebuilds `my_space`. A label with no
canonical id (empty, or over 64 characters once normalized) is refused when configuration
loads.

## Offline Vector Storage Rebuild

`dlightrag-rebuild-vdb` rebuilds LightRAG vectors from existing graph and chunk rows with
the configured workspace, BM25 labels, visual alignment and the embedding of the published
Model Bindings (the head). It ingests nothing. A finished rebuild records the embedding as
each target's baseline, which publications of Model Bindings and LightRAG's start compare
with. Use it for missing or stale vectors, a failed `check`, or an embedding change the
vector schema supports; for ingestion failures retry the files instead.

| Target | Writes | Behavior |
|---|---:|---|
| `check` | no | Compare graph records with entity/relation vectors |
| `graph` | yes | Rebuild entity and relationship vectors |
| `chunks` | yes | Rebuild chunk vectors, labels, and fused visual alignment |
| `all` | yes | Run graph + chunks maintenance |

`graph`, `chunks` and `all` need `--yes` and every writer to the storage stopped, which an
advisory lock enforces. Each writer service (API, MCP) holds it shared while it runs; with
one up, or another rebuild running, the command prints `Nothing was rebuilt: …`, names what
to stop and exits non-zero. A service starting during a rebuild waits 30 seconds, then fails
its start: start it again afterwards. A writer whose lock connection is lost reconnects with
a delay growing to 30 seconds, and logs at error level while a rebuild holds the lock; it
does not stop. `check` takes no lock and reports how many writer sessions hold it.

### Native

```bash
uv run dlightrag-rebuild-vdb --target check
uv run dlightrag-rebuild-vdb --target all --yes

# With an explicit environment file:
uv run dlightrag-rebuild-vdb --env-file /absolute/path/to/.env --target check
uv run dlightrag-rebuild-vdb --env-file /absolute/path/to/.env --target all --yes
```

| Flag | Meaning |
|---|---|
| `--env-file PATH` | Load explicit environment file |
| `--batch-size N` | Source rows per rebuild batch |
| `--no-restore-sidecar-alignment` | Skip fused visual-vector restoration |
| `--embedding-model NAME` | Re-embed with another model, over the head's Connection only |
| `--embedding-dim N` | The dimension of that model, where it differs from the head's |

The last two flags need `--target all`. They swap model and dimension over the head's
Connection, keeping its other embedding options; a model served elsewhere cannot be reached
this way. Before writing, the command refuses a dimension Memory's vector column does not
have and embeds one probe string.

To change the embedding model, rebuild first and publish after (a publication that differs
from the corpus's recorded embedding is refused):

1. Stop the writers.
2. Run `--target all --yes --embedding-model NAME` once for **each** workspace; the closing
   message lists those still recorded under another embedding.
3. Publish Model Bindings with that embedding, then start the services.

A rebuild that stops before visual vectors are restored records no chunk baseline: run it
again. Memory keeps its rows; after a model change at the same dimension they leave its
dense leg until restated (exact and sparse recall still find them), and a dimension change
is refused. `--target check` opens no key.

### Docker Compose

```bash
# Check is read-only.
docker compose run --rm dlightrag-api dlightrag-rebuild-vdb --target check

# Stop writers (the rebuild is refused while they run), rebuild in the app image, restart.
docker compose stop dlightrag-api dlightrag-mcp
docker compose run --rm dlightrag-api dlightrag-rebuild-vdb --target all --yes
docker compose up -d dlightrag-api dlightrag-mcp
```

After `chunks`/`all`, DlightRAG refreshes BM25 labels and, with direct multimodal
embedding active, replaces drawing vectors with fused VLM-description and image vectors.
Skip alignment only for diagnosis or a text-only deployment. With alignment on, the command
first runs the service's image/fusion probe (when `startup_probe` is on); if that cannot
settle, because the provider fails transiently or `input_modality: multimodal` cannot be
honored, it prints `Nothing was rebuilt: …` and exits 1 with every vector untouched. A
failure after writing began also exits non-zero and may leave drawing vectors text-only:
rerun the same target.

Before a destructive production rebuild, back up PostgreSQL and use the service's own
`.env`, `config.yaml`, workspace and model.

## Model Configuration

`dlightrag-models apply FILE` sets a deployment's Connections and Model Bindings from a
[document](configuration.md#the-models-document) through the services Settings uses:
validation, a real call for each new Connection and wire, and audit (actor
`cli:models-apply`). Connections are matched by name, created or re-keyed, and the bindings
published over the head. Applying the same document and keys again changes nothing. It
prints a line per Connection and for the bindings, and exits non-zero on a refusal
(`refused at <step> (<where>): <reason>`); an inconsistent document changes nothing. A
write that still fails part-way prints the Connections already written, which stay. Keys
come from standard input only, so none lands in shell history or the process list:

```bash
(umask 077 && touch keys.json)   # then write {"DeepSeek": "sk-...", "Voyage": "pa-..."} into it
docker compose run --rm -T -v "$PWD/models.yaml:/tmp/models.yaml:ro" dlightrag-api \
  dlightrag-models apply /tmp/models.yaml < keys.json
rm keys.json
```

A publication that would change the embedding's model or dimension from what the data holds
is refused, naming each workspace, vector target and Memory's vector column
([Offline Vector Storage Rebuild](#offline-vector-storage-rebuild)). A workspace LightRAG
refuses to start for it shows as `models: embedding_mismatch`.

`dlightrag-models status`, on a writer or reader, prints one JSON object and exits 0; it
never opens the key ring or prints a key. The setup wizard uses it to decide whether to write
a seed:

```bash
docker compose run --rm --no-deps -T --entrypoint dlightrag-models dlightrag-api status
```

| Field | Meaning |
|---|---|
| `state` | `head`: the database has Model Bindings. `seed`: no head, and a first-start seed (`model-seed.yaml`) waits in the working directory. `none`: the database answers, with no head and no seed. `unknown`: the database does not answer and there is no seed, so a head may be there |
| `revision` | The head's revision, or `null` |
| `roles` | What each role calls, one line a role (`"default": "openai · model"`, `"embedding": "voyage · model (dim 1024)"`, `rerank` as its strategy or `off`, `web search` and `web extract` as their adapters or `off`): from the published document for `head`, from the seed for `seed`; `null` otherwise, and for a head this release cannot read |
| `seed_pending` | Whether a seed waits in the working directory |

`/health` reports `models`; it changes neither `status` nor readiness.

| `models` | Meaning and action |
|---|---|
| `ready` | with the head's `revision` |
| `unconfigured` | apply a document, or place a seed and restart a writer |
| `unreadable` | a stored head this release cannot parse: publish a new one |
| `seed_failed` | `failures` say where and at which step; the writer's log says why |
| `embedding_mismatch` | cleared when the workspace builds, is reset or is deleted |
| `sealed_unreadable` | the key ring cannot open a Connection of the head: restore the ring or enter the keys again ([Backup](#backup-and-moving-to-another-machine)) |

Administrators also get [Notices](domain-language.md#notices): `models.unavailable` while the
head is `unconfigured`, `unreadable` or `sealed_unreadable`, and `models.embedding_mismatch`
for a refused workspace, which a build of that workspace clears.

## Key Ring Rotation

The key ring is `<deployment.working_dir>/connection-keyring.json`, created by the first
writer ([format and consumers](personal-mcp-connections.md#secret-handling-and-key-ring)).

1. Add a fresh 32-byte base64url key under a new ID, keeping the old IDs:

   ```bash
   python3 -c 'import base64, os; print(base64.urlsafe_b64encode(os.urandom(32)).decode().rstrip("="))'
   ```

2. Point `active` at the new ID and restart **all** workers, so none encrypts with the old
   key. Writer maintenance then re-seals live Grants
   ([Operational lifecycle](personal-mcp-connections.md#operational-lifecycle)), Agent
   Account envelopes, [Model Connection](security.md#model-connections) secrets and the
   [Web Push](security.md#web-push-notices) key pair and subscriptions, a page of at most 100
   of each at startup and then once a minute, until none is left under an old key.
3. Wait until every old-key count reaches zero (OAuth inbox flows expire within
   `oauth_timeout`, at most 600 seconds). Count envelopes; never select or export them:

   ```sql
   SELECT key_id, count(*) FROM dlightrag_connection_grants
   WHERE encrypted_envelope IS NOT NULL GROUP BY key_id;
   SELECT envelope::jsonb->>'key_id' AS key_id, count(*)
   FROM dlightrag_connection_oauth_flows f
   CROSS JOIN LATERAL (VALUES (f.encrypted_result), (f.encrypted_credentials)) v(envelope)
   WHERE envelope IS NOT NULL GROUP BY 1;
   SELECT key_id, count(*) FROM dlightrag_agent_accounts GROUP BY key_id;
   SELECT key_id, count(*) FROM dlightrag_model_connections
   WHERE envelope IS NOT NULL GROUP BY key_id;
   SELECT key_id, count(*) FROM dlightrag_push_vapid_key GROUP BY key_id;
   SELECT key_id, count(*) FROM dlightrag_push_subscriptions GROUP BY key_id;
   ```


4. Remove the old key. What it still seals is lost: a Grant needs authorization again, an
   Agent Account needs the site's password reset, a Model Connection needs its keys rotated
   in again, a push subscription receives nothing until its browser subscribes again, a
   VAPID key pair stops every push until `dlightrag-notices rotate-push-key`
   ([Web Push](#web-push)). Backups stay readable with any retained copy of the key.


## Agent Mailbox

The optional Agent Mailbox ([ADR 0032](adr/0032-the-agent-browser.md)) has its fields and
bucket contract in [Configuration](configuration.md#agent-mailbox). How mail reaches the
bucket and how long it stays are the deployment's, and the repository holds no vendor code.
The steps below are one deployment's example, a catch-all on its own domain through
Cloudflare Email Routing and an Email Worker to R2 (SES receipt rules to S3 are another).

- **The domain.** Cloudflare allows catch-all rules only on a zone's apex, and the Agent
  mints a different address for every owner and site, so `alias_domain` is the apex and the
  catch-all takes every address without a literal rule. Give the domain's own mail literal
  rules, or use a domain of its own for the Agent. Check `dig +short MX <domain>`,
  `dig +short TXT <domain>` and its DNS first: Email Routing replaces the MX records, so a
  domain that already receives mail stops.
- **The bucket.** An R2 bucket (for example `dlightrag-agent-mail`; lower-case letters,
  digits, `-`, `.`) in the default location; a jurisdiction changes the endpoint to
  `https://<account-id>.<jurisdiction>.r2.cloudflarestorage.com`.
- **The Worker.** Cloudflare accepts mail up to 25 MiB and gives the Worker the envelope
  recipient as `message.to`. Bind the bucket as `MAIL` and set `PREFIX` to
  `answer.agent.mailbox.prefix` (default `mail`):

  ```js
  // One deployment's example: write every incoming message to R2 as it arrived.
  // key = <PREFIX>/<envelope recipient, lower case>/<ISO time>-<uuid>.eml
  export default {
    async email(message, env, ctx) {
      const recipient = message.to.toLowerCase();   // the envelope RCPT TO, not the To: header
      const prefix = env.PREFIX ? `${env.PREFIX}/` : "";
      const key = `${prefix}${recipient}/${new Date().toISOString()}-${crypto.randomUUID()}.eml`;
      const raw = await new Response(message.raw).arrayBuffer();   // the whole message
      await env.MAIL.put(key, raw, { httpMetadata: { contentType: "message/rfc822" } });
    },
  };
  ```
- **Routing.** Enable Email Routing (it adds Cloudflare's MX and SPF records), set the
  catch-all to **Send to a Worker** with the Worker, check it is **Active**, and leave
  subaddressing off. A destination address the wizard asks to verify is not used.
- **Retention.** DlightRAG never deletes. Add an R2 lifecycle rule that deletes objects
  under the prefix after 30 days, so an alias stays within what a listing reads.
- **The key.** An R2 account API token with **Object Read only**, scoped to the bucket; the
  Secret is shown once. The endpoint is `https://<account-id>.r2.cloudflarestorage.com`.
  Revoke and recreate it if either half may have leaked.
- **Turning it on.** Put the settings in `.env`
  ([names](configuration.md#agent-mailbox)) and restart `dlightrag-api`,
  `dlightrag-mcp` and `dlightrag-reader`. `GET /health` then shows `"accounts": true` and
  `"mailbox": true` under `agent_browser`. A wrong key or bucket answers a Run's `inbox` as
  `The Agent Mailbox could not be read (AccessDenied)`, naming only the error code.
- **Test.** Mail `probe-<anything>@<domain>`; an object
  `<prefix>/probe-<anything>@<domain>/<time>-<id>.eml` appears. If not, look at the Worker's
  logs and Email Routing's activity log.
- **Never log what the browser or client sees.** Do not set `DEBUG=pw:*` (Playwright prints
  call arguments, passwords included), and keep production at `log_level: info` (the S3
  client's debug log names the endpoint and access key id).
- **Development.** `tests/integration/test_agent_accounts_browser.py` drives `register`,
  `login` and `inbox` in real Chromium over a TLS-terminating proxy against a loopback S3
  double; `tests/integration/test_agent_accounts_pg.py` runs the account store against
  PostgreSQL. Both need the browser installed as for the [pool](#agent-browser-pool).

## Telling The Administrators Something

`dlightrag-notices post` raises one [Notice](domain-language.md#notices) for the
administrators, so work outside the product (a batch, a backup, a local gate) reaches them in
the Web inbox:

```bash
docker compose exec dlightrag-api \
  dlightrag-notices post "Backup finished with warnings" \
  --body "2 of 14 volumes were skipped; see the host log." --severity action
```

The title is one line of at most 80 characters and the body at most 160; `--severity` is
`info` (default, nothing asked), `action` (they should act) or `alert` (the product is
broken). Each post is its own Notice, shown to every administrator until one marks it Done,
and kept `retention_days` after that (Runtime Policy `notices`). It runs on a writer and
exits non-zero where it stored nothing: on a reader, or when the administrators already hold
200 open Notices.

### Web Push

A writer pushes `action` and `alert` Notices to the devices of the people concerned. Nothing
turns it on: a writer's first start creates a VAPID key pair when there is a key ring, keeps
the private key sealed in PostgreSQL, and the Web offers each browser a subscription.
Without a key ring Web Push is off. The `notices` Runtime Policy's `push` is the kill switch,
and `notices.push.endpoint_hosts` bounds the push services
([fields](configuration.md#configuration-ownership); [boundary](security.md#web-push-notices)).

Replace the key pair when the private key leaked, or a restore left it sealed under a ring
that is gone (the writer logs
`VAPID private key envelope could not be opened; skipping push delivery`):

```bash
docker compose exec dlightrag-api dlightrag-notices rotate-push-key
```

It seals a new pair and deletes every subscription in one transaction, and says how many it
dropped; browsers subscribe again when next loaded. It exits non-zero on a reader and where
no key ring is configured.

## Local ClickStack Observability

The repository runs a self-hosted ClickStack (ClickHouse, the HyperDX UI and API, the
ClickStack OpenTelemetry collector and MongoDB) from `packages/observability/compose.yaml`.
Product traces and logs go there, and the stack's collector scrapes infrastructure metrics
into the same ClickHouse. What is exported is in [Observability](observability.md).

```bash
make hyperdx-up
```

Open <http://127.0.0.1:8300> and create the first administrator. The collector accepts OTLP
only once the application has a team and a data source, which the first UI run creates.

| Target | Behavior |
|---|---|
| `make hyperdx-bootstrap` | Write `stack/.env` once (generated secrets), send a probe span, apply retention to every telemetry table, and report whether the probe landed |
| `make hyperdx-up` | Start the four containers, then bootstrap |
| `make hyperdx-down` | Stop |
| `make hyperdx-status` | Show containers |
| `make hyperdx-logs` | Follow the stack's logs |
| `make hyperdx-reset` | Stop and delete the stack's volumes: all telemetry. DlightRAG's own data is a separate Compose project and is not touched |

The images are those of the upstream compose file the stack is vendored from, named in that
file's header; bump them together. ClickHouse migrates its volume on the first start and
cannot go back, so rolling back keeps telemetry only by restoring the volume.

The CLI is `dlightrag-observability` (`up`, `down`, `status`, `logs`, `reset`,
`bootstrap`, `alerts push`). It reads the stack from `packages/observability` in a checkout,
or `DLIGHTRAG_OBSERVABILITY_STACK_DIR`. A wheel-only install ships no stack files and every
such command exits 1 with `compose.yaml not found; set DLIGHTRAG_OBSERVABILITY_STACK_DIR …`;
point it at a writable unpacked sdist (`bootstrap` writes `stack/.env`), or use a checkout.

### Pointing DlightRAG At It

The endpoint is not a secret and belongs in `config.yaml`:

| DlightRAG | `observability.otlp_endpoint` |
|---|---|
| Docker Compose | `http://host.docker.internal:4318` |
| Native | `http://127.0.0.1:4318` |

The ingestion key is the **team's** key from the UI's Team Settings, sent as the
`authorization` header. The value `bootstrap` wrote into `stack/.env` only seeds the first
run and can differ, so a 401 from the collector usually means the wrong one. Put it in `.env`:

```bash
DLIGHTRAG_OBSERVABILITY__OTLP_HEADERS={"authorization":"<team ingestion key>"}
```

Compose reads `.env` only when it creates a container:

```bash
docker compose up -d --force-recreate dlightrag-api dlightrag-mcp dlightrag-reader
docker compose logs dlightrag-api | grep -i 'OTLP tracing'
```

`OTLP tracing enabled → http://host.docker.internal:4318/v1/traces` says where spans go, and
`OTLP log export enabled → …/v1/logs` the log channel (no second switch).
`OTLP tracing off (no endpoint configured)` means the setting did not load. Startup checks
no key or reachability, so a wrong key or stopped stack shows as missing traces. Set
`DLIGHTRAG_OBSERVABILITY__SERVICE_NAME` per process (`dlightrag-api`,
`dlightrag-mcp`, `dlightrag-reader`); `environment` and `release` separate deployments
and versions ([fields](configuration.md#observability)).

### The Telemetry Erasure User

`dlightrag-owner-data erase` deletes the owner's spans and logs at once, and the
collector's ClickHouse user is write-only, so it needs a user that may delete; it refuses to
write a receipt until one is configured. The account lives in ClickHouse's access storage:
create it again after `make hyperdx-reset`.

```bash
# 1. Create the account and grant it exactly what an erase runs.
PW=$(openssl rand -hex 24)
CH=http://127.0.0.1:8123/
curl -s "$CH" --data-binary "CREATE USER IF NOT EXISTS dlightrag_erasure
  IDENTIFIED WITH sha256_password BY '$PW' SETTINGS readonly = 0"
curl -s "$CH" --data-binary "GRANT SELECT, ALTER DELETE ON default.otel_traces TO dlightrag_erasure"
curl -s "$CH" --data-binary "GRANT SELECT, ALTER DELETE ON default.otel_logs TO dlightrag_erasure"

# 2. Point the deployment at it (the endpoint is the stack's loopback port, which
#    a container reaches through the same host gateway its OTLP endpoint uses).
cat >> .env <<EOF
DLIGHTRAG_OBSERVABILITY__TELEMETRY_ERASURE__URL=http://host.docker.internal:8123/
DLIGHTRAG_OBSERVABILITY__TELEMETRY_ERASURE__USER=dlightrag_erasure
DLIGHTRAG_OBSERVABILITY__TELEMETRY_ERASURE__PASSWORD=$PW
EOF

# 3. Recreate the API so it reads the new environment, then prove the path.
docker compose up -d --no-deps dlightrag-api
docker exec dlightrag-dlightrag-api-1 dlightrag-owner-data \
  --owner 0000000000000000000000000000000000000000000000000000000000000000 erase --line b2c --region eu
```

Step 3 must print `telemetry=erased`; a deployment that keeps no telemetry passes
`--no-telemetry` and its receipt says `telemetry=skipped`. The invented owner id (64 zeros)
covers no Corpus Workspace. `--owner` takes the runtime's projected id (64 lowercase hex
digits).

`erase` takes `--line b2c|b2b` because the line decides who controls the Corpus Workspaces
the requester created. On `b2c` they are covered: each becomes a `delete_workspace` Corpus
Mutation Run, the receipt records the ids under `corpora_deletion_runs`, and the documents
stay until the Run executes, so the 30-day promise is read from the Run's terminal state.
`--keep-corpora` keeps them and names them. On `b2b` the customer controls them, so
`--customer-approval <ticket or email reference>` is required and recorded. Preview what
would be covered:

```bash
docker exec dlightrag-dlightrag-api-1 dlightrag-owner-data \
  --owner 0000000000000000000000000000000000000000000000000000000000000000 erase --line b2c --dry-run
```

Those Runs are visible at `/web/api/corpus-runs/<run_id>` and in the lane's rows, where each
Run's `owner_id` is the Workspace it deletes:

```bash
docker exec dlightrag-postgres-1 psql -U dlightrag -d dlightrag -c \
  "SELECT run_id, owner_id, status FROM dlightrag_runs WHERE run_kind = 'corpus_mutation'"
```

### Where The Traces Are

Spans land in `default.otel_traces`:

```bash
curl -sS 'http://127.0.0.1:8123/?default_format=TabSeparated' --data-binary \
  "SELECT ServiceName, SpanName, count() AS spans FROM default.otel_traces \
   WHERE Timestamp > now() - INTERVAL 1 HOUR GROUP BY 1, 2 ORDER BY spans DESC"
```

`SpanName` is the registry's name (such as `run-answer`), `session.id` and `user.id` carry
conversation and owner, and usage is `gen_ai.usage.*` with `dlightrag.usage.total`
([rendering](observability.md#rendering-on-the-wire)). A failed Run carries
`dlightrag.error.kind`; an alert prefers it and falls back to the status description.

### Where The Logs Are

Log records land in `default.otel_logs`:

```bash
curl -sS 'http://127.0.0.1:8123/?default_format=TabSeparated' --data-binary \
  "SELECT Timestamp, ServiceName, SeverityText, Body, TraceId, SpanId \
   FROM default.otel_logs WHERE Timestamp > now() - INTERVAL 1 HOUR \
   ORDER BY Timestamp DESC LIMIT 20"
```

`Body` is the masked message, `SeverityText` the OpenTelemetry severity, `LogAttributes` the
caller's `extra` and code location, and `TraceId`/`SpanId` the observation that logged it
(empty outside a Run), so a trace's lines are the rows with its `TraceId`. stdout is
unchanged and still the first place to look: the export never blocks a logging call, and
with the collector down records are dropped from a bounded queue.

### Alerts And The Dashboard

The webhook channel, alerts and dashboard are files under
`packages/observability/stack/alerts/` and `.../stack/dashboards/`, written through
ClickStack's REST API:

```bash
export DLIGHTRAG_OBSERVABILITY_API_KEY=<the access key the UI mints under Team Settings>
uv run dlightrag-observability alerts push
```

A push matches documents **by name**, updating the existing and creating the rest, so a file
change is the change. Files name `${HYPERDX_CONNECTION_ID}`, `${HYPERDX_SOURCE_TRACES}` and
`${HYPERDX_SOURCE_METRICS}` (and `${HYPERDX_WEBHOOK_ID}`, the channel pushed first), which the push asks the stack for unless set in the environment
or `stack/.env`; a stack with no administrator and sources yet makes it stop and say so.
`alerts push --dry-run` sends nothing; `DLIGHTRAG_OBSERVABILITY_API_URL` points elsewhere
(default `http://127.0.0.1:8000`). The webhook URL carries a bot token: set
`DLIGHTRAG_TELEGRAM_CHAT_ID` and `DLIGHTRAG_TELEGRAM_WEBHOOK_URL` in the environment or
`stack/.env` (declared in `stack/.env.example`). Check the files with
`uv run pytest tests/unit/test_observability_stack.py -q`.


The alerts cover p95 answer duration, failing Runs by kind, Runs lost to an outage or
abandoned lease, Postgres availability and connection headroom, host disk pressure,
collector refusals and front-end errors. There is no API 5xx alert, because the API emits no
request-level observation
([ADR 0039](adr/0039-observability-is-always-on-and-the-seam-masks-private-data.md)).

- **Postgres** needs the `metrics` profile (below); without it the alert stays quiet. It
  fires when `pg_up` is zero or one scrape's connections pass 80% of
  `pg_settings_max_connections`, an early warning ahead of `sorry, too many clients already`.
  Sum `pg_stat_activity_count` within one scrape only: a sum over a time bucket counts
  labels times scrapes. A `number` alert's query cannot use `$__timeInterval`: it has no
  `intervalSeconds`, so every evaluation fails with `Substitution intervalSeconds is not set`
  while the alert stays `OK`.
- **Front-end errors** are error spans from `dlightrag-web`; no web log record has been
  exported, so that alert's log branch never fires.

### Where The Metrics Are

The `metrics` profile adds a second collector and its exporters:

```bash
docker compose --project-name dlightrag-observability \
  --env-file packages/observability/stack/.env \
  -f packages/observability/compose.yaml --profile metrics up -d
```

| Source | Metrics | Read by |
|---|---|---|
| `hostmetrics` | `system.cpu.*`, `system.memory.*`, `system.disk.*`, `system.filesystem.usage` | the host-disk alert |
| `docker_stats` | `container.cpu.utilization`, `container.memory.usage.total`, the network counters | an operator asking which container is eating memory |
| `prometheus` → `postgres-exporter` | `pg_up`, `pg_stat_activity_count`, `pg_settings_max_connections`, `pg_stat_database_numbackends`, `pg_database_size_bytes`, `pg_locks_count`, `pg_replication_lag_seconds`, `pg_stat_user_tables_*` | the postgres alert, and an operator |

They land in `otel_metrics_gauge` and `otel_metrics_sum` (`MetricName`, `TimeUnix`, `Value`,
`Attributes`, `ResourceAttributes`):

```bash
curl -sS 'http://127.0.0.1:8123/?default_format=TabSeparated' --data-binary \
  "SELECT MetricName, Attributes, max(Value) AS value FROM default.otel_metrics_gauge \
   WHERE startsWith(MetricName, 'pg_') AND TimeUnix > now() - INTERVAL 5 MINUTE \
   GROUP BY MetricName, Attributes ORDER BY MetricName LIMIT 20"
```

`postgres-exporter` reaches the application database at `127.0.0.1:5432` through the host
gateway with the local defaults. A deployment that changed them sets
`DLIGHTRAG_POSTGRES_USER`, `DLIGHTRAG_POSTGRES_PASSWORD`, `DLIGHTRAG_POSTGRES_HOST`,
`DLIGHTRAG_POSTGRES_PORT` and `DLIGHTRAG_POSTGRES_DATABASE` in
`stack/.env`, which is a separate Compose project. Its exposition is on `127.0.0.1:9187`.

### Retention

`HYPERDX_OTEL_EXPORTER_TABLES_TTL` in `stack/.env` is the deployment's one statement of
telemetry retention (`168h`, `30d`, `2w`; a bare number is seconds; default seven days).
`bootstrap` applies it as stated to every telemetry table it finds, including
`hyperdx_sessions` (session replay) and tables a signal creates on first write:

```bash
uv run dlightrag-observability bootstrap
# retention: 168 hour(s) on hyperdx_sessions.Timestamp, otel_logs.Timestamp, …
```

`--days N` overrides it for one run. The pass is idempotent, reports a table it cannot key
rather than altering it, and says when it is still waiting for `hyperdx_sessions`. To change
retention, edit `stack/.env` and recreate the collector, or bootstrap again with `--days`.
The schedule of every clock is in [Retention](trust/retention.md).

### Health And Outage Behavior

The collector answers on <http://127.0.0.1:13133> (its own metrics on 8888) and the UI on
8300. With the stack down the product keeps running: exports are dropped from a bounded
queue, nothing waits on them, and an outage logs one `WARNING` and, on recovery, one `INFO`
([ADR 0039](adr/0039-observability-is-always-on-and-the-seam-masks-private-data.md)).

### Recovery

Recovery is a restart. If the volumes are gone, `make hyperdx-up`, create an administrator,
and `make hyperdx-bootstrap` re-applies retention and probes ingestion. Generated secrets
stay in `stack/.env`; delete it to have bootstrap write a new pair, then restart the
containers with the new `HYPERDX_API_KEY` and update DlightRAG's `otlp_headers`. The last
resort deletes all telemetry and none of DlightRAG's data:

```bash
make hyperdx-reset
make hyperdx-up
```

Cost is [Observability](observability.md#cost)'s subject.
