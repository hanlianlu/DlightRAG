# Interfaces

This document owns public REST, MCP, Web, and in-process request/response
contracts. Configuration belongs in [Configuration](configuration.md), runtime
behavior in [Retrieval and Answer](retrieval-answer.md), durable lifecycle rules
in [RunRuntime and durable query execution](run-runtime.md), and authorization in
[Security](security.md).

## Choosing An Interface

| Interface | Use when | Ingestion |
|---|---|---|
| REST | An application or script integrates knowledge, research, or authorized management capabilities | Durable Corpus Mutation Runs |
| MCP | An external agent manages knowledge and delegates answers or research over stdio or streamable HTTP | Durable Corpus Mutation Runs |
| Web | A browser user works with knowledge, research, personal settings, and authorized administration | Durable Corpus Mutation Runs |
| In-process Application | Your process owns DlightRAG and its dependencies | Durable Corpus Mutation Runs |

Remote clients use REST, MCP, or Web and do not import `dlightrag`. The interfaces share
Application services and authorization. The top-level public REST families are `/answer`,
`/retrieve`, `/runs`, `/workspaces`, `/files`, `/metadata`, `/images`, `/memory`,
`/schedules`, `/models`, `/health` and `/ready`; new UI or internal orchestration features go
under `/web/api/*` or an existing family. Web's `/web/api/*` contracts support the first-party
browser experience and are not a second REST API. MCP exposes knowledge tasks and answer-level
interaction; it does not mirror every REST route or browser action.

```python
from dlightrag import DlightragConfig, create_application

application = await create_application(DlightragConfig())
try:
    ...
finally:
    await application.aclose()
```

## Common Answer Terms

| Term | Meaning |
|---|---|
| `contexts` | Retrieved evidence. `/answer` returns only what the answer model saw. |
| `sources` | Document-level groups containing chunks, pages, and media routes. `/answer` returns only cited sources. |
| `references` | Compact cited-document projection derived from validated inline citations. |
| `evidence_images` | Visual evidence available for rendering: a cited visual chunk, or a Resource the Run holds and the Answer places. A corpus image carries `workspace` and `chunk_id` and is addressed under them. A held image carries only its address, published only by a transport that serves run resources: the Web does, REST and MCP leave `url` empty. |
| `parts` | One complete Markdown document followed by its Artifact/Evidence Image placements. Each placement carries its parsed `target` and zero-based `slot`; it replaces an occurrence inside the document and is not extra trailing content. |
| `artifact_bindings` | Validated parsed destination → resource id bindings for this document, available and unavailable alike. Each Artifact descriptor carries its own document's bindings. |
| `usage` | Root, child, and inclusive provider usage when available. |
| `evidence` | Counts of admitted chunks, entities, relationships, and cited sources. |
| `link_cards` | At most three `{url, title, description, site, image}` cards, for links in the answer's Markdown to a page whose own metadata declares it a video; every other link stays as written ([ADR 0016](adr/0016-one-run-resource-read-surface.md)). |
| `source_access` | How far the Run reached each public source: one `{url, resource_id, access, given_urls?}` entry per source, `access` being `read`, `copied` or `excerpt`. Reader projections put `access` on the [source](#sources) instead. |
| `attestation` | Per-Artifact record of whether a Skill's declared verifier ran (below). |
| `parent_run_id`, `continuation_kind` | Follow-up/fork lineage. A continuation injects no history; it derives it from its Session branch point. |

**Attestation.** A Skill declares its verifier in `SKILL.md` frontmatter
([ADR 0057](adr/0057-a-skill-names-what-a-run-must-read.md)). The record is derived from the
Run's own event log and Session transcript and has `status` (`attested`, `unattested`,
`unknown`), `skill`, `verifier`, a `reason` when not attested, the `basis` of an attested record,
and `required_reads_missing`: the documents a loaded Skill declares that the Session did not read
to their last line, counted over the Runs of the conversation's branch that the Run continues
(`null` when the records cannot settle it). `attested` means a command recorded in this Run named
the verifier, not that it ran over this file. The record never withholds an Artifact and never
turns a succeeded Run into a failed one: an unattested verdict, and a verdict that names no
verifier (no Skill, none declared, an unreadable declaration, a log that cannot name the Skill),
are served beside the files. REST and the Web stamp it on each Artifact; MCP `get_run` does not.

A later turn of the same Agent Session may name a Published Artifact as a Resource
(`artifact-<hash of its path>`), because publication registers it
([ADR 0016](adr/0016-one-run-resource-read-surface.md)).

**Published bytes.** An Artifact is published as `attach_artifact` checked it, together with what
it links to and the files named in `sources`
([ADR 0038](adr/0038-an-interactive-report-is-built-by-a-toolkit.md)). A root or linked file that
changed afterwards, or was not there then, is reported in `artifact_outcome` as
`stale_attachment`. A source is never one of the Answer's Artifacts, so one that cannot be
published leaves `artifacts` and `artifact_outcome` as they are.

**Rendering an answer.** Render the complete Markdown once and place resources at its actual
link and image tokens. Do not concatenate `parts` as alternating fragments, and do not scan the
source for resource-looking strings: code, math, link titles, and unused reference definitions
are inert. Repeated occurrences have distinct slots. An `artifact:` stable id also resolves
against the returned descriptors; the binding map covers path references and unavailable
targets, records terminal validation, and grants no publication authority. Images inside link
labels are references; links quoted inside image alt text are not. The browser keeps a valid
linked image passive inside its outer link; an unavailable image, or a resource that needs its
own controls, replaces the whole outer link with one placement. The plain-text CLI prints the
Markdown once, then a labelled Resources catalogue listing each identity once.

**Attachments** are files or HTTP(S) links used by one answer only. They never become workspace
documents and never appear in `/retrieve`. `query_images` belongs to `/retrieve` and is a
knowledge-base visual search. An upload is admitted only when an Answer Run can read it
([admission rule](resource-reading.md#registration-and-acquisition)); REST and the Web refuse any
other with HTTP 422 and `error_kind: unsupported_attachment_type`, naming its type, and store
nothing. A link is admitted whatever its address names and is read under the public Web
acquisition contract, except that a link whose address or declared type names an image is fetched
and verified at acceptance. MCP accepts links only.

## Ingestion

### REST

`POST /runs/corpus/ingest` and `/runs/corpus/replace` take JSON and return `202 Accepted` with a
durable `corpus_mutation` Run descriptor; multipart uploads use the `/upload` (one file) and
`/uploads` (batch) suffixes. Every surface applies the same bounds: each file under
`corpus.ingestion.max_upload_bytes`, the whole request under `interfaces.max_upload_size_mb`,
at most 100 files. A single upload may send a 64-character hexadecimal `content_sha256`; a
mismatch refuses it and deletes the staged files. Every Corpus Mutation route requires
`Idempotency-Key` (422 without it).

```bash
curl -X POST http://localhost:8100/runs/corpus/ingest \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: ingest-docs-1' \
  -d '{"source_type":"local","path":"docs"}'

curl -X POST http://localhost:8100/runs/corpus/ingest \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: ingest-s3-1' \
  -d '{"source_type":"s3","bucket":"my-bucket","prefix":"docs/"}'

curl -X POST http://localhost:8100/runs/corpus/ingest \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: ingest-url-1' \
  -d '{"source_type":"url","url":"https://cdn.example.com/report.pdf"}'
```

| Field | Required for | Description |
|---|---|---|
| `source_type` | all | `local`, `azure_blob`, `s3`, or `url` |
| `path` | local | File or directory relative to the managed `input_dir/<workspace>`; exclusive with `documents` |
| `container_name` | Azure | Container name |
| `blob_path` | Azure single | Object path; exclusive with `prefix` |
| `bucket` | S3 | Bucket name |
| `s3_key` | S3 single | Object key; exclusive with `prefix` |
| `s3_region` | S3 optional | Per-request region override |
| `prefix` | Azure/S3 batch | Prefix; omit or `""` for the whole container or bucket |
| `url` / `urls` | URL | One URL or a batch; mutually exclusive |
| `filename` | URL optional | Parser filename when the URL path has no extension |
| `source_uri` / `source_uris` | URL optional | Stable provenance, independent of the fetch URL |
| `download_uri` / `download_uris` | URL optional | Durable S3, Azure, or queryless public HTTPS locator |
| `documents` | optional | Explicit manifest with per-document metadata |
| `retain_source_file` | remote optional | Keep fetched bytes; otherwise a durable locator is required |
| `replace` | optional | Purge an existing document before enqueueing the replacement |
| `workspace` | optional | Target, default `default` |
| `title`, `author` | optional | Built-in document metadata |
| `metadata` | optional | Custom metadata object |

`source_uri` is identity, never a download address. A signed URL with a query or fragment is not
durable: use `retain_source_file: true` or a separate queryless locator. S3 uses the standard AWS
credential chain; payloads never carry access keys.

**Remote failures.** A remote document that cannot be fetched fails alone, the result says
`the source could not be downloaded`, and the Run fails rather than deferring (a remote document
server is the caller's source, so `GET /health` reports no outage). Submit it again once the
source is back: LightRAG never saw it, so a retry Run cannot reach it. A retry Run downloads a
remote document again unless its bytes were retained, and so does an ingest that resumes after
LightRAG processed a document DlightRAG had not finished; when that download fails the document
stays retryable.

**Local sources** are copied into the Run's own stage before acceptance, so later edits under
`input_dir` change nothing. `path` names a file or folder; each `documents` entry names a file.

- The copy follows no link: a symlink, or anything but a regular file or folder, among the
  entries ingestion would read refuses the source, even when swapped in during the copy.
- A folder holds at most 100 files ingestion would read, nests at most 32 deep, and has at most
  10,000 entries in all (skipped entries and ignored links count). A folder with nothing to
  ingest is refused.
- A name starting with a dot, or one of the corpus directory's own folders (`__parsed__`,
  `__local_sources__`, `__remote_sources__`), cannot be a document. A folder listing or upload
  skips it with everything below; an upload left empty, a local file of such a name, or a
  manifest entry naming one is refused with 400.
- LightRAG names a document by its file name alone, so one request holding two files of the same
  name (a parser hint such as `.[mineru]` aside) is refused with 400 before anything is staged.

**Directories.** `input_dir` (`<working_dir>/inputs`) belongs to operators: DlightRAG reads
`input_dir/<workspace>` and never writes there. Everything it writes for a Workspace (Run stages,
parser inputs, documents' source copies, LightRAG's parser sidecars) lives in
`<working_dir>/corpus/<workspace>`, LightRAG's input directory. Corpus Reset and Workspace Delete
clear that directory and never touch `input_dir`.

**Stages.** A Run's stage (`corpus/<workspace>/.runs/<run>/sources`) holds each accepted file as
`<n>/<file name>`, and the Run records that list with each file's size and digest; it ingests only
those files. Before enqueueing, a file is copied to `corpus/<workspace>/<file name>` (an image
with `corpus.ingestion.image_margin`), removed once LightRAG has processed it; the document keeps
the file as given under `__local_sources__/`, which its download and a retry read. A listed file
missing or changed in size when the Run starts, or one that cannot be copied, fails the Run as
`corpus_source_unavailable` before any upstream effect.

The Run removes its stage when it ends (success, failure, or cancellation before handoff) and
keeps it while deferred, waiting for repair, or between workers. Cancelling a queued Run, a full
reset superseding a Run, and Workspace Delete cancelling Runs remove their stages; Reset and
Delete never remove another Run's stage. A writer's hourly maintenance removes stages left behind:
an ended Run's, and one with no Run a day after its request began.

Per-document metadata uses a manifest:

```json
{
  "source_type": "s3",
  "bucket": "my-bucket",
  "metadata": {"source_system": "s3-prod"},
  "documents": [
    {"key": "docs/a.pdf", "metadata": {"department": "legal"}}
  ]
}
```

### In-process And MCP

```python
from dlightrag.application.corpus_admin.service import IngestSpec

creation = await application.corpus_mutations.create_ingest(
    workspace="default",
    spec=IngestSpec(source_type="s3", bucket="my-bucket", prefix="docs/"),
    submitted_by="operator-1",
    idempotency_key="ingest-s3-1",
)
run = await application.runs.get(owner_id="default", run_id=creation.run.run_id)
```

MCP `ingest` takes the REST source fields and returns the common Run descriptor; MCP also has
`retry_files`, `delete_files`, `get_run` and `cancel_run`. Corpus reset, Workspace Delete, and
operator repair/resume are Web and REST only.

### Runs And Results

Corpus Mutation actions are `ingest`, `replace`, `delete`, `retry`, `reset`, and
`delete_workspace`. They use the common `queued`, `running`, `succeeded`, `failed`, and
`cancelled` states and `GET|DELETE /runs/{run_id}` plus `GET /runs/{run_id}/events`.
Cancellation closes at the durable upstream handoff. A multi-document mutation with any failed
document is `failed`, never partially successful. At the Corpus Mutation
[admission limit](run-runtime.md#admission-limits) acceptance returns HTTP 503 before a Run is
inserted.

The terminal result carries the action, a stable `track_id`, bounded per-document outcomes,
`document_count`, and `details_truncated`. An ingest names each failed document by `identifier`
(its file name) with the `reason`. An ambiguous destructive outcome stays `running` with
`phase=waiting_for_repair` and bounded `repair_reason` and `repair_remedy`; an authorized
operator repairs the upstream state and calls `POST /runs/{run_id}/resume`, or supersedes the Run
with a Corpus Reset or Workspace Delete naming it as `supersedes_run_id`
([repair](run-runtime.md#cancellation-repair-and-supersession)).

```json
{
  "action": "ingest",
  "track_id": "dlightrag-corpus-0199a0a0-0000-7000-8000-000000000001",
  "document_count": 1,
  "details_truncated": false,
  "documents": [{"document_id": "file-doc-abc123", "status": "ready", "phase": "finalized"}]
}
```

### Metadata

Custom keys need no declaration and are filterable at once through `filters.custom`, matched
case-insensitively without rewriting stored keys or values. `filename`, `filename_stem`,
`file_extension`, `title`, and `author` are reserved built-ins (set title and author through
their fields). `creation_date` is the one built-in accepted under `metadata`; it is ISO 8601 and
filtered with `creation_date_from`/`creation_date_to`. `_dlightrag_finalization_complete` is
internal and refused from callers.

Metadata read, update, search, planner schema and statistics expose only Product Documents whose
finalization marker is exactly true; pending, failed-finalization, legacy and direct-LightRAG rows
are not found. `POST /metadata/search` returns document IDs ordered by `doc_id` with `limit`
(1–100, default 50) and a sealed `cursor` bound to the workspace, filters, and filename match
mode; an invalid or cross-workspace cursor is 422.

## Retrieval And Answer

### Request Fields

| Field | Endpoint | Default | Description |
|---|---|---|---|
| `query` | both | required | Query text |
| `workspace` | both | configured default | One workspace |
| `workspaces` | both | unset | Explicit federated workspace list |
| `all_workspaces` | both | `false` | Every workspace visible to the caller; exclusive with explicit selection |
| `top_k` | both | config | KG entity/relationship breadth |
| `chunk_top_k` | both | config | Text/visual candidate breadth |
| `federated_rerank` | both | `false` | Rerank the merged multi-workspace pool when a reranker is configured |
| `bm25_query` | retrieve | query-derived | Lexical override, at most 1,024 characters (REST/MCP) |
| `query_images` | retrieve | none | Up to three images for visual search |
| `attachments` | answer | none | Link descriptors `{url, filename?}` (HTTP or HTTPS, no embedded credentials) or multipart files, used by this answer only; more than `answer.generation.max_attachments` is HTTP 413 |
| `semantic_highlights` | answer | `false` | Answer-aware source highlights when globally enabled |
| `history` | answer | none | Up to 100 user/assistant messages of 1–16,000 characters. A call that is not a follow-up or fork re-sends what it needs; a follow-up or fork injects none |
| `effort` | answer | unset | Effort of this Run's own agent: `low`, `high`, or `max` |
| `timezone` | answer (REST, MCP, Web) | unset | IANA time zone of the person asking, such as `Asia/Shanghai` |
| `independent` | answer (REST, MCP, Web) | `false` | Run without reaching the owner's other conversations |
| `filters` | both | none | Built-in and custom metadata filters |

`all_workspaces` is authorization-relative. `None` and `[]` mean omission; `"*"` and `"all"` are
ordinary workspace names. Ingestion stays single-workspace.

**`effort`** ([ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)):

- It re-levels the Run's own agent only; a subagent keeps its role's configured level, and an
  omitted field keeps the deployment default. Another value is a validation error.
- A level the answering model cannot express is clamped to the nearest one it has, preferring the
  higher. A choice the deployment cannot apply at all (a model with no non-off level, or a role
  whose reasoning is in raw model kwargs) is accepted and ignored.
- It is recorded in the prepared input and in the idempotency fingerprint, so a reused submission
  id with another effort is a conflict.
- An administrator's `agent_effort_ceiling` [Runtime Policy](#runtime-policies) bounds every agent
  of the Run, the Run's own and each subagent
  ([ADR 0042](adr/0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)). The Run
  pins it as `effort_ceiling`. A higher request is not refused: it runs at the highest level the
  model offers at or below the ceiling, or the model's lowest. The ceiling is not part of the
  fingerprint and never reaches an accepted Run.
- The trace's `agent_effort` is `{requested, ceiling, effective}`, with `ignored` (`raw_kwargs` or
  `no_level`) where the agent could not be bounded and `above_ceiling: true` where the model's
  lowest level is above the ceiling.

**`timezone`** is a fact of the request; no owner holds one and none is written to Profile Memory.
The Run states its start in that zone and in UTC, or in UTC alone
([Prefix Cache](retrieval-answer.md#prefix-cache)).

- REST and MCP refuse a name the server's database does not know, including offsets (`+08:00`)
  and abbreviations (`CST`). The Web leaves an unknown name out of submissions and commands, so
  a browser newer than the server is never blocked; only a non-text value is refused. Empty or
  blank is no zone everywhere.
- The Web sends the browser's zone (`Intl.DateTimeFormat().resolvedOptions().timeZone`) with every
  submission and command; the database accepts legacy names such as `Asia/Calcutta`.
- The zone is part of the idempotency fingerprint and is kept with the accepted input.
- A Run nobody submits (goal round, queued or woken turn) takes the zone of the conversation's
  newest Run; a follow-up or fork over REST or MCP takes the zone of the Run it continues; a
  Schedule's Fire uses the Schedule's zone. A `/goal` that creates a goal starts its first round
  in the command's zone, and a command without one (another client, a resume) uses the
  conversation's newest.

**`independent`** ([ADR 0019](adr/0019-turn-accurate-forking-and-the-carry-point.md)) is pinned at
acceptance: the Run declares none of `read_conversation`, `copy_from_conversation` and
`send_to_conversation`, and does not read messages other conversations sent to its own (they stay
in that record). Profile Memory is unaffected.

- A follow-up, fork or goal round of an independent Run is independent. REST and MCP Runs are not
  independent unless asked.
- On the Web it is a property of the conversation, chosen by its first message
  (`POST /web/api/answer`, field `independent`, or `independent=true` in the form) or by the
  `/goal` command that starts its first round; a later request is ignored, and the history states
  it beside `conversation`. The top bar toggle is `#independent-btn`.
- It is part of the idempotency fingerprint, and a [Schedule](#schedules) asks for it once.

### REST

```bash
# Accept a durable Retrieval run.
RETRIEVAL_RUN=$(curl -sS -X POST http://localhost:8100/retrieve \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: retrieval-example-1' \
  -d '{"query":"key findings","all_workspaces":true}' | jq -r .run_id)
curl http://localhost:8100/runs/$RETRIEVAL_RUN

# Accept a durable Answer run.
ANSWER_RUN=$(curl -sS -X POST http://localhost:8100/answer \
  -H 'Content-Type: application/json' \
  -d '{"query":"key findings","semantic_highlights":true}' | jq -r .run_id)

# Read status/result and follow events.
curl http://localhost:8100/runs/$ANSWER_RUN
curl -N -H 'Last-Event-ID: 12' http://localhost:8100/runs/$ANSWER_RUN/events

# Attach an HTTPS resource.
curl -X POST http://localhost:8100/answer \
  -H 'Content-Type: application/json' \
  -d '{"query":"summarize this","attachments":[{"url":"https://cdn.example.com/report.pdf","filename":"report.pdf"}]}'

# Upload resources: one JSON request part plus repeated attachments.
curl -X POST http://localhost:8100/answer \
  -F 'request={"query":"summarize this"};type=application/json' \
  -F 'attachments=@report.pdf' \
  -F 'attachments=@figure.png'
```

There is no public `/query` route, inline remote Retrieval result, or ephemeral answer.
`POST /retrieve` and `POST /answer` persist a Run and return HTTP 202:

```json
{
  "run_id": "019…",
  "run_kind": "answer",
  "lane": "query",
  "status": "queued",
  "status_url": "/runs/019…",
  "events_url": "/runs/019…/events",
  "cancel_url": "/runs/019…",
  "session_id": "019…",
  "parent_run_id": null,
  "continuation_kind": null
}
```

A Retrieval descriptor differs in `run_kind: "retrieval"`. `session_id` is the Agent Session an
Answer Run belongs to (null otherwise), and `parent_run_id` and `continuation_kind` name the Run
a follow-up or fork continues. The MCP descriptor carries `run_id`, `run_kind`, `lane`, `status`,
`cancel_requested`, `parent_run_id`, `continuation_kind` and `created_at`, and no URLs.

Every Answer Run is the agent, and an Answer request has no mode. A caller that wants only
retrieval and does its own generation uses `/retrieve`: no agent runs and no Answer is written.
REST takes `query`, `workspaces` or `all_workspaces`, `top_k`, `chunk_top_k`, `federated_rerank`,
`bm25_query`, `filters`, `query_images` and an optional `Idempotency-Key`; the MCP `retrieve`
tool takes the same plus `idempotency_key`. Follow the Run with `GET /runs/{run_id}`, its event
stream, or MCP `get_run`; the terminal result is the canonical
[Retrieval result](#run-lifecycle-and-answer-endpoints).

### Run Lifecycle and Answer Endpoints

| Operation | Contract |
|---|---|
| `POST /retrieve`, `POST /answer` | Accept a Run and return its descriptor. Optional `Idempotency-Key` replays the same normalized request; conflicting reuse is 409. |
| `GET /runs` | This owner's Runs, oldest first; `after` (a run id), `limit` (clamped to 1–100, default 50). `workspace` lists instead that workspace's Corpus Mutation Runs the caller may see, and needs file-listing access on it. |
| `GET /runs/{run_id}` | The descriptor plus `phase`, `durable_progress_version`, `cancel_requested`, `result`, `error_kind`, `error_message`, `repair_reason`, `repair_remedy`, `created_at`, `started_at`, `finished_at`. An Answer that has not succeeded reports only `usage` in `result`, when it has one. |
| `GET /runs/{run_id}/events` | Reconnectable SSE; resume with `Last-Event-ID` or integer `after`. |
| `DELETE /runs/{run_id}` | Idempotent cancellation: 200 once cancelled or already terminal, 202 while the worker has yet to observe it, 409 for a Corpus Mutation past its upstream handoff. |
| `POST /runs/{run_id}/resume` | Requeue a Corpus Mutation in `phase=waiting_for_repair`; 409 in every other state. |
| `GET /answer/{run_id}/artifacts` | List Answer Artifact descriptors and outcome; 409 before a result exists. |
| `GET /answer/{run_id}/artifacts/{resource_id}` | Stream Artifact bytes with Range support; `download=true` forces attachment. |
| `GET /answer/{run_id}/artifacts/{resource_id}/presentation` | An available Markdown Artifact as a typed `AnswerResponse` with its own validated citation sources. |
| `POST /answer/{run_id}/steer` | Queue an instruction for the live Run: `{content}` (1–20,000 characters); 202 `{run_id, control_sequence, kind}`, 409 when not live. |
| `POST /answer/{run_id}/follow-up` | A child Run appended to the terminal Run's lane: `{content}` (1–20,000 characters), optional `Idempotency-Key`; 202 with the descriptor, 409 unless the Run is terminal and the caller's. |
| `POST /answer/{run_id}/fork` | A sibling branch from the state the Run settled at; same body, key and statuses as follow-up. |
| `GET /answer/{run_id}/transcript` | The newest `limit` messages (1–100, default 20) of the conversation's lane as `{run_id, status, messages}`, each with its Session `sequence` and `at` (UTC, `Z`), by which a client times a step. A message states what was said and done, never model, parameters, prompt digests or timings ([ADR 0039](adr/0039-observability-is-always-on-and-the-seam-masks-private-data.md)). |
| `GET /answer/{run_id}/children` | Newest-first Child roster (`limit` 1–100, default 50, `cursor`). Public status only. Each child has `started_at` and `finished_at` (its current Operation; creation time where it has none), `pending_questions` (unanswered and unexpired), `result_sequence` (its answer's message, null until it has one) and `feedback` (`{value, reasons, note}` or null). The page states the Run's own `run_status`, `run_started_at`, `run_finished_at` the same way. |
| `GET /answer/{run_id}/children/{child_session_id}` | Bounded Child observation: public status (with the roster fields above), transcript tail, queued/consumed controls, questions, Evidence handles. `limit` 1–100, default 20. |
| `POST /answer/{run_id}/children/{child_session_id}/control` | `{action: steer\|continue\|cancel, content, reauthorize_user_cancelled}`; `Idempotency-Key` required (1–200 characters). 202 `queued`, `consumed`, `accepted` or `cancellation_requested`; 422 without the key or for invalid input; 404 unknown; 409 with the outcome (`terminal_child`, `run_terminal`, `reauthorization_required`, …). Continuing a user-cancelled Child needs `reauthorize_user_cancelled=true`. |
| `POST /answer/{run_id}/child-guidance/{request_id}/reply` | Reply to one `ask_parent` request; `Idempotency-Key` required. 202 `replied`; 422 as above; 404 unknown request; 409 with the outcome otherwise. |
| `GET /answer/{run_id}/goal` | `{session_id, goal: {goal_id, revision, phase, max_rounds, rounds_started, rounds_left, blocked_reason}, latest_run}`, `latest_run` being the Session's newest Answer Run descriptor with `phase`, `created_at`, `finished_at`, so a client driving goal rounds can tell an interim round from a final Answer. 404 for an unknown Run, a Run with no Session, or a Session with no goal. |

Web-only routes are under [Web](#web).

Run status is `queued`, `running`, `succeeded`, `failed`, or `cancelled`; phase is an
executor-owned string:

- Retrieval: `planning` (describing query images), then `searching`.
- Answer: `preparing` (claim until the agent starts), `working` (model turns, tool calls, waits on
  children), `generating` (answer text going to the client; a draft followed by tool calls
  returns to `working`).
- Corpus Mutation: its own phases, among them `waiting_for_repair`.

Unknown, pruned, and foreign-owner Runs are 404. A retained Run whose event log was trimmed
returns 410 from the event endpoint; its status and result stay readable. Disconnecting never
cancels a Run.

**Events.**

| Event | Payload |
|---|---|
| `progress` | Current `phase` |
| `done` | Terminal success with the full kind-specific `result`, or cancellation without one |
| `error` | Terminal `{kind, message}` |

Answer also emits `token`, `reset`, `reasoning`, `tool_start`, `tool_progress`, `tool_end` and
`memory_operation_settled`. Retrieval emits only `progress` and one terminal event.

- `memory_operation_settled` says a Profile Memory write the agent made settled:
  `{operation, kind, outcome, memory_ids, change_id, intent_id, target_change_id, supersedes_id,
  session_id, body}`, `body` passed through the reader content gate. The browser adds `live`,
  false for a replayed event.
- `reasoning` carries batches of the Run's root agent's own thinking, masked like `token` (a
  protected passage crossing a batch is withheld). A tool event closes the block. It states no
  fact the trace pages hold. REST and MCP transcript tails and the public Child observation do not
  carry reasoning ([ADR 0039](adr/0039-observability-is-always-on-and-the-seam-masks-private-data.md)).
- A `token` frame carries only text the reader may see, so a protected reproduction can be
  withheld and replaced once its end is known; `done` passes the same gate, so a live and a
  reloaded answer agree. Every answer-shaped payload masks a protected Skill document as `[...]`
  in the answer, contexts, source chunks, transcript (Tool arguments included), Profile Memory,
  Child conclusions and questions, and goal text
  ([ADR 0046](adr/0046-a-skills-documents-are-its-authors-to-publish.md)).

Tool events carry metadata only:

| Field | Events | Meaning |
|---|---|---|
| `tool_name` | all three | Transport-neutral tool identity |
| `call_id` | all three | The call |
| `source_index` | all three | Its position in the model turn |
| `outcome` | `tool_end` | `succeeded`, or a typed failure such as `failed`, `invalid_arguments`, `tool_contract_changed`, `outcome_unknown` |
| `duration_ms` | `tool_end` | Measured wall time of the settling attempt; absent when no call ran |
| `object_label` | `tool_progress` | A bounded one-line Tool Subject (query, path, command, pattern, skill name, public URL, Resource Handle) derived from an input, never the raw arguments; absent when the only candidate is prose or an identity no viewer could act on (a Child Session id, a Memory Record id, an Outbound MCP Tool's arguments) |
| `text_chars`, `attachment_count`, `output_bytes`, `spill_state` | either | Bounded size and spill metadata |
| `attached_file`, `attached_digest`, `sealed_skill` | `tool_progress` | `attach_artifact`, one event for each file it accepted: its resource id, the digest of the bytes checked, and the Skill whose gate attested them. Not on the browser's stream |
| `elapsed_ms` | `tool_start` | Browser only: age of a replayed start, so a reloaded trace keeps counting |
| `tool_label` | all three | Browser only: human name of a pinned Connection tool |
| `facts` | `tool_end` | Bounded structured facts about the call (counts, statuses, identifiers; `ToolResult.facts`, at most 16 keys, 2 KiB, two levels), never the result text; its strings pass the reader content gate |

No tool event carries stdout, stderr, arguments as such, or Tool output.

Each durable sequence is the SSE `id`. A non-integer or negative cursor, or header and query
cursors that disagree, are 422. Without a cursor, replay starts at sequence 1. Comment keepalives
every ten seconds consume no sequence. Exactly one terminal event is committed.

**Results.** Canonical successful Retrieval result after reader projection:

```json
{
  "contexts": {"chunks": [], "entities": [], "relationships": []},
  "sources": [],
  "trace": {},
  "image_descriptions": []
}
```

Storage omits authorization-dependent download and image URLs and query-image bytes;
`GET /runs/{run_id}` and terminal SSE reads project them against the caller's current
permissions. Canonical successful Answer result:

```json
{
  "answer": "The key findings are... [1-1] [2-3]",
  "contexts": {"chunks": [], "entities": [], "relationships": []},
  "references": [{"id": "1", "title": "report.pdf"}],
  "sources": [],
  "evidence_images": [],
  "parts": [{"type": "markdown", "text": "The key findings are... [1-1]"}],
  "link_cards": [],
  "artifacts": [],
  "artifact_outcome": {"status": "complete", "issues": []},
  "artifact_bindings": {},
  "usage": {},
  "evidence": {},
  "trace": {},
  "image_descriptions": [],
  "ended_early": null
}
```

`ended_early` is `null` when the model ended the answer itself. Otherwise the Run was made to
answer with its tools off: `turn_budget_exhausted` at a turn ceiling, or `repeated_call_loop` from
the [loop guard](run-runtime.md#agent-session-recovery), with the account in
`trace.wrap_up.detail`.

**Answer trace.**

| Field | Meaning |
|---|---|
| `agent_shell_confinement` | What the Run's processes ran in, the same shape as `/health` |
| `agent_turns` | Model calls of the attempt that finished the Run (a recovered Run counts only those after recovery) |
| `prompt_cache` | `turns`, `prompt_tokens`, `cache_hit_tokens`, `cache_write_tokens`, `cold_turns`, counted the same way |
| `bm25_enabled` | The lexical lane took part |
| `bm25_error_type`, `lightrag_error_type` | A retrieval lane that failed while the other succeeded |
| `lightrag_mix_chunk_count` | LightRAG's count before fusion |
| `tool_observations` | One row per root-agent call: `tool`, `call_id`, `outcome`, `cached`, `is_error`, `content_chars`, `capacity_tokens`, `ceiling_tokens`, `observed_truncated`, and `subject` (the first subject from a progress update, at most 64 characters, absent when none) |
| `web_search_cost_dollars` | Search provider cost of the Run |
| `artifact_sources_withheld` | `{kind, description}` for each declared Artifact source that could not be published; absent when none |
| `agent_operations` | One per Agent Operation in order: `operation_id`, `purpose` (`question`, `follow_up`, `child_result`, `resumed`, `publication_correction` with `publication_outcome`), `status`, `usage` |
| `usage` | `{usage_details, child_usage_details, inclusive_usage_details}` |
| `memory_recall_record_count`, `memory_recall_chars` | What Profile Memory recall added |
| `query_image_description_count` | Descriptions of current images carried |

The trace is a bounded summary, not the call log: full tool arguments and fitted results live in
the Session transcript and, with the owner's consent, the training export
([ADR 0010](adr/0010-separate-run-blob-plane-from-operational-state.md)).

### In-process Application

```python
from dlightrag.application.access.principal import DEPLOYMENT_OWNER_ID
from dlightrag.application.answer.service.contracts import AnswerRequest
from dlightrag.application.retrieval.service import RetrieveProjection, RetrieveRequest

retrieval_run = await application.retrieval.create(
    request=RetrieveRequest(query="What changed?", workspaces=("default",)),
    owner_id=DEPLOYMENT_OWNER_ID,
    idempotency_key="retrieval-example-1",
)
retrieved = await application.retrieval.wait(
    owner_id=DEPLOYMENT_OWNER_ID,
    run_id=retrieval_run.run.run_id,
    projection=RetrieveProjection(
        downloadable_workspaces=None,
        visual_workspaces=None,
    ),
)

answer = await application.answers.runs.answer(
    AnswerRequest(
        query="What changed?",
        workspaces=("default",),
        semantic_highlights=True,
    ),
    owner_id=DEPLOYMENT_OWNER_ID,
)

async for event in application.answers.runs.answer_stream(
    AnswerRequest(query="What changed?", workspaces=("default",)),
    owner_id=DEPLOYMENT_OWNER_ID,
):
    print(event.event_type, event.payload)
```

`AnswerRequest` takes concrete canonical `workspaces` (authorize first) and the request fields:
`retrieval` (`top_k`, `chunk_top_k`, `federated_rerank`), `filters`, `semantic_highlights`,
`history`, `resources`, `effort`, `timezone`, `independent`. `RetrievalService.retrieve()` is
create-and-wait; cancelling that await only detaches. `RunService` gives status, listing,
subscription and cancellation. `application.answers` has `runs` (accept, follow up, fork, wait,
capabilities), `artifacts`, `control` (steering, Child control and reply), `observation` (roster,
activity pages, overview, search, transcript) and `feedback`. There is no separate Python SDK for
remote callers.

### MCP Server

MCP `retrieve` and `answer` return durable descriptors only; poll `get_run`. A result puts typed
JSON in `structuredContent` and the same JSON, formatted, in the first text block. Expected
validation, authorization, conflict and temporary-unavailability failures set `isError: true` with
public text (an invalid argument is named with the reason, never echoed); a Run the caller may not
see is not found; other failures report only an internal tool failure. Protocol failures are
JSON-RPC errors.

The public tools are a fixed task interface: `answer` runs the agent with its internal tools,
children and Memory under the owner's policy; steering, continuation, branching, transcript,
cancellation and Artifact reads direct and receive the work without taking over child agents. A
tool refuses an argument it does not declare; `idempotency_key` is an optional replay key of at
most 255 characters.

| Tool | Arguments | Returns |
|---|---|---|
| `retrieve` | `query`; `top_k`, `chunk_top_k`, `federated_rerank`, `bm25_query` (≤ 1,024 characters), `workspaces`, `all_workspaces`, `filters`, `query_images` (≤ 3), `idempotency_key` | Retrieval Run descriptor |
| `answer` | `query`; `top_k`, `chunk_top_k`, `federated_rerank`, `workspaces`, `all_workspaces`, `filters`, `attachments` (links only), `semantic_highlights`, `history`, `effort`, `timezone`, `independent`, `idempotency_key` | Answer Run descriptor |
| `get_run` | `run_id` | Descriptor with `phase`, `durable_progress_version`, `result` (the kind's canonical result; a non-succeeded Answer has only `usage`), `error_kind`, `error_message`, `repair_reason`, `repair_remedy`, `finished_at` |
| `cancel_run` | `run_id` | Descriptor; refused once a Corpus Mutation is past its handoff |
| `list_runs` | `after`, `limit` (default 50) | `{runs}`, oldest first |
| `steer_answer_run` | `run_id`, `instruction` (1–20,000) | `{run_id, control_sequence, kind}`; refused when not live |
| `follow_up_answer_run` | `run_id`, `query` (1–20,000), `idempotency_key` | Continuation descriptor; refused unless terminal and the caller's |
| `fork_answer_run` | `run_id`, `query`, `idempotency_key` | As above |
| `get_answer_transcript` | `run_id`, `limit` (1–100, default 20) | `{run_id, status, messages}` |
| `list_answer_artifacts` | `run_id` | `{artifacts, artifact_outcome}`; refused until a result is stored |
| `read_answer_artifact` | `run_id`, `resource_id`, `offset`, `length` (≤ 1 MiB) | `{data (base64), offset, next_offset, bytes}`; Published Artifacts only, as on REST and Web |
| `list_workspaces` | none | `{workspaces, records, has_more}`, first 50 |
| `get_capabilities` | none | `answer_image_capability`, `answer_agent_effort_levels` |
| `create_workspace` | `workspace`, `display_name` | `{workspace, display_name, created}` |
| `ingest` | REST source fields including `replace`; `idempotency_key` | Corpus Mutation descriptor |
| `list_files` | `workspace`, `limit` (1–100, default 50), `cursor` | `{files, count, workspace, next_cursor, fetched_rows}` |
| `retry_files` | exactly one of `document_ids` (≤ 100) or `selector: "all_retryable"`; `workspace`, `idempotency_key` | Corpus Mutation descriptor |
| `delete_files` | `filenames`, `file_paths` or `document_ids` (≤ 100 each, at least one); `workspace`, `idempotency_key` | Corpus Mutation descriptor |

Management is not an MCP tool: Profile Memory, Schedules, model catalogue, Model Connections and
Bindings, storage status, corpus reset and resume, child supervision. MCP arguments are not REST
payloads; owner identity, permissions and required idempotency still apply. The standalone Memory
package's own MCP server has five tools (`memory_lookup`, `memory_remember`, `memory_forget`,
`memory_fuse`, `memory_undo`).

### Web

Web routes under `/web/api/*` are browser contracts, not aliases for REST. Writes carry the Web's
double-submit CSRF token.

**Bootstrap.** `GET /web/api/bootstrap` (contract version 7) returns:

- authorized workspaces (`workspaces`, `workspaces_next_cursor`, `primary_workspace`,
  `active_workspaces`, `known_workspaces`, `default_workspace`). Each workspace, like each one
  `/web/api/workspaces` pages and `/web/api/workspaces/create` returns, carries `changes`: the
  mutations the caller may request (`ingest`, `replace`, `delete`, `retry`, `reset`,
  `delete_workspace`); the default workspace never offers `delete_workspace`.
- `answer_attachments` (`count_limit`, `image_max_bytes`, `document_max_bytes`, `extensions` by
  the [admission rule](resource-reading.md#registration-and-acquisition), `image_capability`,
  `image_limit`, `accept`).
- `active_html_preview_enabled` (`answer.conversations.active_html_preview_enabled`: whether a
  self-contained HTML Artifact may run in an opaque-origin preview).
- `agent_effort: {levels, default}`: what the deployment applies to this caller and, when one of
  them, the level their Answers run at by default.
- `answer_feedback_enabled`, `can_manage_models` (holds `models.manage`) and
  `can_manage_runtime_policies` (holds `runtime_policy.manage`). Every route checks its action
  itself; no token travels here.
- `push_enabled` and `push_vapid_public_key` when the deployment has a key ring, a VAPID key pair
  and `push` enabled.
- `observability: {url, apiKey, service, replay_sample_rate}` only where both halves of the
  browser channel are configured; otherwise the page starts no SDK.

Policies are read afresh on every bootstrap. An unreadable stored policy does not take the page
down: `answer_feedback_enabled` is `false` and the rating routes answer 503; `agent_effort.levels`
is empty and a new submission answers 503 (the active-run limit's likewise).

**Route families** (all under `/web/api`):

| Routes | Contract |
|---|---|
| `/conversations` | `GET` pages, `POST` creates, `DELETE` removes all of the owner's; `PATCH` and `DELETE /conversations/{id}` rename and remove one; `GET /conversations/{id}/history` |
| `/conversations/{id}/goal` | `GET` reads the goal; `POST` takes one command `{action: create\|edit\|pause\|resume\|clear, objective?, max_goal_rounds?, workspaces?}` (objective ≤ 2,000 characters), `create` starting the first round |
| `/conversations/{id}/commands` | One server-owned command `{name, input, workspaces?, independent?, timezone?}`, recorded in the history's `commands` |
| `/conversations/{id}/queue` | Messages queued behind the live Run: `GET`, `POST {content}` (201), `PUT .../queue/order`, `PATCH`/`DELETE .../queue/{message_id}` |
| `/conversations/{id}/workspace` | The conversation's Agentspace: branch heads and snapshots, `.../snapshots/{run_id}` (and its `/file`, `/archive`), `.../files?path=`, `POST .../reset` (409 while a Run is live) |
| `/runs/{run_id}/resources/{resource_id}` (`/thumbnail`) | The one run-resource read surface: accepted uploads, publications, images the Run fetched, rendered or adopted |
| `/answer`, `/answer-submissions/{id}`, `/runs/{run_id}` (`GET`, `DELETE`, `/events`) | Submit, reconcile, status, cancel, events |
| `/answer/{run_id}/children` and below, `/fork`, `/transcript`, `/transcript/search`, `/transcript/{sequence}`, `/overview`, `/steps/search`, `/feedback`, `/artifacts/{resource_id}` (`/presentation`) | Inspector and artifact reads (below) |
| `/run-activity` | The owner's recent conversation Runs (below) |
| `/files` (`GET`, `DELETE`), `/files/upload`, `/files/retry`, `/files/failed`, `/files/raw/{document_id}` | Workspace files |
| `/corpus-runs/{run_id}` (`GET`, `DELETE`, `/resume`, `/events`) | Same-origin Corpus Run status, cancel, repair |
| `/workspaces`, `/workspaces/create`, `/workspaces/reset`, `/workspaces/delete`, `/images/{workspace}/{chunk_id}` | Workspace catalogue, admin, visuals |
| `/memory`, `/schedules`, `/connections/mcp`, `/agent-accounts`, `/privacy/settings`, `/skills` | Owner settings ([Personal MCP Connections](personal-mcp-connections.md), [Schedules](#schedules), below) |
| `/models/catalogue`, `/models/connections`, `/models/bindings`, `/runtime-policies`, `/notices`, `/push/subscription` | Administration and inbox (sections below) |
| `/video-playback` | `POST {url}` → `{embed_url, aspect_ratio}`, 422 with no supported player |
| `/client-errors` | Logs one uncaught browser error |


#### Sign-in and pages

`/web/` is unpersisted New Chat; `/web/conversations/{conversation_id}` selects an owner-scoped
conversation; `/web/notices/{notice_id}` opens the Notices inbox on that Notice. The URL is
authoritative for reload and history.

A missing, expired or rejected sign-in is answered by what the request is. A top-level browser
navigation (`Sec-Fetch-Mode: navigate`, GET, no `Authorization`) redirects to
`/web/login?next=…`, download links under `/web/api` included, and drops a stale pasted-token
cookie. Every other request gets 401 in the general envelope (`error_type: "auth"`) with cookies
untouched. A client without `Sec-Fetch-Mode` is judged by path: `/web/api/*` 401s, other `/web`
pages redirect. With an edge-asserted identity nothing redirects. The browser app reads any 401 as
the end of its sign-in and prompts to sign in again.

#### Sending an answer

`POST /web/api/answer` takes JSON, or multipart with attachments (`workspaces` a JSON list, file
parts `attachments`): `submission_id` (required UUID), `query`, optional `conversation_id`,
`workspaces`, `requested_skill` (chosen by `/skill:` completion), `effort`, `timezone`,
`independent`, and `delivery`. It returns 202 `{kind: "accepted", conversation, turn}`, creating
conversation, turn, blobs and Run in one transaction keyed by `submission_id`.

- A send to a conversation with a live Run creates no turn: `delivery` `queue` (default) holds it
  as the next turn, `steer` injects it, falling back to the queue when the Run takes no more
  steers. The answer is `{kind: "queue", message}` or `{kind: "steer", run_id, control_sequence}`;
  a send with attachments is refused instead. The Web has no steer, resume or follow-up route.
- On an ambiguous result use `GET /web/api/answer-submissions/{submission_id}`; do not repeat the
  POST blindly.
- Submit, lookup and `POST /web/api/answer/{run_id}/fork` refuse typed failures with
  `{kind, message, error_kind?}`: `invalid_request`, `attachment_rejected`, `scope_forbidden`,
  `conversation_missing`, `submission_conflict`, `service_unavailable`. `service_unavailable` can
  follow an accepted submission, so reconcile by lookup or retry with the same `submission_id`.
  Request-shape, sign-in and internal failures keep the general envelope.

The Web event stream follows the REST sequence and projects a typed `AnswerPresentation`
(`video_links`, `answer_text`, `parts`, `sources`, `evidence_images`, `link_cards`, `artifacts`,
`artifact_outcome`, `ended_early`); history uses the same shape. Pending, failed and cancelled
turns stay visible, and only succeeded turns become model history. A history turn also carries
`steering_messages` (the owner's steers of the Run, oldest first, newest 50 at most; never a
Child's control), `answer_sequence` (the message the Run answered with: its last assistant
message, if it has words and no tool calls; null until then), `feedback` on exactly that message,
and `quiet` (a Schedule's Fire that succeeded and told its owner nothing; the Web folds it).
History defaults to the newest 40 turns, `limit` up to 100, with a sealed cursor. Attachments are
owner-scoped, content-addressed run blobs, re-registered lazily for continuations; count,
per-file and total limits are checked before acceptance, and a later read failure is a terminal
error.

An answer citing a stored image gets `<img src>` rewritten to the run-resource address when the
Run holds the bytes (matched on the URL it recorded), and is otherwise left as written; no image
is fetched for the rewrite ([ADR 0016](adr/0016-one-run-resource-read-surface.md)).

#### Run activity

`GET /web/api/run-activity?limit=` (1–100, default 30) answers `{"items": [{"run_id",
"conversation_id", "conversation_title", "status", "phase", "created_at", "started_at",
"finished_at", "goal_round", "quiet"}]}`, newest first. Only conversation-linked Answer Runs
appear (REST and MCP Runs do not). `conversation_title` is null when untitled; `goal_round` marks a
goal's continuation round, never announced as completion; `quiet` marks a Schedule's silent
success, with no unread mark. It is a read of durable Runs that creates nothing
([ADR 0002](adr/0002-browser-wire-validation.md)).

#### Activity, search and overview

All of these are owner-scoped: an unknown or foreign Run is 404.

- **Transcript page.** `GET /web/api/answer/{run_id}/transcript`: the Run's main agent, or a Child
  with `child`. `limit` 1–50 (default 30), `filter` `all`, `tools`, `thinking`, `failed` or
  `compaction`. Without a cursor it returns the newest page; `before` asks for older messages
  (`next_before` null at the start), `since` for messages after a sequence (`next_before` null);
  naming both is 422. `running` says the agent is still working. An assistant message's
  `tool_calls` carry `id`, `name` and, when an event had one, `subject` (the live row's
  `object_label`); `reasoning` is the turn's thinking, gated and at most 4,000 characters, omitted
  when empty; `at` is when the entry was written. `GET .../transcript/{sequence}` returns one
  entry's detail (masked tool arguments and turn usage; `child` as above).
- **Child observation.** `GET /web/api/answer/{run_id}/children/{child_session_id}`, without the
  transcript. The Inspector shows it but offers no control or reply; the POST routes stay for
  direct callers.
- **Transcript search.** `GET .../transcript/search?q=` (1–200) returns, for **every agent** of
  the Run, the messages holding **every word** of `q` (split on whitespace and punctuation,
  quoted phrases whole, Han as written). Only if nothing matches does a second pass ask for any of
  the characters; `match` says `all` or `any`. Order: the Run's agent first, oldest first; `limit`
  (100) bounds one agent and `total` states the unbounded count. Each hit has `snippet` (≤ 800
  characters), `agent`, `agent_label`; `terms` are the words read. No cursor.
- **Step search.** `GET .../steps/search?q=` returns the matching steps of every agent, newest
  page first: `limit` 1–200 (default 100), `before` the previous `next_before`. The answer is
  `{run_id, steps[], next_before, matched, terms, match}`; a step has `agent`, `agent_label`, `at`,
  `kind` (`tool`, `say`, `answer`, `instruction`, `delivery`; never thinking), tool
  `name`/`subject`/`outcome`/`duration_ms`, `sequence`, `excerpt` and `marks`.
  `Cache-Control: private, no-store`; 422 for a cursor the route did not give.
- **Overview.** `GET .../overview`: `{run_id, totals: {steps, kinds: {thinking, tool, say,
  answer, instruction, delivery}, decisions, marks: {failed, degraded, repeated, redirect, review},
  tool_time_ms}, agents: [{agent, label, order, steps, tool_calls, marks, tool_time_ms, first_at,
  last_at}], findings: [{agent, sequence, kind, at, name, subject, outcome, marks, excerpt}],
  findings_total, usage}`. Counts cover the whole Run. `findings` are the marked and delivery
  steps, at most 40, excerpts ≤ 160 characters, never thinking. `usage` is the result's record or
  `null`, never zeros. `Cache-Control: private, no-cache` with an `ETag` from the Run version
  (`If-None-Match` → 304).

#### Answer feedback

Owners judge one message of an answer. Web only; REST and MCP have no route (a Child's row shared
with REST still shows the owner's judgement).

| Route | Contract |
|---|---|
| `GET /web/api/answer/{run_id}/feedback` | `{run_id, enabled, feedback: [{agent, sequence, value, reasons, note, updated_at}]}`, the Run's agent first, oldest first. `enabled: false` with empty `feedback` where the `answer_feedback` [policy](#runtime-policies) turns it off. |
| `PUT ...` | Body `{agent, sequence, value, reasons, note}`; 200 with the stored judgement, replacing an earlier one. 403 `Answer feedback is turned off for you`; 404 unless an assistant message that Run itself wrote (not a user message, tool result, earlier Run's or another Run's Child); 422 for an invalid judgement. |
| `DELETE ...?agent=&sequence=` | 204 whether or not one existed; 404 only for an unknown Run. Works even where feedback is off. |

`agent` is `main` or a Child Session id (lower-case canonical); `sequence` is the message's own.
`value` is `up` (no reasons or note) or `down`, which needs `reasons` (any of `unsupported`,
`factual_error`, `too_verbose`, `off_topic`, `irrelevant_citations`, kept once each in that order)
or a `note` of up to 2,000 characters. Judgements are deleted with the Run. Rating needs no
workspace access ([Security](security.md#actions-and-presets)).

#### Browser live preview

`/web/api/runs/{run_id}/browser/live/` has `frames` (WebSocket), `control`, `input` and
`screenshot` for a browser the Run has leased. HTTP refusals are `{kind, message}` with `kind`
`not_configured`, `unreachable`, `no_page`, `taken_over`, `action_failed` or `expired`; HTTP
answers are `Cache-Control: private, no-store`.

- **`frames`** accepts only a session cookie plus this application's own `Origin`, and only
  reads. A binary message is a 16-byte big-endian `!Qd` header then the JPEG bytes: bytes 0–7 the
  session's frame sequence (from 1, only increasing), bytes 8–15 the capture time in epoch
  seconds (CDP's frame timestamp, else server receipt). Readers drop a frame at or below the one
  drawn. A text message is sent on every change:
  `{"control": "agent"|"human", "driver": <label>|null, "attached": <bool>, "ended": <string>,
  "sequence": <int>, "frames_per_second": <number>|null, "jpeg_quality": <number>|null,
  "max_width": <number>|null, "at": <epoch seconds>}`. `driver` is a display label, never a
  credential; the budget fields show what the session delivers now (it steps down for slow
  viewers). After 30 quiet seconds a heartbeat `{"at": <epoch ms>, "sequence": <int>}` keeps
  proxies open. Capture runs only while someone reads, and a slow reader gets fewer frames, not
  older ones; a hidden page closes the socket. Close codes: `1000` session ended; before any
  frame `4401` (no credential), `4403` (wrong `Origin`), `4404` (no such Run), `4409` (no live
  session; reason `not_configured`, `unreachable`, `no_page` or `expired`).
- **`control`** `{"state": "human"}` takes the seat and answers `{"control", "driver", "token"}`;
  `token` is minted once and replaced when the seat changes hands. `{"state": "agent"}` hands it
  back with `X-Live-Seat`, answering `token: null`; without it the hand-back is 409 `taken_over`.
- **`input`** sends one mouse, wheel, key or navigation event (204) with `X-Live-Seat`,
  `Idempotency-Key` and an optional `sequence` (an event at or below one already run is dropped).
  A missing credential is unprocessable; a wrong one is 409 `taken_over`.
- **`screenshot`** serves the last stored picture, or 404 when none.

#### Owner settings

**Agent Accounts** (Web only, no REST). `GET /web/api/agent-accounts` answers
`{"available": <bool>, "registration": {"allowed": <bool>, "enabled": <bool>}, "accounts":
[{"site", "email", "username", "created_at", "last_used_at"}]}`, by site. `available` means an
Agent Browser is configured; `allowed` is the deployment allowance
([`account_registration`](configuration.md#agent-browser)), `enabled` the owner's switch, and the
Agent may register only with both. `email`, `username` and `last_used_at` may be null.
`PUT .../settings` takes `{"registration_enabled": <bool>}`, accepted even where not allowed.
`DELETE .../{site}` removes the owner's account, 404 when none. Each answers 200 with the fresh
view, takes no `Idempotency-Key`, and never carries a password, envelope, key id or account id
([Security](security.md#agent-accounts)).

**Conversation Contribution** (Web only, no access action).
`GET /web/api/privacy/settings` answers `{"contribute": <bool>, "since": <string|null>}`: whether
the owner lets conversations be used to evaluate and train models (on by default, not
configurable), and when it was last re-enabled after an opt-out (UTC, else null). `PUT` takes
`{"contribute": <bool>}` (a JSON boolean, else 422) and answers the same shape; turning on an
already-on setting keeps `since`, turning off clears it and stops export at once. The export
honours it with no override: a Run is exported only if its owner contributes then and, when
`since` is set, its Agent Session started at or after it (a conversation and its forks and
follow-ups share one Session). A covered conversation brings its attachments, the `history` sent
after `since`, and recalled Profile Memory bodies. Retrieval and Corpus Mutation Runs are never
exported. In `none` and `simple` authentication one switch covers the deployment. Monitoring is
unaffected ([ADR 0039](adr/0039-observability-is-always-on-and-the-seam-masks-private-data.md)).

**Skills.** `GET /web/api/skills` is what `/skill:` completion offers:
`{"skills": [{"name", "description", "source"}]}` (built-in, global and own; an own Skill turned
off is replaced by any same-named lower-tier one). `GET /web/api/skills/mine` answers
`{"skills": [{"name", "description", "enabled"}], "limit": <int>}`, `limit` being the owner's Skill
quota. `PUT .../mine/{name}/enabled` (`{"enabled": <bool>}`, 200 with the row),
`DELETE .../mine/{name}` (204) and `GET .../mine/{name}/document` (`SKILL.md` as `text/plain`,
`nosniff`) answer 404 `error_type: "not_found"` for anything but the owner's own Skill. None takes
an `Idempotency-Key`. A `/skill:` request for a turned-off Skill no lower tier serves is
`invalid_request`.

#### Trace export

A host tool with no server surface: `make export-traces` runs `scripts/export_traces.py` with
`ARGS`, reading PostgreSQL in one read-only transaction. It honours Conversation Contribution.

- **Raw** (default): one JSONL record per Run on stdout or `--out` (mode 0600), ids as stored.
  `--since`/`--until` (Run creation), `--limit` (default 1000), `--run-id`, `--owner`, `--dedupe`
  (newest Run per request fingerprint).
- **Dataset**, `ARGS="--dataset DIR"`
  ([ADR 0010](adr/0010-separate-run-blob-plane-from-operational-state.md)): `train.jsonl`,
  `eval.jsonl`, `datasheet.json` in a new or empty directory (0700, files 0600). Whole Sessions,
  every finished Run; `--owner`, `--since`, `--until` apply to a Session by when it began;
  `--limit`, `--run-id`, `--dedupe` and `--out` are refused. Owner, `submitted_by`, Session, Run,
  Entry, Child, tool intent/attempt, compaction, steer and fork-lane ids are replaced by
  HMAC-SHA256 under `DLIGHTRAG_EXPORT_KEY` (at least 32 characters; required); the same key
  gives the same pseudonyms. Text is not scrubbed. A Session is in `eval` when a hash of its id is
  below `--eval-fraction` (0.10). The same database, key and options write byte-identical JSONL.
  `datasheet.json` states selection, consent, counts, time window, label distribution,
  exclusions, split, key fingerprint, file SHA-256s, how times are measured, and limits.

A record is one Run: `schema_version` (6), `split` (null in raw mode), `run`, `input`, `routing`,
`session`, `steps`, `children`, `evidence`, `session_notes`, `result`, `labels`.

| Field | Content |
|---|---|
| `run` | Status, stop reason, error kind (never the message), `created_at`, `started_at`, `finished_at`, `duration_seconds` |
| `routing` | Model fingerprints, context policy revision, agent Lane and source Lane, fork entry; null without a routing record |
| `steps` | The entries this Run wrote: `sequence`, `entry_id`, `parent_entry_id`, `type`, `schema_version`, `timestamp`, `payload` (without `provider_state`), `tool` (`started_at`, `ended_at`, `duration_ms`, each null when unknown). Assistant and compaction payloads carry `call` (model, parameters, prompt digests, `queued_ms`, `duration_ms`), absent on older steps |
| `session` | `id`, `head_entry_id`, and `carried`: chain entries above the first step that no exported Run wrote, whole, root first |
| `children` | Nested episodes tied to the spawning call by `parent_call_id` |
| `evidence` | Ledger snapshots by digest and locator, no passage text |
| `result` | `{"sources": [...]}` cited with passages, or null |
| `labels` | `agent`, `sequence`, `value`, `reasons`, `note`, `given_at`; never a score |

## Contexts

`contexts` always contains `chunks`, `entities`, and `relationships`. Public REST/Web responses
use image routes rather than inline base64; in-process internals may carry bounded `image_data`
for model use.

### Chunk

```json
{
  "chunk_id": "abc123",
  "reference_id": "1",
  "file_path": "report.pdf",
  "content": "Page text...",
  "page_number": 2,
  "image_url": "/images/default/abc123?size=full",
  "thumbnail_url": "/images/default/abc123?size=thumb",
  "image_mime_type": "image/png",
  "relevance_score": 0.87
}
```

| Field | Meaning |
|---|---|
| `chunk_id` | Unique chunk ID |
| `reference_id` | Document-level citation ID |
| `file_path` | Display basename, not provenance or download authority |
| `content` | Chunk text |
| `page_number` | Optional 1-based display page |
| `image_url`, `thumbnail_url`, `image_mime_type` | Optional visual route metadata |
| `relevance_score` | Optional 0–1 rerank score |
| `metadata` | Extra metadata |
| `_workspace` | Source workspace for federated retrieval |

### Entity And Relationship

Entity rows contain `entity_name`, `entity_type`, `description`, `source_id` and optional
`reference_id`. Relationship rows contain `src_id`, `tgt_id`, `description`, `source_id` and
optional `reference_id`. `source_id` is a comma-separated list of supporting chunk IDs.

## Sources

A source groups one document's chunks in citation-index order:

```json
{
  "id": "1",
  "title": "report.pdf",
  "type": "file",
  "source_uri": "local://default/docs/report.pdf",
  "download_url": "/files/raw/doc-a1b2c3?workspace=default",
  "cited_chunk_ids": ["abc123"],
  "chunks": [{
    "chunk_id": "abc123",
    "chunk_idx": 1,
    "page_number": 2,
    "content": "Page text...",
    "image_url": null,
    "thumbnail_url": null,
    "highlight_phrases": null
  }]
}
```

- `source_uri` is stable provenance. `download_url` is an authorized projection
  (`/files/raw/{document_id}` for REST, `/web/api/files/raw/{document_id}` for Web); MCP
  payloads leave it null.
- `retrieve` returns all retrieved sources; `answer` returns cited sources only and sets
  `cited_chunk_ids`.
- Projecting a historical result does not re-authorize its source: the live download and visual
  routes return 404 once a document is hidden.
- `access` (`read`: the Run opened the original; `copied`: it copied it into its workspace;
  `excerpt`: it saw only what a search returned) is on an `answer` source whose Run recorded it
  in `source_access` (the entry names its `source_uri` or one of its `given_urls`). It is absent
  for an unnamed source, a source with no public address and a result settled before the record
  was kept, and `retrieve` never states it. REST, MCP and an Artifact's presentation carry it;
  the Web carries it on each source (whose address is `source_url`) and draws a read-only mark.

## Citations

`references` is the compact `{id, title}` projection of validated cited sources. Inline
citations are `[3]` (document 3) or `[1-2]` (document 1, its second chunk): find source
`id: "1"`, then chunk `chunk_idx: 2`. `page_number` helps navigation but does not affect
validity.

Markers are recognized in Markdown prose. Code, math, escaped brackets, existing link and image
contents and reference definitions stay literal, and a real reference link such as
`[official][1]` with a `[1]: ...` definition takes priority. Validation, source selection,
highlights and browser badges share this reading. Finalization preserves surrounding Markdown and
ordinary `References` sections and removes only invalid markers.

Visual bytes are read through authenticated routes. Full and thumbnail reads return 404 when the
chunk has no attributable, currently finalized Product Document; cached thumbnails do not bypass
that check.

| Interface | Reference |
|---|---|
| REST | `/images/{workspace}/{chunk_id}?size=thumb\|full` |
| Web | `/web/api/images/{workspace}/{chunk_id}?size=thumb\|full` |
| MCP | REST-style URL when a reachable REST route exists; no MCP binary stream |
| Application | Render references; internals may also expose `image_data` |

## Multimodal Inputs

Answer attachments carry question-local documents and images
(`-F 'attachments=@photo.png'` in the [REST](#retrieval-and-answer) examples). `query_images` is only visual retrieval
against the knowledge base:

```json
{
  "query": "diagrams like this",
  "query_images": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,<base64>"}}
  ]
}
```

Image support is a deployment capability: discover it through REST `GET /health`, MCP
`get_capabilities`, or `await application.answers.runs.capabilities()`. Unsupported or unknown
image input fails closed with `current_images_unsupported` or `answer_image_capability_unknown`.

Effort levels are a capability of the caller: MCP `get_capabilities` reports them as
`answer_agent_effort_levels` and the Web bootstrap as `agent_effort.levels`. Levels the answering
model cannot express or above the caller's `agent_effort_ceiling` are absent, and a deployment
whose answering role sets reasoning through raw model kwargs offers none, as does an unreadable
ceiling policy. An `effort` among the three levels but outside that set is accepted: it runs at
the nearest level that applies or is ignored, and the trace's `agent_effort` records which.

## Workspace And File Management

| Route | Contract |
|---|---|
| `GET /workspaces` | The authorized workspace catalogue ordered by id: `limit` (default 50, maximum 100) and a sealed cursor; `{workspaces, records, next_cursor}`. Access filtering follows paging, and the encrypted cursor names no row the caller cannot see. MCP `list_workspaces` returns the first 50 plus `has_more`. |
| `POST /workspaces` | Create an empty workspace attributed to the caller (201; duplicate 409). |
| `GET /workspaces/{workspace}/storage` | Operator storage and promotion state. |
| `POST /runs/corpus/reset` | Corpus Reset, keeping Workspace identity and history. |
| `POST /runs/corpus/delete-workspace` | Delete an explicitly named, registered, non-default workspace (404 once gone). Like reset, it may name the Workspace's waiting mutation as `supersedes_run_id`. |
| `GET /files` | Processed files of one workspace. |
| `POST /runs/corpus/delete` | Durable deletion by exact path, name or document ID. |
| `GET /files/failed` | Failed documents. |
| `POST /runs/corpus/retry` | Retry exact document IDs or `all_retryable`. |
| `GET /files/raw/{document_id:path}` | Stream or redirect one authorized source. |
| `POST /metadata/search` | Matching document IDs. |
| `GET /metadata/{doc_id}` | One document's metadata. |
| `POST /metadata/{doc_id}` | Merge nonempty custom metadata. |

```bash
curl -X POST http://localhost:8100/workspaces \
  -H 'Content-Type: application/json' \
  -d '{"workspace":"Research Notes"}'

curl -X POST http://localhost:8100/runs/corpus/reset \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: reset-research-notes-1' \
  -d '{"workspace":"research_notes"}'
```

Deletion, reset and Workspace Delete are durable Run actions, not direct mutation routes.

- Every Corpus Mutation, ingest and uploads included, needs a Workspace the catalogue lists: one
  never created or deleted is refused before anything is staged (404 on REST and MCP), and an
  unreadable catalogue refuses with 503. The Web files routes (listing, upload, delete,
  failed-file recovery) answer 409 from their own catalogue check.
- A retried idempotency key returns its Run first for a delete, retry, reset, Workspace Delete or
  remote ingest. A local source or upload is identified by the bytes it stages, so a retry after
  its Workspace is gone is refused like a new submission.
- A Run accepted while its Workspace was being deleted runs after the delete and fails as
  `workspace_not_found` before any effect.
- Reset keeps the Workspace registry, access scope and history. Workspace Delete also removes the
  Workspace from the catalogue and cancels mutations queued behind it; Runs and Conversations
  stay. Either may supersede one mutation waiting for repair.

Web Files uses a workspace-bound sealed keyset cursor, default 50 (maximum 100), ordered by
`updated_at DESC, id ASC`. A processed row appears only after Product Document finalization; an
ingest finalizes each document as soon as LightRAG settles it, so rows appear one by one. The
failed-files view stays available for repair regardless of publication.

## Model Catalogue And Profile Memory

| REST route | Contract |
|---|---|
| `GET /models/catalogue` | Effective runtime overlay with revision. |
| `PUT /models/catalogue` | Upsert one complete endpoint profile under optimistic revision; needs `models.manage`. |
| `DELETE /models/catalogue` | Remove one overlay entry under optimistic revision; needs `models.manage`. |
| `GET /memory` | Active records, newest first, `limit` 1–100 and sealed cursor; each names `kind`, `origin_kind` and `scope` (the Skill whose work it holds in, or null). |
| `POST /memory` | Remember one record of kind `preference`, `fact` or `experience`; may name a `supersedes_id`. |
| `POST /memory/fuse` | Replace 2–10 active records with one supplied sentence; `kind` is required when they differ. |
| `GET /memory/runs/{run_id}/changes` | What one Run's writers left that is still active, oldest first: `{changes: [{memory_id, kind, body, scope, action, change_id, writer}]}`; `action` is `add`, `update` (a remember that named a predecessor) or `fuse`, `writer` `agent` (the Agent's tool) or `conversation` (the Session Memory Pass). A record since forgotten, corrected, merged, restored by an undo or past retention is not listed. Owner-scoped; empty, not refused, while Memory is off. |
| `DELETE /memory/{memory_id}` | Forget a record. |
| `POST /memory/changes/{change_id}/undo` | Apply the compensating undo. |
| `GET\|PUT /memory/settings` | Read or change the owner's switch (body `{enabled}`). |
| `POST /memory/clear` | Clear the owner's records; 204. |

- `POST /memory`, `POST /memory/fuse`, `DELETE /memory/{memory_id}` and
  `POST /memory/changes/{change_id}/undo` need an `Idempotency-Key` (1–255 characters, 422
  without it), as do the Web's routes of the same names (the Web has no fuse route);
  `POST /memory/clear` and `PUT /memory/settings` do not.
- A memory or change id (and `supersedes_id`, `memory_ids` entry) is a UUID; anything else is 422
  before storage, on the Web too. A well-formed id no record has is a receipt with `outcome`
  `unchanged` (forget) or `conflict` (undo, fuse, superseding remember).
- A fuse receipt's `memory_ids` lists the new record first, then the superseded sources;
  `supersedes_id` is null. Request validation refuses fewer than 2 or more than 10 ids and a body
  outside 1–500 characters (422); a repeated id, mixed kinds without `kind` or sources of
  different scopes are 409; a source not the owner's or not active, or a body another active
  record holds, is `outcome: "conflict"` and changes nothing.
- Cursors are sealed and owner scope is an authenticated predicate; an invalid cursor is 422.
  With Memory off, only reading and changing the setting work.

The Web serves the same list as `GET /web/api/memory` for Settings (a record with `origin_kind`
`session_pass` is labelled as learned from a conversation) and the same Run changes as
`GET /web/api/memory/runs/{run_id}/changes` for the notice under an answer: an `update` or `fuse`
is undone with `POST /web/api/memory/changes/{change_id}/undo`, an `add` with
`DELETE /web/api/memory/{memory_id}`. A record the pass wrote names the Run whose success
scheduled it as its provenance `run_id`.

**Records.** A `preference` is what the owner wants of an answer, a `fact` what the owner is like,
and an `experience` what the agent learned about its own work. A record may hold in one kind of
work only, its `scope`: a Skill name, given once by the Session Memory Pass to an experience it
adds. A correction keeps the scope, a fuse across scopes is refused (409), and neither
`memory_remember`, `POST /memory`, `POST /memory/fuse` nor the MCP write tools take a scope or
a quote.

**Recall** injects two labelled sections into the answering request, each line `- (preference,
2026-10-17 14:00) ...` with the time the record was last written in UTC, sharing an
8,000-character budget, each section oldest first ([ADR 0045](adr/0045-profile-memory-is-maintained-per-session-and-owned-across-them.md),
[Session Memory Pass](retrieval-answer.md#session-memory-pass)):

- **Relevant to this request**, filled first within half the budget: the ten best records of any
  kind with evidence they bear on the question (a word-for-word restatement, a shared content
  word, or embedding similarity at or above the model's calibrated floor).
- **Standing memories**: the newest preferences and experiences not already shown, in what is
  left; the block says how many it did not show.
- A scoped record (`(experience for <scope>, time)`) is recalled only once a Run of the Session
  has loaded that Skill; a Run that loads one gets them with the `load_skill` result.
- A record the pass wrote from the owner's words shows them on a second line
  (`  owner said: "…"`, at most 120 characters, in the owner's language). Kind, time, scope and
  quote count toward the budget.
- Words are matched by BM25 in every language the owner's facts are in (jieba for Chinese,
  stemming and stopwords for the profile languages). Without `pg_jieba` Chinese facts are indexed
  under `simple`; without `pg_textsearch` there is no BM25 index and facts need an exact
  restatement or embedding similarity. Only `voyage-multimodal-3.5` has a floor (0.35 at 1,024
  dimensions); with other models, and when the query embedding misses its two-second deadline,
  facts are recalled by their words.

The Agent's memory tools are `memory_remember`, `memory_forget`, `memory_undo` and
`memory_lookup`; a Child holds only `memory_lookup`. `memory_lookup` (the Agent's and the MCP
one, which reach every scope) also lists the ten newest other memories with their ids; each MCP
record is `{memory_id, kind, body, written_at_utc, quote, scope}` (`YYYY-MM-DD HH:00`, null when
there is none). `memory_forget` and `memory_undo` take an id or the exact body; an unknown one is
an error that points to `memory_lookup`, and so is an undo of a forgotten or replaced memory
(a forget of one says so). A malformed id is refused as invalid arguments before storage. MCP
adds `memory_fuse`, which the Agent never holds, and its `memory_undo` names a change id.

### Profile Memory Package Internals

[Domain Language](domain-language.md) keeps only **Memory Record** and **Session Memory Pass** as
product vocabulary. The mechanics of `packages/memory` use these internal terms:

- **Memory Subject**: the host-bound owner identity that scopes every store operation (JWT owner,
  deployment owner under `none`/`simple`, or stdio MCP `--subject`), never a model argument.
- **RecallResult**: the structured recall outcome (relevant and standing sections sharing one
  budget, filtered by active Skill scopes), not a rendered prompt fragment.
- **Memory Operation**: one host-bound, owner-scoped `remember`, `forget`, `undo`, `fuse`,
  `recall`, `lookup`, `browse` or `clear` request with an idempotency key and trusted provenance;
  the tools that ask for one are
  `memory_remember`, `memory_forget`, `memory_undo` and `memory_lookup`.
- **Memory Fusion**: one atomic operation superseding 2–10 active records with one sentence (from
  the Session Memory Pass, Settings or MCP, never an Agent tool).
- **Memory Undo Addressing**: compensating one change (by `change_id` over REST/MCP, or by active
  `memory_id` or exact body from the Agent's `memory_undo`); an undo writes a restored record and
  cannot itself be undone.
- **Memory Operation Receipt / Journal**: the replay-stable outcome (`change_id`, action, affected
  ids, provenance, links) committed atomically with record transitions.
- **Memory Record Lifecycle**: `active → superseded` or `active → forgotten` (idempotent
  tombstone kept under the shared retention floor; `POST /memory/clear` erases records and journal
  without touching conversation history).

## Model Connections

A [Model Connection](security.md#model-connections) is an endpoint and the keys that call it.
Every route needs `models.manage`, which ordinary callers never hold; the browser serves the same
routes and payloads under `/web/api` (`/web/api/models/connections` and below) for Settings'
Models page. They are not MCP tools
([ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)).
A Run resolves its Connection's current keys on each call, so a rotation reaches a Run under way
and a revoked Connection fails its next call as `model_connection_revoked`. A Connection the
published [Model Bindings](#model-bindings) call cannot be retired. Credentials belong in `keys`
and `headers`, never in the `base_url`'s path or query.

| REST route | Contract |
|---|---|
| `GET /models/connections` | Oldest first: `{connections: [{connection_id, name, host, state, secret_version, key_tag, last_check, created_at, created_by, updated_at, updated_by}]}`. `host` is the endpoint's host and port (null for an SDK default); `state` `active`, `retired` or `revoked`; `last_check` `{at, outcome: ok\|failed, latency_ms, error_class}` or null. A secret is write-only: no response carries a key, header value or envelope. |
| `POST /models/connections` | Create from `{name, base_url, keys: [..], headers: {..}}`; 201. `base_url` null means the SDK's own endpoint, otherwise it passes `models.endpoint_policy`; it never changes. 422 for a refused endpoint, name, key or header. |
| `GET /models/connections/{connection_id}` | One Connection; 404 for an unknown id. |
| `PATCH /models/connections/{connection_id}` | Rename: `{name}`. |
| `POST /models/connections/{connection_id}/rotate` | Replace the secret, one version on: `{keys, headers, use?}`, or `{key_slots, headers, keep_headers, use?}` with 1–16 slots `{keep: <6-hex key_tag>}` or `{replace: <key>}` (exactly one of `keys` and `key_slots`; `keep_headers: true` keeps the stored headers, needs `key_slots` and excludes `headers`). Answers `{connection, failures}`. It is checked for `use`, or for every wire the published bindings call it over, and saved even when a check fails (`failures`: `{where, error_class}`, `where` null for a `use` the bindings do not make; nothing to check leaves `last_check` null). 422, saving nothing, for a `use` the Connection cannot serve (a fixed-host Web adapter on another endpoint, a key pool for a one-key wire, headers the wire cannot send). 409 when it changed meanwhile or is not `active`. |
| `POST /models/connections/{connection_id}/check` | One real call over the wire `{use}` names; answers the Connection with its new `last_check`. A `use` is `{kind: chat, provider, model, api_family?, structured_output?}`, `{kind: embedding, provider, model, dim}`, `{kind: rerank, strategy, model}` or `{kind: web, adapter: exa\|tavily\|deepseek}`. |
| `POST /models/connections/{connection_id}/retire` | Retire an `active` Connection; its secret stays until a later change erases it. |
| `POST /models/connections/{connection_id}/revoke` | Erase the secret now and mark it `revoked`, which is final. |

## Model Bindings

[Model Bindings](security.md#model-connections) say which Connection's model each role calls and
with what options. Every route needs `models.manage` and is served under `/web/api` as well. A
reader replica reads them and cannot publish. An Answer, Retrieval or Corpus Mutation Run pins
the head revision at acceptance and resolves its models through it to the end
([ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)).
A document is `{chat: {default, roles: {extract, keyword, query, vlm}}, embedding, rerank, web:
{search, extract}}`: a chat role is a complete assignment or `"inherit"`, an assignment names its
`connection` and states the engine's options without `api_key`, `base_url` or request headers, and
an omitted option takes the engine default and is written into the revision. A revision is
`sha256:` over the document's canonical JSON.

| REST route | Contract |
|---|---|
| `GET /models/bindings` | The head: `{revision, document, connections, uses}` with the Connections it calls and, per id, the places that call each (a rerank turned off calls none). `revision` and `document` are null before the first publication; `document` alone is null when this release cannot read the head, and publishing over that `revision` replaces it. |
| `GET /models/bindings/revisions` | Newest first: `{revisions: [{revision, parent_revision, published_at, published_by}]}`. |
| `GET /models/bindings/revisions/{revision}` | One revision with its `document`; 404 if never published. |
| `DELETE /models/bindings/revisions/{revision}` | Delete an unused historical revision; `{deleted}`, with a `delete` audit row. 404 absent; 409 `bindings_revision_in_use` when it is the head or pinned by a `queued`/`running` Run; 503 on a read-only replica. |
| `POST /models/bindings/revisions/prune` | Delete every unused non-head revision in one transaction; `{deleted, kept_in_use}` (non-head revisions kept for in-flight Runs), with a `prune` audit row each; 503 on a read-only replica. |
| `POST /models/bindings/publish` | Publish `{expected_revision, document}` over the head the writer read (null before the first) and answer `{revision, document, connections, uses, published}`; `published` false where the document is already the head. Refuses at the first failing step with 422 and `results: [{where, step, reason}]`: `validation` (refused schema, an empty model name, a missing or inactive Connection or one that cannot serve its use, or a document that would not read back as written, such as `-0.0`; in `model_kwargs` and `agentic_model_kwargs` a whole-number float is stored as the integer), `catalogue` (an unresolvable reasoning level), `embedding` (a model or dimension that would move stored vectors, or Memory's column, to another space, naming each workspace and vector target), `live_check` (the real call over a wire the head does not already make). 409 `bindings_revision_conflict` when the head moved, naming the current one; 503 when the vectors' recorded baselines cannot be read (try again). |
| `POST /models/bindings/restore` | Publish an old revision again: `{revision, expected_revision}`, checked and answered as any publication, keeping its revision; a Connection it names that is gone, retired or revoked is a 422 listing each place; 404 only for a revision never published. |

## Notices (Web Inbox)

A Notice is a typed pointer at durable state that waits on an owner or the deployment's
administrators ([ADR 0042](adr/0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md);
types under [Notices](#notices)). The inbox is Web-only; writes carry the double-submit CSRF token
(`X-CSRF-Token`). Every route is scoped to the signed-in owner, plus deployment Notices for a
caller with `deployment_notices.read`.

| Web route | Contract |
|---|---|
| `GET /web/api/notices?state=open\|resolved&locale=&cursor=&limit=` | `{notices, next_cursor}`, newest opening first, rendered server-side in `locale` (`en` default, `zh`); `limit` 1–200 (50). A Notice is `{notice_id, type, audience, severity, title, body, target, resolution, opened_seq, opened_at, last_raised_at, occurrences, resolved_at, read}`. |
| `GET /web/api/notices/summary` | `{unread: {action, alert, info}}` for open Notices; the sidebar badge counts `action + alert`. |
| `POST /web/api/notices/{notice_id}/read` | Mark read for this reader (204); 404 if unseen. |
| `POST /web/api/notices/read` | Mark read every open Notice opened at or before `{up_to_opened_seq}` (204). |
| `POST /web/api/notices/read-target` | Mark read every open Notice targeting `{kind, ref}` (resolving `ends_when_read` types) and answer `{unread: {action, alert, info}}`. |
| `POST /web/api/notices/{notice_id}/done` | Resolve a `reader`-resolved Notice for its whole audience (204); 409 for a `producer`-resolved one; 404 if unseen. |
| `PUT /web/api/push/subscription` | Register or renew `{endpoint, keys: {p256dh, auth}, locale}` (CSRF) and answer `{subscription_id}`. An endpoint belongs to one owner: registering removes it from any other. 422 outside `notices.push.endpoint_hosts`, 503 when Web Push is disabled. |
| `DELETE /web/api/push/subscription` | Delete the caller's `{endpoint}` subscription (204, CSRF). |
| `GET /web/notices`, `GET /web/notices/{notice_id}` | Page routes: the Web shell with the Notices dialog open (focused on `notice_id`). |
| `GET /web/sw.js` | Web Push service worker scoped to `/web/` (`push` and `notificationclick` only; no `fetch` handler, no cache). |
| `GET /web/manifest.webmanifest` | Manifest (`start_url` and `scope` `/web/`, `display: standalone`, 192px and 512px PNG icons). |

## Runtime Policies

A Runtime Policy is a setting an administrator changes while the deployment runs. It is kept in
PostgreSQL and read on every request that depends on it, so a change holds on the next request of
every API process, with no restart. It is not in `config.yaml`, which is read when a process
starts ([Configuration](configuration.md#configuration-ownership)). The Web is its only surface:
Settings, Runtime policies, for a caller with `runtime_policy.manage`.

| Web route | Contract |
|---|---|
| `GET /web/api/runtime-policies?locale=en\|zh` | `{policies: [policy, ...], access_note}`, in registration order, in the language asked for (else English). `access_note` is a sentence, said once, where the deployment has no access rules and so every signed-in user holds `runtime_policy.manage`; else null. Needs `runtime_policy.manage`. |
| `GET /web/api/runtime-policies/{key}?locale=` | One policy. |
| `PUT /web/api/runtime-policies/{key}?locale=` | Replace the whole document; answers the stored policy. 404 unregistered key (never stored), 422 a document that does not fit, 409 a stale version: `If-Match: <version>` (quoted or not) refuses the write if it changed since; without it the write replaces whatever is there. |
| `DELETE /web/api/runtime-policies/{key}?locale=` | Delete the stored document so the policy follows the code default (and later changes to it); kept in history. Answers the default with `version` `"0"`. `If-Match` as for a write. A policy holding none is returned unchanged. |
| `GET /web/api/runtime-policies/{key}/changes?limit=&before=` | Changes newest first (`limit` 1–100, default 20): `{changes: [{change_id, changed_at, changed_by, previous, value}], next_before}`. `previous` is what was replaced (the code default if none stored); `value` null where the default was restored. `change_id` only grows and is the cursor; `next_before` null on the last page. |

A policy is `{key, title, description, consequence, targeted, shape, default, policy, version,
updated_at, updated_by, unreadable}`. `description` says what it governs, `consequence` what a
change does to what is already there (or null). `policy` is the document held now, `default` the
one held until one is written. `version` is what `If-Match` names: the last write's time to the
microsecond, `"0"` if never written. `updated_at` (UTC, `Z`) and `updated_by` are null then. Where
a stored document no longer fits, `policy` is null and `unreadable` says why (the refusal's
position, never the input); it is listed, never read as its default, and replaced by writing a
valid one.

`shape` tells a form how to draw the document and is derived from the validating model, so a new
policy is listed with a form and no other change. Its closed vocabulary: `boolean`; `integer` and
`number` (with `minimum`, `maximum`, `exclusive_minimum`, `exclusive_maximum` where stated);
`string` (`min_length`, `max_length`); `choice` (`options`); `nullable` (`of`, and `none_label`,
such as "no limit"); `list` (`item`, `max_items`); `object` (`fields`, each `name`, `title`,
`description`, `required`, `default`, `shape`); `targeted` (`value`, `max_rules`,
`claim_max_length`, `match_max_length`); and `json`, edited as text. A client reads an unknown
kind as `json`.

`runtime_policy.manage` is deployment-wide and `common_user` does not hold it: `admin` over every
workspace, or a rule naming the action over every workspace, does
([Security](security.md#actions-and-presets)). With no `access.control.rules` every signed-in
caller holds every action, so anyone signed in may read and change the policies (`access_note`).
The caller's user id is kept as `updated_by`; every write is kept with the document it replaced in
`dlightrag_runtime_policy_changes` (the newest 100 per policy, none older than a year:
[Retention](trust/retention.md)). A stored document that no longer validates answers 503 wherever
it decides a request until an administrator `PUT`s a valid one: the rating routes for
`answer_feedback`, a new Answer submission for the others read at acceptance. A keyed replay of an
accepted Answer is answered without reading a policy, and the bootstrap still loads, with no
thumbs and no effort.

| Key | Value | Code default | Decides |
|---|---|---|---|
| `answer_feedback` | `true` or `false` | `true` | Whether an owner is offered the thumbs under an answer ([Answer Feedback](web-theme-design.md#answer-feedback)). |
| `agent_effort_ceiling` | `"low"`, `"high"`, `"max"` | `"max"` (no ceiling) | The highest effort an Answer's agents run at, for the callers it reaches ([Request Fields](#request-fields)). |
| `active_answer_runs` | whole number ≥ 1 or `null` | `null` (no limit) | Answers one owner may have queued or running at once. |
| `sandbox_egress` | `"open"`, `"allowlist"` | `"open"` | Whether the Agent's sandboxes reach the public network or only `answer.agent.sandbox.egress_allow`; non-public ranges are denied either way. Pinned into the Run. |
| `notices` | strict object: `push` (bool), `push_coalesce_seconds` (0–3600), `push_hourly_cap` (1–60), `retention_days` (7–3650) | `{"push": true, "push_coalesce_seconds": 120, "push_hourly_cap": 6, "retention_days": 90}` | [Notices](domain-language.md#notices): how long a resolved one is kept (`retention_days`), and Web Push. Deployment-wide, no rules; a `PUT` replaces all of it; unreadable stops the sweep from deleting. |
| `conversation_messages` | strict object: `wake_chain_limit` (1–1000), `wake_per_hour` (1–10000), `wake_per_conversation_per_hour` (1–10000) | `{"wake_chain_limit": 20, "wake_per_hour": 60, "wake_per_conversation_per_hour": 12}` | Messages one conversation sends another ([ADR 0019](adr/0019-turn-accurate-forking-and-the-carry-point.md)): chain length before the next is only delivered (a turn a person or Schedule starts resets it), wakes per hour per owner and per conversation. No rules; pinned into an Answer Run. |
| `agentspace_retention` | strict object: `snapshot_history` (1–200), `working_tree_days` (1–365) | `{"snapshot_history": 32, "working_tree_days": 7}` | The committed file snapshots a conversation keeps besides each branch's head, trimmed when its next Run settles, and the days a finished Run's working tree, or a head tree with no Session, stays on disk ([Retention](run-runtime.md#retention)). No rules; read where judged. |
| `standing` | strict object: `max_age_days` (1–3650) | `{"max_age_days": 30}` | How long an identity kept with no one present is trusted since its person confirmed it (a Schedule, a conversation's record of its last speaker, a push subscription). No rules; read where judged ([Security](security.md#source-of-truth-and-revocation)). |

A targeted policy's document is a default and ordered rules:

```json
{
  "default": true,
  "rules": [{"claim": "email", "value": "someone@example.com", "then": false}]
}
```

`then` has the policy's value type: a bool, a level, or a count or `null` (unlimited). A rule
applies to a caller whose verified JWT claim `claim` is `value` or holds it among several, as an
Access Rule matches; the first match decides, else the default. Where no JWT is verified (`none`,
`simple`) only the default applies. At most 100 rules, a `claim` of 1–64 and a `value` of 1–256
characters (trimmed), and no other field. A policy nobody has written holds its code default
(`{"default": true, "rules": []}` for `answer_feedback`).

`agent_effort_ceiling`, `active_answer_runs` and `sandbox_egress` name a caller: they are read
once when an Answer is accepted and kept in the Run (`policies`), so a change reaches the next
submission and never an accepted Run
([ADR 0042](adr/0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)).

**Triggered Runs.** A queued message, a goal's next round, a resumed goal and a turn a message
woke have no caller to read the policies for. They take the narrower (lower ceiling, smaller
active-run limit, allowlist over open) of the values the conversation's newest Run kept and what
the trigger holds: for queued words, the reader's when queued; for a resumed goal, the policies
for the person resuming (which also confirms their identity); for a woken turn, the sending Run's.
So a chain is never wider than the person's Run it continues. A goal's own next round and a turn
that only comes due follow the record. The limit is enforced anew, so queued words wait while it
is reached. A conversation whose newest Run kept no record starts nothing a message wakes until a
person's turn records one; words a person queued and a round a person's command made use that
person's values. A goal's first round is read for the person who commanded it, or for the
Schedule's identity when the clock starts it.

The record also keeps what the access rules looked at of the person (`policies.standing`). A Run
nobody submits asks the current rules with it which of its workspaces the owner may still query
([Security](security.md#source-of-truth-and-revocation)): it takes those, and is not started if
none is left. A Schedule Fire past the trust age is skipped (`skipped_standing`), not paused.

**Active-run limit.** It counts the owner's Answer Runs `queued` or `running` (deferred included)
under the lock that admits the Run. At the limit a new submission is refused before anything is
stored: HTTP 429 `{detail, error_type: "unavailable", error_kind: "active_run_limit"}` on REST,
the same kind in the Web command envelope (`kind: "service_unavailable"`, retried with the draft
kept), and `Error [active_run_limit]: …` on MCP. A keyed retry of an accepted submission is still
answered, a lowered limit cancels nothing, and an ended Run makes room. Under `none` and `simple`
authentication every caller is one owner, so the limit is the deployment's. It bounds Answers only
and is separate from the lane's [admission limit](run-runtime.md#admission-limits).

## Schedules

A Schedule is an owner's durable record that starts an Answer Run on the clock
([ADR 0007](adr/0007-unified-durable-runs-and-execution-lanes.md)). The owner creates, edits,
pauses, resumes, runs and deletes it here; the Agent does the same (except running it) through its
own tools on a turn a person started, never with a goal or a token ceiling. Every route is
owner-scoped (another owner's Schedule is 404). Creating, editing or resuming makes the caller the
identity its fires act as, confirmed then. A Schedule the Agent or the deployment makes uses the
identity of the owner's latest turn, confirmed when that turn presented it.

| REST route | Contract |
|---|---|
| `GET /schedules` | `{schedules: [Schedule], default_max_tokens_per_day}`: the owner's Schedules and a new one's daily token ceiling. |
| `POST /schedules` | Create an active Schedule; 201. |
| `GET /schedules/{schedule_id}` | One Schedule. |
| `PATCH /schedules/{schedule_id}` | Change the parts named; 200. |
| `DELETE /schedules/{schedule_id}` | Delete it and its Fire history; 204. Conversations its Runs wrote stay. |
| `POST /schedules/{schedule_id}/pause` | Stop firing until resumed; pausing a paused one changes nothing. |
| `POST /schedules/{schedule_id}/resume` | Fire again, as the caller; replays no slept slot beyond the one late fire its grace window allows. |
| `POST /schedules/{schedule_id}/run` | Fire once now, under every rule a clock fire meets, and answer the Fire (`state` says what became of it). External trigger, below. |
| `GET /schedules/{schedule_id}/fires` | `{fires: [Fire], next_cursor}`, newest slot first, `limit` 1–200 (50). |
| `POST /schedules/preview` | `{zone, slots: [{at, local}]}`: the next five slots of a cadence (`check: true` for a cadence carrying a check, which may recur as often as `schedules.min_check_interval_minutes`, else `schedules.min_interval_minutes`). Stores nothing; its 422 is what saving would answer. |

**Schedule object:** `{schedule_id, name, prompt, workspaces, target, conversation_id, zone, cron,
at, max_tokens_per_day, goal_max_rounds, independent, state, pause_reason, next_fire_at,
created_at, updated_at, changed_by, change_reason, check}`. It never shows the identity it acts
as; times are UTC ISO 8601 with `Z`.

| Field | Meaning |
|---|---|
| `target`, `conversation_id` | `new_conversation` or `same_conversation`; the one conversation a `same_conversation` Schedule keeps after its first fire |
| `cron`, `at`, `zone` | Five cron fields read on the wall clock of the IANA `zone`, or one UTC instant; the other is null |
| `state` | `active`, `paused` or `completed` (a fired single time, or ended by its own Run) |
| `pause_reason`, `change_reason` | Why the platform paused it (null if its owner or Run did); the Run's line for moving its next look, pausing or ending it (null once anyone else changes it) |
| `next_fire_at` | Null when nothing is left to fire |
| `goal_max_rounds` | Null unless each fire starts a goal whose objective is the `prompt` |
| `independent` | Its Runs are independent of the owner's other conversations; fixed at creation ([ADR 0019](adr/0019-turn-accurate-forking-and-the-carry-point.md)) |
| `changed_by` | `owner`, `agent` or `system`: who last made, edited or resumed it |
| `check` | Below |

**Create and edit.** `POST /schedules` takes `name`, `prompt`, `workspaces` (at least one),
`zone` and exactly one of `cron` or `at` (with its offset); optional `target` (default
`new_conversation`), `max_tokens_per_day` (default `default_max_tokens_per_day`),
`goal_max_rounds`, `independent` (false). `PATCH` takes any of `name`, `prompt`, `workspaces`,
`zone`, `cron`, `at`, `max_tokens_per_day`, `goal_max_rounds`. Naming `cron` or `at` replaces the
cadence, naming only `zone` moves its recurrence; any cadence change recomputes `next_fire_at`.
Goal-or-not, `target` and `independent` are fixed (an edit naming `independent` is refused), a
completed Schedule takes no edit, and unnamed fields are refused.

**Refusals.** Workspaces need `workspace.query` at creation (403, nothing stored) and again at
every fire. A bad cadence (does not parse, under the minimum interval, not in the future), unknown
zone or out-of-bounds field is 422. A change the state disallows (edit, pause or resume of a
completed one, run while the previous Fire is under way) and the per-owner cap on active
Schedules (`schedules.max_active_per_owner`, counted at create and resume) are 409.

**External trigger.** `POST /schedules/{schedule_id}/run` is how something outside the product
triggers a Schedule ([ADR 0007](adr/0007-unified-durable-runs-and-execution-lanes.md) §3). It
authenticates like any call (401 unknown caller, 404 not the caller's) and the Run acts as the
caller. The body is optional `{"text": "..."}`, at most 8,000 characters and no NUL (422 if
longer, not cut; empty is none), given to the Run after the prompt as data between two marker
lines under a sentence saying an external call carried it and it is not the owner's instruction.
The Fire's `origin` is `external`. Unlike the owner's Run now it does not run a paused or
completed Schedule (409); it is 409 while a Fire is starting or working; and it takes at most
`schedules.external_triggers_per_hour` (12) calls an hour, after which 429 `error_kind`
`schedule_trigger_limit` with `Retry-After`. The Web's `POST /web/api/schedules/{id}/run` is the
owner's hand: `manual`, no text, not counted.

**Check commands.** `check` is null unless the Schedule carries a check command: shell the Agent
wrote that each slot runs in the sandbox in place of a Run, starting one only when it prints
something ([ADR 0007](adr/0007-unified-durable-runs-and-execution-lanes.md) §3). It reads
`{command, last_at, last_result, last_note, checks_today, seconds_today, limit_seconds,
failures, held}`: `last_result` is `quiet`, `started`, `held`, `failed` or `skipped` (null before
the first); `last_note` is why it failed or did not run, or the end of its standard error;
`checks_today`/`seconds_today`/`limit_seconds` follow
`schedules.max_check_minutes_per_day`; `failures` counts consecutive ones; `held` says output
waits for a Run to be allowed. The command is not settable on these routes (the Agent attaches it
with `create_schedule` or `update_schedule`; the owner stops it by pausing or deleting).

**Fire object:** `{fire_id, schedule_id, slot, state, reason, run_id, conversation_id,
missed_count, last_slot, origin, input_preview, last_error, flag_message, plan, created_at,
updated_at}`. A Schedule keeps its latest `schedules.fires_kept` (200).

| Field | Meaning |
|---|---|
| `state` | `pending`, `started`, `succeeded`, `failed`, `cancelled`, `refused`, `skipped_busy`, `skipped_limit`, `skipped_standing`, `missed`, `check_failed` |
| `reason` | Why a Fire that started nothing did not, or what a failed Run said |
| `missed_count`, `last_slot` | A `missed` Fire stands for `missed_count` slots from `slot` to `last_slot` |
| `origin` | `clock`, `manual` (Web Run now), `external`, or `check` (a check printed; `check_failed` started nothing) |
| `input_preview` | First line (≤ 200 characters) of the check output or external text given to the Run, or null |
| `last_error` | What stopped the latest start attempt of a still-`pending` Fire |
| `flag_message` | The line its Run told the owner with `flag_for_owner`, or null |
| `plan` | What the Run decided about its Schedule: `{kind, at, reason}`, `kind` `next`, `recurrence`, `paused`, `ended`, `check` (check command set or removed) or `watch` (command and recurrence together); `at` null for `paused`, `ended`, `check`; or null |

The Web serves the same operations and shapes under `/web/api/schedules` (`GET`/`POST`,
`GET`/`PATCH`/`DELETE /{schedule_id}`, `POST .../pause`, `.../resume`, `.../run`,
`GET .../fires`, `POST /preview`) for the sidebar's Scheduled row and dialogs, with the
double-submit token on writes. The dialog gives each Fire an outcome: the flag line, "Nothing to
report" for a success without one, or the reason it failed or started nothing, plus the plan.

## Notices

A [Notice](domain-language.md#notices) is a typed pointer at something that needs a person
([ADR 0042](adr/0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)). Each is
raised after the change it tells of commits, and resolved by the producer when the condition no
longer holds, or by its reader where stated:

| Type | Audience | Severity | Raised when | Resolved when | Points at |
|---|---|---|---|---|---|
| `schedule.paused` | owner | `action` | the platform pauses a Schedule (it has a `pause_reason`), such as for failed or refused runs | owner resumes or deletes | Schedule |
| `schedule.unconfirmed` | owner | `action` | a Schedule's Fires start being skipped because its identity is past the trust age | reader (ends when read), a Fire that starts, or an edit, resume or delete of the Schedule | Schedule |
| `schedule.check_paused` | owner | `action` | a Schedule is paused because its check failed several times running | owner resumes or deletes | Schedule |
| `schedule.check_set` | owner | `action` | a Fire's Run sets or replaces the check command (parameters: name, command ≤ 2,000 characters shown as text, recurrence, zone); one open per Schedule | owner opens or marks Done | Schedule |
| `schedule.check_capped` | owner | `info` | checks used the day's sandbox time; at most one a day | owner marks Done | Schedule |
| `schedule.fire_failed` | owner | `info`; `action` for one-time | a Fire ends `failed` or `refused` without pausing (parameters: `error_kind`, never its message) | owner marks Done, a later Fire succeeds, or deleted or paused | Schedule |
| `schedule.flagged` | owner | `action` | a Fire's Run calls `flag_for_owner` with a line of at most 200 characters (the only text of a Run's a Notice carries besides the command; never a link); one open per Schedule | owner opens or marks Done | Run's conversation |
| `goal.blocked` | owner | `action` | a write leaves a goal `blocked` | resumed, cleared or replaced | goal's conversation |
| `goal.completed` | owner | `action` | a goal transitions into `complete` | owner opens or marks Done | goal's conversation |
| `conversation.turn_refused` | owner | `action` | queued words or a wake message were not started for lack of access or an identity past `standing`; once while refused | owner opens or marks Done | conversation |
| `connection.needs_authorization` | owner | `action` | an enabled Personal Connection's refresh records `needs-auth` | works again, authorized, disabled, revoked or deleted | Settings, Connections |
| `models.unavailable` | deployment | `alert`; `action` if `unconfigured` | the Bindings head cannot serve (`/health` `models.state` `unconfigured`, `unreadable`, `sealed_unreadable`) | it can | Settings, Models |
| `models.embedding_mismatch` | deployment | `alert` | a workspace build is refused for a different embedding (one process's finding, per workspace) | the build succeeds or marked Done | Settings, Models |
| `operator.note` | deployment | as given | an operator posts one | marked Done | none |
| `notices.overflow` | owner or deployment | `alert` | an audience holds 200 open Notices and another would be kept | under 200 again | none |

An audience keeps at most 200 open Notices. A raise of an open Notice counts an occurrence; one at
higher severity, or within 24 hours of resolution, reopens it unread. Producers that see a whole
state restate their Notices from durable state at writer start and hourly, so a lost raise or
resolve is repaired (never undoing what happened after the state was read);
`models.embedding_mismatch` is one process's finding and is not restated. A resolved Notice is
deleted `retention_days` after resolution (policy `notices`).

`Application.notices` serves them in process: `reader`, `list` (paged by `before_seq`),
`summary`, `mark_read`, `mark_all_read` (both also end a type that is over once read:
`schedule.unconfirmed`, `schedule.check_set`, `schedule.check_capped`, `schedule.flagged`,
`conversation.turn_refused`) and `done` (409 for a producer-resolved one). Writers deliver
`action` and `alert` openings over Web Push (`Application.push`) on a 15-second loop.

`dlightrag-notices post TITLE [--body TEXT] [--severity info|action|alert]` raises an
`operator.note` (title ≤ 80, body ≤ 160 characters; each post is its own Notice) so host work
outside the product can tell administrators. `dlightrag-notices rotate-push-key` replaces the
sealed VAPID key pair and drops all push subscriptions (browsers re-subscribe on next load). Both
run on a writer, apply the Notices schema if missing, and exit non-zero where nothing was stored
or no key ring is configured.

## Health And Errors

### Health and readiness

`GET /health` is liveness: in-process state with no model, parser, corpus or database I/O, and
HTTP 200 even when degraded.

| Field | Meaning |
|---|---|
| `status`, `rag_initialized`, `service_role` | `healthy` or `degraded`, and this process's role |
| `components` | Fixed sanitized states of `process`, `operational_state`, `run_coordinator`, `cancellation_listener`, `corpus_storage`, `parser`, `providers`, `agent_workspace`, `agent_sandbox`, `database` |
| `warnings` | Fixed sanitized text, when any |
| `answer_image_capability` | Whether answers take images |
| `agent_shell_confinement` | What the Agent's processes run in: `disabled`, `opensandbox:docker`, `opensandbox:kubernetes`, `+kata` with a secure runtime |
| `agent_browser` | `{state: configured\|disabled, endpoints, sandbox, accounts, registration, mailbox}` from configuration alone: it names no endpoint and probes neither pool nor bucket (see [Operations](operations.md#agent-browser-pool), [Agent Mailbox](operations.md#agent-mailbox)). `sandbox` is the configured `chromium_sandbox`; `registration` is the allowance in the [Agent Accounts view](#web) |
| `models` | `{state: ready, revision}`, or `unconfigured`, `unreadable`, `seed_failed` (`failures` of `{where, step}`, at most ten of `failure_count`; reasons go to the log), `embedding_mismatch` (`detail`), `sealed_unreadable` (head `revision`); does not change `status` ([Operations](operations.md#model-configuration)) |

`GET /ready` checks only what durably admits and coordinates Runs: Application Operational State
and the writable Operational State database probe, not the reader corpus, parser or providers. It
answers a fixed-detail 503 when unavailable, single-flighted and memoized for two seconds.

### Error bodies

General errors are `{detail, error_type, error_kind?}`; `error_type` is `validation`, `auth`,
`not_found`, `conflict` (409 and 412), `unavailable`, `configuration` or `internal`. A request
failing validation is 422 whose `detail` names each invalid field and why (`body.query: Field
required`), never echoing values, hand-read parts included (`body.file`, `body.metadata`,
`query.after`, `header.Last-Event-ID`, `header.Idempotency-Key`); OpenAPI documents every 422 with
this body. A refusal of well-formed input keeps the status of its route (400 for the Corpus
Mutation refusals above). REST and MCP Run acceptance answer a reused idempotency key with
`Idempotency key was reused with a different request` (409 on REST); browser commands use their
own envelope.

### Error kinds

Stable answer error kinds, and every other kind, are lower_snake_case strings that clients
compare exactly (the same spelling is `dlightrag.error.kind` in telemetry); a shipped kind does
not change. An input rejection at
acceptance stores nothing and answers HTTP 422 with `error_kind` on REST, `kind:
"invalid_request"` with `error_kind` in the Web envelope, and `Error [kind]: …` on MCP. A failure
that ends an accepted Run is its `error_kind` in `GET /runs/{run_id}` and MCP `get_run`, and the
`kind` of the terminal `error` event.

| Kind | Meaning |
|---|---|
| `current_images_unsupported`, `current_image_limit_exceeded`, `answer_image_capability_unknown`, `answer_input_overflow`, `unsupported_resource_capability`, `answer_resource_invalid`, `unsupported_attachment_type` | Input rejections, raised at acceptance; one found while the Run prepares ends it under the same kind. `answer_input_overflow` also ends a Run whose request is over the model's input limit before sending, with the figures |
| `answer_output_truncated` | The output limit was reached before any answer or tool call and compaction cannot help; retry or lower the effort |
| `answer_context_overflow`, `answer_compaction_failed` | The conversation is past what the model can read: the provider refused an over-window request with nothing left to summarize, or every summary attempt failed. Start a new conversation (the Web localizes the words; reasons are in the log and the failed Operation's detail) |
| `invalid_tool_configuration` | Two tools share a name (a composition fault: 500 `error_type: "configuration"`, else the Run's kind) |
| `run_abandoned`, `workspace_integrity_error`, `payload_unrepresentable`, `run_execution_failed` | `payload_unrepresentable`: the context holds a character the store cannot keep; the conversation survives |
| `incompatible_answer_run` | The accepted input's schema, context policy, Evidence schema or a pinned tool contract is no longer available; start a new Run. It does not stop a process from starting |
| `session_busy` | The Run lost its Session's one agent lane before beginning; send again (queued while the other runs). The Web answers a held Session slot, and an Agentspace reset while a Run is live, with this kind as 409 `submission_conflict` |
| `fork_point_missing`, `fork_point_stale`, `agent_session_conflict` | A fork or follow-up's recorded Fork Point or Agent Lane is gone; fork from a Run whose head is present |
| `model_connection_revoked` | The Run's Model Connection was revoked (Answer or Retrieval); an administrator re-enters the key and the question is asked again |
| `provider_request_rejected` | The model provider deterministically rejected a request (for example HTTP 400, 401, 402 or 403, or an unsupported reasoning control); the message carries the sanitized verdict and HTTP status with no raw provider or prompt text |
| `no_model_configured` | Acceptance refusal with no readable Bindings: 503 `no model is configured; an administrator sets one in Settings` (REST `detail`, Web envelope adds `error_kind`, no Retry) for Answer, Retrieval, ingest, replace, retry and delete. Keyed replays still work; `reset` and `delete_workspace` are accepted |
| `answer_stream_failed` | An Answer failure no other kind names |
| `active_run_limit` | Acceptance refusal only (429 on REST and Web, MCP `Error [active_run_limit]: …`): the caller is at its [`active_answer_runs`](#runtime-policies) limit |
| `owner_daily_token_limit` | Acceptance refusal only (429 on REST and Web, MCP `Error [owner_daily_token_limit]: …`): the caller reached its rolling 24-hour [`owner_daily_token_limit`](#runtime-policies) token budget |

Retrieval's terminal kinds are `retrieval_timeout`, `retrieval_failed`,
`retrieval_context_policy_changed`, `retrieval_input_incompatible`, `model_connection_revoked`
and `retrieval_input_missing`; `run_abandoned` is common to both Query kinds.
`dependency_unavailable` ends any Run, Corpus Mutations included, deferred ten times for
dependency outages. A Corpus Mutation defers when the parser is unavailable, once every document
it attempted has settled, and resumes only those not ready
([Parser Services](operations.md#parser-services)). Transient corpus or provider interruptions
(and, for Answer, an unanswering Agentspace volume or sandbox service) defer Retrieval and Answer
with a durable bounded retry checkpoint and release Query capacity. Authentication, unsupported
configuration or schema, invalid input, deterministic model rejection, context overflow and
unknown exceptions are terminal. Internal exception text and schema detail are not public.

A lane at its [admission limit](run-runtime.md#admission-limits) answers 503 with
`Deployment-wide nonterminal admission limit reached` before inserting the Run (an owner at
`active_answer_runs` gets 429 `active_run_limit` even when the lane has room). Queue residence has
no application timeout; `corpus.retrieval.timeout` applies to Retrieval only during claimed
execution (`retrieval_timeout`). Attachment total-byte overflow is HTTP 413 before buffering.
Rate, connection and volumetric controls belong at ingress
([Security](security.md#ingress-responsibilities)).
