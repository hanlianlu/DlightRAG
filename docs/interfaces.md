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

Remote clients should not import `dlightrag`; use REST, MCP, or Web. Configure
models, PostgreSQL, credentials, and the parser once, then reuse the service or
Application instance.

The interfaces share Application services and authorization, while exposing
operations suited to their callers. Web's `/web/api/*` contracts support the
first-party experience (including browser-only workflows such as Conversations,
Personal Connections, Notices, Skills settings, Runtime Policies, and privacy
controls). Public REST keeps a bounded set of top-level resource families
(`/answer`, `/retrieve`, `/runs`, `/workspaces`, `/files`, `/metadata`,
`/images`, `/memory`, `/schedules`, `/models`, `/health`, `/ready`) for custom
clients, explicit child-agent supervision, owner-scoped Memory management, and
authorized service administration; new UI or internal orchestration features
belong under `/web/api/*` or existing resources rather than introducing new
top-level public REST namespaces. MCP exposes knowledge tasks and answer-level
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
| `evidence_images` | Visual evidence available for rendering: a cited visual chunk, or a Resource the Run itself holds and the Answer places. A corpus image carries `workspace` and `chunk_id` and is addressed under them; a held image carries only its address, which a transport publishes only where it serves run resources -- the Web does, and cookie-free REST and MCP calls leave `url` empty rather than inventing one. |
| `parts` | One complete Markdown document followed by its actual Artifact/Evidence Image placements. Each placement carries its parsed `target` and zero-based `slot`; these replace occurrences inside the document, not additional trailing content. |
| `artifact_bindings` | Validated parsed destination → resource id bindings for this document. Available and unavailable resources share this resolution path. Each Artifact descriptor carries its own document's bindings. |
| `usage` | Root, child, and inclusive provider usage when available. |
| `evidence` | Counts of admitted chunks, entities, relationships, and cited sources. |
| `link_cards` | At most three cards, each `{url, title, description, site, image}`, for links the answer's Markdown makes to a page that declares itself a video in its own metadata; any other link stays as written ([ADR 0026](adr/0026-a-video-artifact-plays-and-a-video-link-is-a-card.md)). |
| `source_access` | The stored result's record of how far the Run reached each public source: one `{url, resource_id, access, given_urls?}` entry per source, `access` being the furthest reach (`read`, `copied` or `excerpt`; see [Sources](#sources)). Reader projections state it as `access` on the source instead of repeating the record. |
| `attestation` | Per-Artifact record derived from the Run's own durable records: the event log says which Tool calls ran, crossed with the Session transcript by `call_id` so only a call the log shows executed supplies its full arguments: `status` (`attested`, `unattested`, `unknown`), the `skill`, the declared `verifier`, a `reason` when not attested, the `basis` an attested record rests on, and `required_reads_missing` (evidence beside the verdict: the documents a loaded Skill declares that the Session did not read to their last line, counted over the Runs of the conversation's branch the Run continues and not the Run alone; `null` means the records cannot settle it). `attested` means a command recorded in this Run named the Skill's verifier; it is evidence the verifier ran, not proof it ran over this file. The REST and Web projections stamp it on each Artifact; MCP `get_run` does not stamp it. The record never withholds an Artifact: a Run whose records name an unattested verifier is served with the record beside its files, and a verdict that names no verifier (no Skill, a Skill that declares none, an unreadable declaration, a log that cannot name the Skill) is served the same way. |
| `parent_run_id`, `continuation_kind` | Follow-up/fork lineage. A continuation injects no history: it derives it from its Session branch point. |

A Resource handle a later turn may name includes a Published Artifact of the same Agent
Session (`artifact-<hash of its path>`), because publication registers it as a Resource
([ADR 0023](adr/0023-a-published-product-is-a-resource.md)); the handle is what the
attaching Tool returns and what the compaction summary keeps naming.

Render the complete Markdown once and place resources at its actual link/image
tokens. Do not concatenate `parts` as alternating source fragments or scan the
source for resource-looking strings: code, math, link titles, and unused reference
definitions are inert. Repeated resource occurrences have distinct slots. An
`artifact:` stable id can also resolve directly against the returned descriptors;
the binding map covers path references and explicitly unavailable targets. The
map records terminal validation and grants no publication authority.

Images inside link labels are actual references too; links quoted inside image
alt text are not. The browser keeps a valid linked image passive inside its
outer link. An unavailable image or a resource needing its own controls replaces
the whole outer link with one resource placement, avoiding nested controls.

The plain-text CLI prints the complete Markdown once, then a separately labelled
Resources catalogue with each resource identity listed once. It does not attempt
an interactive inline layout or concatenate placement metadata into the prose.


Answer **attachments** are files or HTTP(S) references used only by one answer.
They never become workspace documents or appear in `/retrieve`. The separate
`query_images` input belongs only to `/retrieve` and performs knowledge-base
visual search.

An upload is admitted only when an Answer Run can read it
([admission rule](resource-reading.md#registration-and-acquisition)). REST and
the Web refuse any other upload at acceptance with HTTP 422 and
`error_kind: unsupported_attachment_type`, naming its type; nothing is stored. A
link is not an upload: it is admitted whatever its address names and read under
the public Web acquisition contract, except that a link whose address or declared
type names an image is fetched and verified when the request is accepted. MCP
accepts links only.

## Ingestion

### REST

`POST /runs/corpus/ingest` and `/runs/corpus/replace` accept JSON and
return `202 Accepted` with a durable `corpus_mutation` Run descriptor.
Single and batch multipart uploads use the corresponding `/upload` and
`/uploads` suffixes. Every surface stages uploads through the same Application
bounds: each file under `corpus.ingestion.max_upload_bytes`, the whole request
under `interfaces.max_upload_size_mb`, and at most 100 files. A single upload may
provide a 64-character hexadecimal
`content_sha256`; mismatch rejects acceptance and deletes the Run-exclusive
staging directory. Every Corpus Mutation route requires `Idempotency-Key` (422
without it).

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
| `path` | local | File/directory relative to managed `input_dir/<workspace>`; exclusive with `documents` |
| `container_name` | Azure | Container name |
| `blob_path` | Azure single | Object path; exclusive with `prefix` |
| `bucket` | S3 | Bucket name |
| `s3_key` | S3 single | Object key; exclusive with `prefix` |
| `s3_region` | S3 optional | Per-request region override |
| `prefix` | Azure/S3 batch | Prefix; omit or use `""` for the whole container/bucket |
| `url` / `urls` | URL | One URL or a batch; mutually exclusive |
| `filename` | URL optional | Parser filename when the URL path lacks an extension |
| `source_uri` / `source_uris` | URL optional | Stable provenance, independent of the fetch URL |
| `download_uri` / `download_uris` | URL optional | Durable S3, Azure, or queryless public HTTPS locator |
| `documents` | optional | Explicit manifest with per-document metadata |
| `retain_source_file` | remote optional | Keep fetched bytes; otherwise a durable locator is required |
| `replace` | optional | Purge an existing document before enqueueing replacement |
| `workspace` | optional | Target, default `default` |
| `title`, `author` | optional | Built-in document metadata |
| `metadata` | optional | Custom metadata object |

`source_uri` is identity, never a download address. A signed URL containing a
query or fragment is not durable; use `retain_source_file: true` or supply a
separate queryless locator. S3 uses the standard AWS credential chain. Payloads
never carry access keys.

A remote document that cannot be fetched fails alone, however briefly its
server refused, dropped, timed out, or answered with an error. The Run's result
names it and says why (`the source could not be downloaded`), and the Run fails
with it rather than deferring; nothing is reported as a dependency outage in
`GET /health`. A remote document server is the caller's source, not a service
this deployment runs, and a Run that deferred on it would fetch every other
document again when it resumed. LightRAG never saw the document, so a retry Run
cannot reach it: submit it again once its source is back. A retry Run downloads
a remote document again unless its bytes were retained, and so does an ingest
that resumes after LightRAG processed a document DlightRAG had not yet
finished. When that download fails, the document fails the same way, and it
stays retryable: retry it once its source is back.

A `local` source is copied into the Run's own stage before it is accepted, so
later edits under `input_dir` never change what the Run ingests. `path` may name
a file or a folder; each `documents` entry must name a file. The copy never
follows a link: among the entries ingestion would read, a symlink or anything
but a regular file or folder refuses the source as the caller's to fix, even
when the link is swapped in while the copy runs. A folder is listed before
anything is copied; it may hold at most 100 files that ingestion would read,
nest folders at most 32 deep, and hold at most 10,000 entries in all. Entries
ingestion skips are not copied, and a link among them is ignored, but they
count toward the 10,000. A folder with nothing to ingest is refused too.

A document's parser input takes its file name in the Workspace's corpus
directory, so a name that directory keeps for itself cannot be a document's:
one starting with a dot (Run stages, temporary copies) or one of its folders
(`__parsed__`, `__local_sources__`, `__remote_sources__`). A
folder listing and an upload skip such an entry, with everything below it
(`.DS_Store`, `.git/`), and an upload left with nothing to ingest is refused
with 400; so is a local file of such a name, or a manifest entry naming one.

LightRAG names a document by its file name alone, so one request may not hold
two files with the same name (a parser hint such as `.[mineru]` aside), even
from different folders or uploads: it is refused with 400 before anything is
staged.

`input_dir` (`<working_dir>/inputs`) belongs to operators: DlightRAG reads local
sources from `input_dir/<workspace>` and never writes there. Every file
DlightRAG writes for a Workspace (Run stages, parser inputs, the copies
documents keep of their sources, and LightRAG's parser sidecars) lives in its
own `<working_dir>/corpus/<workspace>`, which is LightRAG's input directory.
Corpus Reset and Workspace Delete clear that directory; they never delete
operators' files in `input_dir`.

A Run's stage (`corpus/<workspace>/.runs/<run>/sources`) holds each accepted
file as `<n>/<file name>`, and the Run records exactly that list, in order, with
each file's size and digest. The Run ingests only the files it lists; nothing
scans a folder. Right before a file is enqueued it is copied to
`corpus/<workspace>/<file name>`, the one place LightRAG looks a document up,
with its page margin when it is an image (`corpus.ingestion.image_margin`);
LightRAG archives that copy, and it is removed once LightRAG has processed the
document. The document keeps the file as it was given in
`corpus/<workspace>/__local_sources__/<file name>`, which its download and a
retry read. A listed file missing or no longer of its recorded size when the
Run starts fails it as `corpus_source_unavailable` before any upstream effect,
and so does one that cannot be copied.

A stage belongs to its Run alone. The Run removes it once it ends: it succeeds,
fails, or is cancelled before its handoff. It stays while the Run is deferred or
waiting for repair, and when its worker stops or loses the Run to another, which
resumes from it. Cancelling a queued Run removes its stage at once, a full reset
removes the stage of the Run it supersedes, and Workspace Delete those of the
Runs it cancels. Corpus Reset and Workspace Delete clear the rest of the
Workspace's corpus directory but never another Run's stage, so an upload still
being staged is never cut short. The hourly Run maintenance of a `writer`
removes any stage left behind: one whose Run has ended, and one with no Run (its
request stopped before the Run was accepted) a day after the request began.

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

MCP `ingest` exposes the REST source arguments and returns the common Run
descriptor. MCP also exposes `retry_files` and `delete_files`; use `get_run` and
`cancel_run` for their shared lifecycle. Corpus reset, Workspace Delete, and explicit operator
repair/resume are available through Web and REST.

### Runs And Results

Corpus Mutation actions are `ingest`, `replace`, `delete`, `retry`, `reset`, and
`delete_workspace`.
They use the common `queued`, `running`, `succeeded`, `failed`, and `cancelled`
states and the common `GET|DELETE /runs/{run_id}` plus
`GET /runs/{run_id}/events` observation routes. Cancellation closes at the
durable upstream handoff. A multi-document mutation with any failed document is
`failed`, not partially successful. Acceptance is bounded by the Corpus Mutation
[admission limit](run-runtime.md#admission-limits): reaching it returns HTTP 503
before a Run is inserted, and accepted work is durable.

The terminal result carries the action, stable `track_id`, bounded per-document
outcomes, `document_count`, and `details_truncated`. An ingest's result names
each document that failed by `identifier`, its file name, with the `reason` it
failed. An ambiguous destructive
outcome remains `running` with `phase=waiting_for_repair` and exposes bounded
`repair_reason` and `repair_remedy` guidance. An authorized operator repairs the
upstream state and explicitly uses `POST /runs/{run_id}/resume`, or supersedes
the waiting Run with a Corpus Reset or Workspace Delete naming it as
`supersedes_run_id`.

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

Custom keys need no declaration and are immediately filterable through
`filters.custom`. Matching is case-insensitive without rewriting stored values
or keys. Built-ins such as `filename`, `filename_stem`, `file_extension`,
`title`, and `author` are reserved. Set title/author through their fields.
`creation_date` is the one built-in accepted under `metadata`; it must be ISO
8601 and is filtered with `creation_date_from`/`creation_date_to`.
`_dlightrag_finalization_complete` is internal and is rejected from caller
metadata.

Metadata GET, update, search, planner schema, and search statistics expose only
Product Documents whose internal finalization marker is exactly true. Pending,
failed-finalization, legacy-unproven, and direct-LightRAG-bypass rows behave as
not found on these surfaces.

`POST /metadata/search` returns document IDs ordered by `doc_id`, with `limit`
(1–100, default 50) and a sealed opaque `cursor`. The cursor is bound to the
workspace, request filters, and filename match mode. Invalid or cross-workspace
cursors return 422 before storage access.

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
| `federated_rerank` | both | `false` | Rerank the merged multi-workspace candidate pool when a reranker is configured |
| `bm25_query` | retrieve | query-derived | Optional lexical override; REST/MCP cap it at 1,024 characters |
| `query_images` | retrieve | none | Up to three current images for visual search |
| `attachments` | answer | none | Link descriptors `{url, filename?}` (HTTP or HTTPS, no embedded credentials) or multipart files used only by this answer. At most `answer.generation.max_attachments` in all; more is HTTP 413 |
| `semantic_highlights` | answer | `false` | Add answer-aware source highlights when globally enabled |
| `history` | answer | none | Up to 100 caller-supplied user/assistant messages of 1–16,000 characters each. A call that is not a follow-up or fork re-sends whatever history it needs. A follow-up or fork injects none: the Agent Session fold at the branch point is the context. |
| `effort` | answer | unset | Agent effort for this Run's answering agent: `low`, `high`, or `max` |
| `timezone` | answer (REST, MCP and Web) | unset | IANA time zone name of the person asking, such as `Asia/Shanghai`: the Run states its start in that zone as well as UTC. None, empty and blank mean UTC only. A name this server's database does not know is refused over REST and MCP and left out over the Web |
| `independent` | answer (REST, MCP and Web) | `false` | Run with no tool that reaches the owner's other conversations (`read_conversation`, `copy_from_conversation`, `send_to_conversation`) and without the messages other conversations sent its own; Profile Memory is unaffected. A REST or MCP Run is not independent unless it asks. In the Web it is a property of the conversation, asked by the first message or by the `/goal` command that starts the conversation's first round (`independent` in the command's body); a conversation that already has a turn is what it began as, and a later asking is ignored |
| `filters` | both | none | Built-in and custom metadata filters |

`all_workspaces` is authorization-relative. `None` and `[]` mean omission;
`"*"` and `"all"` are ordinary workspace names. Ingestion remains
single-workspace.

`effort` re-levels the answering agent of one accepted Run and nothing else: a
subagent keeps the level configured for its own role, and a Run that omits the
field keeps the deployment default. The value is refused with a validation error
when it is not one of the three. A level below what the answering model can express is
clamped by the engine to the nearest supported one, preferring the higher neighbour, and
a choice the deployment cannot apply at all — a model that names no
non-off level, or a role whose reasoning belongs to raw model kwargs — is accepted and
ignored rather than failed; the Run trace's `agent_effort` states the requested level and
what ran. The accepted Run records the choice in its prepared input, and the
submission's idempotency fingerprint distinguishes it, so reusing a submission
id with another effort is a conflict rather than a replay. [ADR 0014](adr/0014-caller-chosen-agent-effort.md)
owns the decision.

`timezone` is a fact of the request and no setting of its owner: no owner holds one, and nothing of it is written to
Profile Memory. A Run that is given one has one line of clock at the end of its request, after the transcript (under the Run-context mark that says it is no new turn and no new Run): the
owner's local time first (its weekday, date and time, the zone and its offset at that moment) and then the same moment in
UTC; one that is given none states UTC alone. Names are the
database's own, case and all, which is what a browser reports: the Web sends
`Intl.DateTimeFormat().resolvedOptions().timeZone` with every submission, and the server's database holds the legacy
names browsers still use (`Asia/Calcutta`, `Europe/Kiev`). An offset (`+08:00`), an abbreviation (`CST`) or any text
that names no zone is a validation error over REST and MCP, where the caller wrote it. The Web does not write it: a browser's copy of
the database is not this server's (a newer or older one, or the `Etc/Unknown` a browser reports when it cannot tell), so a
name the server does not know is left out of the Web's submissions and commands, JSON and multipart alike, and the Run states UTC
alone, as for a browser that says nothing; only a value that is no text is refused. An empty or blank `timezone` is no zone on
every surface. The accepted Run keeps the zone in its prepared input and, where one was
named, in the accepted input that outlives it, and the submission's idempotency fingerprint distinguishes it, so
reusing a submission id with another zone is a conflict rather than a replay. A Run nobody submits is for the person
who wrote last: a goal round, a queued message's turn and a turn a message woke take the zone of the conversation's
newest Run, and a follow-up or fork over REST or MCP, which have no option for it, the zone of the Run they continue.
A Schedule's Fire is for the Schedule's own zone (the one its cadence is read in), whatever the conversation it goes in
was last asked from. The Web sends the browser's zone with every conversation command too (`timezone` in the command's body), and a `/goal` that creates a goal starts its first round in it, which is what a conversation with no turn yet has to go on; the rounds after it take it from the one before, and a command that names none (another client, a resume) starts its round in the conversation's newest.

`independent` asks for a Run that does not depend on what came before in the owner's other conversations
([ADR 0019](adr/0019-turn-accurate-forking-and-the-carry-point.md)). Acceptance pins it with the Run's other
pins, so the Run's tools are what it was accepted with in whichever process claims it: none of the three conversation
tools is declared, and the block of messages other conversations sent to its own conversation is not read (the messages
stay in that conversation's record). It does not reach Profile Memory, which is the owner's across conversations and keeps
its own switch. A follow-up or fork of an independent Run is independent, as it was accepted, and so is a goal round of one.
On the Web the first turn of a new conversation chooses it: `POST /web/api/answer` takes `independent` (a JSON field, or
`independent=true` in the form), the top bar offers it as a toggle button named "Independent run" (`#independent-btn`, `aria-pressed`) before the Agentspace button until the conversation has a turn,
and a later turn is accepted as the conversation began whatever its request says. The conversation's history states it
(`independent`, beside `conversation`), which is what draws the read-only mark in the top bar, where the toggle was. The
idempotency fingerprint distinguishes it, so reusing a submission id with the option changed is a conflict. A
[Schedule](#schedules) asks for it once, when it is made (`independent` on the Schedule), and every Run it starts is
accepted as that Schedule asked.

An administrator may also set a ceiling on how high a caller's Answers run (the
`agent_effort_ceiling` [Runtime Policy](#runtime-policies)). The Run is pinned to the ceiling
its caller had when it was accepted, as `effort_ceiling` beside `effort`, and every agent
of it runs no higher: the Run's own agent, whatever it chose, and each subagent, whatever its
role was configured with. A level above the ceiling is not refused: it runs at the highest level
the model offers at or below the ceiling, and a model that offers none runs at its lowest. The
ceiling is no part of the idempotency fingerprint, so an edit between a submission and its retry
leaves the retry a replay, and it never reaches a Run already accepted. The trace's
`agent_effort` is `{requested, ceiling, effective}`, with `ignored` (`raw_kwargs` or
`no_level`) where the Run's agent could not be bounded and `above_ceiling: true` where the model's
lowest level is above the ceiling. [ADR 0042](adr/0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)
owns the decision.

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

There is no public `/query` route, inline remote Retrieval result, or ephemeral
answer. `POST /retrieve` and `POST /answer` persist a Run and return HTTP
202. A Retrieval descriptor differs only in `run_kind: "retrieval"`:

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

`session_id` is the Agent Session an Answer Run belongs to (null for a Retrieval or a Corpus Mutation), and
`parent_run_id` and `continuation_kind` name the Run a follow-up or fork continues. The MCP descriptor
carries `run_id`, `run_kind`, `lane`, `status`, `cancel_requested`, `parent_run_id`, `continuation_kind` and
`created_at`, and no URLs.

Every Answer Run is the agent, and an Answer request has no mode: the one thing a caller chooses about how a
Run runs is its [`effort`](#request-fields). A caller that wants only retrieval and does its own generation
(its own model, its own prompt and citations) uses `/retrieve` and not `/answer`: no agent runs and no Answer
is written. Over REST it is `POST /retrieve`, with
a JSON body of `query` and, from the table above, the workspace selection (`workspaces` or `all_workspaces`), `top_k`,
`chunk_top_k`, `federated_rerank`, `bm25_query`, `filters` and `query_images`, and an optional `Idempotency-Key` header. Over MCP it
is the `retrieve` tool, which takes the same fields as arguments and `idempotency_key`. Each returns the Retrieval Run's
descriptor at once: REST follows it with `GET /runs/{run_id}` or `GET /runs/{run_id}/events`, MCP polls `get_run`, and the
terminal result is the canonical Retrieval result shown under
[Run Lifecycle and Answer Endpoints](#run-lifecycle-and-answer-endpoints): `contexts`, every retrieved source, `trace` and
`image_descriptions`.

### Run Lifecycle and Answer Endpoints

| Operation | Contract |
|---|---|
| `POST /retrieve` | Accept a Retrieval Run and return its descriptor. Optional `Idempotency-Key` replays the same normalized request; conflicting reuse returns 409. |
| `POST /answer` | Accept an Answer Run. Optional `Idempotency-Key` replays the same normalized request; conflicting reuse returns 409. |
| `GET /runs` | List this owner's runs oldest-first; `after` (a run id) + `limit` (clamped to 1–100, default 50). `workspace` instead lists the Corpus Mutation Runs of that workspace that the caller may see, and needs the file-listing access on it. |
| `GET /runs/{run_id}` | Return the descriptor plus `phase`, `durable_progress_version`, `cancel_requested`, `result`, `error_kind`, `error_message`, `repair_reason`, `repair_remedy`, `created_at`, `started_at` and `finished_at`. |
| `GET /runs/{run_id}/events` | Reconnectable SSE; resume with `Last-Event-ID` or integer `after`. |
| `DELETE /runs/{run_id}` | Idempotent cancellation; 200 once the Run is cancelled or already terminal, 202 while its worker has yet to observe the request, 409 for a Corpus Mutation Run past its upstream handoff. |
| `POST /runs/{run_id}/resume` | Requeue an authorized Corpus Mutation Run from `phase=waiting_for_repair`; 409 for every other lifecycle state. |
| `GET /answer/{run_id}/artifacts` | List Answer Artifact descriptors/outcome; 409 before a result exists. |
| `GET /answer/{run_id}/artifacts/{resource_id}` | Stream Answer Artifact bytes with Range support; `download=true` forces attachment. |
| `GET /answer/{run_id}/artifacts/{resource_id}/presentation` | Project an available Markdown Artifact as typed `AnswerResponse`, including that Artifact's validated citation sources. |
| `POST /answer/{run_id}/steer` | Queue an instruction for the live Run: body `{content}` (1–20,000 characters); 202 with `{run_id, control_sequence, kind}`, 409 when the Run is not live. |
| `POST /answer/{run_id}/follow-up` | Create a child run that appends to the selected terminal run's Lane: body `{content}` (the question, 1–20,000 characters), optional `Idempotency-Key`; 202 with the descriptor, 409 unless the Run is terminal and the caller's. It injects no history; the fold at the tip is the context. |
| `POST /answer/{run_id}/fork` | Create a sibling branch from the state that run settled at: the same body, key and statuses as follow-up. It injects no history; the fold at the Fork Point is the context. |
| `GET /answer/{run_id}/transcript` | Return the newest `limit` messages (1–100, default 20) of the conversation's lane as `{run_id, status, messages}`. Each message carries its Session `sequence` and `at`, the moment its entry was written (UTC ISO 8601 with a `Z`), which is what a client times a step by: a Tool's own time is the gap between the message that called it and the result's. A message states what was said and done, never the model, parameters, prompt digests or timings of the call that made it: those stay in the Session ([ADR 0043](adr/0043-a-step-records-the-model-parameters-and-prompt-digests-it-ran-on.md)). |
| `GET /answer/{run_id}/transcript/search` | Web only, under `/web/api`. Return the messages of **every agent of that Run** that hold **every word** of `q` (1–200 characters). The words are split on whitespace and punctuation, a quoted `"…"` stays whole, and a run of Han is read **as written**; only when those words match nothing does a second pass ask for **any** of their characters, and the answer's `match` says which pass answered (`all` or `any`). Every word is matched with `ILIKE`, the shape a `pg_trgm` index over the words stored beside each entry serves — a word of one or two characters cannot use it and is scanned, which is stated where the index is declared. Answers are ordered the Run's own agent first and oldest first within an agent, `limit` bounds what one agent contributes (100), and `total` states how many messages the Run holds before that bound, so a shortened list is never silent. Every hit carries the words in their neighbourhood as `snippet` (up to 800 characters, centred on the first word that appears, so a reader can read past the match in place), names its agent (`agent`, `main` for the Run's own) and that agent's task (`agent_label`), and the answer states the words it read as `terms` — which is what a client marks, so a mark always agrees with the match. There is no cursor: one Run is the scope. |
| `GET /answer/{run_id}/overview` | Web only, under `/web/api`. The Inspector's Run-level overview: whole-Run facts only, never a page of steps. `{run_id, totals: {steps, kinds: {thinking, tool, say, answer, instruction, delivery}, decisions, marks: {failed, degraded, repeated, redirect}, tool_time_ms}, agents: [{agent, label, order, steps, tool_calls, marks, tool_time_ms, first_at, last_at}], findings: [{agent, sequence, kind, at, name, subject, outcome, marks, excerpt}], findings_total, usage}`. `agents` are the roster's agents in roster order, the Run's own first (`main`); every count covers the whole Run, not a loaded page. `findings` are the steps the whole Run's mechanical marks name plus its `delivery` (checkpoint) steps, in merge order, capped at 40 with the uncapped `findings_total`: each carries its mark words and the first line of its already-masked content (at most 160 characters), and a thinking step is never a finding, so no reasoning travels. `usage` is the Run result's own `{usage_details, child_usage_details, inclusive_usage_details}` record when the record states one, else `null` — never zeros, and never recomputed. Agent labels and finding excerpts pass the reader content gate (ADR 0061). `Cache-Control: private, no-cache`; the `ETag` is derived from the Run version the read was built under and a matching `If-None-Match` answers `304`. 404 for an unknown or foreign Run. What the panel renders, and why the Run grain is an overview and not a step index, is [ADR 0085](adr/0085-the-run-panel-is-an-overview-and-steps-belong-to-the-agent-page.md). |
| `GET /answer/{run_id}/steps/search` | Web only, under `/web/api`. The one step list the Run panel walks: the steps whose messages hold the search's words across **every agent of the Run** — the same match `/transcript/search` performs — paged newest page first. `q` is required (1–200 characters), `limit` is 1–200 (default 100), and `before` is the `next_before` the previous page stated. The answer is `{run_id, steps[], next_before, matched, terms, match}`: each step names its agent (`main` or a Child Session id), `agent_label`, `at`, `kind` (`tool`, `say`, `answer`, `instruction`, or `delivery` — a thinking step never appears, because a search row names the message's actionable step and the list states no reasoning), the Tool `name`/`subject`/`outcome`/`duration_ms` where it is one, its `sequence`, a bounded `excerpt`, and the mechanical `marks` the whole Run states about it; `matched` is how many matching steps the Run holds, and `terms`/`match` state the words the search read. The cursor names the step's kind as well as its agent and sequence, so a page boundary cannot split one message's thought from its words. `Cache-Control: private, no-store`. 404 for an unknown or foreign Run; 422 for a cursor this route did not state. |
| `GET /answer/{run_id}/feedback` | Web only, under `/web/api`. Whether the owner is offered feedback, and the judgements they gave the messages of that Run: `{run_id, enabled, feedback: [{agent, sequence, value, reasons, note, updated_at}]}`. The Run's own agent comes first, then each Child, and within an agent the oldest message first. `enabled` is false where the `answer_feedback` [Runtime Policy](#runtime-policies) turns feedback off for the caller, and `feedback` is then empty without being read. |
| `PUT /answer/{run_id}/feedback` | Web only, under `/web/api`. Keep the owner's judgement of one message, replacing an earlier one. Body `{agent, sequence, value, reasons, note}`; 200 with the judgement as kept, `{run_id, agent, sequence, value, reasons, note, updated_at}`; 404 for an unknown Run or a message that is not an assistant message that Run wrote; 403 where the `answer_feedback` policy turns feedback off for the caller; 422 for a judgement that cannot be kept. |
| `DELETE /answer/{run_id}/feedback` | Web only, under `/web/api`. Take the judgement of the message named by `agent` and `sequence` (query) back. 204 whether or not there was one, so 404 only for an unknown Run and never for the message. The `answer_feedback` policy does not gate it: taking a judgement back removes only the owner's own data, so it works for a caller the policy has since turned feedback off for. |
| `GET /answer/{run_id}/children` | Newest-first Child Session roster page (`limit` 1–100, default 50). Public status only: no host/plan/budget envelopes or provider-private reasoning. Each child carries `started_at` and `finished_at` (UTC ISO 8601 with a `Z`): when its current Operation began, and when it settled, null while the Child runs; a Child with no Operation reports its own creation time. `pending_questions` counts its questions to the parent that still await a reply and have not expired. `result_sequence` is the `sequence`, in the Child's own Session, of the message it answered with (null until it has), and `feedback` the owner's judgement of exactly that message as `{value, reasons, note}` (null while there is none), so a client names the message to judge without reading the transcript. The page states the Run's own row the same way: `run_status`, and `run_started_at` / `run_finished_at` (same form, null before it starts and while it runs), so a client draws the main agent from the facts a child's row is drawn from instead of inventing a clock for it. |
| `GET /answer/{run_id}/children/{child_session_id}` | Bounded Child Session observation: public status (with the roster's `started_at`, `finished_at`, `pending_questions`, `result_sequence`, and `feedback`), transcript tail, queued/consumed controls, questions, and Evidence handles. `limit` 1–100, default 20. |
| `POST /answer/{run_id}/children/{child_session_id}/control` | Steer, continue, or cancel one Child Session. Requires `Idempotency-Key`. Body `{action, content, reauthorize_user_cancelled}`. 202 for `queued` / `consumed` / `accepted` / `cancellation_requested`; 422 without `Idempotency-Key` or for invalid content or key; 409 with the explicit outcome (`terminal_child`, `run_terminal`, `reauthorization_required`, …); 404 if unknown. User-cancelled continuation requires `reauthorize_user_cancelled=true`. |
| `POST /answer/{run_id}/child-guidance/{request_id}/reply` | Reply to one correlated `ask_parent` request. Requires `Idempotency-Key`. 202 for `replied`; 422 without `Idempotency-Key` or for invalid content or key; 404 if the request is unknown; 409 with the outcome otherwise. |
| `GET /answer/{run_id}/goal` | The goal the Run's Session executes under, so a client that drives goal rounds can tell an interim round from a terminal Answer: `{session_id, goal: {goal_id, revision, phase, max_rounds, rounds_started, rounds_left, blocked_reason}, latest_run}`, where `latest_run` is the descriptor of the Session's newest Answer Run with its `phase`, `created_at` and `finished_at`. 404 for an unknown Run, a Run with no Session, or a Session with no goal. |

Run status is `queued`, `running`, `succeeded`, `failed`, or `cancelled`. Phase is
an executor-owned string. A Retrieval Run reports `planning` while it describes its
query images and then `searching`. An Answer Run reports `preparing` from its claim
until its agent starts (its Session read, its models, tools and resources pinned),
`working` while its agent does (model turns, tool calls, waits on children), and
`generating` while the text of an answer is written to the client; a streamed draft
that the agent then follows with tool calls returns the Run to `working`. A
Corpus Mutation Run reports its own phases, among them `waiting_for_repair`. Unknown,
pruned, and foreign-owner Runs all return 404. A retained Run whose event log was
trimmed returns 410 from the event endpoint; status/result remains readable.
Disconnecting a client never cancels a Run.

The common SSE terminal and progress events are:

| Event | Payload |
|---|---|
| `progress` | Current executor-owned `phase` |
| `done` | Terminal success with full kind-specific `result`, or cancellation without one |
| `error` | Terminal `{kind, message}` failure |

Answer may additionally emit `token`, `reset`, `reasoning`, `tool_start`, `tool_progress`,
`tool_end` and `memory_operation_settled`. Retrieval emits only `progress` and one terminal event.

`memory_operation_settled` states that a Profile Memory write the Run's agent made has settled:
`{operation, kind, outcome, memory_ids, change_id, intent_id, target_change_id, supersedes_id, session_id,
body}`, with the `body` passed through the reader content gate. The browser adds `live`, false for a
replayed event.

A `reasoning` frame carries a batch of the Run's root agent's own reasoning text while its model
is thinking. It is a reader-facing projection like `token`: the edge masks it with the same
safe-prefix carry, so a protected passage crossing a batch boundary is withheld rather than
released early. A `tool_start`, `tool_progress`, or `tool_end` frame closes the reasoning block:
the projection drops that block's held tail there rather than carrying it into the next block, and
the trace page is what states the block whole; the `token` draft's carry survives a Tool event. A
`reasoning` frame states no fact the trace pages hold, so a client that reads pages for facts does
not treat it as one. The same text is what the Inspector carries after the fact, bounded to 4000 characters: the
activity page draws it on the step that message produced — the words it said, the Tool calls it chose, or the answer it concluded (a message with
no words of its own stands as a Thinking step before its calls); the Run panel states no
reasoning and no step order, so the activity page is the only trace surface that reads it; REST and
MCP's transcript tail and the public Child observation do not carry it
([ADR 0065](adr/0065-the-models-reasoning-is-a-trace-surface-bounded-and-masked.md)).

Every answer-shaped payload here is a reader-facing projection, and a projection masks the words
of a protected Skill document: a verified reproduction becomes `[...]` in the answer, its retrieval
contexts, its source chunks, the transcript (including Tool arguments), Profile Memory, a Child's
conclusion and questions, and a conversation's goal text. A `token` frame carries only text the
reader may be shown, so a reproduction can be withheld for a batch and replaced once its end is
known; the `done` frame is projected through the same gate, so a finished answer and a reloaded
one agree ([ADR 0061](adr/0061-a-protected-skills-text-is-masked-at-the-readers-edge.md)).

Tool events carry metadata only; the browser projection adds fields of its own:

| Field | Events | Meaning |
|---|---|---|
| `tool_name` | all three | Transport-neutral tool identity |
| `call_id` | all three | The one call being started, updated, or settled |
| `source_index` | all three | Position of the call in its model turn |
| `outcome` | `tool_end` | `succeeded`, or a typed failure such as `failed`, `invalid_arguments`, `tool_contract_changed`, `outcome_unknown` |
| `duration_ms` | `tool_end` | Measured wall time of the attempt that settled; absent when no call ran |
| `object_label` | `tool_progress` | The bounded one-line Tool Subject a Tool reports for its live row (a query, a path, a command, a pattern, a skill name, an anonymous public URL, a Resource Handle). It is the Tool's own label derived from one of the call's inputs, never the raw argument payload; a Tool reports it at its own discretion: a call whose only candidate subject is prose rather than a name, or an identity no viewer could act on — a Child Session id, a Memory Record id, an Outbound MCP Tool's unknowable arguments — reports none |
| `text_chars`, `attachment_count`, `output_bytes`, `spill_state` | either | Bounded size and spill metadata when a producer reports it |
| `elapsed_ms` | `tool_start` | Browser projection only: how long a replayed start has already been running, so a reloaded trace keeps counting |
| `tool_label` | all three | Browser projection only: a human name for a pinned Connection tool, resolved from the Run's pins |
| `facts` | `tool_end` | The bounded structured facts a Tool reports about what it did: counts, statuses, and identifiers (a search's provider and hit count, the sources it returned, a read's line window). Never the result text: facts are the shape of a step. Their string leaves still pass the reader's content gate, because a query or a page title is a Tool's prose: the browser and REST frames mask them, and a frame rendered without a gate omits the field ([ADR 0061](adr/0061-a-protected-skills-text-is-masked-at-the-readers-edge.md)) |

No tool event carries stdout, stderr, arguments as such, or Tool output. The
producer-chosen facts that do cross are `object_label` and, on the settled event, `facts`: a bounded
Tool Subject the Tool derives from one of the call's inputs — a command, a query, a path — never the
argument payload itself, and a Tool reports it only when it names one thing; and a closed set of
bounded structured facts about the call (`ToolResult.facts`, at most 16 keys, 2 KiB, two levels), which
the Runtime validates and the transcript carries beside the result.

Each durable sequence is the SSE `id`. A cursor that is not a non-negative
integer, or header and query cursors that disagree, return 422. Without a
cursor, replay starts at sequence 1. Ten-second
comment keepalives consume no sequence. Exactly one terminal event is committed.

Canonical successful Retrieval result after reader projection:

```json
{
  "contexts": {"chunks": [], "entities": [], "relationships": []},
  "sources": [],
  "trace": {},
  "image_descriptions": []
}
```

Runtime storage omits authorization-dependent download/image URLs and query-image
bytes. `GET /runs/{run_id}` and terminal SSE reads project source and visual URLs
against the caller's current permissions.

Canonical successful Answer result:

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
  "image_descriptions": []
}
```

In the REST and Web projections, each Artifact a result lists carries the record the platform
derives from the Run's own durable records
([ADR 0058](adr/0058-a-skill-declares-the-verifier-of-its-delivery.md)); the MCP `get_run` result does
not stamp it. A Skill declares its verifier in `SKILL.md` frontmatter, and the record says
whether that verifier was recorded running and which declared reads the Run skipped. The record never
withholds the file: an unattested verdict is served beside the Artifacts it covers, and a verdict that
names no verifier (no Skill, a Skill that declares none, an unreadable declaration, a log that cannot
name the Skill) is served the same way. It never turns a succeeded run into a failed one.

`trace.agent_shell_confinement` states what the answering Agent's processes ran in, in the
same closed shape `/health` reports. An Answer Run's `trace.agent_turns` counts its own model calls, and
`trace.prompt_cache` aggregates their billed prompt, cache hits and cache writes (`turns`,
`prompt_tokens`, `cache_hit_tokens`, `cache_write_tokens`, `cold_turns`); both count the attempt that finished
the Run, so a Run recovered after a crash reports only the calls made after its recovery.
`trace.bm25_enabled` reports lexical-lane participation. If one retrieval lane
fails and the other succeeds, the result continues with `bm25_error_type` or
`lightrag_error_type`; `lightrag_mix_chunk_count` records the pre-fusion
LightRAG count.

An Answer Run's `trace.tool_observations` is one row per root-agent tool call: `tool`, `call_id`,
`outcome`, `cached`, `is_error`, `content_chars`, `capacity_tokens`, `ceiling_tokens`,
`observed_truncated`, and `subject` — the first subject the Tool reports in a progress update (later
updates, and a subject present only on the settled result, are ignored): a bounded, tool-reported line
naming what the call acted on (a search query, a read URL or path, a shell command, a browser action;
at most 64 characters, absent when the tool reports none, and never inferred from its arguments).
`trace.web_search_cost_dollars` is the web-search provider cost the search tool accumulates for the
run. The trace is a bounded summary of what the Run did, not its durable call log: the event log
carries call metadata and the subject only, while full tool arguments and model-visible (fitted) tool
results live in the Session transcript, and in the training export where that Session is exported with
the owner's consent ([ADR 0044](adr/0044-the-training-dataset-is-a-full-re-export-of-whole-consented-sessions.md)).

`trace.agent_operations` is one record per Agent Operation the Run ran, in order:
`operation_id`, `purpose`, `status` and `usage`. `purpose` is
`question` (the Run's first, which answers the question it was asked), `follow_up`,
`child_result`, `resumed` (an Operation an earlier attempt of the Run had accepted) or
`publication_correction`, which also carries the `publication_outcome` the corrected publication
ended with. `trace.usage` is `{usage_details, child_usage_details,
inclusive_usage_details}`: the tokens the Run's own Operations used, its Children's, and both. The trace's
`memory_recall_record_count` and `memory_recall_chars` say what Profile Memory recall added to the
request, and `query_image_description_count` how many descriptions of the current images it
carried.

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

`AnswerRequest` takes concrete canonical `workspaces` (authorization happens before it exists) and the fields of
the table above: `retrieval` (`top_k`, `chunk_top_k`, `federated_rerank`), `filters`, `semantic_highlights`,
`history`, `resources`, `effort`, `timezone` and `independent`.
`RetrievalService.retrieve()` is the create-and-wait convenience; cancelling that
await only detaches and does not cancel its accepted Run. `RunService` exposes
common status, listing, subscription, and cancellation.

`application.answers` holds five services for what is Answer-specific: `runs` (accept, follow up,
fork, wait, and the deployment's Answer capabilities), `artifacts` (Published Artifacts and a Run's
resources), `control` (steering and Child control and reply), `observation` (the Child roster and
observation, activity pages, the overview, step and trace search, and the transcript tail) and
`feedback`. There is no separate public Python SDK for remote callers.

### MCP Server

MCP `retrieve` and `answer` return only durable descriptors; poll `get_run` for
the canonical result. A tool result puts typed JSON in `structuredContent` and
formatted equivalent JSON in its first text block. Expected validation,
authorization, conflict, and temporary-unavailability failures set
`isError: true` with their public text; an invalid argument is named with the
reason, never echoed. A Run the caller may not see reads as not found. Other
failures report only an internal tool failure. Protocol failures remain
JSON-RPC errors.

The 18 public tools form one fixed task interface. `answer` runs the agent
with its internal tools, child agents, and
Memory under the existing owner policy. Run-level steering, continuation,
branching, transcript access, cancellation, and Artifact reads let the caller
direct and receive the work without taking over individual child agents.

Registered public tools, with their arguments (a tool refuses an argument it does not
declare, and `idempotency_key` is an optional replay key of at most 255 characters):

| Tool | Arguments | Returns |
|---|---|---|
| `retrieve` | `query`; `top_k`, `chunk_top_k`, `federated_rerank`, `bm25_query` (at most 1,024 characters), `workspaces`, `all_workspaces`, `filters`, `query_images` (at most three), `idempotency_key` | The Retrieval Run's descriptor |
| `answer` | `query`; `top_k`, `chunk_top_k`, `federated_rerank`, `workspaces`, `all_workspaces`, `filters`, `attachments` (links only), `semantic_highlights`, `history`, `effort` (`low`, `high` or `max`), `timezone`, `independent`, `idempotency_key` | The Answer Run's descriptor |
| `get_run` | `run_id` | The descriptor with `phase`, `durable_progress_version`, `result`, `error_kind`, `error_message`, `repair_reason`, `repair_remedy` and `finished_at`, where `result` is the canonical result of the Run's kind |
| `cancel_run` | `run_id` | The descriptor; a refusal once a Corpus Mutation is past its upstream handoff |
| `list_runs` | `after` (a run id), `limit` (50 unless given) | `{runs}`, oldest first |
| `steer_answer_run` | `run_id`, `instruction` (1–20,000 characters) | `{run_id, control_sequence, kind}`; a refusal when the Run is not live |
| `follow_up_answer_run` | `run_id`, `query` (1–20,000 characters), `idempotency_key` | The continuation's descriptor; a refusal unless the Run is terminal and the caller's |
| `fork_answer_run` | `run_id`, `query`, `idempotency_key` | As `follow_up_answer_run` |
| `get_answer_transcript` | `run_id`, `limit` (1–100, default 20) | `{run_id, status, messages}` |
| `list_answer_artifacts` | `run_id` | `{artifacts, artifact_outcome}`; a refusal until the Run has a stored result |
| `read_answer_artifact` | `run_id`, `resource_id`, `offset`, `length` (at most 1 MiB) | `{data (base64), offset, next_offset, bytes}` |
| `list_workspaces` | none | `{workspaces, records, has_more}` for the first 50 |
| `get_capabilities` | none | `answer_image_capability` and `answer_agent_effort_levels` |
| `create_workspace` | `workspace`, `display_name` | `{workspace, display_name, created}` |
| `ingest` | the REST source fields, including `replace`; `idempotency_key` | The Corpus Mutation Run's descriptor |
| `list_files` | `workspace`, `limit` (1–100, default 50), `cursor` | `{files, count, workspace, next_cursor, fetched_rows}` |
| `retry_files` | exactly one of `document_ids` (at most 100) or `selector: "all_retryable"`; `workspace`, `idempotency_key` | The Corpus Mutation Run's descriptor |
| `delete_files` | `filenames`, `file_paths` or `document_ids` (at most 100 each, at least one); `workspace`, `idempotency_key` | The Corpus Mutation Run's descriptor |

`read_answer_artifact` serves only an available Published Artifact from the
Run's stored result, the same rule as the REST and Web artifact routes; input
uploads and fetched resources are not artifacts.

Management operations are not MCP tools: Profile Memory, Schedules, the model
catalogue, Model Connections and Model Bindings (REST, and the Web's routes), storage
status, corpus reset and resume, and child supervision. MCP argument
objects are not REST payloads; owner identity, resource permissions, and required
idempotency keys still apply. The standalone Memory package's separately bound
MCP server keeps its own five-tool contract (`memory_lookup`, `memory_remember`, `memory_forget`,
`memory_fuse` and `memory_undo`).

### Web

Web routes under `/web/api/*` are browser contracts, not compatibility aliases
for REST. `GET /web/api/bootstrap` (bootstrap contract version 7) returns
authorized workspace state, Files target, attachment limits, image capability,
`active_html_preview_enabled` (whether the page may run a self-contained HTML Artifact in an opaque-origin
preview, `answer.conversations.active_html_preview_enabled`), the document types admitted by their extension (`answer_attachments.extensions`,
the list the [admission rule](resource-reading.md#registration-and-acquisition) applies, which is what the
composer offers),
`agent_effort: {levels, default}` — the efforts this deployment applies to this
caller and, when it is one of them, the level their Answers run at when they
choose none (the deployment's own, lowered to the caller's `agent_effort_ceiling`)
— and `answer_feedback_enabled`,
whether the `answer_feedback` [Runtime Policy](#runtime-policies) offers this
caller the thumbs under an answer, and `can_manage_models`, whether the caller holds
`models.manage`, which is what Settings offers its Models page by (every
[Model Connections](#model-connections) and [Model Bindings](#model-bindings) route checks the action
itself), and `can_manage_runtime_policies`, whether the caller holds `runtime_policy.manage`, which is what
Settings offers its Runtime policies page by (every [Runtime Policies](#runtime-policies) route checks the
action itself) — never bearer or edge tokens. Where the
deployment configured both halves of the browser channel it also returns
`observability: {url, apiKey, service, replay_sample_rate}`, the ClickStack ingestion address, key,
and service name the page's RUM and session replay report under, and the share of sessions whose replay is
recorded; the object is absent otherwise, and the page starts no SDK. Every bootstrap
reads the policies afresh, so a change holds on the next page load. A stored
document that no longer validates never takes the page down: the feedback
policy's leaves `answer_feedback_enabled` `false` and the rating routes answer
503, and the ceiling's leaves `agent_effort.levels` empty and a new submission
answers 503 (so does the active-run limit's), until an administrator replaces
the document.
Each workspace it lists, like each one `/web/api/workspaces` pages and the one
`/web/api/workspaces/create` returns, carries `changes`: the Corpus Mutations its
caller may request there, of `ingest`, `replace`, `delete`, `retry`, `reset`, and
`delete_workspace`. The default workspace never offers `delete_workspace`.
Route families cover:

- `/conversations` (`GET` pages them, `POST` creates one, `DELETE` removes every one of the owner's;
  `PATCH` renames and `DELETE /conversations/{id}` removes one), `/conversations/{id}/history`,
  `/conversations/{id}/goal` (`GET` reads the conversation's goal, `POST` takes one goal command: `{action:
  create|edit|pause|resume|clear, objective?, max_goal_rounds?, workspaces?}`, a `create` starting the goal's first
  round in the composer's workspaces), `/conversations/{id}/commands` (one server-owned command: `{name, input,
  workspaces?, independent?, timezone?}`, recorded in the history's `commands`), `/conversations/{id}/queue`
  (the messages the reader queued behind the conversation's live Run: `GET`, `POST {content}` answering 201,
  `PUT .../queue/order`, and `PATCH` or `DELETE .../queue/{message_id}`) and `/conversations/{id}/workspace`
  (the conversation's Agentspace: its branch heads and snapshots, `.../snapshots/{run_id}`, `.../files?path=`
  and `POST .../reset`, which answers 409 while the Session has a live Run); the one run-resource read
  surface `/runs/{run_id}/resources/{resource_id}` (plus `/thumbnail`), which
  serves an accepted upload, a publication, and an image the run fetched,
  rendered, or adopted under the id its registry recorded;
- `/runs/{run_id}/browser/live/frames`, `/control`, `/input`, and `/screenshot`, the
  live preview of a browser the Run has leased. `frames` is one WebSocket
  (`WS`/`WSS`, the scheme of the page that opened it), and it is accepted only for a
  caller whose session cookie authenticates and whose `Origin` is this application's
  own: a browser can set neither a header nor a token on an upgrade, so those two are
  the whole handshake. The binary opcode carries one frame — a fixed 16-byte header and
  then the JPEG bytes the page's browser encoded, handed on to the byte, never base64 and
  never wrapped in text. The header is `!Qd`, big-endian: bytes 0–7 are this session's own
  sequence number for that frame (a `uint64` starting at 1 that only ever goes up), and
  bytes 8–15 are the moment the page was captured as a `float64` of epoch seconds, which is
  CDP's own frame metadata `timestamp` handed on as it stands: the protocol states that
  moment in seconds since the epoch, and a frame whose metadata carries none is stamped with
  the moment it reached the server instead, a little later and never earlier. A reader drops
  a frame whose sequence is at or below the one it has already drawn rather than painting it
  over a newer one, subtracts the capture time from its clock to know how old the picture
  already was when it was drawn, and compares that frame's number with the newest the
  session has delivered — every text message states it — to know whether it is behind the
  stream or only looking at a page that has stopped changing. The header is fixed-width in
  front of the picture precisely so that a frame and what describes it cannot race each
  other. The text opcode carries the state it arrived in:
  `{"control": "agent"|"human", "driver": <label>|null, "attached": <bool>,
  "ended": <string>, "sequence": <newest frame int>, "frames_per_second": <number>|null,
  "jpeg_quality": <number>|null, "max_width": <number>|null, "at": <epoch seconds>}`.
  `driver` is a *display label* for
  whoever holds the seat, such as `"viewer-3f9a1c04"`, and never a credential: it is
  broadcast to every reader of the Run, so nothing that can drive may travel in it. A text
  message is sent for every
  update, whether or not a frame follows it, so a reader that missed a frame still reads
  who drives from the next one, and the three budget fields say what the session is
  delivering at now — a session whose viewers cannot keep up steps itself down, so the
  rung moves without anybody asking. Both are driven by the page, so a page that is quiet sends
  nothing at all, and the route keeps the socket alive itself: when nothing has gone out
  for 30 seconds it sends one heartbeat, `{"at": <epoch ms>, "sequence": <newest frame int>}`
  — a text message carrying no state field, which a reader applies as no state change and
  no repaint, and whose sequence is the number the last state message stated, repeated
  unchanged: level with the newest frame a reader has drawn it says the page has not
  changed, and ahead of it says a frame was delivered the reader has not drawn yet. That
  is also what holds a proxy's idle window (Cloudflare's is about 100 seconds) open, so it
  does not close a dock whose page has not moved. The 10-second comment keepalive the SSE
  routes use
  (`SSE_KEEPALIVE_SECONDS`) is another protocol's answer to another clock; this route's own
  window is the 30 seconds above. The socket is read-only: a viewer sends it nothing, and
  the budget in force paces every frame it is sent. It captures only while somebody is
  reading it, and a viewer that reads slowly is sent fewer frames rather than older ones.
  A reader whose page is hidden closes this socket and opens no other, which is the whole
  of the protocol for a preview nobody is looking at: the last reader leaving is what
  stops the page's capture, and there is no message for it. It closes `1000`
  when the session ends, and before any frame with `4401` (no credential), `4403` (the
  `Origin` is not this application's), `4404` (no such Run for this caller), or `4409`
  (the Run holds no live session, its close reason the browser failure's own word:
  `not_configured`, `unreachable`, `no_page`, or `expired`). `control` takes the driving
  seat
  (`{"state": "human"}`) or hands it back (`{"state": "agent"}`). A take carries no
  credential and answers the seat as `{"control", "driver", "token"}`: `token` is the
  credential that holds the seat, minted as that one request is answered, written down
  nowhere else and replaced whenever the seat changes hands. A hand-back presents it in
  `X-Live-Seat` and answers `{"control", "driver", "token": null}`; the credential is spent
  with the hand-back, and a hand-back that presents none is refused 409 as `taken_over` with
  the seat still held, because the credential *is* the authority to give the seat up. `input`
  sends one mouse, wheel, key or navigation event (answering 204), carrying that same `X-Live-Seat`
  credential and the `Idempotency-Key` a retry resumes
  under, plus an optional `sequence` — the sender's own count of the events it has sent,
  which the session drops rather than runs when it is at or below one already run, so an
  event the wire overtook cannot land after the event that overtook it. A write with no
  credential is refused as an unprocessable request, and one presenting a credential that
  is not the seat's is refused 409 as `taken_over`: a second reader — which reads the whole
  broadcast, and the broadcast holds only the label — stays an observer. Nothing drives or
  types over the socket: it carries
  the read stream only. `screenshot` serves the last picture the Run's
  browser stored, or 404 where it stored none, so a dock with nothing attached is
  never blank. A refusal here is the browser command envelope, `{kind, message}`,
  with `kind` one of `not_configured`, `unreachable`, `no_page`, `taken_over`,
  `action_failed`, `expired`; every answer of the three HTTP routes is
  `Cache-Control: private, no-store`;
- `/answer`, submission reconciliation, run status and cancel (`GET` and `DELETE /runs/{run_id}`), the
  children roster (whose page also carries the Run's own row — `run_status`, `run_started_at`,
  `run_finished_at` — so a client sees whether Child commands still apply and
  draws the main agent from the same facts every child's row carries),
  child observation/control/guidance reply, fork, transcript and its search, the Run overview and step
  search, Artifacts/presentation, answer feedback, and events. The Web has no steer, resume or follow-up
  route of its own: a send to a conversation whose Run is live is queued behind it, or steers it when the
  request names `delivery: "steer"`, and a conversation continues through the composer;
- `/run-activity`, the reader's recent conversation-linked Answer Runs: what is
  running and what finished where, across conversations. `GET
  /web/api/run-activity?limit=` answers `{"items": [{"run_id",
  "conversation_id", "conversation_title", "status", "phase", "created_at",
  "started_at", "finished_at", "goal_round", "quiet"}]}` for the authenticated owner, newest first,
  bounded to `limit` (1–100, 30 unless given). A row is a conversation-linked
  Answer Run only — a Run accepted through REST or MCP has no conversation and
  is absent — and `conversation_title` is null for an untitled conversation.
  `goal_round` is true when the Run is a goal's continuation round: the page keeps
  it as activity but never announces it as a completion. `quiet` is true when the Run is a
  Schedule's Fire's own Run that succeeded and told its owner nothing (it is on a Schedule that
  keeps one conversation, and its Fire holds no line from `flag_for_owner`):
  activity that is no news, so the page leaves no unread mark for it and announces nothing. The list is a read of the
  durable Runs and never a queue: it creates nothing, and a page derives running
  and unread from it, keeping unread in its own storage and watching only while a
  Run is live ([ADR 0069](adr/0069-the-web-reads-run-activity-from-the-runs-it-keeps.md));
- Files/upload and same-origin `/corpus-runs/{run_id}`
  status/events/cancel/resume, workspaces, images, Memory, the owner's [Schedules](#schedules),
  the owner's MCP Connections ([Personal MCP Connections](personal-mcp-connections.md)),
  the owner's Agent Accounts, the owner's Conversation Contribution, the Agent Skills the
  viewer can load and the owner's own, model catalogue, [Model Connections](#model-connections) and
  [Model Bindings](#model-bindings), the [Notices](#notices-web-inbox) inbox and Web Push, the
  [Runtime Policies](#runtime-policies), `/video-playback` (`POST {url}` resolves a public video page to
  `{embed_url, aspect_ratio}`, 422 where no supported player exists), and `/client-errors`, which logs one
  uncaught browser error.

`/agent-accounts` is an owner's Agent Accounts in Settings. It is Web-only, like Connections:
owner Settings state has no REST counterpart. `GET /web/api/agent-accounts` answers
`{"available": <bool>, "registration": {"allowed": <bool>, "enabled": <bool>}, "accounts":
[{"site", "email", "username", "created_at", "last_used_at"}]}`, the accounts in the order of
their sites. `available` says the deployment composes Agent Accounts, which it does wherever
an Agent Browser is configured; `registration.allowed` is the deployment's allowance for the
Agent to register, which holds where an Agent Browser is configured and
[`account_registration`](configuration.md#agent-browser) is on, and `enabled` the owner's
switch, and what the Agent may do is both. `email`, `username`, and `last_used_at` may be null,
and times are UTC ISO 8601 with a `Z`. `PUT /web/api/agent-accounts/settings` takes
`{"registration_enabled": <bool>}` and is accepted even where the deployment does not allow
registration.
`DELETE /web/api/agent-accounts/{site}` removes the owner's account on a site, and answers 404
where this owner has none there, another owner's account being as unknown as none. Each
answers 200 with the fresh view, and none takes an `Idempotency-Key`, since both writes are
idempotent by key. No answer carries a password,
envelope, key id, or account id ([Security](security.md#agent-accounts)).

`/privacy/settings` is an owner's Conversation Contribution in Settings
([ADR 0041](adr/0041-a-conversation-improves-the-product-only-when-its-owner-asked.md)). It is
Web-only, like Agent Accounts, and no access action guards it: it is the owner's own state.
`GET /web/api/privacy/settings` answers `{"contribute": <bool>, "since": <string|null>}`.
`contribute` is whether the owner lets their conversations be used to evaluate and train models
(on by default for every owner, with no configuration option), and `since` is UTC ISO 8601 with a
`Z` when the owner re-enabled contribution after turning it off, or null while on by default or
off. An owner who has never changed the switch reads `{"contribute": true, "since": null}`.
`PUT /web/api/privacy/settings` takes `{"contribute": <bool>}`, a JSON boolean and nothing else
(422 otherwise), and answers 200 with what is kept, in the same shape. It is idempotent by value:
turning it on while it is on keeps `since` (null if never turned off, or the existing re-enable
timestamp), turning it off clears `since` and stops export immediately, and turning it back on
after turning it off sets `since` to that moment. The operator's trace export,
`scripts/export_traces.py`, honours the setting and has no option that includes opted-out owners or
earlier Sessions: it exports a Run only if its owner contributes then (`COALESCE(contribute, TRUE)`)
and, when `since` is set, the Run's Agent Session started at or after `since`. A Session starts at
the earlier of its own row's creation and the acceptance of its first remaining Run, and the Run's
Session is the one its routing row names, never a Child's. A conversation and everything forked or
followed up from it, on the Web or over REST or MCP, share one Agent Session, and a Run submitted
without a parent starts a new one, so re-enabling after an opt-out covers no earlier conversation,
even one that is continued or forked. A covered
conversation is covered with what it brings in: an attachment, the `history` a REST caller sends
with a request made after `since`, and a Profile Memory the agent recalls, whose body is a Tool
result in the Session. A Run with no Session, a Retrieval or a Corpus Mutation, is never exported.
In `none` and `simple` authentication every caller is the same owner, so one switch covers the
whole deployment, REST and MCP clients included. The setting changes nothing in monitoring
([ADR 0039](adr/0039-observability-is-always-on-and-the-seam-masks-private-data.md)).

The export is a host tool and the server has no surface for it. `make export-traces` runs
`scripts/export_traces.py` and passes `ARGS` on. It reads the deployment's PostgreSQL in one
read-only transaction, in one of two modes that share one record builder and the rule above:

- **Raw**, the default: one JSONL record per Run on stdout or in `--out`, ids as stored, for the
  operator to inspect. `--out` is written with mode 0600, replacing a file already there and
  leaving its directory as it is. `--since` and `--until` bound when a Run was created; `--limit`
  (1000 unless given), `--run-id` and `--owner` narrow; `--dedupe` keeps the newest Run of each
  request fingerprint.
- **Dataset**, `make export-traces ARGS="--dataset DIR"`
  ([ADR 0044](adr/0044-the-training-dataset-is-a-full-re-export-of-whole-consented-sessions.md)):
  `train.jsonl`, `eval.jsonl` and `datasheet.json`, written into a directory that does not exist
  or is empty (mode 0700, the files 0600) and refused for any other. It takes whole Sessions, every
  finished Run (succeeded, failed or cancelled) of each, and `--owner`, `--since` and `--until`
  apply to a Session as a unit, by when it began. `--limit`, `--run-id`, `--dedupe` and `--out` are
  refused, because each would cut a Session or leave the directory. Every owner, `submitted_by`,
  Session, Run, Entry and Child id, and the ids minted for a tool call's intent and attempt, a
  compaction, a steer and a fork's lane, is replaced, wherever it stands in a record, by its
  HMAC-SHA256 under the key `DLIGHTRAG_EXPORT_KEY` ([Configuration](configuration.md)), at least 32
  characters in `.env` or the environment, and the mode refuses to run without it; the same key
  gives the same pseudonyms, so datasets made with it link up. Text is not scrubbed. A Session goes
  to `eval` when a hash of its stored id is below `--eval-fraction` (0.10 unless given) and to
  `train` otherwise, so exporting more never moves one. Records are sorted by Session, creation and
  Run, so the same database, key and options write the same `train.jsonl` and `eval.jsonl` byte for
  byte. `datasheet.json`, written last, states the selection rule and consent basis, the counts
  (which are of the files), the time window, the label distribution, what is left out and why,
  the split, a fingerprint of the key, the SHA-256 of each file, how every time is measured, and the
  limits of the data.

A record is one Run, an episode: `schema_version` (6), `split` (null in raw mode), `run`, `input`,
`routing`, `session`, `steps`, `children`, `evidence`, `session_notes`, `result` and `labels`.

- `run` has the status, stop reason, error kind (never the error message), and `created_at`,
  `started_at`, `finished_at` and `duration_seconds`.
- `routing` has the fingerprints of the models the Run was accepted with, its context policy revision, its
  agent Lane and source Lane, and the entry a fork starts from; it is null for a Run with no routing record.
- `steps` are the entries the Run itself wrote, in Session order, each with `sequence`, `entry_id`,
  `parent_entry_id`, `type`, `schema_version` (that of the entry's payload format), `timestamp`,
  `payload` as stored but for `provider_state`, and `tool`. An assistant message or a compaction
  carries its `call` at `payload.call`: the model, parameters, prompt digests and timings
  (`queued_ms`, the wait for a model slot, and `duration_ms`) of the model call that made it, absent
  on a step written before it existed
  ([ADR 0043](adr/0043-a-step-records-the-model-parameters-and-prompt-digests-it-ran-on.md)). A tool
  result's `tool` has `started_at`, `ended_at` and `duration_ms`, from the `tool_start` and
  `tool_end` events of its call, each null where those events do not say it exactly.
- `session` has `id`, `head_entry_id` (the Run's last entry) and `carried`: the entries of the chain
  above the Run's first step which no exported Run wrote, whole, root first, because retention
  pruned their Run, its owner deleted it, or an option left it out. The Run saw them. The rest of
  the chain is steps of the Session's other records, so a consumer rebuilds all of it by following
  `parent_entry_id` from the first step through those steps and `carried`; no list of it is kept,
  since it would grow with the square of a conversation.
- `children` are nested episodes, each tied to the step that spawned it by `parent_call_id`, with
  its own `steps`, `started_at`, `finished_at` and `duration_seconds` (null while it has not
  finished).
- `evidence` lists the ledger snapshots the Run's tool calls left, by digest and locator and with
  no passage text; `result` is `{"sources": [...]}`, the sources the answer cites with the
  passages cited, or null; `labels` lists the owner's judgements of its answers, each `agent`
  (`main` or a Child), `sequence` of the step judged, `value`, `reasons`, `note` and `given_at`, and
  is never reduced to a score.

`GET /web/api/skills` is what `/skill:` completion offers: `{"skills": [{"name",
"description", "source"}]}` for the built-in, global and own Skills the viewer's agent can load.
An own Skill its owner turned off is not in it, and a same-named Skill of a lower tier is.
`/skills/mine` is the owner's own Skills in Settings, Web-only like Agent Accounts, and none of it
takes an `Idempotency-Key`, since each write is idempotent. `GET /web/api/skills/mine` answers
`{"skills": [{"name", "description", "enabled"}], "limit": <int>}`, the owner's own tier by name
with those turned off included, and `limit` the quota of Skills an owner may keep.
`PUT /web/api/skills/mine/{name}/enabled` takes `{"enabled": <bool>}` and answers 200 with the
updated row. `DELETE /web/api/skills/mine/{name}` answers 204, and
`GET /web/api/skills/mine/{name}/document` the Skill's `SKILL.md` as `text/plain` with
`X-Content-Type-Options: nosniff`, whether the Skill is on or off. The three that name a Skill
answer 404 in the general envelope (`error_type: "not_found"`) where this owner has none: a
built-in or global Skill, another owner's, and a name that is not kebab-case are as unknown as no
Skill at all. A `/skill:` request for a Skill the owner turned off, and that no lower tier serves,
is refused with `invalid_request` and says to turn it on in Settings.

An answer that cites a stored image is projected with that image addressed on
this origin: `<img src>` is rewritten to the run-resource address when the run
holds the bytes (matched on the URL its own row recorded), and left exactly as
the answer wrote it otherwise — no image is fetched to make a rewrite possible.
[ADR 0016](adr/0016-one-run-resource-read-surface.md) owns the decision.

`/web/` is unpersisted New Chat;
`/web/conversations/{conversation_id}` selects a durable owner-scoped
conversation; `/web/notices/{notice_id}` loads the application shell and opens
the Notices inbox focused on that Notice. The URL is authoritative for reload
and browser history.

A missing, expired, or rejected sign-in is answered by what the request is. A
browser's top-level navigation (`Sec-Fetch-Mode: navigate`, GET, no
`Authorization` header) is redirected to `/web/login?next=…` wherever it
points, a download link under `/web/api` included, and drops a pasted-token
cookie that stopped working. Every other request (`fetch`, a nested frame, a
bearer header) gets HTTP 401 in the general envelope (`error_type: "auth"`),
never a redirect or the login page, and its cookies are left alone. A client
that sends no `Sec-Fetch-Mode` is judged by the path: `/web/api/*` answers the
401 and any other `/web` page redirects. With an edge-asserted identity nothing
redirects; the edge owns sign-in. The browser app reads any 401 as the end of
its sign-in: it replaces the page with one prompt to sign in again that returns
to the current URL.

`POST /web/api/answer` takes a JSON body, or a multipart form when it carries attachments (the form's
`workspaces` is a JSON list; the file parts are `attachments`). The fields are the owner-scoped
`submission_id` (required, a UUID), `query`, an optional `conversation_id`, `workspaces`, `requested_skill`
(a Skill chosen by `/skill:` completion), the same optional `effort`, `timezone` and `independent` as REST
and MCP, and `delivery`. It returns HTTP 202 with canonical `{kind: "accepted", conversation, turn}`. A send
to a conversation whose Run is live creates no turn: `delivery` `queue` (the default) holds it behind that Run
as the next turn, and `steer` injects it into the Run, falling back to the queue where the Run takes no more
steers. The answer is then `{kind: "queue", message}` or `{kind: "steer", run_id, control_sequence}`, and a
send that carries attachments is refused rather than delivered to a live Run.
For a first submission, the server creates conversation, turn, blobs, and run in
one transaction from the owner-scoped `submission_id`. On an ambiguous result,
use `GET /web/api/answer-submissions/{submission_id}`; the browser must not
blindly repeat the POST. Submit, lookup, and `POST /web/api/answer/{run_id}/fork`
refuse typed failures with `{kind, message, error_kind?}`, where `kind` is one
of `invalid_request`, `attachment_rejected`, `scope_forbidden`,
`conversation_missing`, `submission_conflict`, or `service_unavailable`, and
`error_kind` names the stable answer error kind when admission rejected the
input. `service_unavailable` can also follow an accepted submission, so the
browser reconciles through the lookup or retries with the same `submission_id`.
Request-shape validation, sign-in, and internal failures keep the general
envelope.

The browser reads an agent's activity a page at a time with
`GET /web/api/answer/{run_id}/transcript`: the Run's main agent, or the Child
Session named by `child`. An assistant message's `tool_calls` entries carry `id`, `name`, and —
where the call's `tool_progress` event carried one — the optional `subject`: the same bounded
`object_label` the live Tool row shows, joined from the Run's durable events. It is metadata about
what the call acted on, not the call's result. `limit` is 1-50 (default 30). Without a cursor it
returns the newest page; each page holds the messages older than the `before`
sequence, oldest first, and carries `next_before` (the cursor of the page before
it, null at the start) and `running` (whether that agent is still working, so a
Tool call without a result is in flight). An assistant message also carries
`reasoning`, the model's own thinking for that turn, when the provider returned
any: it is projected through the same reader content gate as the message's words,
bounded to 4000 characters, and omitted rather than sent empty. The live
`reasoning` frame is the same text while the Run runs; this is how the trace reads
it back, and REST and MCP's transcript tail do not carry the field
([ADR 0065](adr/0065-the-models-reasoning-is-a-trace-surface-bounded-and-masked.md)).
Each message carries `at`, the moment
its entry was written, so a pane times a Tool step by the gap between the message
that called it and the result's, and a call still in flight by the clock it
holds; a message built from a request rather than a stored entry leaves it out. A
page reads the Run's own messages: the Run's main agent is one Session across
every Run of its conversation, and what spans those Runs is what a conversation
projects.

A reader that already holds a transcript asks the other way round with `since`:
the oldest messages written after that sequence, so asking again from the last
message it holds appends what landed without skipping one. A delta carries
`next_before: null`, because walking back is the page read's business. `before`
and `since` are alternatives: naming both is a 422.

`GET /web/api/answer/{run_id}/children/{child_session_id}` observes a
Child without its transcript. The Inspector is a reading surface: it shows that observation (including
the controls a Run received) but offers no child control or guidance reply itself; the two POST routes
below keep their contract for clients that call them directly, and an owner who wants to act does so in
the conversation.

A reader searching those words asks `GET /web/api/answer/{run_id}/transcript/search`
with `q`, and gets back the messages of every agent of that Run that hold them, each naming
its agent and carrying the words in their neighbourhood, so the dock marks exactly what the
search read. That answer states how many matches the Run holds — a shortened list says so —
and whether the words as written answered or a looser reading of them did.

An owner judges one message of an answer with `PUT /web/api/answer/{run_id}/feedback`, body
`{agent, sequence, value, reasons, note}`. `agent` is `main` for the Run's own agent or a Child
Session's id, spelled as the transcript and the search name it (lower-case, canonical), and
`sequence` is the message's own `sequence` in that agent's transcript. `value` is `up` or `down`.
A `down` says why in `reasons` — any of `unsupported`, `factual_error`, `too_verbose`, `off_topic`,
and `irrelevant_citations`, kept once each in that order — or in a `note` of the owner's own words
of up to 2000 characters, trimmed and null when empty; one that says neither, with no reason and no
note, is refused with 422. An `up` carries neither, and one that does is refused with 422. Judging a
message again replaces the earlier judgement whole. The answer is 200
`{run_id, agent, sequence, value, reasons, note, updated_at}`, `updated_at` being when the
judgement was last given, in UTC ISO 8601 with a `Z`, as the roster states its times.

Only an assistant message that Run itself wrote can be judged. A user message, a tool result, a
message an earlier Run of the same conversation wrote, and a message of another Run's Child all
answer 404, because the statement that keeps a judgement also checks that its message is there:
a judgement for a message that is not there is never stored. `DELETE
/web/api/answer/{run_id}/feedback?agent=&sequence=` takes a judgement back and answers 204 whether
or not there was one, and `GET` answers what the owner has given the Run's messages. The Run has
to be the caller's own (404 otherwise, for all three). Rating asks for no access to the workspaces
the answer searched, because a judgement is its owner's own state
([Security](security.md#actions-and-presets)); whether the owner is offered it is the
`answer_feedback` policy below. Where it is off for the caller, `PUT` answers 403 "Answer
feedback is turned off for you" and `GET` answers `enabled: false`, but `DELETE` still takes a
judgement back, because that removes only the owner's own data. A judgement that cannot be
kept is refused with 422 before the message is looked up. A Run's judgements are
deleted with it. REST and MCP have no route to give, read, or take back a judgement; a
Child's row, which REST shares with the Web, still carries the owner's judgement of its answer.

The Web event stream follows the same durable sequence as REST but projects a
typed `AnswerPresentation` (`video_links`, `answer_text`, `parts`, `sources`,
`evidence_images`, `link_cards`, `artifacts`, and `artifact_outcome`). Conversation history
uses the same shape. Pending, failed, and cancelled turns remain visible;
only succeeded turns become model history. A history turn also carries the
`steering_messages` its Run received, oldest first and at most the newest 50:
the owner's own steers of the parent Run, never a Child's targeted control or a
message the parent wrote itself. The Web draws them under the question, above
the Run's answer. Each turn carries the two facts the thumbs under its answer
need: `answer_sequence`, the `sequence` of the message the Run answered with, and
`feedback`, the owner's judgement of exactly that message as `{value, reasons, note}`.
The message a Run answered with is the one its agent ended on: its last assistant
message, when that carries no tool calls and says something. `answer_sequence` is
null until there is one (and for a turn just accepted), `feedback` is null while the
owner has given none, and a judgement of any other message of the Run is not shown.
The same two facts come on a Child's row as `result_sequence` and `feedback`, in the
Child's own Session. A turn also carries `quiet`, true for the turn a Schedule's Fire started that
succeeded and told its owner nothing (the rule of run activity's `quiet`): the Web folds such a
turn into one line, and a run of them into one that counts them
([ADR 0103](adr/0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md) Decision 16).

History defaults to the newest 40 turns and accepts a sealed cursor plus a limit
up to 100. Attachments are owner-scoped, content-addressed run blobs and are
re-registered lazily for continuations. Count, per-file, and total-byte limits are
validated before acceptance; read failures after acceptance produce a terminal
error rather than silent omission. Lifecycle details are centralized in
[RunRuntime and durable query execution](run-runtime.md).

## Contexts

`contexts` always contains `chunks`, `entities`, and `relationships`. Public
REST/Web responses use image routes rather than inline base64. In-process
internals may carry bounded `image_data` for model use.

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

Entity rows contain `entity_name`, `entity_type`, `description`, `source_id`,
and optional `reference_id`. Relationship rows contain `src_id`, `tgt_id`,
`description`, `source_id`, and optional `reference_id`. `source_id` is a
comma-separated list of supporting chunk IDs.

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

`access` is present on an `answer` source whose Run recorded how far it reached it: `read` (it opened the
original), `copied` (it copied it into its workspace) or `excerpt` (it saw only what a search returned of it).
The Run's result records it as `source_access` (see [Common Answer Terms](#common-answer-terms)), one entry for each
public source with the furthest reach it made, and a projection puts that reach on the source whose `source_uri`
(or one of the entry's `given_urls`) the entry names. The key is absent for a source the record does not name,
for a source with no public address, and for every source of a result settled before the record was kept;
`retrieve` never states it. It is on the sources of REST and MCP results and of an Artifact's presentation, and
the Web's presentation carries it on each source, which that projection addresses as `source_url`; the Web
draws it beside the source's title as a read-only mark.

`source_uri` is stable provenance. `download_url` is an authorized projection
(`/files/raw/{document_id}` for REST,
`/web/api/files/raw/{document_id}` for Web); MCP transport-neutral payloads
leave it null. `retrieve` returns all retrieved sources. `answer` returns cited
sources only and sets `cited_chunk_ids`. Projecting a historical result does not
re-authorize its source: the live download and visual routes return 404 after a
document is hidden.

## Citations

`references` is the compact `{id, title}` projection of validated cited sources.
Inline citations accept:

| Format | Meaning |
|---|---|
| `[1-2]` | Document/reference 1, its second chunk (1-based) |
| `[3]` | Document/reference 3 |

Resolve `[1-2]` by finding source `id: "1"`, then chunk `chunk_idx: 2`.
`page_number` helps navigation but does not affect citation validity.

Markers are recognized in Markdown prose. Code, math, escaped brackets, existing
link/image contents and reference definitions stay literal. A real reference
link such as `[official][1]` with a `[1]: ...` definition takes priority over
the numeric citation form. Validation, source selection, highlights and browser
badges share this interpretation. Finalization preserves surrounding Markdown
and ordinary `References` sections; only actual invalid markers are removed.

Visual bytes are read through authenticated routes. Both full and thumbnail
reads return 404 when the chunk has no attributable, currently finalized
Product Document; cached thumbnails do not bypass that check:

| Interface | Reference |
|---|---|
| REST | `/images/{workspace}/{chunk_id}?size=thumb|full` |
| Web | `/web/api/images/{workspace}/{chunk_id}?size=thumb|full` |
| MCP | REST-style URL when a reachable REST route exists; no MCP binary stream |
| Application | Render references; internals may also expose `image_data` |

## Multimodal Inputs

Use answer attachments for question-local documents/images:

```bash
curl -X POST http://localhost:8100/answer \
  -F 'request={"query":"What does this show?"};type=application/json' \
  -F 'attachments=@photo.png'
```

Use `query_images` only for visual retrieval against the knowledge base:

```json
{
  "query": "diagrams like this",
  "query_images": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,<base64>"}}
  ]
}
```

Image support is a deployment capability. Discover it through REST
`GET /health`, MCP `get_capabilities`, or
`await application.answers.runs.capabilities()`. Unsupported/unknown image input
fails closed with `current_images_unsupported` or
`answer_image_capability_unknown`.

The agent efforts a deployment applies to a caller are the same kind of fact. MCP
`get_capabilities` reports them as `answer_agent_effort_levels` and the Web bootstrap as
`agent_effort.levels`, for the caller asking: the levels the answering model cannot express and the levels above
that caller's `agent_effort_ceiling` are not in them, and a deployment whose answering role owns its reasoning
through raw model kwargs offers none. An `effort` that is one of the three levels but outside that set is accepted and never a
validation failure: it runs at the nearest level that applies, or is ignored, and the Run trace's
`agent_effort` records the level that ran. A ceiling policy that cannot be read offers none.

## Workspace And File Management

| Route | Contract |
|---|---|
| `GET /workspaces` | Page the authorized workspace catalogue. |
| `POST /workspaces` | Create an empty workspace attributed to the caller (201; duplicate 409). |
| `GET /workspaces/{workspace}/storage` | Read operator storage/promotion state. |
| `POST /runs/corpus/reset` | Accept Corpus Reset while retaining Workspace identity and history. |
| `POST /runs/corpus/delete-workspace` | Accept Workspace Delete for an explicitly named, registered, non-default workspace (404 once it is gone). Like reset, it may name the Workspace's waiting mutation as `supersedes_run_id`. |
| `GET /files` | Page processed files for one workspace. |
| `POST /runs/corpus/delete` | Accept durable deletion by exact path, name, or document ID. |
| `GET /files/failed` | Page failed documents. |
| `POST /runs/corpus/retry` | Accept retry for exact document IDs or `all_retryable`. |
| `GET /files/raw/{document_id:path}` | Stream or redirect one authorized source. |
| `POST /metadata/search` | Page matching document IDs. |
| `GET /metadata/{doc_id}` | Read one document's metadata. |
| `POST /metadata/{doc_id}` | Merge nonempty custom metadata. |

REST uses resource-oriented operations:

```bash
curl -X POST http://localhost:8100/workspaces \
  -H 'Content-Type: application/json' \
  -d '{"workspace":"Research Notes"}'

curl -X POST http://localhost:8100/runs/corpus/reset \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: reset-research-notes-1' \
  -d '{"workspace":"research_notes"}'
```

`GET /workspaces` orders by workspace ID and pages with `limit` (default 50,
maximum 100) plus a sealed cursor. Access filtering happens after catalog
paging; the cursor is encrypted, so it names no row its caller cannot see. The
response contains `workspaces`, `records`, and `next_cursor`. MCP
`list_workspaces` returns only the first 50 plus `has_more`.

Corpus deletion, reset, and Workspace Delete are durable Run actions rather than
direct mutation routes. Every Corpus Mutation, ingest and uploads included,
needs a Workspace the catalogue lists: one never created, or deleted, is refused
before anything is staged, and an unreadable catalogue refuses with 503. REST
and MCP refuse it as not found (404). The Web files routes (listing, upload,
delete, and failed-file recovery) answer 409 from their own catalogue check,
which the page reports as a Workspace that is no longer available. A retried idempotency key
returns its Run first for a delete, retry, reset, Workspace Delete, or remote
ingest; a local source or upload is identified by the bytes it stages, so a
retry after its Workspace is gone is refused like a new submission. A Run
accepted while its Workspace was being deleted runs after that delete and
fails as `workspace_not_found` before any effect. Reset preserves the Workspace
registry, access scope, and history.
Workspace Delete also removes the Workspace from the catalogue and cancels
mutations queued behind it; Runs and Conversations stay. Either may supersede
one mutation waiting for repair. Web
Files uses a workspace-bound sealed keyset cursor, defaults
to 50 files (maximum 100), and orders by `updated_at DESC, id ASC`; processed
rows appear only after Product Document finalization. An ingest finalizes each
document as soon as LightRAG has settled it, so a multi-document ingest's rows
appear one by one while its other documents are still processing. The
failed-files view remains administrative and available for repair regardless of
publication.

## Model Catalogue And Profile Memory

| REST route | Contract |
|---|---|
| `GET /models/catalogue` | Effective runtime overlay with revision. |
| `PUT /models/catalogue` | Upsert one complete endpoint profile under optimistic revision; requires `models.manage`. |
| `DELETE /models/catalogue` | Remove one overlay entry under optimistic revision; requires `models.manage`. |
| `GET /memory` | Newest-first active records with `limit` 1–100 and sealed cursor; each names its `kind`, `origin_kind` and `scope` (the Skill whose work it holds in, or null). |
| `POST /memory` | Remember one owner-scoped Profile Memory record of kind `preference`, `fact` or `experience`; 422 for a `supersedes_id` that is not an id. |
| `POST /memory/fuse` | Replace 2–10 active records with one supplied sentence; `kind` is required when they differ; 422 for a `memory_ids` entry that is not an id. |
| `GET /memory/runs/{run_id}/changes` | What one Run's writers left in the owner's Profile Memory that is still active, oldest first: `{changes: [{memory_id, kind, body, scope, action, change_id, writer}]}`. `action` is `add`, `update` (a remember that named a predecessor) or `fuse`, read from the operation journal row behind the record; `writer` is `agent` for a record the Agent's own memory tool wrote in the Run and `conversation` for one the Session Memory Pass wrote after it. A record since forgotten, corrected or merged away is not listed, nor is one an undo restored (an undo of an undo is refused), nor one whose journal row has aged out of the retention window, since nothing could undo it. Owner-scoped: another owner's records under the same `run_id` are never listed. Empty, not refused, while the owner's Profile Memory is off. |
| `DELETE /memory/{memory_id}` | Forget a record. 422 for a `memory_id` that is not an id. |
| `POST /memory/changes/{change_id}/undo` | Apply the compensating undo. 422 for a `change_id` that is not an id. |
| `GET|PUT /memory/settings` | Read/change the owner capability switch. |
| `POST /memory/clear` | Clear owner records; returns 204. |

`POST /memory`, `POST /memory/fuse`, `DELETE /memory/{memory_id}` and `POST /memory/changes/{change_id}/undo`
require an `Idempotency-Key` header (1–255 characters, 422 without it), as the Web's routes of the same names
do (the Web has no fuse route); `POST /memory/clear` and `PUT /memory/settings` (body `{enabled}`) do not. A memory or change id is a UUID, and one that is not is
refused with the shared 422 before storage, on the Web routes as on the REST ones. A well-formed id no record has is not a 422 but a receipt
whose `outcome` is `unchanged` (forget) or `conflict` (undo, fuse, remember with a `supersedes_id`).

The Web adapter exposes the same paginated `GET /web/api/memory` contract for
the Settings memory list, which labels a record the Session Memory Pass wrote
(`origin_kind` `session_pass`) as learned from a conversation; per-record forget
and undo use the existing Web mutation routes and owner policy. Settings opens
independently of Memory reads. `GET /web/api/memory/runs/{run_id}/changes` is
the same read as the REST route above, for the notice under an answer: its
`change_id` is what `POST /web/api/memory/changes/{change_id}/undo` takes for an
`update` or a `fuse`, and an `add` is taken back with `DELETE /web/api/memory/{memory_id}`.
A record the pass wrote names the Run whose success scheduled it in its
provenance `run_id`, which is what lists it under that answer.

A fuse names its sources and the sentence that replaces them; the store never
words it. The receipt's `memory_ids` lists the new record first and the
superseded sources after it, and its `supersedes_id` is null. A malformed
request is refused: fewer than two or more than ten ids and a body outside
1–500 characters by request validation (422), and a repeated id, mixed kinds without `kind`
or sources of different scopes with 409. A source
that is not the owner's or not active, or a body another active record holds,
returns `outcome: "conflict"` and changes nothing.

Memory cursors are sealed and owner-independent as tokens; owner scope remains
an authenticated query predicate. Invalid cursors return 422 before storage.
When Memory is disabled, mutation/recall operations are unavailable except
reading/changing the setting.

A record's `kind` says whose statement it is and how it is recalled: a
`preference` is what the owner wants of an answer, a `fact` what the owner is
like, and an `experience` what the agent learned to be true about its own work.
Recall injects two labeled sections, every line naming its kind and when the
record was last written, to the hour in UTC (`- (preference, 2026-10-17 14:00) ...`);
the block's title says once that times are UTC. **Relevant to
this request** is filled first: the ten best records of any kind with evidence
that they bear on the question — a word-for-word restatement, a shared content
word, or embedding similarity at or above the model's calibrated relevance
floor — within half the budget. **Standing memories** apply to every answer:
the newest preferences and experiences, whatever the question, in what the
budget has left and leaving out any record already shown as relevant. A
standing record crowded out by newer ones is not deleted; a question that bears
on it brings it back as relevant, and the block ends by saying how many
standing memories it did not show. Records are indexed for BM25 the way
corpus chunks are: the corpus language classifier labels each fact, and that
language's profile analyzes it (jieba for Chinese, stemming and stopwords for
English, German and the other profile languages), so function words never count.
A question is searched in every language the owner's facts are in, so a Chinese
question naming Python meets an English fact. Without pg_jieba Chinese facts are
indexed under `simple`; without pg_textsearch there is no BM25 index, and facts
need an exact restatement or embedding similarity. Only `voyage-multimodal-3.5` has a floor:
0.35, calibrated at 1,024 dimensions; with other models, and whenever the query
embedding misses its two-second deadline, facts are recalled by their words.
A record the Session Memory Pass wrote from the owner's own words carries them, a short
verbatim excerpt of at most 120 characters in the language the owner wrote, and recall shows
them on a second line under the memory, with the Agent's `memory_lookup` as with the injected
block: `  owner said: "…"`. Nothing else about the line changes, and the id a lookup adds stays on
the first. Both sections share an 8,000-character budget that counts each rendered line, its
kind and time label included, and for a record that has one its quote line, the words and 17
characters of framing: a record with a full quote costs up to 120 characters more, so fewer
records fit. The Agent's `memory_lookup` tool and the
dlightrag-memory MCP `memory_lookup` also list the ten newest other memories
with their ids, so an agent can correct a record that recall did not find
relevant; the Agent's lines carry the same time after the kind, and each MCP record
is `{memory_id, kind, body, written_at_utc, quote, scope}`, `written_at_utc` being that time (`YYYY-MM-DD HH:00`,
null when the record has no timestamp), `quote` the owner's words or null and `scope` the Skill the
record holds in or null. Every section
lists oldest first. The quote is written by the pass alone: `memory_remember`, `POST /memory`,
`POST /memory/fuse` and the MCP write tools take none.

A record may also hold in one kind of work only, its `scope` ([ADR 0133](adr/0133-an-experience-carries-the-skill-it-was-learned-in-and-stands-only-where-that-skill-is-loaded.md)):
the name of a Skill, which only the Session Memory Pass gives, once, to an experience it adds. A
scoped record's label reads `(experience for <scope>, time)`, and it costs its scope and five
characters more of the budget. Recall's two sections draw only from records with no scope and
records whose scope is in effect, a scope being in effect for a Run once a Run of its Session has
loaded that Skill, and the injected block is made again when a Run loads one; the Agent's
`memory_lookup` and the MCP one reach every scope. A correction keeps the scope of the record it
replaces, a fuse of records of different scopes is refused with 409, and none of `memory_remember`,
`POST /memory`, `POST /memory/fuse` or the MCP write tools takes a scope.

The Agent's memory tools are `memory_remember`, `memory_forget`, `memory_undo`
and `memory_lookup`; a Child holds only `memory_lookup`. `memory_forget` of an id no
memory has, or of a body no active memory has exactly, is an error that points to
`memory_lookup`; of a memory already forgotten or replaced it says so and is not.
`memory_undo` names an active record by id or exact body and compensates the change behind
its current form. Of an id no memory has, or a body no active memory has exactly, it is an
error that points to `memory_lookup`, and so is an undo of a memory already forgotten or
replaced, which it says is no longer active. A `memory_id` of `memory_forget` or `memory_undo`,
or a `supersedes_id` of `memory_remember`, that is not an id at all is refused as invalid
arguments before storage, with the same pointer to `memory_lookup`; the tool schemas stay
plain strings, because a Run's tool schemas are pinned when it is accepted. MCP adds
`memory_fuse`, which the Agent never holds, and its `memory_undo` names a change id.

### Profile Memory Package Internals

Global product vocabulary in [Domain Language](domain-language.md) keeps only **Memory Record** and **Session Memory Pass**. The storage and operation mechanics owned by `packages/memory` use these internal terms:

- **Memory Subject**: the host-bound owner identity that scopes every Memory store operation (JWT owner, deployment owner under `none`/`simple`, or stdio MCP `--subject`), never accepted from a model tool argument.
- **RecallResult**: the structured query-aware recall outcome returned by the package (relevant section + standing section sharing one character budget, filtered by active Skill scopes), never a pre-rendered prompt fragment.
- **Memory Operation / Vocabulary**: one host-bound, owner-scoped `remember`, `forget`, `undo`, `fuse`, `recall`, `lookup`, `browse`, or `clear` request carrying an idempotency key and trusted provenance; tool names prefix the package method with `memory_` (`memory_remember`, `memory_forget`, `memory_undo`, `memory_lookup`, plus MCP-only `memory_fuse`).
- **Memory Fusion**: one atomic operation superseding 2–10 active records with one supplied replacing sentence (from a Session Memory Pass verdict, Settings, or MCP — never an Agent tool).
- **Memory Undo Addressing**: compensating one change (by `change_id` over REST/MCP, or by active `memory_id`/exact body from the Agent's `memory_undo`); an undo writes a restored record and cannot itself be undone.
- **Memory Operation Receipt / Journal**: the replay-stable outcome (`change_id`, action, affected ids, provenance, links) committed atomically with record transitions in the package's owner-scoped journal.
- **Memory Record Lifecycle**: `active → superseded` or `active → forgotten` (idempotent tombstone, retained under the shared retention floor; `POST /memory/clear` physically erases records and journal without touching conversation history).

## Model Connections

A [Model Connection](security.md#model-connections) is an endpoint and the keys that call it. Every route
needs `models.manage`, which ordinary callers never hold; the browser serves the same routes under
`/web/api` (`/web/api/models/connections` and below), with the same payloads and answers, for Settings' Models page. They
are not MCP tools
([ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)).
A Run resolves its Connection's current keys on each call, so a rotation reaches a Run under way and a
revoked Connection fails its next call as `model_connection_revoked`. A Connection the published [Model Bindings](#model-bindings) call is not retired,
and rotating one without a `use` checks every use the bindings make of it. Credentials belong in `keys` and `headers`, never in the
`base_url`'s path or query.

| REST route | Contract |
|---|---|
| `GET /models/connections` | The deployment's [Model Connections](security.md#model-connections), oldest first: `{connections: [{connection_id, name, host, state, secret_version, key_tag, last_check, created_at, created_by, updated_at, updated_by}]}`. `host` is the endpoint's host and port, null for an SDK's own default; `state` is `active`, `retired` or `revoked`; `last_check` is `{at, outcome: ok\|failed, latency_ms, error_class}` or null (unchecked). A secret is write-only: no response carries a key, a header value or an envelope. Requires `models.manage`, as every route below does. |
| `POST /models/connections` | Create a Connection from `{name, base_url, keys: [..], headers: {..}}` and answer 201 with it. `base_url` is null for an SDK's own endpoint, and otherwise passes the deployment's `models.endpoint_policy`; it never changes. 422 for a refused endpoint, name, key or header. |
| `GET /models/connections/{connection_id}` | One Connection; 404 for an id none has. |
| `PATCH /models/connections/{connection_id}` | Rename it: `{name}`. |
| `POST /models/connections/{connection_id}/rotate` | Replace its secret, one version on, from `{keys, headers, use?}` (the whole replacement) or from `{key_slots, headers, keep_headers, use?}`, where each of the one to 16 slots is `{keep: <6-hex key_tag>}` or `{replace: <key>}` and `keep_headers: true` keeps the stored headers (exactly one of `keys` and `key_slots`; `keep_headers` needs `key_slots` and excludes `headers`); answer `{connection, failures}`. With a `use` it is checked for that use, without one for every wire the published bindings call it over; it is saved even when a check fails, and `failures` lists each call that failed as `{where, error_class}` (`where` is the place of the document that makes the call, `null` for a `use` the bindings do not make; the client words both). With nothing to check `last_check` is null and `failures` is empty. A `use` the Connection cannot serve (a fixed-host Web adapter on another endpoint, a pool for a wire that takes one key, headers the wire cannot send) is a 422 and saves nothing. 409 when the Connection changed meanwhile or is not `active`. |
| `POST /models/connections/{connection_id}/check` | Make one real call over the wire `{use}` names and answer the Connection with its new `last_check`. A `use` is `{kind: chat, provider, model, api_family?, structured_output?}`, `{kind: embedding, provider, model, dim}`, `{kind: rerank, strategy, model}` or `{kind: web, adapter: exa\|tavily\|deepseek}`. |
| `POST /models/connections/{connection_id}/retire` | Retire an `active` Connection; its secret stays until a later change erases it. |
| `POST /models/connections/{connection_id}/revoke` | Erase its secret now and mark it `revoked`, which is final. |

## Model Bindings

[Model Bindings](security.md#model-connections) say which Connection's model each role calls and with what
options. Every route needs `models.manage` and is served under `/web/api` as well. A reader replica reads them
and cannot publish. An Answer, Retrieval or Corpus Mutation Run pins the revision that is the head when it is
accepted and resolves its models through it to the end ([ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)). A document is `{chat: {default, roles: {extract, keyword, query, vlm}}, embedding, rerank, web: {search, extract}}`:
a chat role is a complete assignment or `"inherit"`, an assignment names its `connection` and states the engine's
options without `api_key`, `base_url` or request headers, and an option left out takes the engine's default and is
written into the revision. A revision is `sha256:` over the document's canonical JSON.

| REST route | Contract |
|---|---|
| `GET /models/bindings` | The head: `{revision, document, connections, uses}`, with the views of the Connections it calls and, by Connection id, the places of the document that call each (a rerank that is turned off calls none). `revision` and `document` are null before the first publication, and `document` alone is null when this release cannot read the head: publishing over it, with that `revision` as `expected_revision`, replaces it. |
| `GET /models/bindings/revisions` | Every revision, newest first: `{revisions: [{revision, parent_revision, published_at, published_by}]}`. |
| `GET /models/bindings/revisions/{revision}` | One revision with its `document`; 404 for one never published. |
| `DELETE /models/bindings/revisions/{revision}` | Delete one unused historical revision and answer `{deleted}`, writing a `delete` audit row in the same transaction. 404 when absent; 409 with `error_kind: "bindings_revision_in_use"` when it is the published head or pinned by a `queued`/`running` Run; 503 on a read-only replica. |
| `POST /models/bindings/revisions/prune` | Delete every unused non-head historical revision in one transaction and answer `{deleted, kept_in_use}`, writing a `prune` audit row per deleted revision. The published head and revisions pinned by `queued`/`running` Runs are kept (`kept_in_use` counts non-head revisions retained for in-flight Runs); 503 on a read-only replica. |
| `POST /models/bindings/publish` | Publish `{expected_revision, document}` over the head the writer read (`expected_revision` is null before the first publication) and answer the new head as `{revision, document, connections, uses, published}`; `published` is false where the document is the head already (nothing is made or audited). It refuses at the first failing step with 422 and `results: [{where, step, reason}]`: `validation` (a document the schema refuses, such as an empty model name; a Connection that is missing, not `active`, or cannot serve its use; or a document that would not read back from storage as written, such as a `-0.0`; in the free-form options `model_kwargs` and `agentic_model_kwargs` a whole number written as a float, at any depth, is stored as the integer, so `1.0` and `1` are one value and one revision), `catalogue` (a reasoning level the catalogue cannot resolve), `embedding` (a model or dimension that would put the stored vectors, or Memory's column, in another space, naming each workspace and vector target), `live_check` (the real call over a wire the head does not already make, with the failure's class). 409 with `error_kind: "bindings_revision_conflict"` when the head moved, naming the current revision; 503 when the baselines the stored vectors recorded cannot be read, so that nothing is published on a guess (try again). |
| `POST /models/bindings/restore` | Publish an old revision again: `{revision, expected_revision}`. It is checked and answered as any publication is, and keeps the revision it had: a Connection the revision names that is gone, retired or revoked is refused with a 422 that lists each place, as a publication's refusal does. 404 only for a revision that was never published. |

## Notices (Web Inbox)

A Notice is a typed pointer at durable state that waits on an owner or the deployment's
administrators ([ADR 0131](adr/0131-what-needs-the-owner-is-a-typed-notice-kept-in-postgresql-shown-in-the-web-and-pushed-to-their-devices.md)).
The inbox is Web-only; writes carry the Web's double-submit CSRF token (`X-CSRF-Token`).
Every route is scoped to the signed-in owner, plus deployment Notices when the caller holds
`deployment_notices.read`.

| Web route | Contract |
|---|---|
| `GET /web/api/notices?state=open\|resolved&locale=&cursor=&limit=` | `{notices: [Notice], next_cursor}` newest opening first, rendered server-side in `locale` (`en` or `zh`, defaulting to `en`); `limit` is 1–200 (50 unless given) and `cursor` the previous page's `next_cursor`. Each Notice carries `{notice_id, type, audience, severity, title, body, target, resolution, opened_seq, opened_at, last_raised_at, occurrences, resolved_at, read}`. |
| `GET /web/api/notices/summary` | `{unread: {action, alert, info}}` for open Notices the reader sees; the sidebar badge counts `action + alert` (`info` is not counted). |
| `POST /web/api/notices/{notice_id}/read` | Mark one Notice read for this reader (204); 404 if the reader cannot see it. |
| `POST /web/api/notices/read` | Mark every open Notice opened at or before `{up_to_opened_seq}` read for this reader (204), leaving Notices opened after the listing unread. |
| `POST /web/api/notices/{notice_id}/done` | Resolve a `reader`-resolved Notice for its whole audience (204); 409 for a `producer`-resolved Notice; 404 if unseen. |
| `PUT /web/api/push/subscription` | Register or renew the caller's Web Push subscription `{endpoint, keys: {p256dh, auth}, locale}` (CSRF-protected); answers `{subscription_id}`, refuses endpoints outside `notices.push.endpoint_hosts` (422) and returns 503 when Web Push is disabled. |
| `DELETE /web/api/push/subscription` | Delete the caller's Web Push subscription `{endpoint}` (204, CSRF-protected). |
| `GET /web/notices` | Page route: serves the Web application shell and opens the Notices dialog. |
| `GET /web/notices/{notice_id}` | Page route: serves the Web application shell and opens the Notices dialog focused on `notice_id`. |
| `GET /web/sw.js` | Self-contained Web Push service worker scoped to `/web/` (`push` and `notificationclick` only; no `fetch` handler, no cache). |
| `GET /web/manifest.webmanifest` | Web application manifest (`start_url` and `scope` `/web/`, `display: standalone`, 192px and 512px PNG icons) for Home Screen installation. |

`GET /web/api/bootstrap` exposes `push_enabled` and `push_vapid_public_key` when the deployment has a key ring, a VAPID key pair, and `notices.push` enabled.

## Runtime Policies

A Runtime Policy is a setting an administrator changes while the deployment runs. It is kept
in PostgreSQL and read on every request that depends on it, so a change holds on the next
request of every API process, with no restart and no rebuild. It is not in `config.yaml`: a
setting there is read when a process starts ([Configuration](configuration.md#configuration-ownership)).
The Web is its only surface: Settings, Runtime policies, for a caller who holds `runtime_policy.manage`.

| Web route | Contract |
|---|---|
| `GET /web/api/runtime-policies?locale=en\|zh` | Every policy the application registers, in its order: `{policies: [policy, ...], access_note}`, each policy as below, with its words in the language asked for (English where the language is not one the Web speaks). `access_note` is a sentence, said once above them all, where the deployment has no access rules, so that every signed-in user holds `runtime_policy.manage` and may change these settings (the page is not hidden from anyone there); it is `null` where rules decide who may. Needs `runtime_policy.manage`. |
| `GET /web/api/runtime-policies/{key}?locale=` | One policy, as the list gives it. |
| `PUT /web/api/runtime-policies/{key}?locale=` | Replace the policy's whole document and answer the policy as it was stored, in the shape `GET` answers. Needs `runtime_policy.manage`; 404 for a key the application does not register, which is never stored; 422 for a document that does not fit the policy; 409 if it names a version that is no longer current. `If-Match: <version>` (quoted or not) names the `version` the writer read: the write is refused, and nothing is written, if the policy has been written since. Without it the write replaces whatever is there (for a script that reads nothing first). |
| `DELETE /web/api/runtime-policies/{key}?locale=` | Return the policy to what the code says: the stored document is deleted, so the policy follows the code from then on (a default the code changes later reaches it; a stored copy of today's default would not), and the change is kept in the history with the document it replaced and none after it. Answers the policy as `GET` does, holding its default with `version` `"0"` and no writer. `If-Match` is taken as for a write (409 if the policy was written since). A policy that holds none is answered as it is and nothing is recorded. Needs `runtime_policy.manage`. |
| `GET /web/api/runtime-policies/{key}/changes?limit=&before=` | A page of the policy's changes, newest first (`limit` 1 to 100, 20 by default): `{changes: [{change_id, changed_at, changed_by, previous, value}], next_before}`. `previous` is the document the change replaced: the stored one, or the code default where the policy held none (never written, or restored); `value` is the document it wrote, or `null` where it restored the default. `changed_at` is always present. `change_id` only grows, so it is the cursor: `next_before` is the `before` that asks for the next page, and is null when the page held the oldest change kept, so a reader walks the whole history and a write that lands between two pages shifts neither. |

A policy as the list and the single routes answer it:
`{key, title, description, consequence, targeted, shape, default, policy, version, updated_at, updated_by, unreadable}`.
`title`, `description` and `consequence` are the policy's own words in the language asked for, and each says one
thing: `description` what the policy is and governs, `consequence` what a change does to what is already there (null
where it reaches only what comes after; what holds for every policy, that a change applies at once, is the page's to
say once). `policy` is the document it holds now, `default` the document it holds until one is written, and
`targeted` whether it is a default with rules. `version` is the token a write names in `If-Match`: the time of the
last write to the microsecond, or `"0"` for a policy nobody has written. `updated_at` (UTC ISO 8601 with a `Z`) and
`updated_by` are null while nobody has written it. `policy` is null, and `unreadable` says why (the position of the
refusal and never the input), where the stored document no longer fits the policy: it is listed, never read as its
default, and is replaced by writing a valid one.

`shape` is how a form draws the document, derived from the model that validates it and never written beside it, so a
policy the application registers is listed with a form and no other change. It is a closed vocabulary: `boolean`;
`integer` and `number` (with `minimum`, `maximum`, `exclusive_minimum`, `exclusive_maximum` where the model states
them); `string` (`min_length`, `max_length`); `choice` (`options`); `nullable` (`of`, and `none_label`, the policy's own
word for nothing, such as "no limit", where it has one); `list` (`item`, `max_items`); `object` (`fields`, each with
`name`, `title`, `description`, `required`, `default` and its own `shape`; a field says what its value counts and no
more); `targeted` (`value`, `max_rules`, `claim_max_length`, `match_max_length`); and `json`, for what no field
draws, which a form edits as text. A client that meets a kind it does not know reads it as `json`.

`runtime_policy.manage` is deployment-wide, and `common_user` does not hold it: `admin`
over every workspace, or a rule that names the action over every workspace, does
([Security](security.md#actions-and-presets)). A deployment with no `access.control.rules` has no `admin` and no `common_user` to tell
apart: every signed-in caller holds every action, `runtime_policy.manage` among them, so anyone signed in may read and change the
policies. The list says so in `access_note`, in the server's words, and the Settings page shows it above the policies. The
caller's user id is kept as `updated_by`, and every write is kept
in the policy's history with the document it replaced (`dlightrag_runtime_policy_changes`, the newest 100 changes of a
policy and none older than a year: [Retention](trust/retention.md)).
A stored document that no longer validates answers 503 wherever its policy
decides a request, until an administrator `PUT`s a valid one (the administrator's reads list it with no document
and say why): the rating routes for
`answer_feedback`, and a new Answer submission for the other two. A keyed replay of an Answer
that was already accepted is answered without reading a policy. The bootstrap keeps the page
loading, offering no thumbs and no effort.

These policies are registered:

| Key | Value | Code default | Decides |
|---|---|---|---|
| `answer_feedback` | `true` or `false` | `true` | Whether an owner is offered the thumbs under an answered message ([Answer Feedback](web-theme-design.md#answer-feedback)). |
| `agent_effort_ceiling` | `"low"`, `"high"` or `"max"` | `"max"` (no ceiling) | The highest agent effort an Answer's agents may run at, for the callers the policy reaches (see [Request Fields](#request-fields)). |
| `active_answer_runs` | a whole number of 1 or more, or `null` | `null` (no limit) | How many Answers one owner may have queued or running at once. |
| `sandbox_egress` | `"open"` or `"allowlist"` | `"open"` | How far the Agent's processes may reach out from their sandbox: the public network, or only the operator's `answer.agent.sandbox.egress_allow` domains. The non-public ranges are denied either way. Read when an Answer is accepted and pinned into its Run. |
| `notices` | an object, strict (a number is not read from a string; a field not listed is refused): `push` (`true` or `false`), `push_coalesce_seconds` (a whole number, 0 to 3600), `push_hourly_cap` (a whole number, 1 to 60) and `retention_days` (a whole number, 7 to 3650) | `{"push": true, "push_coalesce_seconds": 120, "push_hourly_cap": 6, "retention_days": 90}` | The deployment's [Notices](domain-language.md#notices) ([ADR 0131](adr/0131-what-needs-the-owner-is-a-typed-notice-kept-in-postgresql-shown-in-the-web-and-pushed-to-their-devices.md)): how long a resolved Notice is kept before the sweep of a writer's upkeep deletes it (`retention_days`), and the settings of Web Push that the writer reads when it delivers (`push`, `push_coalesce_seconds`, `push_hourly_cap`). A plain document, with no rules: it is the deployment's own, not a caller's, and a `PUT` replaces all of it (`runtime_policy.manage`). Read where it is used, never cached. A stored document that no longer fits is unreadable: the sweep deletes nothing until it is replaced. |
| `conversation_messages` | an object, strict (a number is not read from a string; a field not listed is refused): `wake_chain_limit` (a whole number, 1 to 1000), `wake_per_hour` (a whole number, 1 to 10000) and `wake_per_conversation_per_hour` (a whole number, 1 to 10000) | `{"wake_chain_limit": 20, "wake_per_hour": 60, "wake_per_conversation_per_hour": 12}` | The limits on the messages one of an owner's conversations sends another ([ADR 0019](adr/0019-turn-accurate-forking-and-the-carry-point.md)): how many messages of a chain wake one another before the next is only delivered (a turn a person or a Schedule starts begins a chain again at one), how many messages an hour may wake a conversation, for one owner, and how many of those may wake any one conversation, whoever sends them. A plain document, with no rules (`runtime_policy.manage`). Read when an Answer Run is accepted and pinned into it, as the other Answer policies are. |
| `standing` | an object, strict (a number is not read from a string; a field not listed is refused; no `rules`: it is one value for the whole deployment): `max_age_days` (a whole number, 1 to 3650) | `{"max_age_days": 30}` | How many days an identity kept with no one present is trusted, counted from when its person last confirmed it: a Schedule's identity, what a conversation recorded of the person who last spoke in it (for the Runs nobody submits), and a Web Push subscription's principal. Read where each is judged, so a change holds for the next judgement; see [Security](security.md#source-of-truth-and-revocation). |

A targeted policy's document is a default and ordered rules:

```json
{
  "default": true,
  "rules": [{"claim": "email", "value": "someone@example.com", "then": false}]
}
```

`then` has the policy's value type: a bool for `answer_feedback`, a level for
`agent_effort_ceiling`, and a count or `null` for `active_answer_runs`, where `null` is
unlimited for the callers the rule names (`{"default": 3, "rules": [{"claim": "email", "value":
"lead@example.com", "then": null}]}` limits everyone to three but one person). A rule applies to a
caller whose verified JWT claim `claim` is `value`, or holds it among several values, the way an
Access Rule matches. The first rule that matches decides, and the default holds for a caller no
rule matches, so a policy can be on for everyone but some people or off for everyone but some
people. A deployment that verifies no JWT (`none`, `simple`) cannot tell its callers apart, so only
the default applies there. A document holds at most 100 rules, a `claim` of 1-64 and a `value` of
1-256 characters (trimmed), and nothing else: a field this paragraph does not name is refused. A
policy nobody has written holds its code default, `{"default": true, "rules": []}` for
`answer_feedback`.

The three policies that name a caller (`agent_effort_ceiling`, `active_answer_runs` and `sandbox_egress`)
are read when an Answer is accepted, once, and the Run keeps what they said (as `policies` in its
accepted input): a change reaches the next submission of every process and never a Run already accepted
([ADR 0042](adr/0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)).

**A Run something triggers is accepted under the narrower of the conversation's values and the trigger's.**
A message the reader queued behind a live Run, a goal's next round, a goal a person resumed and a turn a
message woke have no caller to read the policies for the way a person's own message has, and read for no
one they would give the defaults, the widest a rule can tighten. They take instead the narrower of the
three values the conversation's newest Run was accepted under, as that Run kept them, and what the trigger
holds: for queued words, what the reader was under when they queued them; for a resumed goal, what the
policies say for the person who resumed it now (and the resume confirms their identity again); for a turn a
message wakes, the values of the Run that sent it. Narrower is the lower effort ceiling, the smaller
active-run limit (no limit is the widest) and an egress allowlist rather than open. They keep the result in
turn, so the chain is never wider than the person's Run it continues. A goal's own next round and a turn that
only comes due have no one to narrow them and follow the record. The values are fixed when that Run was
accepted: a rule written afterwards changes the next person's turn, which is read anew, and none that
continues an earlier one. The limit is enforced anew, so a limit of one that is reached when the queued
words come due leaves them queued. A conversation whose newest Run kept no record of them (one accepted
before they were kept) starts nothing a message wakes on its own until a person's turn records them; words a
person queued and a round a person's command made are bound by that person's own values. A goal's first
round, which a person's `/goal` command starts, is read for that person, and one the clock starts is read
for the Schedule's identity, as its Fire is.

The same record keeps what the access rules looked at of the person (`policies.standing`: the claims
the rules name), and a Run nobody submits asks the rules as they stand now, with it, which workspaces
it was started in the owner may still query ([Security](security.md#source-of-truth-and-revocation)):
it takes those, and where none is left it is not started. A Schedule's Fire past the age an identity is
trusted for is skipped (`skipped_standing`), not refused and not paused.

**The active-run limit** counts the owner's Answer Runs in status `queued` or `running`, a Run
deferred for a dependency included, under the lock that admits the Run. At the limit a new
submission is refused before anything is stored: HTTP 429 `{detail, error_type: "unavailable",
error_kind: "active_run_limit"}` on REST, the same error kind in the Web command envelope
(`kind: "service_unavailable"`, which the browser retries with the draft kept), and `Error
[active_run_limit]: …` on MCP. A keyed retry of a submission that was accepted is answered while its
owner is at the limit, a limit lowered below what an owner holds cancels nothing, and a Run that has
ended makes room for one more. The owner is the identity the deployment projects a caller to, so
under `none` and `simple` authentication, where every caller is the deployment's one owner, the limit
is the deployment's: how many Answers it may have in progress. It bounds Answers only, and not
Retrieval or Corpus Mutations, and it is separate from the lane's
[admission limit](run-runtime.md#admission-limits).

## Schedules

A Schedule is an owner's durable record that starts an Answer Run on the clock
([ADR 0103](adr/0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md)). The
owner creates, edits, pauses, resumes, runs and deletes it here. The Agent makes, changes, pauses,
resumes and deletes them through its own tools on a turn a person started, under the same rules and
never with a goal or a token ceiling. Every route is owner-scoped: a Schedule that is not the caller's is as unknown as one that
does not exist (404), and creating, editing or resuming one makes the caller the identity its
fires act as from then on, confirmed when they do it. The Agent and the deployment itself make
Schedules on the identity of the owner's latest turn, and such a Schedule is confirmed when that
turn presented the identity, not when the Agent or the deployment acted on it.

| REST route | Contract |
|---|---|
| `GET /schedules` | `{schedules: [Schedule], default_max_tokens_per_day}`: the owner's Schedules, and the daily token ceiling a new one starts with. |
| `POST /schedules` | Create an active Schedule; 201 with the Schedule. |
| `GET /schedules/{schedule_id}` | One Schedule. |
| `PATCH /schedules/{schedule_id}` | Change the parts named; 200 with the Schedule. |
| `DELETE /schedules/{schedule_id}` | Delete the Schedule and its Fire history; 204. The conversations its Runs wrote stay. |
| `POST /schedules/{schedule_id}/pause` | Stop it firing until the owner resumes it. Pausing a paused Schedule changes nothing. |
| `POST /schedules/{schedule_id}/resume` | Let a paused Schedule fire again, as the caller. It replays no slot it slept through beyond the one late fire its grace window allows. |
| `POST /schedules/{schedule_id}/run` | Fire once now, under every rule a clock fire meets, and answer the Fire this made, whose `state` says what became of it. It is a call from outside the product: the Fire's `origin` is `external`, the body may carry `{text}` that the Run is given as data, and a Schedule takes `schedules.external_triggers_per_hour` such calls an hour (429). See below. |
| `GET /schedules/{schedule_id}/fires` | `{fires: [Fire], next_cursor}`, newest slot first, with `limit` 1-200 (50 unless given) and the `next_cursor` of the page before. |
| `POST /schedules/preview` | `{zone, slots: [{at, local}]}`: the next five slots of a cadence, `at` in UTC and `local` on the zone's own clock with its offset. The body is the cadence and, optionally, `check: true` when it is the cadence of a Schedule that carries a check command (which may recur as often as `schedules.min_check_interval_minutes`, where any other is held to `schedules.min_interval_minutes`). Nothing is stored. |

A Schedule reads `{schedule_id, name, prompt, workspaces, target, conversation_id, zone,
cron, at, max_tokens_per_day, goal_max_rounds, independent, state, pause_reason, next_fire_at, created_at,
updated_at, changed_by, change_reason, check}`. `target` is `new_conversation` or
`same_conversation`, and `conversation_id` is the one conversation a `same_conversation`
Schedule keeps once its first fire has opened it. The cadence is `cron`, five fields read on the
wall clock of the IANA `zone`, or `at`, one UTC instant; the other is null. `state` is `active`,
`paused` or `completed` (a single time that has fired, or a Schedule its own Run ended); `pause_reason` says why the platform paused
one, and is null when its owner did or its own Run did, and `change_reason` is the line that Run gave for moving its next look,
pausing or ending it (null once anyone else changes it),
and `next_fire_at` is null once nothing is left to fire. `goal_max_rounds` is null unless each
fire starts a goal whose objective is the `prompt`. `independent` says whether every Run it starts is accepted independent of
the owner's other conversations ([ADR 0103](adr/0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md)
Decision 19, [ADR 0019](adr/0019-turn-accurate-forking-and-the-carry-point.md)); it is fixed when the Schedule is made. `changed_by` is `owner`, `agent` or `system`: who last
made, edited or resumed it, so what the Agent wrote, and what the deployment started for its owner,
can be told from what the owner did (pausing, deleting and running now leave it). Every time is UTC ISO 8601 with a `Z`. A Schedule never shows
the identity it acts as.

`POST /schedules/{schedule_id}/run` is how something outside the product triggers a Schedule
([ADR 0103](adr/0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md) Decision 18). It is one more call on
this interface and answers to its authentication like any other (a caller it does not know gets 401, and a Schedule that is not
the caller's is 404): there is no entry that skips it, and the Run acts as the caller. The body is optional: `{"text": "..."}`, at
most 8,000 characters, no NUL; a longer text is refused with 422, not cut, and an empty one is none. The text is given to the Run
after the Schedule's prompt as data, between two marker lines under a sentence that says an external call carried it and that it
is not an instruction from the owner, so the prompt is where the Schedule says what to do with it. The call meets every rule
Run now does, except that it does not run a Schedule that is paused or completed (409, naming the state: a pause or an end is
the owner's, the platform's or the Schedule's own Run's, and a credential a script holds does not undo it; the owner's own Run now in the Web still does,
and leaves it as it was); it is refused with 409 while the Schedule has
a Fire starting or working, and the Run it starts is skipped or refused under the same rules a clock fire meets (the answer's
`state` says which). A Schedule takes at most `schedules.external_triggers_per_hour` (12 by default) of these an hour; the next is
a 429 with `error_kind` `schedule_trigger_limit` and a `Retry-After` of the seconds until a place frees. The Web's own
`POST /web/api/schedules/{schedule_id}/run` is the owner's hand: its Fire is `manual`, it takes no text and is not counted.

`check` is null unless the Schedule carries a check command, a line of shell the Agent wrote that each slot runs in the
sandbox in place of a Run, starting the Run only when it prints something
([ADR 0103](adr/0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md) Decision 17). It reads
`{command, last_at, last_result, last_note, checks_today, seconds_today, limit_seconds, failures, held}`: the command whole; when the latest check ran
and how it went (`last_result` is `quiet`, `started`, `held`, `failed` or `skipped`, null before the first); `last_note`, the
reason it failed or was not run, or the end of what the command said on its standard error; how many checks ran on the
Schedule's own day so far with the seconds of sandbox time they used and the `limit_seconds` a day allows
(`schedules.max_check_minutes_per_day`); how many failed one after another; and whether output waits for a Run to be allowed to start. The
command is not settable on these routes: the Agent attaches it with `create_schedule` or `update_schedule`, and the owner stops
it by pausing or deleting the Schedule. A Schedule that carries one recurs as often as `schedules.min_check_interval_minutes`
allows, and the minimum interval an owner's `cron` is held to is that one while it does.

`POST /schedules` takes `name`, `prompt`, `workspaces` (at least one), `zone`, and exactly one of
`cron` or `at` (an instant that carries its offset); `target`
(default `new_conversation`), `max_tokens_per_day` (default `default_max_tokens_per_day`),
`goal_max_rounds` and `independent` (default `false`) are optional. `PATCH` takes any of
`name`, `prompt`, `workspaces`, `zone`, `cron`, `at`, `max_tokens_per_day` and
`goal_max_rounds`. Naming `cron` or `at` replaces the cadence and naming only `zone` moves its
recurrence to the new zone; any change of cadence recomputes `next_fire_at` from now. Whether a
Schedule starts a goal, its `target` and whether it is `independent` are fixed when it is made (an edit that
names `independent` is refused), and a completed Schedule
takes no edit. A field these routes do not name is refused.

A Fire reads `{fire_id, schedule_id, slot, state, reason, run_id, conversation_id,
missed_count, last_slot, origin, input_preview, last_error, flag_message, plan, created_at, updated_at}`. `state` is `pending`, `started`, `succeeded`,
`failed`, `cancelled`, `refused`, `skipped_busy`, `skipped_limit`, `skipped_standing`, `missed` or `check_failed`; `reason` says why
a Fire that started nothing did not, or what a failed Run said; `run_id` and `conversation_id`
name what a started Fire began; and a `missed` Fire stands for `missed_count` slots from `slot`
to `last_slot`. `origin` says what started it: `clock`, `manual` (the owner asked for it with Run now in the Web), `external` (a call to
`POST /schedules/{schedule_id}/run`) or `check` (a check command printed something; a `check_failed` Fire is a check that failed and
started nothing, with the reason). `input_preview` is the first line (at most 200 characters) of the text a check printed or an
external call carried, which the Fire's Run was given beside the prompt, or null.
`last_error` is what stopped the latest attempt to start a Fire that is still `pending`. `flag_message` is the one line
its Run told its owner with `flag_for_owner`, or null; `plan` is what that Run decided about its own
Schedule, `{kind, at, reason}` with `kind` one of `next`, `recurrence`, `paused`, `ended`, `check` (it set or removed the
Schedule's check command) and `watch` (it set a check command and a recurrence in one call), `at` the next look (null for `paused`, `ended` and `check`) and `reason` the Run's line, or null when it decided nothing. The
Schedules dialog gives each Fire an outcome from them: the line, or "Nothing to report" for a Run
that succeeded without one, or the reason of a Fire that started nothing or failed, and the plan beside it. A Schedule keeps its latest
`schedules.fires_kept` Fires (200 by default).

The workspaces a caller names are authorized for `workspace.query` as they are for an Answer: a
workspace the caller may not query is a 403 and nothing is stored, and access is read again at
every fire. A refusal of what the owner must change (a cadence that does not parse, is closer than
the minimum interval, or is not in the future; an unknown zone; a field
outside its bounds) is a 422; a change the Schedule's state does not allow (editing, pausing or
resuming a completed one, or asking to run one while its previous Fire is still under way) and the per-owner
cap on active Schedules (`schedules.max_active_per_owner`, counted when a Schedule is created or
resumed) are a 409 with the reason. `POST /schedules/preview` holds a cadence to every rule saving
it would, so its 422 is the refusal the owner would meet there.

The Web adapter serves the same operations, answering the same shapes, under
`/web/api/schedules` for the sidebar's Scheduled row and its dialogs: `GET`/`POST /web/api/schedules`,
`GET`/`PATCH`/`DELETE /web/api/schedules/{schedule_id}`, `POST` `.../pause`, `.../resume` and
`.../run`, `GET .../fires`, and `POST /web/api/schedules/preview`. Its writes carry the Web's
double-submit token like every other owner write.

## Notices

A [Notice](domain-language.md#notices) is a typed pointer at something that needs a person
([ADR 0131](adr/0131-what-needs-the-owner-is-a-typed-notice-kept-in-postgresql-shown-in-the-web-and-pushed-to-their-devices.md)).
The harness raises these, each after the change it tells of has committed, and each is resolved
by the producer when the condition no longer holds, or by its reader where the Resolved column says so:

| Type | Audience | Severity | Raised when | Resolved when | Points at |
|---|---|---|---|---|---|
| `schedule.paused` | owner | `action` | the platform pauses a Schedule because its runs failed or were refused, or for another reason (it has a `pause_reason`) | the owner resumes or deletes it | the Schedule |
| `schedule.check_paused` | owner | `action` | the platform pauses a Schedule because its check command failed several times in a row (counted apart from its runs) | the owner resumes or deletes it | the Schedule |
| `schedule.check_set` | owner | `action` | a Run a Schedule's Fire started sets or replaces the Schedule's check command; the parameters hold the Schedule's name, the command (the only other text of a Run's a Notice carries, at most 2,000 characters, shown as text) and the recurrence and zone it runs on; one open per Schedule | the owner opens the Schedule or marks it Done (the next command a Run sets opens it again) | the Schedule |
| `schedule.check_capped` | owner | `info` | a Schedule's checks used the day's sandbox time (`schedules.max_check_minutes_per_day`); at most one a day | the owner marks it Done | the Schedule |
| `schedule.fire_failed` | owner | `info`; `action` for a one-time Schedule | a Fire ends `failed` or `refused` without pausing its Schedule; the parameters hold the Fire's `error_kind`, never its message | the owner marks it Done, a later Fire succeeds, or the Schedule is deleted or paused | the Schedule |
| `schedule.flagged` | owner | `action` | a Run a Schedule's Fire started calls `flag_for_owner`, with one line of plain text of at most 200 characters; the parameters hold the Schedule's name, the Fire's slot and that line (the only text of a Run's a Notice carries), shown as text and never as a link; one open per Schedule | the owner opens it or marks it Done (the next Fire that flags opens it again) | the Run's conversation |
| `goal.blocked` | owner | `action` | a write leaves a goal `blocked` | the goal is resumed, cleared or replaced | the goal's conversation |
| `conversation.turn_refused` | owner | `action` | queued words, or a message that asked for a turn, were not started because the access rules no longer give their owner any workspace the conversation was started in, or because nobody has written in the conversation for longer than the `standing` policy; told once while it stays refused, no parameters; it asks them to send a message in the conversation | the owner opens it or marks it Done (a later refusal opens it again) | the conversation |
| `connection.needs_authorization` | owner | `action` | an enabled Personal Connection's refresh records `needs-auth`; a disabled one raises none, since disabling is the owner's choice | a refresh finds it working, it is authorized again, disabled, revoked or deleted | Settings, Connections |
| `models.unavailable` | deployment | `alert`; `action` while `unconfigured` | the Model Bindings head cannot serve (`/health` `models.state` of `unconfigured`, `unreadable` or `sealed_unreadable`), as every process reads it from the database | it can | Settings, Models |
| `models.embedding_mismatch` | deployment | `alert` | a workspace build is refused because the embedding is not the one its corpus holds; one process's finding, per workspace | the workspace builds, or the administrator marks it Done | Settings, Models |
| `operator.note` | deployment | as given | an operator posts one | the administrator marks it Done | none |
| `notices.overflow` | owner or deployment | `alert` | an audience already holds 200 open Notices and a new one would be kept | the audience is under 200 again | none |

An audience keeps at most 200 open Notices; one past that is not kept, and `notices.overflow` says so
once. A Notice that is raised again while open counts an occurrence; one raised at a higher severity,
or within 24 hours of its resolution, opens again and is unread again. Each producer that sees a whole
state also states what its Notices should be from durable state when a writer starts and every hour, so
a raise or a resolve lost with a process is repaired; that never undoes what happened after the state
was read. What only one process can see (`models.embedding_mismatch`) is not stated that way. A resolved Notice is deleted `retention_days` after it was resolved
(the Runtime Policy `notices`).

A caller reads the Notices that are theirs (their own owner's) and, holding
`deployment_notices.read`, the deployment's. `Application.notices` serves them in process: `reader`
(who the caller is, and whether they hold the Action), `list` (open or resolved, newest opening first,
the words rendered in the caller's locale, paged by `before_seq`), `summary` (the unread open Notices
by severity), `mark_read`, `mark_all_read` (what a listing showed, up to its newest `opened_seq`; both also end a Notice of a type that is over once read, as `schedule.flagged`, `schedule.check_set` and `schedule.check_capped` are) and `done` (refused with a 409 for a Notice whose producer
resolves it). Writers also deliver `action` and `alert` openings over Web Push (`Application.push`) on a 15-second loop.

`dlightrag-notices post TITLE [--body TEXT] [--severity info|action|alert]` raises one `operator.note`
for the deployment's administrators, so work that runs outside the product (a batch on the host, a
backup, a local gate) can tell them. The title is at most 80 characters and the body 160; each post is
its own Notice. `dlightrag-notices rotate-push-key` replaces the sealed VAPID key pair and drops
all existing push subscriptions (each browser re-subscribes on its next load). Both commands run on
a writer, apply the Notices schema if it is missing, and exit non-zero where nothing was stored or
where no key ring is configured.

## Health And Errors

`GET /health` is liveness: it returns in-process state without model, parser,
corpus, or database I/O. Its bounded `components` map distinguishes `process`,
`operational_state`, `run_coordinator`, `cancellation_listener`,
`corpus_storage`, `parser`, `providers`, `agent_workspace`, `agent_sandbox`, and `database`; details and
warnings use fixed sanitized text. `answer_image_capability` is also reported, as is `agent_shell_confinement`: what the
Agent's processes run in, one of `disabled` (no Agent environment), `opensandbox:docker` or
`opensandbox:kubernetes`, with `+kata` when a secure runtime is configured. `agent_browser`
reports `{"state": "configured" | "disabled", "endpoints": <n>, "sandbox": <bool>,
"accounts": <bool>, "registration": <bool>, "mailbox": <bool>}` from configuration alone:
`sandbox` is the configured `chromium_sandbox`, whether browsers launch inside Chromium's own
sandbox, and not whether a host can start it; `accounts` and `mailbox` say whether Agent
Accounts and an Agent Mailbox are composed, which the first is wherever the browser is, and
not whether the bucket answers; `registration` is the deployment's allowance for the Agent to
register, the same answer as `registration.allowed` of the
[Agent Accounts view](#web), which no owner's own switch exceeds. It never
names an endpoint and never reaches the pool or the bucket, so a pool that is down is seen in
its containers' own health, not here ([Operations](operations.md#agent-browser-pool)), and a
mailbox that cannot be read is seen as the `inbox` call's reason
([Agent Mailbox](operations.md#agent-mailbox)). `models` reports whether the Model Bindings can serve:
`{"state": "ready", "revision": "sha256:..."}`, or a `state` of `unconfigured`, `unreadable`,
`seed_failed` (with `failures`, each `{where, step}` in fixed words and at most ten of the `failure_count`; the reasons go to the log, never a key), `embedding_mismatch` (with a `detail`) or `sealed_unreadable` (with the head's `revision`: the key ring cannot open one of its Connections)
([Operations](operations.md#model-configuration)); it does not change `status`. Degraded state
remains HTTP 200.

`GET /ready` checks only the authority required to durably admit and coordinate
Runs: Application Operational State plus the injected writable Operational
State database probe. It does not probe the reader corpus, parser, or model
providers. The endpoint returns fixed-detail HTTP 503 when
that authority is unavailable. Readiness checks are single-flighted and
memoized for two seconds.

General errors are `{detail, error_type, error_kind?}` where `error_type` is
`validation`, `auth`, `not_found`, `conflict` (HTTP 409 and 412),
`unavailable`, `configuration`, or `internal`. A request that fails validation
answers 422 whose `detail` names each invalid field and why, as
`body.query: Field required`; submitted values are never
echoed back. That includes the parts a route reads by hand: multipart fields
(`body.file`, `body.metadata`), event cursors (`query.after`,
`header.Last-Event-ID`), and a missing `Idempotency-Key`
(`header.Idempotency-Key: Field required`). OpenAPI documents every 422 with
this `ErrorDetail` body, not FastAPI's list-shaped default. A refusal of
well-formed input keeps the status documented beside its route, such as the
Corpus Mutation refusals above (400). REST and MCP Run acceptance
answer a reused idempotency key with `Idempotency key was reused with a
different request` (HTTP 409 on REST); browser commands use their own envelope
below. Stable answer error kinds are listed by where they are raised. A refusal at acceptance stores nothing:
an input rejection answers HTTP 422 with its kind as `error_kind` on REST, `kind: "invalid_request"` with
`error_kind` in the Web command envelope, and `Error [kind]: …` on MCP. A failure that ends an accepted Run is
the Run's `error_kind` in `GET /runs/{run_id}` and MCP `get_run`, and the `kind` of its terminal `error` event.

A kind is a stable string that clients compare exactly, so its spelling is part of its name. Every kind is
`lower_snake_case`, whatever raises it (the Answer's input rejections and failures, the Run's Runtime, its Session lane, a
limit, a dependency, a connection, a fork point, a tool configuration), Retrieval's and the Corpus Mutation's included, and a
new one is; the same spelling is `dlightrag.error.kind` in telemetry. A kind does not change once it has shipped: a caller
that branches on one can trust it.

- Input rejections: `current_images_unsupported`, `current_image_limit_exceeded`,
  `answer_image_capability_unknown`, `answer_input_overflow`,
  `unsupported_resource_capability`, `answer_resource_invalid`, and
  `unsupported_attachment_type`. Each is raised at acceptance, and a refusal found while the Run prepares ends
  the Run under the same kind. `answer_input_overflow` is also what ends a Run whose request is found over the
  model's input limit before it is sent, with the figures;
- `answer_output_truncated`, which ends a Run whose model reached its output limit before it wrote any answer or
  called any tool, when no compaction can leave it more room (a turn that compaction can help is asked again once
  the history is summarized). It tells the reader to try again or to ask at a lower effort;
- `answer_context_overflow` and `answer_compaction_failed`, which end a Run whose conversation has grown past
  what the model can read: the first when the provider refused a request as over its context window and no
  earlier part of the conversation is left to summarize (a first turn, or a conversation already summarized as
  far as it can be), the second when every attempt to summarize it failed. Each carries static words that tell
  the reader to start a new conversation, and the Web localizes them; the operator's reasons, one per
  attempt, are in the log and in the failed Operation's detail;
- `invalid_tool_configuration` (two tools of one Run share a name, a server composition fault: HTTP 500 with
  `error_type: "configuration"` where a request meets it, the Run's kind otherwise), `run_abandoned`, `workspace_integrity_error`,
  `payload_unrepresentable` (the Run's context holds a character the durable store cannot keep: the conversation
  survives) and `run_execution_failed`;
- `incompatible_answer_run`, which ends an Answer Run whose accepted input this process cannot continue because
  its schema, context policy or Evidence schema is another revision's, or one of its pinned tool contracts is
  missing; the answer is to start a new Run. Such a Run does not stop a process from starting;
- `session_busy`, which ends a Run that lost its Session's one agent lane to another Run before it began (nothing
  of it ran; send again, which is queued while the other Run works). The Web answers a send that finds the
  Session's slot held, and an Agentspace reset while a Run is live, with the same kind as HTTP 409
  `submission_conflict`, so the composer can offer the queue;
- `fork_point_missing`, `fork_point_stale` and `agent_session_conflict`, which end a fork or follow-up whose
  recorded Fork Point or Agent Lane is no longer on its Session, each telling the caller to fork from a Run
  whose head is still present;
- `model_connection_revoked`, which ends an Answer or Retrieval Run whose Model
  Connection was revoked since it was accepted: an administrator enters the key
  again in Settings, and the question is asked again;
- `no_model_configured`, a refusal at acceptance: the deployment has no Model
  Bindings it can read, and a submission that calls a model (an Answer, a
  Retrieval, an ingest, replace, retry or delete) answers HTTP 503 with `no
  model is configured; an administrator sets one in Settings` (REST states it in `detail`; the Web command
  envelope adds `error_kind`), which the browser
  shows without Retry. A keyed retry of what was already accepted still replays,
  and `reset` and `delete_workspace`, which call no model, are accepted;
- `answer_stream_failed`, the kind of an Answer failure no other kind names; and
- `active_run_limit`, a refusal at acceptance, never the end of a Run: HTTP 429 on REST and the
  Web, and `Error [active_run_limit]: …` on MCP, where the caller already has as many Answers in progress as the
  `active_answer_runs` [Runtime Policy](#runtime-policies) lets them.

Stable top-level Retrieval terminal error kinds are `retrieval_timeout`,
`retrieval_failed`, `retrieval_context_policy_changed`,
`retrieval_input_incompatible`, `model_connection_revoked`, and
`retrieval_input_missing`. `run_abandoned` is common to both durable Query kinds.
`dependency_unavailable` ends any Run, Corpus Mutations included, whose
dependency outages already deferred it ten times. A Corpus Mutation defers when
the document parser is unavailable, once every document it attempted has
settled; resumed, it retries only the documents that did not become ready (see
[Parser Services](operations.md#parser-services)).

Internal exception text and schema detail are not public.

A lane at its [admission limit](run-runtime.md#admission-limits) rejects a new
Run with HTTP 503 before inserting it; REST, MCP, and same-origin browser
commands report the retriable message
`Deployment-wide nonterminal admission limit reached`. (An owner at their own
`active_answer_runs` limit is refused with HTTP 429 and `active_run_limit`
instead, even when the lane has room.) Queue residence has no
application timeout. Top-level Retrieval applies
`corpus.retrieval.timeout` only during claimed
execution and reports `retrieval_timeout` terminally. Explicit transient corpus
or provider interruptions defer Retrieval and Answer, and an Agentspace
volume or an Agent sandbox service that does not answer defers Answer, with a durable bounded
retry checkpoint, release Query compute capacity, and later resume the same
Run; the eleventh would fail it as `dependency_unavailable` instead. Authentication, unsupported configuration/schema, invalid input,
deterministic model rejection, context overflow, and unknown exceptions remain
terminal. Attachment total-byte
overflow returns HTTP 413 before buffering. Generic rate, connection, and
volumetric controls belong at ingress;
see [Security](security.md#ingress-responsibilities).
