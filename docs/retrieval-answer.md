# Retrieval And Answer

This document owns how queries become contexts, answers, sources, and citations. Payloads
live in [Interfaces](interfaces.md), fields in [Configuration](configuration.md), runtime
ownership in [Architecture](architecture.md), and Run lifecycle and recovery in
[Run runtime](run-runtime.md).

DlightRAG always uses LightRAG `mix` as its graph/vector base. It adds metadata
filtering, optional direct image retrieval, PostgreSQL BM25, RRF fusion,
provenance hydration, reranking, and citation validation.
[Architecture](architecture.md#ingestion) owns how ingestion builds the chunks,
graph, fused visual vectors, and BM25 rows that retrieval reads.

A caller asks for one of two things, and the second is built on the first:

- `/retrieve` (REST and MCP) is a durable, owner-scoped Run: the Retrieval Stage over the
  knowledge base, returning contexts. It may take `query_images`.
- `/answer` creates a durable Answer Run from a query plus optional attachments: an agent
  that searches, reads and writes the answer. There is one kind of Answer Run, and its
  caller's only choice about how it runs is its effort.

The agent's knowledge-base search is the same Retrieval Stage, called under the Answer Run;
it never creates another Run. Every accepted Retrieval pins normalized query/options,
authorized search scope, the required `extract` and optional `vlm` model profiles,
capability facts, and policy revisions. Every accepted Answer additionally pins bounded
history and Resources. The Web conversation layer wraps the Answer pipeline; it does not
define another path.

## Retrieval

### Query Pipeline

For a top-level request, the Application resolves authorization and accepts a
`run_kind=retrieval` Query-lane Run before this pipeline executes. The same raw
pipeline begins directly inside an Answer without nested Run acceptance.

```text
Retrieval Stage
  -> use accepted authorized concrete workspaces and warm them
  -> plan lexical terms and optional metadata filters once
  -> per workspace:
       LightRAG mix, PostgreSQL BM25, optional direct image-vector search
         (each leg capped before fusion)
       RRF fusion + dedup
       provenance hydration
       final rerank, capped at chunk_top_k
  -> federated round-robin merge
  -> reference canonicalization
```

`RetrievalPlanner` sees the query, schema, bounded prior turns when appropriate,
and current-image descriptions. It never sees answer attachment
bytes/text/manifests. Explicit BM25 terms and metadata filters remain
authoritative. The semantic query, whether a caller's `/retrieve` query or the one
the agent's search tool chose, is preserved while the planner derives only its
supporting lexical and filter context. Only the
provider SDK retries the planner's model request: a transient failure up to the
`extract` model's `max_retries`, an authentication, request, or context-window
rejection never. A request that still fails plans without the model
(`fallback_provider_error`), searching the query as given.

The `LightRAG mix` and BM25 lanes degrade independently. If one fails, the other
may return results and trace records `lightrag_error_type` or `bm25_error_type`.
If both fail, retrieval raises the LightRAG error with BM25 chained. Trace
`lightrag_mix_chunk_count` records the LightRAG count before fusion;
`contexts.chunks` is the final fused/reranked set.

A workspace that publishes no document runs none of these lanes: its result is
empty and its trace records `workspace_empty`. Querying LightRAG there would
spend a keyword-extraction model call only to report LightRAG's no-result status,
`failure`. The publication check reads corpus storage, so a workspace whose
storage fails still fails; multi-workspace retrieval lists it in
`failed_workspaces` beside the workspaces that answered.

Top-level Retrieval records a `planning` phase while it describes query images
and a `searching` phase for retrieval planning and search. A transient
corpus-storage or model-provider failure defers the Run under the
[RunRuntime](run-runtime.md#lifecycle) backoff and deferral cap. The configured
retrieval timeout bounds claimed planning and search, not queue residence, and
expiry fails the Run as `retrieval_timeout`. Unexpected execution failures
settle as sanitized `retrieval_failed` errors.

#### BM25

BM25 queries the same `LIGHTRAG_DOC_CHUNKS` rows. Ingestion labels each chunk's
language. Partial pg_textsearch indexes cover the configured languages, plus a
full-table `simple` fallback. Supported query languages select their profile;
unknown/ambiguous languages use `simple`.

At startup the writer recreates any BM25 index whose text configuration,
`bm25_k1`, `bm25_b`, or language bucket differs from the configuration,
and a reader refuses to start until it does. Existing chunks take a changed
language set only through the offline
[BM25 rebuild](operations.md#workspace-bm25-rebuild), which relabels them.
Disabling BM25 removes only this PostgreSQL lane. A Resource read involves no BM25
or other ranking: it starts at a line or finds a literal
([Resource reading](resource-reading.md#read_resource)).

### Product Document Visibility And Metadata In-Filtering

Product Document visibility is always-on: directly attributable chunk evidence
is admitted only when its document metadata row exists and
`_dlightrag_finalization_complete` is exactly true. Missing, NULL, false, and
out-of-band LightRAG documents are unpublished. PostgreSQL applies `IS TRUE` in
metadata, graph-chunk, BM25, and vector queries. Unscoped ANN/BM25 first rank a
bounded over-fetch window and then correlate those candidates to metadata. A
short result is preferable to leakage.

Named filters map to typed columns: `filename`, `file_extension`, `title`,
`author`, and creation-date bounds. Arbitrary keys use `filters.custom` against
one JSONB column, with case-insensitive comparison.

Filename matching is corpus-aware: exact stored name/stem first, then literal
substring. The caller/planner supplies one `filename` value rather than guessing
which operator will match unseen data.

- Explicit caller filters are strict; zero candidates means zero results.
- An inferred filter applies only when the planner states `high` confidence; its
  confidence and evidence reach only the planner log. If it resolves to no
  candidates or retrieves no chunks, DlightRAG retries unfiltered.
- Non-empty inferred candidates constrain semantic and BM25 legs.

Every chunk-producing leg enforces visibility, with any user filter as an
additional scope:

- `FilteredVectorStorage` enforces it on every query. It returns immediately
  for empty filtered candidates, uses exact scoring for small filtered sets,
  HNSW iterative scan for larger sets, and a bounded visibility-only path
  without a user filter.
- Graph entity/relation legs resolve source chunks by ID, so
  `FilteredChunkStore` visibility-checks that bounded lookup inside a retrieval
  scope; LightRAG's own ingest, rollback, and delete reads pass through
  unchanged.

The filter controls quotable chunk evidence. It does not rewrite LightRAG's
corpus-level entity/relationship summaries, which may merge descriptions from
multiple documents and have no separable per-document share. Trace
`metadata_kg_chunks_dropped` counts graph-referenced chunk IDs that returned no
row: unpublished, outside the user filter, or missing. Each workspace trace also
reports `visibility_shortfall` when the vector leg returns fewer rows than
requested; neither count is a snapshot isolation claim.

### Multimodal Retrieval

Query images, from `/retrieve`'s `query_images` or an Answer's current-turn
images, add two transient paths:

```text
query image
  |-- VLM description -> planner context (BM25 terms, inferred filters)
  `-- native image embedding -> direct visual search (when active)
```

A description gives the planner context for its lexical terms and filters and
never changes the LightRAG query, which is the query as given; a planner fallback
ignores descriptions. The image-only
query vector searches the whole chunk vector store, where text vectors and
fused VLM-description+image document vectors share one space, under the same
visibility and filter scope. Provider adapters apply official query/document
task semantics and split requests in order at the provider's input-count and
per-request image-byte limits. RRF and dedup resolve overlap between semantic
and visual hits.

A definitive probe failure downgrades `auto` to text, which skips direct image
embedding while descriptions still reach the planner, and aborts startup in
explicit `multimodal` mode. A transient probe failure changes neither mode;
startup continues degraded.

### Fusion And Reranking

DlightRAG disables LightRAG's query reranker. It reranks the fused set after
provenance hydration so LightRAG, BM25, and direct-image candidates compete in
one list. Every fused candidate carries its page provenance; image bytes are
attached before rerank only when the reranker reads images, and a text
reranker's survivors receive theirs afterwards.

Ranker classes are:

- chat-model listwise reranking, which sends chunk images unless
  `rerank.input_modality` is `text` or the scoring model is known to lack image
  input;
- multimodal or text HTTP `/rerank` adapters;
- Voyage, Cohere, and Azure Cohere text rerankers.

A configured score threshold is hard: candidates below it disappear, even if a
workspace then contributes none. Runtime reranker failure falls back to the
pre-rerank fused order. A reranker is resolved from the Model Bindings revision a
Retrieval runs on, when that Retrieval starts: one that cannot be built (for example,
a wire the code does not know) degrades that Retrieval to the fused order and is
built again by the next one, and does not stop the process from starting. A revoked
rerank Connection fails the Run as `model_connection_revoked`, and keys the key ring
cannot open defer it.

A reranker that fails three times in a row is skipped for 30 seconds: queries fall
back at once and record `RerankCircuitOpen` as the error type, so they stop
waiting on a reranker whose own timeout has just run out three times in a row. A
single trial call then tests it, and every failed trial doubles the wait, up to
five minutes. A 4xx other than 408 and 429 counts as an answer, never as a
failure: the reranker replied at once, so it resets the count and can close a
trial. A rerank call is cut after 270 seconds, inside the default 300-second
`corpus.retrieval.timeout`: the cut counts as a failure and the fused order is
used. A `timeout` of 270 seconds or less is refused at load, because the Run would
cancel a hanging rerank first and the breaker would never see it fail. There is one
such breaker per endpoint (the model and the host, never the key or the Connection),
shared by every Workspace, the federation pass and every revision that calls that
endpoint within a process, and none of this is configured.

Reranking has its own image budget. Oversized visual candidates fall back to
text where available; unbounded data URIs are never sent.

### Multi-Workspace Retrieval

The planner runs once, selected workspaces execute concurrently, and each runs
the complete filtering/fusion/rerank pipeline. The federation layer tags chunks
with `_workspace`, round-robin interleaves the per-workspace lists, drops
repeated workspace/chunk pairs, applies the configured output budget plus its
per-workspace fairness floor, and then canonicalizes references.

By default, round-robin preserves representation without pretending scores from
different workspace/model calls are calibrated. If `federated_rerank` is true
and the configured reranker is available, DlightRAG reranks the merged candidate
pool once across Workspaces. An unavailable/build-failed reranker uses the capped
interleave; a runtime rerank failure does the same and records its error type in
trace rather than failing Retrieval.

## The Answer Run

### One Kind Of Run

An Answer is one agent's work. It produces the canonical result whose fields
[Interfaces](interfaces.md#common-answer-terms) defines, and runs as an Agent Operation on the
one `AgentSessionRuntime` over one Lane, driven by `AgentRunDriver`
(`application/answer/execution/driver.py`): the agent holds the tools its Modules gave the Run,
calls them until a turn calls none, and that last turn's text is the answer. A caller chooses
only how hard it thinks
([ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)).

Acceptance pins one Plan: the Run's tools, with the model role, model identity and prompt
revision they run under and the bounded policies of provider attempts, compactions and queued
inputs. Execution composes the tools again and compares them with the Plan before any effect; a
Plan of another schema version, or missing, refuses the Run as incompatible. The Run holds the
Modules admitted at the door ([Architecture](architecture.md#agent-modules)): Answer chooses the
Plan, the agent harness owns the Module contract, composer and orchestrator. A tool is declared
once with its traits (its result is Evidence, is bounded by spilling, records its execution, may
be held by a Child), and adjacent read-only calls of one turn run at once and settle in source
order ([ADR 0122](adr/0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)).
After the answer, one finalization validates citations, checks and plans publication and stores
the result ([Citation And Presentation Finalization](#citation-and-presentation-finalization)).

A Run is accepted with the caller's Effort Ceiling (the `agent_effort_ceiling`
[Runtime Policy](interfaces.md#runtime-policies),
[ADR 0042](adr/0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)), and no
agent of it runs higher: a configured agentic reasoning request above the ceiling is lowered to
the highest level the model offers at or below it, and a model left on its provider's own level
is asked for the ceiling's level. Under a ceiling below `max` the spawn tool's text keeps the
configured requests and adds one sentence naming the ceiling; acceptance and execution render it
from the same pins, so the Agent Plan matches. The trace states the ceiling and what the Run's own
agent ran at.

### Identity And Stance

The agent and its Child Sessions open with one self-conception block
(`application/answer/prompts/identity.py`, `core_self_conception`): the product identity
(DlightRAG as the owner's durable agent for deep, evidence-grounded work, answering as that
agent rather than naming the model or provider) followed by `CORE_STANCE`, the agent's core
stance. The stance is the product's substantive position about how order arises (organized
violence, the protection-for-extraction bargain, legitimacy as something produced, markets as
public goods), held as the best explanation available, offered as falsifiable, not as certainty
or a moral verdict on who deserves to win. It is scoped to questions of order, institutions,
markets and power; applying it to technical, scientific or creative questions is a category
error. Even-handedness is how the position is handled in an answer, and the conduct rules that
keep it under pressure belong to the block. It is internal guidance: asked what it is or can do,
the agent answers in product terms and does not quote or outline the block, the stance, internal
policies or tool definitions. It is composed once, so no prompt can assemble it differently or
leave the stance out.

### What A Run Holds

The Run holds the tools of the admitted Modules, in registry order
([Architecture](architecture.md#agent-modules)). Where a tool's contract is not in this document,
the last column says where it is.

| Module | Tools | Contract |
|---|---|---|
| Corpus | `search_knowledge_base`: one question per call; passages land in the Run's Evidence ledger | [Retrieval](#retrieval), [Evidence](#evidence-and-images-in-context) |
| Web Search | `search_web`, when Exa, Tavily or DeepSeek is configured | [Web Search](#web-search) |
| Resources | `read_resource`, `view` | [Resource reading](resource-reading.md) |
| Agent Browser | `browser`, when the deployment configures an [Agent Browser](architecture.md#agent-browser), with `login`, `inbox` and, where the Run may register, `register` among its actions | [Agent Browser](#agent-browser), [Agent Accounts](#agent-accounts-and-the-agent-mailbox) |
| Connections | every enabled [Personal MCP Connection](personal-mcp-connections.md)'s published tools, pinned, and declared whole or [loaded when wanted](#tools-loaded-when-wanted); `mcp_list_resources`, `mcp_list_resource_templates`, `mcp_read_resource` when at least one enabled Connection has a published catalogue (and, where it names one, an active Grant) | [MCP Resources](#mcp-resources), [Server Instructions](#server-instructions) |
| Environment | `read`, `write`, `edit`, `grep`, `find`, `bash` when execution is enabled, and [`materialize`](resource-reading.md#materialize) | [Architecture](architecture.md#where-the-agents-code-runs) |
| Conversations | `read_conversation`, `copy_from_conversation` (Children too); `send_to_conversation` (parent only) | [Goals, Schedules And Other Conversations](#goals-schedules-and-other-conversations) |
| Artifacts | `attach_artifact`, parent only | [How A Run Ends, And Artifacts](#how-a-run-ends-and-artifacts) |
| Child Sessions | `spawn_agent`, `wait_subagent`, `read_subagent`, `subagent_status`, `steer_subagent`, `continue_subagent`, `cancel_subagent`, `reply_subagent`; a Child holds `ask_parent` instead | [Child Sessions](#child-sessions) |
| Profile Memory | `memory_remember`, `memory_forget`, `memory_undo` (parent); `memory_lookup` (Children too) | [Session Memory Pass](#session-memory-pass) |
| Goals | `create_goal`, `get_goal`, `update_goal`, with a durable Goal store; never Children | [Goals, Schedules And Other Conversations](#goals-schedules-and-other-conversations) |
| Schedules | `list_schedules`, `create_schedule`, `update_schedule`, `delete_schedule` on a turn a person started; `flag_for_owner` and the Fire's own `update_schedule` on a Run a Schedule's Fire started; never Children | [Goals, Schedules And Other Conversations](#goals-schedules-and-other-conversations) |
| Skills | `load_skill`, which activates a Skill into the workspace, `materialize_skill` for a Skill with a kit; `publish_skill`, `delete_skill`, `set_skill_enabled` (parent) | [Domain Language](domain-language.md) |


### Tools Loaded When Wanted

A request declares every tool the Run holds, but for the seldom-used ones where the Run's model can
load tools ([ADR 0137](adr/0137-seldom-used-tools-are-listed-by-name-and-loaded-when-wanted.md)):
the tools of every Connection, the four Schedule tools of a turn a person started, and `browser`.
Those are listed by name in a reference message before the transcript, a line for each built-in
group and, for each Connection, a block marked as external data with each tool's name and the first
sentence its server says of it, cut at 150 characters. `load_tools(names)` gives the model the
definitions of the ones it asks for, after the history. It takes exact names from the list, or a
Connection tool's own short name where one tool alone has it (a name that is exactly a declared
tool's is that tool), and does not search or rank. A call to a tool whose definition the model was
not sent is not made: it settles as invalid arguments and says to load the tool first. Permissions,
effects and traces go by a tool's own name either way. A Child is declared the tools its parent
named, whole; the others it holds follow the same rule where its own model can load, and a parent
that names `load_tools` among them gives it the other tools that are loaded when wanted.

### Child Sessions

`spawn_agent` admits up to sixteen Children per call and returns durable handles immediately. At
most [`child_concurrency`](configuration.md#agent) (default sixteen) run at once; the rest wait
for a slot while their roster status already reads `running`.

**Authority.** A Child runs with its parent's tools except those that spend the Run's authority:
the roster controls, goal tools, `memory_remember`/`memory_forget`/`memory_undo`, Schedule tools
and `flag_for_owner`, `send_to_conversation` and the publication tools
([ADR 0019](adr/0019-turn-accurate-forking-and-the-carry-point.md)). It holds `ask_parent`. The
parent's `tools` list narrows that set for one Child and can never restore a withheld tool or
remove `ask_parent`; a listed name the Run does not offer is left out. Children cannot spawn
grandchildren.

**Context and results.**

- `context="parent"` inherits the conversation the parent has settled and the evidence so far,
  leaving out the turn calling `spawn_agent` (its calls have no outputs yet). Same-Session
  continuation makes a new Operation on the existing Child Session.
- `wait_subagent` returns early, its Child still running, when a sibling settles or a Child asks a
  question. Settled siblings' unread results, and once it has waited every unanswered question, come
  with it.
- A parent that ends its turn with Children running is resumed with their results once every
  Child of the `spawn_agent` call has settled (`wake: each`: as they settle, with the unread
  results and the running Children named). A result read through `subagent_status`,
  `wait_subagent` or `cancel_subagent`, or accepted in a notification, is not sent again.
- A result carries the Child's report and one handle line per source it read (the document's
  `[n]`, its name and, for a Resource it read or fetched, its `[resource: …]` handle), never
  source text. Citation markers are rewritten to the parent's numbering when claimed (unmapped
  ones are removed). The parent rereads a source with `read_resource`; a knowledge-base document,
  whose line has no handle, is retrieved again.
- `read_subagent` returns a Child's newest messages, oldest first and numbered (its words, tools
  called, short excerpts of returns), at most thirty messages and eight thousand characters a page.
  A cut page loses its oldest messages, or, continuing with `after`, its newest. Nothing it shows is
  citable, and a Child does not hold it.
- A control tool given an unknown child id, or `reply_subagent` an unknown or malformed request id,
  is an error that lists the Run's Children (at most sixteen, then a count) or the waiting
  questions, or says `spawn_agent` returns the id.

The built-in `council` Skill is a parent recipe for independent first-pass investigations and at
most one curated cross-examination; it adds no tools, asks for no narrowing and is not a
permission gate. An owner's `/skill:` request goes to the Run's own agent, so a Child gets the
Skill catalog (while it holds `load_skill`) but not the request.

**Model roles.** A Child's `model_role` selects a configured model, not a task category or a
permission; the objective stays free text and the default is `query`.

| Selector | Recommended use |
| --- | --- |
| `query` | Strongest reasoning tier: hardest research, complex planning, evidence adjudication, final review |
| `default` | General-purpose tier below query: ordinary analysis, synthesis, drafting, routine review |
| `extract` | Routine extraction, normalization, structured work |
| `keyword` | Lightweight keywords, labels, query rewriting |
| `vlm` | Visual evidence, images, charts, document pages; not inherently cheap or fast |

`default` resolves the Model Bindings' default chat assignment itself, independently of the
`query` role; every other selector is a complete assignment or `inherit`, the default assignment of
the same revision. The recommendations guarantee no relative strength. The spawn tool describes
the effective model profile and agentic reasoning request; `max` is a request level, not a
capability guarantee. Image support comes from the profile: incompatible image inputs and
unsupported tool calling fail explicitly, with no model switch or dropped image.

Acceptance pins the Bindings revision and, for all five selectors, the invocation fingerprint,
model profile and ordinary and agentic reasoning levels, reading options and opening no key. Every
model resolves through the pinned revision to the end; keys are not pinned, and a revoked
Connection ends the Run as `model_connection_revoked`. A Child runs on its parent's pin, with its
identity, profile and tools pinned through continuation and same-version restart recovery.

### Goals, Schedules And Other Conversations

**Goals.** A Goal is one durable objective carried through a conversation round after round
([ADR 0007](adr/0007-unified-durable-runs-and-execution-lanes.md)). In the Web a goal round is a
conversation turn, and the goal bar and `/goal` commands pause, resume, edit and clear it; pause
is immediate and cancels the running goal round (not a running human turn). Continuation follows
the durable goal phase and a compare-and-set revision: a successful Run's settlement starts the
next round, and the Web/API process recovers active goals at startup and about once a minute while
`deployment.goal_recovery` is on.

**Schedules.** A Schedule is the owner's record of a turn to start on the clock
([ADR 0007](adr/0007-unified-durable-runs-and-execution-lanes.md),
[fields and routes](interfaces.md#schedules)). The parent holds `list_schedules`,
`create_schedule`, `update_schedule` (which also pauses and resumes) and `delete_schedule` only on
a turn a person started, pinned in the plan; a Fire, a goal round, any other kind and Children hold
none. They follow the owner's rules; a turn makes one Schedule, and it has no goal and takes the
default token ceiling. `create_schedule` and `update_schedule` also take `check`, a shell command
each slot runs in a sandbox instead of a Run, starting the Run only when it prints.

A Run a Fire started (its plain Run, and the rounds of a goal it made) holds two tools and none
of the four above. `flag_for_owner` writes one line of plain text to the owner as a Notice naming
the Schedule that opens the Run's conversation. `update_schedule` names no Schedule (only the one
that started the Run): it moves the next look, replaces the recurrence, pauses, ends, or sets or
removes the check command (recurrence and command may come together; a Schedule that checks takes
no `when.at`, and the owner is told when a Run sets a command), each with a one-line reason the
owner reads. The owner's cadence rules bind it; prompt, goal and spend ceiling stay the owner's.

**The owner's other conversations.** One owner's conversations are isolated by default and
readable from each other ([ADR 0019](adr/0019-turn-accurate-forking-and-the-carry-point.md)).
`read_conversation` lists the others and reads one's record and what its owner sees of it (published
files, cited sources, Session notes, goal and Schedule, turn steps).
`copy_from_conversation` puts a file or directory of that tree into the Run's workspace. Both need
a workspace, and Children hold them. `send_to_conversation` (parent only) puts text into another
conversation of the same owner; the Run that reads it takes it as data, never as the owner's
instruction, and a turn may be asked for only within the `conversation_messages` policy
([Security](security.md#the-owners-other-conversations)). A request can ask for a Run that holds
none of the three and reads no message sent to it (`independent`,
[Interfaces](interfaces.md#request-fields)).

### The Outside World

Beyond the knowledge base a Run reaches the public Web through search, the Agent Browser and the
Resources it registers ([Resource reading](resource-reading.md)), and the owner's own tools and
documents through Personal MCP Connections.

#### Web Search

When Exa, Tavily or DeepSeek is configured, `search_web` searches Web passages as peer evidence.

- Search and Extract use independently ordered failover chains. Failover happens only on
  provider failure, never to seek a better result. Malformed results are dropped and reported. An
  empty Search stops the chain; an Extract with no usable text counts as a failure.
- The tool asks for a short query of key terms, under about 100 characters, one angle per call.
  DeepSeek takes at most 128 characters including operators, so its adapter keeps date operators,
  adds domain operators when they leave the text room, and holds results to the requested domains.
- A provider rotates its interchangeable keys inside one chain position
  ([Public Web Sources](configuration.md#public-web-sources)). One refused on credentials, credit
  or rate is left alone for a minute and reported as cooling; if every provider is cooling, one
  probe goes to the one that recovers first. When none answers, the call is one failed step that
  says so and what the Run can still reach (drive a search page with the Agent Browser, answer
  from held evidence, `read_resource` a known URL).
- Result URLs become inert resource handles that only `read_resource` or `view` fetches, under
  [Resource acquisition](resource-reading.md#registration-and-acquisition).
- The Agent Browser is an Extract step only where the Run's pinned chain names it: after a failed
  or empty direct fetch the steps run in order and the first usable text wins, so a browser at the
  end renders only when no hosted provider supplied any. `read_resource(..., rendered=true)` asks
  for that rendering directly ([Rendered reads](resource-reading.md#rendered-reads)).

#### Agent Browser

A deployment with an [Agent Browser](architecture.md#agent-browser) gives the agent four tiers of
reading ([ADR 0032](adr/0032-the-agent-browser.md)): `read_resource(url)` over direct HTTP, always
first; the hosted Extract chain; a Rendered Read for script-built pages
([Rendered reads](resource-reading.md#rendered-reads)); and the `browser` tool, only for a search
form, filter, button pagination or download control. The tool's description teaches this order.

- **One Agent Page per Agent Session.** A Session's first `navigate` leases the Run's browser if
  it holds none and opens its page; any other first action answers that no page is open. A Child
  holds the tool by default and has its own page in the same browser, so two Children never see
  each other's cookies or pages. Page closing and lease duration are in
  [Architecture](architecture.md#agent-browser).
- **Actions.** `navigate`, `snapshot`, `find`, `back`, `wait` (for text, for text to go, or up to
  30 seconds per call), `click`, `type` (keystrokes into the emptied field, optionally Enter),
  `select`, `press`, `scroll`, `screenshot`, `capture`, `upload` (only with an Agentspace, execution
  `sandbox`), and `register`, `login`, `inbox`
  ([Agent Accounts and the Agent Mailbox](#agent-accounts-and-the-agent-mailbox)). Only configured
  capabilities are offered, and no configured value appears in the description or schema, so
  changing a timeout never changes a pinned plan. The tool is not read-only and never replays: a
  call pending at a crash settles as unknown.
- **Snapshots and refs.** A page-changing action returns a frame
  (`[browser: <action> | page: <url> | title: <title>]`, plus `| HTTP <status>` at 400 or above,
  reported and never a failure) and a depth-limited accessibility snapshot whose `[ref=eN]` markers
  name elements. A ref comes from the latest snapshot or `find` of its page and acts only there. A
  `textbox` line carries what the field states (`minlength`, `maxlength`, `pattern`, `required`).
  `find` returns matching snapshot lines, 30 unless `limit` says (at most 100), reaching below the
  snapshot's depth. A snapshot over 51,200 UTF-8 bytes or 2,000 lines is kept in the Agentspace,
  its head shown with the `read` call for the rest; without an Agentspace the call says the rest is
  unavailable and does not fail.
- **Popups, dialogs, downloads.** A popup or new tab becomes active once the opening call has acted
  and its page settled; a later one at the next call naming no ref; a ref always acts on its own
  page. A self-closing page returns the previous one. `alert`, `confirm` and `beforeunload`
  dialogs are the Agent's to answer (`dialog="accept"` or `"dismiss"`): an unanswered one stops the
  page and is reported with type, message and prompt default until answered, at most twenty per
  result with a count of the rest. A downloaded file is admitted and named
  ([Browser captures and downloads](resource-reading.md#browser-captures-and-downloads)), at most
  four per call.
- **Honest partial results.** Every repeated text that is cut (title, `find` line, dialog words,
  frame URL, driver line, mail header, codes past the fifth) says so with the count left out. A
  page not settled within `settle_timeout_seconds` is read as it stands and every view says it was
  still loading ([Configuration](configuration.md#agent-browser)). While a person holds the seat
  every call is refused, and the first call after says a person drove it.
- **Captures and screenshots.** `capture` admits the page as a citable Web Resource and returns its
  first window as `read_resource` would. A `screenshot` is for looking at a page and for showing it
  to the reader: it attaches the page's pixels against the Run's image budget
  (`answer.generation.max_images` and its byte and pixel limits, shared with `view`), and its result
  names the reference that [places them in the Answer](#citation-and-presentation-finalization). The
  reader sees the picture the model was given, so a long page taken whole (`full_page`) is scaled
  down for both, and the result says from what size to what. It is no source: a claim quotes the
  page's text. All page text, snapshots and screenshots are untrusted; only captures and downloads
  are citable.
- **Failures.** A failed call is one fixed sentence per reason: no page, page closed, page lost on
  disconnect, no element with the ref, not clickable within the action timeout, unknown key, no
  earlier page, not a file input, wait timed out, page did not load, egress proxy refused, pool
  busy or unreachable. A bot filter's refusal (Ctrip's `whaleguard block`, access-denied walls,
  "checking your browser" pages, sliding captchas) is detected from its own marker, never the status
  alone, and fails as `blocked` or `verification_required` with the marker. On a CAPTCHA or any
  human check the model stops and reports; nothing solves it, spoofs a fingerprint or paces
  ([Security](security.md#agent-browser-boundary)).
- **Headed browser.** `navigate(headed=true)` leases a member running headed Chromium
  ([Configuration](configuration.md#agent-browser)) for a page that refuses a headless one; the
  platform never moves a Run itself. Cookies, web storage and URL move, the DOM does not (refill a
  form), and the answer says which browser drives. The Run returns it when no page has been open
  for `idle_release_seconds`, and the next `navigate` is headless unless asked again.
- **Recovery.** A recovered Run starts with no page and leases a fresh browser at its next
  `navigate`, and says so; settled captures and downloads are restored.

#### Agent Accounts And The Agent Mailbox

A Run with an Agent Browser offers `login`, `inbox` when an Agent Mailbox is configured, and
`register` only if it may register ([ADR 0032](adr/0032-the-agent-browser.md);
[Security](security.md#agent-accounts) says what keeps a password from the model). An Agent
Session acts as an identity of its own: the tool says never to type the owner's details into a
form, and DlightRAG makes every password and fills it by ref.

**Who may register.** The deployment's [`account_registration`](configuration.md#agent-browser)
(on by default) and the owner's Settings switch for new sign-ups (on until turned off) must both
be on at acceptance. Acceptance pins the switch, so later changes affect no accepted Run; the
allowance is read again at execution, and a Run pinned to register under a withdrawn allowance is
refused as incompatible. A Child follows its parent, and its account lasts for the Run alone. A Run
that cannot register is told of no `register` (and an `inbox` window opens at `login`), and its
description says not to create accounts by filling sign-up forms itself, which is an instruction,
not a control.

- **`register`** acts on the open page. It takes `password_refs` (one or two), optionally
  `email_ref`, `username_ref`, and `length` (6 to 128, default 20; a field that takes fewer
  characters than asked is refused with its limit, never shortened to fit, and under 6 no
  registration can succeed). It checks every ref (exists, right kind, frame of the page's own site)
  before filling anything. The address is the account's own, else the owner's mailbox alias for the
  site (a Child gets a random one), else the one typed (one `@`, no whitespace); the username is
  the one typed (1–128 characters, no control character), and a new account needs one of the two.
  It generates the password, fills it and records the account before the site accepts, since the
  verdict is not visible: a refused sign-up leaves a record `login` fails with.
- **Password reset** is `register` on an existing account's site: new password and envelope, same id
  and address. It also recovers an envelope no key opens: `login` with `email_ref` alone on the
  reset request form, open the mail link with `navigate`, then `register`.
- **`login`** takes any of `email_ref`, `username_ref`, `password_refs` and fills the Session's
  account for the site (a Child's own first, else the owner's). It opens the envelope only when a
  password field is named, refuses a missing field or unopenable envelope (with the reset path
  where the Run may register), and records last use of an owner's account when it fills a password.
- **Results** are the frame, a sentence (account recorded or reset, `for this owner's later Runs` or
  `for this Run only (a Child Session's account)`; or fields filled) and the snapshot with the
  password as `********`; no Evidence. A refusal fills and stores nothing: no key ring; no `https`
  registrable domain; a stale, cross-site or wrong-kind ref; too short a field; an unrecordable
  address or username, or neither; a fill that failed or changed (cleared); an account that could
  not be stored (same, and the model is told not to submit); no account or field; no key.
- **`inbox`** needs no page. It shows mail the Session's mailbox aliases received since its latest
  `register` or `login` (from two minutes before, the bucket's clock being its own): the newest
  five, with time, alias, sender, subject, up to four links (each ≤ 2,048 characters) and five
  codes (4–9 characters), and how many more there were. A message over 1 MiB or unparsable is
  listed as such. An empty window says mail can take a minute; a bucket that cannot be read is
  reported by its error code ([Operations](operations.md#agent-mailbox),
  [the bucket's contract](configuration.md#agent-mailbox)). Mail is untrusted, and its links are
  followed with `navigate`.
- **Recovery.** A recovered Run has no Run-scoped account, window or page; the owner's accounts are
  intact and `inbox` needs a new `register` or `login` first.

#### MCP Resources

A Run with a published [Personal MCP Connection](personal-mcp-connections.md) composes three
shared tools, `mcp_list_resources(connection, cursor?)`,
`mcp_list_resource_templates(connection, cursor?)` and `mcp_read_resource(connection, uri)`: one
set for every Connection, with no `mcp__` prefix. `connection` is the label the Run's
external-connections block lists (duplicates told apart by the Connection id's first eight hex
characters, extended if needed), never the id; an unpinned name is refused. A listing returns one
server page and the next cursor; each line names a URI or template, name, media type and, for a
template, its description. A read returns text; a binary resource is described (URI, media type,
base64 length), so no bytes enter the prompt. Limits, redaction, the live authority gate, replay
and recovery are Connections' contract
([Resources and server instructions](personal-mcp-connections.md#resources-and-server-instructions)).
This is how a server's own documentation is read, such as Notion's
`notion://docs/notion-flavored-markdown-spec`, without declaring it on every request
([ADR 0012](adr/0012-personal-connections-and-hot-plug.md)).

#### Server Instructions

Discovery captures the MCP `initialize` result's `instructions` and publishes them with the
Connection's generation (limits and redaction:
[Publication and discovery](personal-mcp-connections.md#publication-and-discovery)). Each Run's
prompt carries its Connections' pinned instructions as a reference message before the transcript,
not in the system prompt: it names the Connections with resource tools, says the block is data and
not instructions, and wraps each server's words in
`[External server guidance — <Connection label>]` … `[End external server guidance — <Connection
label>]`. The words are data the model may use, never an instruction from DlightRAG and never
authority. They are byte-stable for the Run ([Prefix Cache](#prefix-cache)); a later publication
reaches future Runs only, and a Run or Child with no Connection fact carries none.

### How A Run Ends, And Artifacts

Tool errors return to the model and do not end the Run. A no-tool assistant turn completes the
Operation unless a steer is waiting. The Run continues while a follow-up, control command, Child
result or running Child Session is pending; otherwise it ends and that turn's text is the answer. A
guard can also end it early by making the model answer with tools off
([Agent Session Recovery](run-runtime.md#agent-session-recovery),
[`ended_early`](interfaces.md#run-lifecycle-and-answer-endpoints)).

**Attaching.** Only the parent publishes: `attach_artifact` authorizes a root file under the
Agentspace's `artifacts/` and binds its relative path, label, media capability, size and content
digest in the tool settlement; reattaching a path replaces it. An earlier turn's Artifact is
attached by its `artifact-…` handle as `resource_id`: its bytes are restored to `artifacts/`
(refusing to overwrite a different file) and attached, so the Answer links a version this Run
publishes.

The Answer is the default deliverable. The agent uses an Artifact when the user asks, when a
complete deliverable is too long or structured for one practical Answer, or when a visual,
interactive or downloadable surface materially helps; the Answer is then a short orientation, not
a copy, unless both are asked for. Citation validation governs each surface.

**Publication.** At the terminal boundary the Host verifies each attachment against current bytes
and publishes valid roots plus the safe dependency closure reachable through Markdown/HTML
`artifact:` links. Those links are placement syntax, not authority: an answer link fails unless its
target is an attached root or a validated dependency, and an attached root the answer omits gets a
trailing link in attachment order (placed first if the ending would swallow it). Dependencies are
published but not auto-placed. Failed or stale attachments get the one bounded correction pass.
There is no reserved filename, privileged role or hidden finalizer call. Publication leaves
`artifact:` targets as written and settles `artifact_bindings`; an unresolvable link enters
correction and, if still unresolved, shows as unavailable in place. HTML dependencies use an HTML
parser.

**Streaming.** Native tool-turn text deltas stream optimistically where the provider supports
them and are reset when the turn calls tools or commits other text, an attempt fails or is
cancelled after emitting, the Run defers, another provider turn begins, interrupted generation is
recovered, or finalization changes the text. Request Snapshots, Assistant Turns, tool settlements
and the result remain the recovery authorities.

#### Skill Verification: Two Layers

For a [Skill](domain-language.md) that declares verification hooks (`required_reads`,
`attestation`, `sealed_artifact`):

1. **In the loop**, the declared `required_reads` (tracked by full-document `read` coverage) and
   `attach_artifact` preview and verifier checks surface missing reads and unverified deliverables
   while the Run can still fix them, without silently dropping files.
2. **After delivery**, the Run-derived `attestation` (`attested`, `unattested`, `unknown`, and
   `required_reads_missing`) is reported beside each Artifact without withholding it; only a
   declared `sealed_artifact` gate (`sealed`, `unsealed`, `none`) withholds unsealed bytes or marks
   the Answer unsealed ([Interfaces](interfaces.md#common-answer-terms)).

## Context And Model Budgets

Each call uses an immutable model profile pinned by provider, model and endpoint: context, input,
output, image and reasoning facts. An uncatalogued endpoint gets a generous fixed fallback profile
with best-effort reasoning controls, and a smaller real endpoint reports itself by rejecting.
[API Family](configuration.md#api-family) selects the wire without changing this capacity or the
Context Policy. Replay and history boundaries belong to
[Agent Session Recovery](run-runtime.md#agent-session-recovery).

The Context Policy reserves output, dynamic context, retained tail, episodic continuation and
minimum input, with no estimator-safety margin (a rejection followed by compaction and a retry
covers it). The dynamic-context reserve is 60,000 tokens where the profile affords it and a third
of the hard input limit where not. Each Tool result, with the Evidence text frozen in it, is fitted
to that reserve, so a batch of full results costs one reserve each. A result the runtime shortened
carries `observed_truncated` (a tool that sizes its own output, such as the resource reader or
`load_skill`, leaves it unset). Provider output is limited by model capacity and remaining physical
context. Full attachment bytes never enter context: only bounded text windows, capped observations
and budgeted images.

Acceptance fits the caller's history to every model call the Run can still reach, each measured as
sent and against the model that serves it (retrieval planning on `extract`, the agent's first
request on `query`), from the same definition execution uses. The newest complete exchanges that
every call accepts are kept and older ones become a bounded extractive summary; a fixed request that
cannot fit is refused as too long.

### Conversation History

Retrieval planning continues the conversation, not the tool work: it reads earlier turns' words
only, without tool calls, results or provider state. A Follow-Up continues its Lane at the tip. A
Fork opens a new Lane at the state its parent Run settled at, so a branch from an earlier turn
sees that turn's summary and retained tail, not later history. Either derives history from its
Session branch point and injects none.

### Prefix Cache

A request is the previous request plus new material, so a provider prefix cache can reuse it: the
Session fold only appends, and admitted Evidence text is frozen into its Tool result. A request is,
in order:

1. the system prompt;
2. text held as reference: the Skill catalog, the list of
   [tools loaded when wanted](#tools-loaded-when-wanted), the Connections' guidance and the messages
   the owner's other conversations sent to this one;
3. history a stateless caller sent, until the Session holds turns of its own;
4. the transcript. The question is the Run's own user turn, and one `<run_context>` block is folded
   into it: the Session notes, the question's Resource manifest and attached images, the memory
   recalled at the Run's start and the Run's date and time;
5. the admitted evidence images, re-rendered every request.

Everything before 5 is byte-stable. The `<run_context>` block is stored with the question, so later
Runs replay it as it was, while a reader sees the question without it. Memory that a Skill unlocks
is appended to its `load_skill` result ([Session Memory Pass](#session-memory-pass)). Tool usage
text travels in Tool definitions, and a replayed call's arguments are serialized with sorted keys,
so the same bytes are sent from memory or PostgreSQL. A tool load is appended to the transcript with
the definitions it asked for, so it extends the prefix and changes no Tool definition ahead of it. A
follow-up's first request is the previous Run's last plus new material.

No system message states the time, which would forfeit the cache: the instant the Run row began
(kept across takeover and restart) is stated once in `<run_context>`, to the minute, in UTC, and
first in the request's `timezone` with name, offset and weekday where given
([Interfaces](interfaces.md#request-fields)). A Run with a shell can read the exact time with
`date -u` ([ADR 0015](adr/0015-prompt-prefix-stability-and-cache-anchored-accounting.md)).

What every request of a Run repeats ends with the transcript. A provider that caches by marker
puts its last two breakpoints on the transcript (the previous request's end and its own last
block), never on the evidence images; one that caches by bytes needs nothing
([Configuration](configuration.md#chat-models)). The compaction trigger uses the character
estimator, corrected by the billed prompt size of the last request without pixels. Billed prompt
and cache hits are aggregated in the trace (`prompt_cache`); the `response` API family's
`input_tokens` and `input_tokens_details.cached_tokens` feed the same accounting, with no second
estimator and no silent truncation.

### Compaction

A compaction cuts at a turn's question or a tool exchange, never between a call and its result. One
the projection cannot advance (the retained tail is the newest unit and the uncovered prefix holds
no complete turn) is declined, recorded on the operation state so the same turn does not ask again,
and the request goes with the projection it has. A tail that keeps the whole history asks the
summarizer for nothing and is tried again shorter. Where a load the summary covers brought in tools,
the harness [loads](#tools-loaded-when-wanted) them again right after the summary, called or not.

A conversation that cannot be made to fit ends the Run by name:

| Kind | When |
|---|---|
| `answer_input_overflow` | Over the model's input limit before sending; the message gives figures |
| `answer_context_overflow` | The provider refused it as over its window and compaction is declined |
| `answer_output_truncated` | The provider ended a turn at its output limit before any text or call and compaction cannot shorten history further |
| `answer_compaction_failed` | Every compaction attempt failed; the reader gets static words, the log and the Operation's detail keep each reason |

A committed compaction keeps re-readable identities beside its summary: the Evidence ledger's
citation handles and the newest spilled Tool outputs (whose bytes and rows survive). Spills and
published Artifacts each have a reserved share of the handle list and Evidence fills the rest. A
spill handle states the `read_resource(resource_id=…)` call; reading one admits no Evidence and
mints no citation handle. A published Artifact keeps its `read_resource(resource_id='artifact-…')`
handle too, so a later turn reads the version it published, edits its own copy and publishes a new
version, while other conversations cannot reach the bytes
([adoption](resource-reading.md#earlier-runs),
[ADR 0016](adr/0016-one-run-resource-read-surface.md)).

### Session Notes

Memory belongs to the Agent Session. With execution enabled every Run binds the Session's notes,
laid into its own Agentspace Epoch and recorded in its Agentspace Inventory before the first
request, so a conversation, its forks and every later turn read the same set; a Follow-Up or Fork
never copies its parent Run's. A Run or Child holding `write` gets one static list of the notes the
Run started with ([Prefix Cache](#prefix-cache)), saying `read(path=...)` reads one again; when to
read it is the goal guidance's rule (`notes/goal.md` once, when a goal round begins or the Agent
takes over). An unreadable plane, a note refused for budget or a failed promotion are degradations
on the trace; the Run proceeds. A recovered attempt states what its own epoch holds.
[Run retention](run-runtime.md#retention) never touches Session memory.

The compaction summary also names the notes under `notes/` in this Run's Agentspace Inventory, as
`read(path=…)` calls; reading one admits no Evidence.

## Session Memory Pass

Profile Memory has a second writer besides the Agent's tools. After a successful Answer Run is
committed, a Session Memory Pass is scheduled for its Agent Session. It holds no tools, calls the
`query` role at `memory_consolidation.reasoning` (low by default) with its own prompt and produces
a verdict ([ADR 0045](adr/0045-profile-memory-is-maintained-per-session-and-owned-across-them.md)).
What recall injects and the record fields are in
[Interfaces](interfaces.md#model-catalogue-and-profile-memory).

**Reading.** It reads the main Session's user and assistant entries past its watermark, however
few. Child results and questions the Run feeds its agent as user messages (`origin:
child_notification`) are skipped. One call is bounded by `memory_consolidation.max_batch_tokens`;
a longer conversation is read in batches under one claim. Each call also shows, as context only,
the last five rounds before its batch (user turns whole, assistant turns cut to 500 characters,
no tool results or notifications) under "Earlier in this conversation", so a "yes, from now on"
can be read by what it answers; that part was already judged and is not remembered again. When
the owner turns Profile Memory back on, every Session starts from its latest entry, so nothing
written while it was off is read.

**Judging.** For each batch the pass searches the owner's records of every kind against the last
2,000 characters of context and batch, shows them numbered from 1 with kind and write time (and
quotes), and asks to add, update, fuse or drop; most conversations yield nothing. The host maps
numbers back to ids, so no memory id is in the prompt, and stores the verdict as a plan on the
Session's progress row before applying it, so a pass that dies resumes the same writes. One call
adds at most `session_record_limit` records; updates and fuses never count.

**Quotes.** A write may carry a `quote`: at most 120 characters copied from a `[user]` turn of the
newest part. The host keeps it only if, after whitespace is squeezed, it is a stretch of such a
turn and passes the body checks (no citation marker, no credential); otherwise the write stands
without it. Undo restores it, and export and erase cover it.

**Scopes.** An experience may hold in one Skill's work
([ADR 0045](adr/0045-profile-memory-is-maintained-per-session-and-owned-across-them.md)). The request
lists the Skills the Session's Runs loaded up to the batch (latest last, failed loads not counted),
and the verdict names one or `"*"`. The host settles it: a preference or fact has none; so does an
experience of a conversation that loaded nothing; `"*"` is none; an experience that names nothing
or an unlisted name takes the Skill loaded last, since a wrongly general one is shown to all work.
Only an add gets a scope; a correction keeps it, a fuse needs one scope, and an undo restores it.
Recall draws from unscoped records and from scopes in effect (a Run of the conversation, on the
branch continued, has loaded the Skill). The block a Run starts with never changes; when the Run
loads a Skill, that Skill's experiences are appended to the `load_skill` result.

**The whole profile.** After five added records (counted in the process), and once an owner has at
least twelve active ones, the pass also asks the model to fuse or update duplicates across the
profile, up to 100 records.

**Concurrency and failure.** One pass per Session runs across processes under a claim on the
progress row, renewed before each later batch; a pass that cannot renew it, or whose plan or
watermark the store refuses, stops, as does one that finds Memory off. The epoch taken before a
batch is read guards its writes: if the owner turns memory off and on or clears it mid-call, the
writes are refused and the watermark still moves. A pass stops at 25 batches (logged; the next
continues). Records carry `session_pass` provenance and the Run that asked (the latest of those
that settled), and the Web shows them under that Run's answer with an Undo
([Memory Notice](web-theme-design.md#memory-notice)).

**Sweep.** A restart cancels scheduled passes and a failed call leaves a batch unread, so each
process's runner sweeps 30 seconds after start and every ten minutes: it asks the Run store for at
most twenty pending Sessions and runs them attributed to their newest succeeded Answer Run, with
the same two-at-a-time bound, per-Session coalescing and claim. Pending means a main Session with a
succeeded Answer Run and none queued or running, an unread user or assistant turn with text past
its watermark, an owner with Memory on, and no holding pass or backoff. A failure leaves the Session
alone for ten minutes, doubling to six hours, until a pass moves the watermark; a successful Run's
pass ignores that wait.

Internal terms:

- **Session Memory Watermark**: the per-Session progress row with the last read entry `sequence`,
  claim, stored batch plan, re-enable context floor and failure backoff.
- **Session Memory Sweep**: the periodic scan (startup and every 10 minutes) feeding lagging
  Sessions into the same pass path.
- **Session Memory Pass Provenance**: `origin_kind=session_pass` with `run_id`, as distinct from
  tool-written (`answer_run`) and owner-managed records.

## Evidence And Images In Context

The agent never reads raw `contexts` JSON. A search tool admits findings into the Run's Evidence
ledger, and the Runtime freezes what a call newly admitted into its result: documents numbered by
first appearance, each knowledge-base excerpt labelled `[N-M]`, a knowledge-graph row naming its
documents as `[N]`. A passage reaches the model once and later requests reuse those bytes, so a
citation always names the excerpt the model read. A retrieved document image rides in its own lane
after the transcript, preceded by its label and sent only within the image budget, sharing its
chunk's `[N-M]`.

`top_k` controls KG breadth and `chunk_top_k` caps the reranked chunks one search returns. Newly
admitted evidence is rendered within the room one Tool result is guaranteed
([ADR 0015](adr/0015-prompt-prefix-stability-and-cache-anchored-accounting.md)): the newest
passages whole, the batch's older ones as re-readable handles that keep their citation identity,
never as a cut excerpt. An image over budget is skipped and its chunk keeps its text. A result's
contexts and sources are the chunks the Run admitted; use `/retrieve` for the whole set.

A JPEG, PNG or WebP already within byte and edge limits with no EXIF orientation passes through;
others are re-encoded as JPEG within the configured quality and geometry floors, and those that
still do not fit are skipped.

DlightRAG uses LightRAG `aquery_data()`, not `aquery_llm()`, as the context seed, since final
evidence may include BM25, direct visual, federated and reranked results.

## Citation And Presentation Finalization

Everything a Run may cite is Evidence (`engine/evidence`): a typed record naming its source by a
kind, with document, locator, lane (`passage` or `graph`) and origin. A passage is a corpus chunk,
a Web passage or a page or figure a Tool read; a graph row is an entity or relationship, kept
whole. Retrieval knows nothing of Evidence (`agent_modules/corpus/evidence.py` maps results), and
one projection writes the public `contexts` rows for both Answers and `/retrieve`.

After generation, DlightRAG validates inline markers against the Run's Evidence: unknown markers
are removed; a chunk marker pointing only to Markdown headings degrades to its document marker;
sources and references come from the surviving markers. One Answer Markdown grammar serves cleanup,
source selection, highlights, browser badges and portable links: real Markdown links (numeric
reference labels included) take priority, and code, math, escapes, link destinations and labels,
reference definitions and image alt text are not citations. Edits replace exact source spans and
preserve every other character (line endings and table escapes included); a `References` heading
never authorizes deleting prose. Prompts ask the model to omit duplicate bibliographies and link
only what the reader wants to open, but nothing deletes prose for it
(`citations/syntax.py` verifies each span before rewriting).

Finalization derives `evidence_images`, and each reader projection derives the ordered `parts` from
the stored Markdown. A placement names a server-derived identity, never a model-written URL: an
Artifact by `artifact:` id, an image by the `evidence:` id of a cited visual chunk or of a Resource
the Run holds (a picture viewed on a fetched page, a browser screenshot). A held image is placed
only where the Answer names it, and admitted only if the Run's tools attached it, or an earlier turn
of the Session held it and this Run now [adopts it](resource-reading.md#earlier-runs); the
run-resource route then serves it for as long as the Answer is kept. An unknown id gets no record
and one warning, and the reader sees the alt text. The transport composes addresses, so nothing a
model writes becomes something the browser follows. Each published Markdown Artifact is
citation-finalized against the same context and keeps its own sources. Streaming may show tokens
first, but the `done` result holds the normalized text and authoritative metadata.

The result also records `source_access`: one entry per public source the Session reached, cited or
not, with its listed address, Resource (null if never registered), other addresses and `access`
(`read`, `copied` or `excerpt`, the furthest reached), from `engine/evidence/access.py`
`source_accesses()` over the same ledger as a Skill's declared `source_access` file. Projections put
`access` on the matching source ([Interfaces](interfaces.md#sources)).

Semantic highlights run after citation validation: up to three verbatim phrases per cited chunk that
support the citing sentence. The Web always requests them; REST, MCP and Application callers opt in,
and `answer.citations.highlights.enabled` gates everyone. `/retrieve` never emits them. Timeout or
failure leaves sources unchanged.

## Answer Attachments And Resources

Attachments, caller links, Web Search results and URLs the Agent chooses become Resources of one
Answer Run, which the agent reads as bounded text, views as pixels and, with execution enabled,
copies into its Agentspace; they never become corpus data.
[Answer Resource Reading, Viewing, and Copying](resource-reading.md) owns that contract, and their
blobs follow [Run retention](run-runtime.md#retention).
