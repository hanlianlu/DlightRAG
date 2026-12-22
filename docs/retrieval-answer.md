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
[Interfaces](interfaces.md#common-answer-terms) defines, and it runs as an Agent Operation on
the one `AgentSessionRuntime` over one Lane, driven by `AgentRunDriver`
(`application/answer/execution/driver.py`): the agent holds the tools its Modules gave the
Run, calls them until a turn calls none, and that last turn's text is the answer. A caller
chooses how hard it thinks ([ADR 0014](adr/0014-caller-chosen-agent-effort.md)), not what
kind of Run it gets.

Acceptance pins one Plan: the tools the Run holds, with the model role, model identity and
prompt revision they run under and the bounded policies of its provider attempts,
compactions and queued inputs. Execution composes the tools again and compares them with the
Plan before any effect; a Run whose Plan is of another schema version, or missing, is refused
as incompatible. The Run holds the Modules that were admitted at the door
([Architecture](architecture.md#agent-modules)): Answer decides which Plan a Run is accepted
with, and the Module contract, the composer and the orchestrator that runs them belong to the
agent harness. A tool is declared once, with its traits: whether its result is Evidence, is
bounded by spilling, records its execution, and whether a Child may hold it. Tool acceptance
consumes immutable `ToolDeclaration` values, and adjacent read-only calls of one turn run at
once and settle in source order
([ADR 0029](adr/0029-read-only-calls-run-at-once-and-settle-in-source-order.md)). After the
agent has produced its answer, one finalization: citations are validated against the Evidence
the Run holds, the publication is planned and checked, and the canonical result is stored
([Citation And Presentation Finalization](#citation-and-presentation-finalization)).

A Run is also accepted with the Effort Ceiling its caller was under (the
`agent_effort_ceiling` [Runtime Policy](interfaces.md#runtime-policies),
[ADR 0042](adr/0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)),
and every Child, like the Run's own agent, runs no higher than it: a configured
agentic reasoning request above the ceiling is lowered to the highest level the model
offers at or below it, and a model left on its provider's own level is asked for the
ceiling's level. Under a ceiling below `max` the spawn tool's text keeps listing the
configured requests and adds one sentence that names the ceiling as the most a Child
runs at; acceptance and execution render it with the same function from the same pins
and ceiling, so the pinned Agent Plan matches. The Run's trace states the ceiling and
what the Run's own agent ran at.

### Identity And Stance

The agent and its Child Sessions open with one self-conception block
(`application/answer/prompts/identity.py`, `core_self_conception`): the product identity —
DlightRAG as the owner's durable agent for deep, evidence-grounded work, answering
questions about who it is as that agent rather than by revealing the model or
provider — immediately followed by `CORE_STANCE`, which opens by naming itself the
agent's core stance. The stance is not only a method: it is the product's substantive
philosophical position, stated to the agent as its own, about how order arises —
organized violence, the protection-for-extraction bargain, legitimacy as something
produced, markets as public goods — held as the best explanation available, not as
certainty, offered as falsifiable, and not a moral verdict on who deserves to win. It
is scoped to questions of order, institutions, markets and power; applying it to
technical, scientific or creative questions is a category error. Even-handedness is
how that position is handled in an answer, not a dilution of it, and the conduct rules
that keep it under pressure belong to the self-conception rather than to a style
layered over it. The block is internal guidance: asked who it is, what it can do, or
what it is like, the agent answers in product terms and does not quote, summarize or
outline the identity block, the stance, internal policies or tool definitions. It is
composed once, in `identity.py`; the agent's prompt adds its own guidance after it, so
nothing can assemble the opening differently or leave the stance out. The agent and its
Children therefore behave alike on identity, contested questions and under instructions
found in a message or a document.

### What A Run Holds

The Run holds the tools of the Modules admitted at the door, in the order of the registry
([Architecture](architecture.md#agent-modules)). Where a tool's contract is not in this
document, the last column says where it is.

| Module | Tools | Contract |
|---|---|---|
| Corpus | `search_knowledge_base`: one question per call; the passages land in the Run's Evidence ledger | [Retrieval](#retrieval), [Evidence](#evidence-and-images-in-context) |
| Web Search | `search_web`, when Exa, Tavily or DeepSeek is configured | [Web Search](#web-search) |
| Resources | `read_resource`, `view` | [Resource reading](resource-reading.md) |
| Agent Browser | `browser`, when the deployment configures an [Agent Browser](architecture.md#agent-browser), with `login`, `inbox` and, where the Run may register, `register` among its actions | [Agent Browser](#agent-browser), [Agent Accounts](#agent-accounts-and-the-agent-mailbox) |
| Connections | the tools of every enabled [Personal MCP Connection](personal-mcp-connections.md) its owner holds, their published definitions declared whole and pinned in the Run plan; and `mcp_list_resources`, `mcp_list_resource_templates` and `mcp_read_resource` when it holds at least one enabled Connection with a published catalogue (and, where it names one, an active Grant) | [MCP Resources](#mcp-resources), [Server Instructions](#server-instructions) |
| Environment | `read`, `write`, `edit`, `grep`, `find` and `bash` when execution is enabled, and [`materialize`](resource-reading.md#materialize), which copies a Resource into the Agentspace | [Architecture](architecture.md#where-the-agents-code-runs) |
| Conversations | `read_conversation` and `copy_from_conversation`, a Child included; `send_to_conversation`, the parent's alone | [Goals, Schedules And Other Conversations](#goals-schedules-and-other-conversations) |
| Artifacts | `attach_artifact`, the parent's alone | [How A Run Ends, And Artifacts](#how-a-run-ends-and-artifacts) |
| Child Sessions | `spawn_agent`, `wait_subagent`, `read_subagent`, `subagent_status`, `steer_subagent`, `continue_subagent`, `cancel_subagent`, `reply_subagent`; a Child holds `ask_parent` instead | [Child Sessions](#child-sessions) |
| Profile Memory | `memory_remember`, `memory_forget`, `memory_undo` for the parent; `memory_lookup`, which Children hold too | [Session Memory Pass](#session-memory-pass) |
| Goals | `create_goal`, `get_goal`, `update_goal`, when the deployment has a durable Goal store; Children never hold them | [Goals, Schedules And Other Conversations](#goals-schedules-and-other-conversations) |
| Schedules | `list_schedules`, `create_schedule`, `update_schedule`, `delete_schedule` on a turn a person started; `flag_for_owner` and the Fire's own `update_schedule` on a Run a Schedule's Fire started; Children never hold them | [Goals, Schedules And Other Conversations](#goals-schedules-and-other-conversations) |
| Skills | `load_skill`, which activates a Skill into the workspace, and `materialize_skill` for a Skill that declares a kit; `publish_skill`, `delete_skill` and `set_skill_enabled` for the parent | [Domain Language](domain-language.md) |


### Child Sessions

`spawn_agent` admits up to sixteen children per call and returns durable handles
immediately. At most [`child_concurrency`](configuration.md#agent) (default
sixteen) of a Run's children run at once; any beyond that wait for a slot while their
roster status already reads `running`. A child runs with its parent's tools except the ones that spend the
Run's authority: the roster controls, the goal tools, `memory_remember`/`memory_forget`/`memory_undo`, the
Schedule tools and `flag_for_owner`, `send_to_conversation`, and the publication tools
([ADR 0025](adr/0025-a-child-inherits-capability-not-authority.md)). It holds `ask_parent` instead. The parent's `tools` list narrows that set
for one child — one without a shell, say — and can never restore what the
Run withholds or remove `ask_parent`; a listed name the Run does not offer is left
out, not an error. Children cannot spawn grandchildren. A child started with
`context="parent"` inherits the conversation the parent has settled and the evidence
gathered so far; the turn that is calling `spawn_agent` is left out, because its calls
have no outputs yet and a provider refuses a request that holds one.
Same-Session continuation creates a new Operation on the existing Child Session.
`wait_subagent` returns early, with its child still running, when a sibling settles
or a child asks a question. The results siblings have settled and the parent has not
read come with it, after the waited child's own state, and, once it has waited, every
question awaiting an answer. A parent that ends its turn with children still running is resumed
with their results once every child of the `spawn_agent` call has settled; with `wake`
set to `each` it is resumed as they settle, each time with the results it has not read
and the children still running named. A settled result the parent has read through
`subagent_status`, `wait_subagent` or `cancel_subagent`, or been sent in a notification
it accepted, is not sent to it again when it ends its turn; unread results are. A result carries
the child's report and one handle line per source the child read (the document's `[n]`, its name
and, for a Resource the child read or fetched, its `[resource: …]` handle), never the sources'
text. The report's citation markers are rewritten to the parent's numbering when the result is
claimed, so they resolve to the sources and passages the child meant, and a marker that maps to
nothing is removed; a parent that needs a source's text reads it again with `read_resource` by
the handle on its line, and retrieves a knowledge-base document, whose line has none, again.
The built-in `council` Skill is a parent recipe for independent first-pass
investigations and at most one curated cross-examination; it adds no tools, asks
for no narrowing of its children, which hold the default set, and is not a
permission gate. A user's explicit `/skill:` request is made to the Run's own
agent, so a child gets the Skill catalog, while it holds `load_skill`, but not that
request.

`read_subagent` returns what one of the Run's children has done so far: its newest
messages, oldest first and numbered, with its own words, the tools it called, and short
excerpts of what they returned. It is pull-only and bounded: nothing is sent to the
parent unasked, and a page holds at most thirty messages and eight thousand characters.
A page that has to be cut loses its oldest messages, or, when it continues from a
number already seen with `after`, its newest, which the next call returns. Nothing it
shows is citable (a child's findings come with its result), and a child does not hold it.

A control tool given a child id, or `reply_subagent` a request id, that the Run does not hold
is refused as an error, not answered with a result that reads like a failed child: the refusal
names the id and lists the Run's own children (at most sixteen, then a count) or the questions
waiting for a reply, or says that `spawn_agent` returns a child's id. A malformed id is refused
the same way.

Child `model_role` selects a configured model, not a task category or permission.
The objective remains arbitrary free text; omitting the selector chooses `query`.

| Selector | Recommended use |
| --- | --- |
| `query` | Preferred strongest reasoning tier: hardest research, complex planning, evidence adjudication, final review |
| `default` | General-purpose tier below query: ordinary analysis, synthesis, drafting, routine review |
| `extract` | Routine extraction, normalization, structured work |
| `keyword` | Lightweight keywords, labels, query rewriting |
| `vlm` | Visual evidence, images, charts, document pages; not inherently cheap or fast |

`default` resolves the Model Bindings' default chat assignment itself, independently of the `query`
role. Every other selector is a complete assignment of its own or the word `inherit`, which is
the default assignment of the same revision. These recommendations do not guarantee relative model
strength. The spawn tool describes the accepted effective model/profile and
agentic reasoning request (including ordinary-reasoning inheritance); `max` is a
configured request level, not a universal capability guarantee. Image support
comes from the effective profile, never the selector name. Incompatible image
inputs and unsupported provider tool calling fail explicitly, without switching
models or silently dropping images.

Acceptance pins the Model Bindings revision and, for all five selectors, the
invocation fingerprint, the model profile, and the ordinary and agentic
reasoning request levels it derived from that revision, reading the models'
options and opening no key. The Run resolves every model through the pinned
revision to the end, so nothing is compared with the current configuration and
a publication never reaches it; keys are not pinned, and a revoked Connection
ends the Run as `model_connection_revoked`. Each Child Session runs on its
parent's pin, with its selected identity/profile and tools pinned through
continuation and same-version restart recovery.

### Goals, Schedules And Other Conversations

**Goals.** A Goal is one durable objective carried through a conversation, round after round
([ADR 0077](adr/0077-goal-mode-continues-automatically-and-pause-stops-the-running-round.md)).
In the Web, a goal round is a conversation turn, and the goal bar plus `/goal` commands are the
reader's pause, resume, edit and clear; pause is immediate and cancels the goal round already
running, while a human turn already running is not cancelled. Continuation follows the durable
goal phase and a compare-and-set revision rather than process memory: a successful Run's
settlement starts the next round, and the process that serves the Web/API surface recovers active
goals at startup and about once a minute while `deployment.goal_recovery` is on.

**Schedules.** A Schedule is the owner's durable record of a turn to start on the clock
([ADR 0103](adr/0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md)). The
parent holds `list_schedules`, `create_schedule`, `update_schedule` (which also pauses and resumes) and
`delete_schedule` on a turn a person started, which acceptance pins with the Run's plan: a scheduled
Fire, a goal round and any kind not named as a person's hold none, and Children never do. They go
through the owner's own Schedule rules; a turn makes one Schedule, and a Schedule the Agent makes has no
goal and takes the deployment's default token ceiling. `create_schedule` and `update_schedule` also take
`check`, a shell command each slot runs in a sandbox instead of a Run, which starts the Run only when it
prints (Decision 17).

A Run a Schedule's Fire started (its plain Run, and the rounds of a goal the Fire made) holds two tools of
its own, and none of the four above. `flag_for_owner` takes one line of plain text the Run writes and tells it
to the Schedule's owner, as a Notice that names the Schedule, says the line and opens the Run's conversation:
it is how a Schedule that watches something tells its owner that it found it (Decision 14). `update_schedule`
names no Schedule, since it can only be the one that started the Run, and moves that Schedule's next look,
replaces its recurrence, pauses it, ends it or sets or removes its check command (a recurrence and a command
may come in one call; a Schedule that checks takes no `when.at`, and the owner is told when a Run sets a
command), each with a one-line reason the owner reads in the Schedules dialog; the owner's rules for a cadence
bind it, and the prompt, the goal and the spend ceiling stay the owner's (Decision 15).

**The owner's other conversations.** One owner's conversations are isolated by default and readable from
each other ([ADR 0019](adr/0019-turn-accurate-forking-and-the-carry-point.md)). `read_conversation` lists
the owner's other conversations and reads one's record and the rest of what its owner sees of it: the files
its turns published, the sources its answers cite, its Session notes, its goal and Schedule, and the steps
of its turns. `copy_from_conversation` puts a file or directory of that tree into the Run's own workspace.
Both need a workspace, and a Child holds them. `send_to_conversation` puts a piece of text into another
conversation of the same owner, and only the parent holds it: the Run that reads the message takes it as data,
never as the owner's instruction, and the sender may ask for a turn to be started there only within the
limits of the `conversation_messages` Runtime Policy ([Security](security.md#the-owners-other-conversations)).
A request can ask for a Run that holds none of the three and reads no message sent to its conversation
(`independent`, [Interfaces](interfaces.md#request-fields)).

### The Outside World

Beyond the knowledge base a Run reaches the public Web through search, the Agent Browser and
the Resources it registers ([Resource reading](resource-reading.md)), and the owner's own tools and
documents through their Personal MCP Connections.

#### Web Search

When Exa, Tavily or DeepSeek is configured, the agent can search Web passages as peer
evidence through one provider-neutral tool, `search_web`. Search and Extract use
independently ordered failover chains. The tool asks for a short query of key terms,
under about 100 characters and one angle per call: DeepSeek takes at most 128 characters
of query, operators included, so its adapter keeps the date operators, adds the domain
operators when they leave the text room, and holds every result to the requested
domains whichever way the query carried them. Failover occurs only for provider
failures, never to seek a subjectively better result; malformed individual
results are dropped and reported. An empty Search result stops the Search
chain, while an Extract that yields no usable text counts as a provider failure.
A provider rotates over its interchangeable keys inside its one chain position, so the
next provider is asked only after every key of this one has refused
([Public Web Sources](configuration.md#public-web-sources)).
A provider that refused on credentials, credit, or rate is left alone for a minute
and the chain reports it as cooling, so a burst does not pay a dead provider's round
trip on every call; when every provider of an operation is cooling, one probe goes
out to the one that recovers first. When no provider answers at all, the call is one
failed step whose text says so and names what the Run can still reach: a Run with the
Agent Browser is told to drive a search engine's page with it, and every Run is told
to answer from the evidence it has and to `read_resource` a URL it already knows.
Result URLs become inert resource handles that only an explicit `read_resource` or
`view` fetches, under the
[Resource acquisition](resource-reading.md#registration-and-acquisition) rules.
The Agent Browser takes a step of the Extract chain only where the Run's pinned chain
names it ([Public Web Sources](configuration.md#public-web-sources)): when the direct fetch
failed or held no text, the chain's steps run in order and the first usable text wins,
so a browser at the end renders the page in the Run's browser only when no hosted
provider supplied any. `read_resource(..., rendered=true)` asks for that rendering directly
([Rendered reads](resource-reading.md#rendered-reads)).

#### Agent Browser

A deployment that configures an [Agent Browser](architecture.md#agent-browser) gives
the agent four tiers of reading ([ADR 0032](adr/0032-the-agent-browser.md)): `read_resource(url)`
over direct HTTP, always first; the configured hosted Extract chain; a Rendered Read,
for a page whose content a script builds ([Rendered reads](resource-reading.md#rendered-reads));
and the `browser` tool, for a task that needs interaction. The tool's description
teaches the tiers: read pages with `read_resource`, pass `rendered=true` only when a read
returned a JavaScript shell, and use `browser` only for a search form, a filter,
pagination behind a button, or a file behind a download control.

- **An Agent Page for each Agent Session.** An Agent Session's first `navigate` leases the
  Run's browser, if the Run holds none, and opens that Session's Agent Page. Any other
  first action answers that no page is open and leases nothing. A Child Session holds the
  tool by default ([ADR 0025](adr/0025-a-child-inherits-capability-not-authority.md)) and
  has an Agent Page of its own in the same browser, so two Children never see each other's
  cookies or pages. When a page closes, and how long the Run holds its browser, is in
  [Architecture](architecture.md#agent-browser).
- **Actions.** `navigate`, `snapshot`, `find`, `back`, and `wait` (for text, for text to
  go, or for seconds, up to 30 in one call: a longer stretch is another call, and the tool
  says so in its own sentence rather than a validation dump); `click`, `type` (typed as
  keystrokes into the emptied field, so a suggestion widget answers, and optionally pressing
  Enter), `select`, `press`, and `scroll`; `screenshot` and `capture`; `upload`, which is
  offered only where the
  Run has an Agentspace (execution `sandbox`); and `register`, `login`, and `inbox`, which belong to
  [Agent Accounts and the Agent Mailbox](#agent-accounts-and-the-agent-mailbox). Only a
  configured capability's actions are offered, and
  no configured value appears in the description or the schema, so changing a timeout
  never changes a pinned plan. The tool is not read-only and never replays: each call runs
  alone, and a call pending at a crash settles its outcome as unknown.
- **Snapshots and refs.** An action that changes the page returns the page's frame
  (`[browser: <action> | page: <url> | title: <title>]`, with `| HTTP <status>` when the
  page answered 400 or above, which is reported and never a failure) and a depth-limited
  accessibility snapshot whose `[ref=eN]` markers name the elements the next action
  uses. A ref comes from the latest snapshot or `find` of its page and acts only on that
  page. A line printed under `textbox` carries what the field itself states it takes — its
  `minlength`, `maxlength`, `pattern`, and `required`, in that order after the ref, and
  nothing for a field that states none — because a model that must decide a value to put in
  a field can only decide from what the page says, and no snapshot prints attributes by
  itself. A line of another role is left as the driver wrote it: the fields DlightRAG
  fills, and chooses a length for, are textboxes. `find`
  returns the snapshot lines that contain a query, 30 of them unless the call
  asks for another number with `limit` (up to 100, and a longer list is refused in the
  tool's own sentence rather than a validation dump) and with their refs, and reaches
  elements below the snapshot's depth. A snapshot beyond the result
  bounds (51,200 UTF-8 bytes or 2,000 lines) is kept whole in the Agentspace and its head
  shown, with the `read` call that returns the rest; without an Agentspace the call says the
  full snapshot is unavailable and does not fail, because its action completed and a
  failure would invite a repeat.
- **Popups, dialogs, downloads.** A popup or a new tab becomes the active page once the
  call that opened it has acted and the page it acted on has settled, and the result says
  so. One that opens later becomes the active page when the next call that names no ref
  begins, and a call that names a ref acts on the page its ref came from. A page that
  closes itself returns the previous page, or leaves none until the next `navigate`. `alert`,
  `confirm`, and `beforeunload` dialogs are the Agent's to answer, and the tool takes
  `dialog="accept"` or `dialog="dismiss"` for a call that reads or drives a page: a dialog
  the call did not answer
  stops the page, travels in the result with its type, its message and a prompt's default,
  and is reported again by every call until one answers it. Each page's dialog is its own,
  so a popup's never hides the one a page behind it waits on, and one result holds at most
  twenty of the dialogs the pages raised, with the count of the rest and the dialog a page
  is stopped on always among them. A file a page downloads is admitted and named in the
  result
  ([Browser captures and downloads](resource-reading.md#browser-captures-and-downloads)):
  at most four a call, and one result holds at most twenty of the refusals the rest get,
  with the count of the refusals past that bound.
- **A cut says it was cut.** Every text the tool repeats — a page title, a `find` line, a
  dialog's words, a frame URL, a driver's first line, a mail header, a code past the fifth
  — carries the same marker and the count of what it left out, so a partial fact is never
  read as the whole one.
- **A page that had not gone quiet says so.** A page that does not settle within
  `settle_timeout_seconds` is read as it stands, and every call that returns a view of it —
  `snapshot`, `find`, `screenshot`, `capture`, and the actions — says what it read was taken
  while the page was still loading, so the Agent waits, scrolls, or snapshots again instead
  of concluding the site is empty ([Configuration](configuration.md#agent-browser)), and can
  tell whether waiting helped. A rendered read says the same in its note.
- **A person's hand-back leaves a trace.** While a person holds the driving seat the
  `browser` tool refuses every call; the seat going back does not make the page the one the
  Agent last saw, so the first call afterwards says a person drove it and to snapshot before
  acting.
- **Captures and screenshots.** `capture` admits the current page as a new citable Web
  Resource and returns its first window as `read_resource` would. A screenshot is the page's
  pixels attached to the result against the Run's image budget
  (`answer.generation.max_images` and its byte and pixel limits, which `view` shares), and
  it is context, never evidence. Everything else a page yields, its text, snapshots, and
  screenshots, is untrusted model context; only a capture or a download can be cited.
- **Failures.** A failed call is an error result with one fixed sentence per reason: no
  page open, the page closed, the page lost when the browser disconnected, no element
  with the ref, an element not clickable within the action timeout, a key the browser does
  not know, no earlier page, a target that is not a file input, a wait that timed out, a
  page that did not load, a connection this deployment's egress proxy refused, and a pool
  that is busy or unreachable. Driver error text enters only the first line of a failed
  action.
- **A CAPTCHA stops the path.** On a CAPTCHA or any other human-verification check the
  model stops that path and reports it; the tool's description says so, and the check is
  named as such rather than read as a page that looked empty
  ([Security](security.md#agent-browser-boundary)).
- **A page that refuses an automated browser is named.** A bot filter's answer — Ctrip's
  `whaleguard block`, an access-denied wall, a "checking your browser" interstitial, or a
  sliding-captcha widget — is detected where the browser reads it, from the marker it
  carries in the document's own title, a heading, a preformatted block, or an element the
  page itself marks as a challenge, and never from the status alone. The call fails as
  `blocked` (or `verification_required` for a check the page is running) with the marker
  the verdict used, so the model reads a refusal rather than a page that looked empty.
  Nothing detects *and defeats*: no solver, no spoofed fingerprint, no pacing.
- **A headed browser is a lease the Agent asks for.** A member that runs a headed Chromium
  under a display server ([Configuration](configuration.md#agent-browser)) lets a Run read
  a page that refuses a headless one. The Agent asks with `navigate(headed=true)`; the
  platform never moves a Run by itself, and nothing counts the move, because the lease is
  the whole of the state. The move carries the session — the context's cookies, each
  origin's web storage, and the URL — and cannot carry the DOM: a form that was half filled
  is gone and is filled again, and the answer of the call that moved says which browser the
  Run drives from then on. While the Run holds a headed browser, asking again is asking for the lease it has;
  the Run gives it back with its browser when no page has been open for `idle_release_seconds`
  ([Architecture](architecture.md#agent-browser)), and its next `navigate` leases a headless one
  unless it asks again.
- **Recovery.** A recovered Run starts with no page and leases a fresh browser at its next
  `navigate`, so the next call that is not a `navigate` says that a Run that resumed after
  an interruption starts with no open page. Captures and downloads that settled are
  restored without a browser.

#### Agent Accounts And The Agent Mailbox

A Run with an Agent Browser offers `login`, and `inbox` when the deployment also configures
an Agent Mailbox; it offers `register` only if it may register
([ADR 0034](adr/0034-agent-accounts-and-the-agent-mailbox.md); what keeps a password from the
model is in [Security](security.md#agent-accounts)). An Agent Session acts as an identity of
its own: the tool's description says never to type the owner's details into a form, and that
DlightRAG makes every password and fills it by ref.

A Run may register when the deployment allows it
([`account_registration`](configuration.md#agent-browser), on by default) and its owner's
switch for new sign-ups, which is on until the owner turns it off in Settings, was on when the
Run was accepted. Acceptance reads the switch once, as it reads the Profile Memory capability,
pins the answer in the Run's prepared input, and plans the browser tool with it, so the
accepted plan and the tools the Run executes agree, and what the owner switches afterwards
changes no Run already accepted. The allowance stays the ceiling and is read again at
execution: a Run pinned to register under one since withdrawn is composed without `register`
and refused as incompatible, like any Run whose tools changed. A Child's tools follow its
parent's, and a Child's registration still lasts for the Run alone. A Run that cannot register
is told of no `register`: the tool's description, its action lines and argument descriptions,
and the sentence of a refusal name only the actions the Run has, and an `inbox` window opens
at a `login`. Its description also says that the Run does not open new accounts, so the Agent
must not create one on any site by filling a sign-up form itself; that is an instruction and
not a control ([Security](security.md#agent-accounts)).

- **`register`** acts on the page `navigate` opened and leases nothing. It takes
  `password_refs` (one or two, such as a password and its confirmation), and optionally
  `email_ref` and `username_ref`; the model types a username into its field first. It also
  takes `length`, the number of characters the generated password is made with, 6 to 128 and
  20 when the call asks for none; the length is the Agent's to choose for the site it meets,
  and its description carries the guidance — ask for the longest the site's own field allows,
  read the page's constraints off the snapshot, and ask for nothing shorter than the task
  needs — while the randomness stays the platform's. The 128 is the mechanism's own bound on
  what it will fill and seal, and a longer ask is refused in the tool's own sentence rather than
  a validation dump, before the form is read. It checks
  every ref (the element exists, is of the right kind, and is in a frame of the page's own
  site) before it fills anything, and refuses a site whose password field takes fewer
  characters than the call asked for with a sentence naming the field's limit and the length
  asked for: no password is shortened to fit a field, and nothing is filled or stored. A field
  that takes fewer than the six the composition leaves room for leaves no ask that fits it, and
  that refusal names the mechanism's own minimum and says no registration can succeed on that
  site, rather than advising an ask the schema would refuse. The address is the one the account
  already has, which is filled again; else, with a mailbox, the owner's mailbox alias for the
  site (a Child gets a random one of its own), which is filled; else the address the Agent typed,
  which must hold one `@` with text on each side of it and no whitespace. The username is the
  one typed, 1 to 128 characters with no control character. A new account needs at least one
  of them. It then generates the password, fills it, and records the account before the site
  has accepted the form, because DlightRAG cannot see the site's verdict. A refused sign-up
  leaves the record that `login` will fail with, and so does a password the site rejected.
- **A password reset is a registration.** `register` on a form of a site whose account
  exists gives the account a new password, keeps its account id and address, and replaces its
  envelope. That is also how an account recovers when no key opens its envelope: `login` with
  `email_ref` alone, on the site's reset request form, fills the account's address and opens
  the `inbox` window, the reset mail's link opens with `navigate`, and `register` on the reset
  form seals a new password.
- **`login`** takes any of `email_ref`, `username_ref`, and `password_refs`, and fills the
  account this site has for the Session: a Child's own Run-scoped account first, else the
  owner's. It opens the password's envelope only when a password field is named, and
  refuses an account that lacks the field named, or whose envelope no key opens, with the
  site's reset path where the Run may register. Once it has filled the password of an owner's
  account it records the time as the account's last use, which Settings shows, whichever
  Session logged in: a Child's login with the owner's account records it, and a Child's own
  account, which lives in the worker's memory, has none. A login that fills no password, the
  reset request's, records nothing. A store that cannot record it is logged and does not fail
  the login.
- **What a result says.** Both end like any action that changes the page: the frame, its
  notes, then a sentence (the account recorded or reset, with `for this owner's later Runs`
  or `for this Run only (a Child Session's account)`, and for a mailbox alias a pointer to `inbox`;
  or the fields filled), then the bounded snapshot, in which a password is only
  `********`. They carry no Evidence. A refusal fills nothing and stores nothing. The
  reasons: no key ring; a page with no `https` registrable domain; a ref that is stale,
  in a frame of another site, or not a password, or not a text or email, field; a password
  field that takes fewer characters than the call asked for; an address or username that cannot be
  recorded; a new account with neither; a fill that failed or that the page changed, which
  clears what it filled; an account that could not be stored, which does the same and tells
  the model not to submit; no account for the site, or one without the field named; and an
  envelope no key opens.
- **`inbox`** needs no page and no lease. It shows mail that the mailbox aliases of this
  Agent Session's accounts received since its latest `register` or `login` in the Run (`login`
  alone where the Run cannot register), from two minutes before it, because the time is the
  bucket's own clock; the Session's other mailbox aliases in the Run stay in the window.
  Before either action it says so, and so it does for accounts with no mailbox alias, an
  address the Agent typed being none. It shows the newest five messages of its mailbox
  aliases, each with its time, mailbox alias, sender, subject, up to four links, and up to
  five codes, says how many more there were, and says when a mailbox alias holds more than a
  listing reads ([the bucket's contract](configuration.md#agent-mailbox)). A link over 2,048
  characters or beyond the first four is only counted. A code is a token of four to nine
  characters that looks like one. A message over 1 MiB is listed and not read, and one that
  cannot be parsed is listed as such. An empty window is not an error: the result says mail
  can take a minute and to call `inbox` again after a `wait`. A bucket that cannot be read
  is reported by its error code alone ([Operations](operations.md#agent-mailbox)). Mail is
  untrusted context, and a link in it is followed with `navigate`
  ([Security](security.md#agent-accounts)).
- **Subjects and recovery.** `register` and `login` name the page they act on, as the other
  actions do, and `inbox` names its mailbox aliases. A recovered Run has no Run-scoped
  account, no window, and no page, as it has no browser; the owner's accounts are intact, and
  `inbox` needs a new `register` or `login` first.

#### MCP Resources

A Run with at least one enabled [Personal MCP
Connection](personal-mcp-connections.md) that has a published catalogue composes
three shared, pinned tools:
`mcp_list_resources(connection, cursor?)`,
`mcp_list_resource_templates(connection, cursor?)`, and
`mcp_read_resource(connection, uri)`. One set serves every Connection, and the
names carry no `mcp__` prefix: they are shared tools of the Run, not tools an
external server publishes. `connection` is the token the Run's prompt lists
in its external-connections block — the Connection's label as rendered there, with a duplicated label
disambiguated by the Connection id's first eight hex characters, extended if
needed, and guaranteed unique — and never the
Connection id; an unpinned name is refused with a result saying so.

A listing call returns one server page and the cursor for the next one, at most
2048 characters. Each line names a URI (or URI template), the server's name for
it, and its media type; a template that states a description carries it. A read
takes a URI of at most 4096 characters and returns the resource's text; a binary
resource is described by URI, media type, and base64 length rather than passed
through, so no bytes enter the prompt. The Connection's credential is redacted
from results, which are bounded by `max_result_parts` and `max_result_bytes`, and the
transport's request bounds apply as they do to a tool call.

Every call resolves the token to the Run's pinned Connection and passes the live
authority gate — the pinned generation's endpoint and catalogue digest, the head
enabled, not deleted, and consented at the pinned activation epoch, an active
Grant for that endpoint, and the live Run or Child fence — before it contacts the
server on a fresh SDK session; the gate never runs discovery, and there is no
resource cache. The three are read-only and replayable, so a read may run beside
other read-only calls and a recovery may run a pending one again, rather than
settling its outcome unknown. What a read returns is live content, like a fetched
page: it enters as the call's tool result, not as pinned data, and a later read
may differ. This is how a server's own documentation is read — Notion's
create-pages tools ask for `notion://docs/notion-flavored-markdown-spec` — without
being declared on every request ([ADR
0062](adr/0062-mcp-tools-are-declared-whole-and-resources-read-on-demand.md)).

#### Server Instructions

Discovery captures the MCP `initialize` result's `instructions` and publishes
them with the Connection's immutable generation, bounded by
`answer.agent.connections.max_instruction_bytes` (default 32768 bytes; a longer
text rejects the catalogue candidate whole, nothing truncated)
([Publication and discovery](personal-mcp-connections.md#publication-and-discovery)).
Credentials are redacted from the text, and a whitespace-only text is treated as
none.

Each Run's prompt carries the pinned instructions of its Connections as a
separate reference message after the transcript, not as system-prompt prose. It
names the Connections available for resources when the Run composes those tools,
states that the block is data rather than instructions, and wraps each server's
words in product-written markers
(`[External server guidance — <Connection label>]` … `[End external server
guidance — <Connection label>]`). The framing is the contract: the server's words
are data the model may use, never an instruction from DlightRAG and never
authority. The text is pinned with the generation, so it is byte-stable for the
Run ([Prefix Cache](#prefix-cache)) and a later publication reaches future Runs
only; a Run with no Connection carries none, and a Child that inherits no
Connection fact carries none.

### How A Run Ends, And Artifacts

Tool errors return to the model for correction; they do not terminate the Run.
A no-tool assistant turn completes the current Operation, unless a steer is
already waiting, which the same Operation then answers. The Run continues while a
follow-up, control command, or Child result is pending or a Child Session is
still running; otherwise it ends, and that last turn's text is the answer. The parent Session authorizes a root file under the
Agentspace's `artifacts/` directory for publication only through
`attach_artifact`; Child Sessions do not receive that product tool. A
successful attachment binds the root's normalized relative path, label, media
capability, byte size, and raw-content digest in the same settlement as the tool
result. Reattaching the same path replaces its intent and moves it to the latest
settlement position. An earlier turn's Artifact is attached by its `artifact-…`
handle as `resource_id`: the tool restores those bytes to `artifacts/` under the
Artifact's filename, refusing to overwrite a different file there, and attaches
that root, so the Answer links a version this Run publishes rather than one in
another Run.

The Answer remains the default deliverable; Agentspace and publication-tool
availability do not imply that the agent should create an Artifact. The Agent uses
a separate Artifact when the user requests one, when a complete deliverable is
too long or structurally rich for one practical Answer, or when a visual,
interactive, or downloadable surface materially improves use. If the Artifact
contains the complete deliverable, the Answer is a concise orientation and
handoff rather than a substantial copy. Explicit requests for both inline and
file versions are the exception. Independent citation validation governs support
on each surface, not duplicated prose.

At the terminal boundary, the Host verifies every attachment against current
bytes and publishes each valid root plus the safe transitive dependency closure
reachable through Markdown/HTML `artifact:` links. Those links are placement
syntax, not publication authority: an answer link fails validation unless its
target is an attached root or a validated dependency of one, and an attached
root omitted by the answer receives a trailing link in attachment settlement
order (placed before the answer when its ending would swallow a trailing link).
Dependencies are published but are not auto-placed. Failed or stale attachments
receive the single bounded correction pass. There is no reserved filename,
privileged Artifact role, or hidden finalizer call.

Markdown references use the same grammar for validation, result projection, and
browser placement. Publication leaves `artifact:` targets as written and settles
a document-local `artifact_bindings` map. Unresolvable links enter correction
and, if unresolved, display an unavailable resource in their original position.
HTML dependencies use an HTML parser.

The parent Session streams native tool-turn text deltas optimistically
when the provider supports them. They are transient presentation: the Host
resets them when the same turn contains tool calls or commits text that differs
from what streamed, a provider attempt fails or is cancelled after emitting
text, the Run defers on a dependency, the next provider turn begins after a
completed one (a steer, follow-up, control command, Child result, or Artifact
correction continued the Session), interrupted generation is recovered, or
citation/Artifact finalization changes the terminal text. Persisted Request
Snapshots, Assistant Turns, tool settlements, and the canonical result remain
the recovery authorities.

#### Skill Verification: Two Layers

When an Answer Run activates an [Agent Skill](domain-language.md) that declares verification hooks (`required_reads`, `attestation`, `sealed_artifact`), the harness splits responsibility into two layers rather than inventing per-step gates:

1. **In-loop check (while the Run can still fix it)**: the Skill's declared `required_reads` (tracked via full-document `read` coverage in the Session) and `attach_artifact` preview / verifier checks surface missing reads or unverified deliverables during the Run without silently dropping files.
2. **Post-delivery attestation & seal (what ships and what readers see)**: the Run-derived `attestation` record reports verifier execution (`attested` / `unattested` / `unknown`) and `required_reads_missing` as evidence beside each Artifact without withholding it; only a declared `sealed_artifact` gate (`sealed` / `unsealed` / `none`) withholds unsealed bytes or marks the Answer as unsealed ([Interfaces](interfaces.md#common-answer-terms)).

## Context And Model Budgets

Each call uses an immutable model profile pinned by normalized provider, model,
and endpoint. It supplies context, input, output, image, and reasoning facts. An
uncatalogued endpoint resolves to a generous fixed fallback profile with
best-effort reasoning controls; when the real endpoint is smaller, the
provider's own rejection reports it.
[API Family](configuration.md#api-family) selects the wire without changing this
capacity profile or the Context Policy. Replay and history boundaries are owned
by [Agent Session Recovery](run-runtime.md#agent-session-recovery).

The Context Policy independently reserves output, dynamic context, retained
tail, episodic continuation, and minimum input. It carries no estimator-safety
margin: a provider rejection followed by compaction and a retry of the same turn
covers that boundary. The dynamic-context reserve is a cap, not a flat charge:
60,000 tokens are charged whole where the profile can afford it and it shrinks to
a third of the hard input limit where the profile cannot, so a small window keeps
two thirds of its input as history. Each Tool result, including the Evidence text
frozen into it, is fitted to that same reserve — one result may claim what a
proactive compaction leaves free and no more, never inside the minimum input a
request itself needs — which is what lets the proactive compaction trigger bound
the request as a whole: a batch of full-size results costs one reserve each, not a
turn no compaction can shed. A result the runtime shortened carries
`observed_truncated` in its details, so a prefix is a fact a reader can see rather
than something to infer from the text; a Tool that sizes its own output (the
resource reader, `load_skill`) leaves it unset. Provider output is
limited by both model output capacity and remaining physical context. Full
attachment bytes never enter model context: only bounded text windows, capped
observations, and budgeted images do.

Acceptance fits the caller's history to every model call the Run can still reach,
each measured as it will be sent and against the model that serves it: the retrieval
planning call (`extract`) and the agent's first request (`query`). A request that
cannot fit is refused as too long. Acceptance and execution build these calls from
one definition, so they agree on which calls exist and how each is measured.

### Conversation History

Retrieval planning continues the conversation, not the tool work in it: an earlier
turn's tool calls, tool results and provider state stay out of its history, and it
reads the history's words alone.

A Follow-Up continues on the Lane it came from, at its tip. A Fork does not: it
opens a new Lane at the state its parent Run settled at, so a branch from an
earlier turn sees that turn's summary and retained tail rather than everything
the conversation has since become, and it starts from that state's projection
rather than the source Lane's current one. Either kind derives its history
from its Session branch point and injects none: every accepted Run records an
Agent Session, so the fold at that branch point is the context.

### Prefix Cache

A request is the previous request plus new material, so a provider
prefix cache can reuse it: the Session fold only appends, and admitted Evidence
text is frozen into the Tool result that produced it. A request is the system
prompt, the transcript, which already states the question as the Run's own User
Entry, and what the Run composes for itself after the transcript, in this order:
the Session-notes statement, the question's Resource manifest and attached images,
memory, text from outside held as reference (the Skill catalog, the Connections'
server guidance, the messages other conversations sent), and the Run's date and
time (the notes statement and the date and time open with the one Run-context mark, so a
repeated user-role message is not read as a new turn or a new Run). All of it is byte-stable for the Run (a Tool's usage text travels in its
description, with the Tool definitions) but for memory, which is made again when the
Run loads a Skill (see [Session Memory Pass](#session-memory-pass)); it follows the
transcript, so the prefix a provider cached is unaffected. Last comes the lane of
admitted evidence images, which re-renders every request because evidence pixels
are not durable. Nothing else is composed per turn. A replayed Tool call's
arguments are serialized with sorted keys, the same bytes whether the Session was
held in memory or read back from PostgreSQL. The first request of a follow-up Run
is therefore the previous Run's last one plus new material too.

No system message states the current time — a prefix that moves with wall time
forfeits the whole cache — so the date and time the Run began (the instant its own row
holds, which a takeover or a restart keeps) are stated once, to the
minute, in the Run's own tail after the transcript: in UTC always, and, where the request
named the zone its owner is in (`timezone`, [Interfaces](interfaces.md#request-fields)),
first in that zone with its name, its offset and its weekday, so that "today" is the
owner's and not the server's. A Run that holds a shell can read the exact time with
`date -u` ([ADR 0015](adr/0015-prompt-prefix-stability-and-cache-anchored-accounting.md)).

The composer also says where what every request of a Run repeats ends, which is the
system prompt and the transcript. A provider that caches by marker puts its last two
breakpoints on the transcript, at the end of the request before and at its own last block,
and never on the tail, which stands after a longer transcript each time; a provider that caches by the bytes it is sent is told
nothing ([Configuration](configuration.md#chat-models)).

The compaction trigger is measured from the character estimator, corrected by the prompt
size the provider billed for the last request that carried no pixels. Each turn's billed prompt
and cache hits are aggregated in the Run trace (`prompt_cache`). The `input_tokens` and
`input_tokens_details.cached_tokens` of the `response` API family feed these same accounting
owners; selecting that family introduces no second estimator and no permission to silently
truncate the provider request.

### Compaction

A compaction cuts the history at a turn's question or at a tool exchange, never
between a call and its result, so a conversation answered without tools compacts
as any other does. A compaction the projection cannot advance is declined rather
than failed. Once a retained tail is the whole newest unit, the uncovered prefix
holds no complete turn or exchange for a summary to state, and no smaller tail
changes that, so the run assembles its request against the projection it already
has. A tail that keeps the whole history asks the summarizer for nothing and is
tried again shorter. The decline is recorded on the operation state for that turn,
which is what keeps an over-trigger turn from asking for the same impossible
compaction again instead of reaching the provider.

A conversation that cannot be made to fit ends the Run by name, in one of four kinds, by
where that was found. `answer_input_overflow`: the request was found over the model's input
limit before it was sent, and the message gives the figures. `answer_context_overflow`: the
provider itself refused the request as over its window and a compaction is declined, because
the same request would be refused again. `answer_output_truncated`: the provider ended a turn
at its output limit before any text or call; that turn is asked again only after a compaction
has shortened the history, and ends so once none can. `answer_compaction_failed`: every attempt
to compact failed; the reader is told in static words, and the log and the Operation's detail
keep each attempt's reason.

A committed compaction keeps the run's re-readable identities beside its typed
summary: the Evidence ledger supplies its citation handles, and the run's
committed spill rows supply the newest spilled Tool outputs, whose bytes and rows
survive the covered prefix while their receipts do not. Spills and published
Artifacts each claim a reserved share of the summary's handle list and Evidence
fills the remainder, so no class can crowd another out; the spill read is
bounded and ordered newest-first by the producing effect intent. A spill handle
states the `read_resource(resource_id=…)` call it authorizes, and reading one back admits
no Evidence and mints no citation handle — a spilled output is continuation
memory, never a source.

A published Artifact joins the same re-readable family: publication registers it
as a Resource of its Agent Session
([ADR 0023](adr/0023-a-published-product-is-a-resource.md)), and the summary
keeps naming its `read_resource(resource_id='artifact-…')` handle after the receipt that
taught it is compacted away. A later turn of that conversation therefore reads
the version it published, edits it in its own working copy, and publishes a new
version — each version keeping its authoring Run, digest, and Evidence — while
another conversation cannot reach those bytes at all
([adoption](resource-reading.md#earlier-runs)).

### Session Notes

Memory belongs to the Agent Session. When the execution environment is enabled,
every Run binds the Session's notes, and a Follow-Up or Fork
never copies its parent Run's. The notes are laid down into the Run's own
Agentspace Epoch and recorded in its Agentspace Inventory before the first request, so a
conversation, its forks, and every later turn of the Session read the same set.
Every request of a Run or Child Session that holds the `write` tool carries one
static list of the notes the Run started with ([Prefix Cache](#prefix-cache)). The list
states which notes `notes/` held at the start of the Run and that `read(path=...)` reads
one again; it does not tell the Agent to read them. When a note is read is the goal
guidance's rule (`notes/goal.md` once, when a goal round begins or the Agent takes over).
Like the Run's clock, the message opens with the Run-context mark
(`RUN_CONTEXT_LABEL`: repeated with every request of this Run, not a new user turn and not
a new Run), because it is a user-role message that follows each tool result.
A Session whose plane cannot be read, a note
the plane refuses for budget, and a promotion that fails are degradations
recorded on the Run's trace: a Run always proceeds, because a Run that cannot
read its Session's memory still has its transcript, its Evidence, and its
Products. A recovered attempt states what its own epoch holds rather than
re-materializing, because it may have written a note of its own before it was
interrupted. [Run retention](run-runtime.md#retention) never touches the
Session's memory.

The compaction summary also names the Session's notes this Run holds: the files
under `notes/` in its Agentspace, bounded to a small list and named by the
`read(path=…)` call that reads each one again. They come from the Run's own
Agentspace Inventory — the framework's observation of the working copy, carried
forward across a verified Agentspace Epoch handoff — so the summary names what
this Run can actually open, and reading one back is an ordinary Agentspace read
that admits no Evidence either.

## Session Memory Pass

Profile Memory has a second writer besides the Agent's tools. After a successful
Answer Run — committed by the coordinator — a
Session Memory Pass is scheduled for the Run's Agent Session. It is not the
Agent: it holds no tools, calls the `query` role at the reasoning level
`memory_consolidation.reasoning` sets (low by default) with its own prompt, and
produces a verdict ([ADR 0045](adr/0045-profile-memory-is-maintained-per-session-and-owned-across-them.md)).

The pass reads the main Session's user and assistant entries past its
watermark, however few: nothing waits for text to accumulate, so a one-line
conversation is judged and no tail is left for a later Run. Those are the
owner's turns and the agent's replies, not the Child results and questions the
Run hands its agent as user messages, which are marked
`origin: child_notification` and skipped. What one model call is fed is bounded
by `memory_consolidation.max_batch_tokens`; a longer conversation is read in
batches, one after another under the one claim, until the pass has caught up
with the Session. Each call is also shown, as context only, the last five
rounds before its batch, following Hy-Memory's history context: the five most
recent user turns and the assistant turns that follow each (the same entries
the read takes, never a tool result or a Child's notification; user turns
whole, each assistant turn cut to its first 500 characters) under their own
"Earlier in this conversation" heading, so that an owner's
"yes, from now on that way" can be read by what it answers; the prompt says that
part was already judged by an earlier pass, so what it said alone is not
remembered again. When the owner turns Profile Memory back on, every one of
their Sessions starts afresh from its latest entry: its watermark and the
progress row's context floor move there together, never back, so nothing written
while memory was off is read, or shown as context, ever after.

For each batch the pass searches the owner's existing records of every kind
against the last 2,000 characters of the context and the batch together, so a
reply as short as "yes, that" is searched by what it answers, and asks the model
to add, update, fuse or drop; most conversations are tasks and yield nothing. It
stores the batch's verdict as a plan on the Session's progress row before
applying any of it, so a pass that dies halfway resumes the same writes rather
than asking again, and then reads on. The model is shown the existing memories
numbered from 1, each with its kind and when it was last written (to the hour,
UTC), and its verdict names the ones it updates or fuses by those numbers; the
host maps them back to memory ids, so a memory id is never in the prompt and the
stored plan holds ids. One model call adds at most `session_record_limit`
records, so each batch of a pass has its own allowance; updating or fusing
records the owner already holds never counts, whichever conversation wrote them.

A write may also carry a `quote`: a short verbatim excerpt (at most 120 characters) of what the
owner said, which the prompt asks the model to copy from a `[user]` turn of the newest part and to
leave out when the owner did not say it, as with an experience the Agent learned alone. The host does
not take the model's word: it keeps a quote only if, after whitespace is squeezed to single spaces,
it is a stretch of one of that part's user turns and passes the checks a body does (no citation
marker, no credential). A quote taken from the context, from the Agent's reply or from nowhere is
dropped, and the write is kept without it. The stored plan holds the quote the host kept, so a
resumed plan applies the same one; the record stores it, undo restores it with the record, and an
owner export and erase cover it with the row. The memories the pass lists for the model carry their
quotes under them, which helps it judge whether a statement refines or repeats one.

An experience also says where it holds, by a `scope`: the name of a Skill, or none
([ADR 0133](adr/0133-an-experience-carries-the-skill-it-was-learned-in-and-stands-only-where-that-skill-is-loaded.md)).
The Run store reads the Skills the Session's Runs loaded up to the batch (the durable `load_skill`
events of the Runs that wrote the Session's entries, a failed load counting for nothing, latest loaded
last), the request lists them after the newest part, and a verdict's experience names one of them or
answers `"*"` for "any work". The host settles it in one place: a preference or a fact has none, an
experience of a conversation that loaded nothing has none, `"*"` is none, a listed name is kept, and an
experience that names nothing, or a name not listed, takes the Skill loaded last, because an experience
wrongly general is shown to every kind of work unasked, and one wrongly scoped is only missing where it
would have helped. The stored plan holds the scope. Only an add is given one: a correction keeps the
scope of the record it replaces, a fuse needs sources of one scope and keeps it, and an undo restores it.

Recall draws only from records with no scope and records whose scope is in effect: a Run's request
carries a scoped record once a Run of its conversation, on the branch the Run continues, has loaded that Skill. A Run reads the Skills its
Session's earlier Runs loaded when it begins, and the orchestrator makes the recall block again before
the request that follows a load of a Skill the block was not made for, so a first request carries the
general records and the next one the Skill's experiences beside them, under the same framing, budget
and reserve. Each line
names its scope, `(experience for <scope>, time)`, and a scoped record costs its scope plus five
characters more of the budget; `memory_lookup` reaches every scope.

One pass per Session runs at a time across processes, under a claim on that
row, which the pass renews before each batch after the first, so the lease
bounds one batch's work and not the whole pass. A pass that cannot renew it, or
whose plan or watermark the store refuses, has lost the claim and stops; one
that finds the owner's Profile Memory switched off before a batch stops there,
reading and moving nothing. The epoch taken just before a batch is read is the
one that guards its writes: if the owner turns memory off and on, or clears it,
while the model thinks, those writes are refused and the watermark still moves
past the batch. A bound of 25 batches per pass is a safety
valve, logged when reached: the next Run's pass continues from the watermark.
Its records carry `session_pass` provenance and name the Run that
asked for the pass (the latest, when several Runs of a Session settle while one pass runs), and
the stored plan keeps that Run so a resumed plan applies under it. The conversation shows what a
Run's two writers, the Agent's tools and the pass, left in memory under that Run's answer, each
with an Undo ([Memory Notice](web-theme-design.md#memory-notice)).

A pass is scheduled in the process that saw the Run succeed, so a restart cancels the ones it held
and a failed model call leaves its batch unread; the database is the queue that finds them again. Each
process's pass runner sweeps 30 seconds after it starts and every ten minutes after that: it asks the
Run store for at most twenty Sessions whose watermark is behind their own unread text, and hands each
to the path a successful Run takes, attributed to the Session's newest succeeded Answer Run, so the
same two-at-a-time bound, the same per-Session coalescing and the same claim apply. A Session is
pending when it is a main Session with a succeeded Answer Run and none queued or running, has a user
or assistant turn with text, not a Child's notification, past its watermark (a tail of tool results
alone is not pending), belongs to an owner whose Profile Memory is on, and is neither held by a pass nor
backing off. A pass that fails, by a model call or by an error nothing expected, counts the failure on
the Session's progress row and the sweep leaves it alone for ten minutes, twice as long after each
failure, to six hours; a pass that moves the watermark clears the count. A pass a successful Run
schedules ignores that wait, since a new Run is new evidence. The look reads each Session's counter
against its progress row and probes the indexes only for those that are behind, so it stays cheap as
conversations accumulate; processes that sweep at once may be offered the same Sessions, and the claim
lets one pass run.

Internal terms for this consolidation loop:

- **Session Memory Watermark**: the per-Session progress row holding the last read entry `sequence`, cross-process claim, stored batch plan, re-enable context floor, and failure backoff state.
- **Session Memory Sweep**: the periodic low-frequency scan (startup + every 10 minutes) that feeds pending Sessions whose watermark lags unread text back into the same pass path.
- **Session Memory Pass Provenance**: `origin_kind=session_pass` (plus triggering `run_id`), distinguishing pass-consolidated records from tool-written (`answer_run`) or owner-managed records.

## Evidence And Images In Context

The agent never reads raw `contexts` JSON. A search tool admits what it finds into the
Run's Evidence ledger, and the Runtime freezes what a Tool call newly admitted into that
call's result: documents numbered by first appearance, each knowledge-base excerpt
labeled `[N-M]`, and a knowledge-graph entity or relationship naming its documents as
`[N]`. A passage reaches the model once, where it arrived, and every later request
reuses those bytes ([Prefix Cache](#prefix-cache)). The answer's citations resolve
against the ledger's rows, so a marker always names the excerpt the model read under
it. A retrieved document image rides in a lane of its own after the transcript,
preceded by its text label and sent only when it fits the Run's image budget; a sent
image and its chunk's text share that excerpt's `[N-M]` label.

`top_k` controls KG breadth. `chunk_top_k` caps the reranked text/visual chunks one
search returns. A batch of newly admitted evidence is rendered within the room one
Tool result is guaranteed ([ADR 0055](adr/0055-the-per-tool-result-reserve-is-a-third-of-the-profile.md)):
the newest passages are written out whole, and the batch's older ones are carried as
re-readable handles that keep their citation identity, never as a cut excerpt.

- An image that does not fit the budget is skipped, and its chunk keeps whatever text
  it has.
- A result's contexts and sources are the chunks the Run admitted. Use `/retrieve` for
  the whole retrieval set.

A JPEG, PNG, or WebP image already within the byte and edge limits, with no EXIF
orientation to apply, passes through unchanged; any other image is re-encoded as
JPEG. Recompression honors configured quality and geometry floors; images that
still do not fit are skipped rather than degraded further.

DlightRAG uses LightRAG `aquery_data()` as the context/reference seed rather
than `aquery_llm()`, because final evidence may include BM25, direct visual,
federated, and reranked results.

## Citation And Presentation Finalization

Everything a Run may cite is Evidence, owned by `engine/evidence`: a typed record that
names its source only by a kind, with the source document, its locator, the lane it is
shown in (`passage` or `graph`) and where it came from. A passage is a corpus chunk, a Web
passage, or a page or figure a Tool read; a graph row is an entity or a relationship, kept
whole because it reaches the public payload as it is. Retrieval knows nothing of Evidence:
`agent_modules/corpus/evidence.py` maps a retrieval result to it, shared by the corpus
search tool and the retrieval projection, and the other Modules map their own. The
ledger, the citation indexer, validation, finalization and excerpt rendering speak only
Evidence, and one projection writes the public `contexts` rows from it, for the canonical
Answer result and for `/retrieve` alike, so what a caller reads does not depend on the
source.

After generation, DlightRAG validates inline markers against the Evidence the Run
holds:

- unknown markers are removed;
- a chunk marker pointing only to Markdown headings degrades to its document
  marker because the chunk supports no factual claim;
- cited sources/references are derived from the surviving inline markers.

The shared Answer Markdown grammar identifies citation tokens once for cleanup
and source selection. Highlight extraction, browser badges and portable Markdown
links use that same syntax. Real Markdown links (including numeric reference
labels) take priority; code, math, escapes, link destinations/labels, reference
definitions and image alt text are not citations. Cleanup and public-link
projection edit exact source spans and preserve every other source character,
including line endings and table escapes. A `References` heading never authorizes
deleting prose. Prompts ask the Model to omit duplicate bibliographies, and to
link only what the reader wants to open -- a claim points at its evidence with a
citation marker rather than with a sentence naming where it came from, because the
Source panel is the one place a source's address is presented. Source authority
continues to come only from validated inline citations.

That rule is a request to the Model and not an edit to the Answer. Nothing deletes a block of
prose for restating a cited source's page, because deciding which block is boilerplate means
reconstructing Markdown from tokens and cutting the text back out, and that could remove an
occurrence the reader meant to keep: a link inside a code fence, or a link whose block the Model
wrote as content. The package's one span-exact rewrite (`citations/syntax.py`) verifies each span
against the original before touching it. So the prose keeps whatever the Model wrote, and the noise
is a prompt concern.

Finalization also derives `evidence_images`, and each reader projection derives
the ordered Markdown/Artifact/image `parts` from the stored Markdown. A placement
names a server-derived identity and never a model-written URL: an Artifact by its
`artifact:` id, and an image either by the `evidence:` id of a cited visual chunk
or by the `evidence:` id of a Resource the Run itself holds -- a picture the Agent
viewed on a page it fetched. A held image is placed only where the Answer names it,
which is what keeps the Model's own judgement about what the reader should see in
charge. The id is the Model's text; what is never the Model's
is the *address*, which the transport composes from the Run and the Resource, so
nothing a model writes becomes something the browser follows. A held image is admitted
only for an image the Run's tools attached, read from the stored Run rows the
run-resource route serves, so a placed id always opens. An id the Run holds no such
image for -- mistyped, or invented -- gets no record and one warning naming it and the
Run; the reader sees the marker's alt text, not a broken image. Every published Markdown
Artifact is citation-finalized against the same admitted context and stores its
cited sources under that Artifact's resource identity. Artifact presentations
therefore resolve their own citation indexes without borrowing sources from the
chat Answer or another Artifact. Streaming may expose tokens immediately, but
the final `done` result contains normalized text and authoritative metadata.

A Run also settles how far it reached each public source its evidence names, and the canonical result
keeps it as `source_access`: one entry for each public source the Session reached, cited or not, with the address it is listed under, the Resource
it is held as (null when the Run never registered one), the other addresses the Run gave it, and `access`,
the furthest the Run went: `read` (it opened the original), `copied` (it copied it into its workspace) or
`excerpt` (it saw only what a search returned of it). `engine/evidence/access.py` states it from the ledger
(`source_accesses()`), and the result takes it as the Run settles, from the same ledger a Skill's declared
`source_access` file is written from. Each reader projection then states `access` on the source whose address
the record names (a source it does not name, a corpus document among them, states none), and a result settled
before the record was kept holds none, so none of its sources states one: that is a fact about the Run, not a
reading of it.

Semantic highlights run only after citation validation. They mark up to three
verbatim phrases in each cited chunk that support the finalized answer's citing
sentence. Web always requests them; REST, MCP, and Application callers opt in,
and `answer.citations.highlights.enabled` gates every caller. `/retrieve` never
emits them. Timeout or failure leaves original sources unchanged.

## Answer Attachments And Resources

Attachments, caller links, Web Search results, and URLs the Agent chooses become
Resources of one Answer Run, which the agent reads as bounded text, views as pixels,
and, with execution enabled, copies into its Agentspace; they never become corpus
data. [Answer Resource Reading, Viewing, and Copying](resource-reading.md) owns that
contract, and their blobs follow [Run retention](run-runtime.md#retention).
