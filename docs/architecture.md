# Architecture

This document owns DlightRAG's code layering and runtime boundaries: which code may
import which, what a Run is made of, the LightRAG/DlightRAG responsibility split,
browser ownership, and the deployment topology. The [README](../README.md#architecture)
shows the system and its neighbours. See [Domain Language](domain-language.md) for
terms, [Interfaces](interfaces.md) for contracts, [Security](security.md) for trust
boundaries, and [Retrieval and Answer](retrieval-answer.md) for how a query becomes a
context or an answer.

## Layers

![DlightRAG code layers: inbound HTTP and MCP adapters and the in-process
create_application facade, the Application use cases with Answer, the agent
harness at the centre with the Agent Modules plugged into its Module contract, the
Engine libraries, the outbound adapters, and the separately distributed packages,
all constructed and wired by the composition root](diagrams/architecture.svg)

Arrows are imports the [import contracts](#import-contracts) allow. The zones run
Adapters, Application, Modules, Engine, in one direction
([ADR 0001](adr/0001-application-engine-adapters-architecture.md)).
Inbound HTTP and MCP adapters, and a trusted embedding caller entering the public
`create_application` facade, call Application use cases. `create_application` enters
the private composition root, which constructs one `Application`, builds the registry of
Modules, injects the concrete adapters and operation executors, wires the separately
distributed packages, and leaves the runtime path. Outbound adapters implement narrow
ports owned by Application, a Module or Engine, so a call through a port never imports
its concrete adapter. HTTP and MCP lifespans bind one started instance; importing a
transport or tool module never composes a fallback service.

**Application** owns the product's use cases and what they share: Access (identity and
the access rules), Runtime Policies (the settings an administrator changes while the
deployment runs), Answer, Retrieval, Corpus Administration and Corpus Mutation, Run
Service (the lifecycle every Run shares), the owner's Web conversations, Schedules,
Notices, Profile Memory, Personal Connections, Agent Accounts and Privacy settings, the
live browser, and Models (Model Connections, Bindings and the catalogue); and the
configuration, lifecycle, health and service projections around them. Answer, Retrieval
and Corpus Mutation services accept top-level work through the Run runtime, which owns
lifecycle, fencing, events, capacity, and dispatch for every lane
([Run runtime](run-runtime.md)). The agent's own corpus search calls the raw Retrieval
Stage directly rather than creating a nested Run. Workspace authorization resolves at
the Access boundary before Engine RAG runs.

**Engine** is the agent harness and the libraries it is built on. The harness,
`engine/agent`, is one owner in two parts: the Kernel (Session, Plan, tools, Skills,
environment, Inquiry), which stays product-neutral and imports nothing of the Run layer, and the
Run layer (`engine/agent/run`), which is what a Run is made of and how it runs
([below](#what-a-run-is-made-of)). The libraries are Runtime, AI, RAG, Evidence,
Markdown, Web sources, and Documents (the conversion of PDF, Office, HTML, and CSV
files to text and images). AI depends on nothing; RAG, Web sources, and Documents on AI;
Evidence, the typed record of what sources returned, on the Markdown grammar and on AI's
logging and token helpers; the Markdown grammar on nothing; Runtime on nothing above the
neutral leaves, its Session store a Protocol the kernel's repository satisfies. The
harness depends on AI, Runtime, Evidence, Web sources, and Documents, on the Markdown
grammar only through Evidence, and on no RAG, Module, Application, or adapter code.
Engine RAG alone owns the LightRAG dependency.

The **Modules** (`agent_modules/`) are the capabilities a Run may hold. They plug into
the harness's Module contract and depend on Engine and the Memory package; they import
neither Application nor each other, and of them only the corpus Module imports RAG.
Application, with Answer among its use cases, depends on Engine and the Modules, RAG
included through Retrieval and Corpus Administration.

### Import contracts

Application imports no adapter and never composes; no Engine module imports
Application, a Module or a transport; a Module imports Engine, never Application, an
adapter or another Module; RAG owns the LightRAG dependency, never imports PostgreSQL
code, and of the Modules only the corpus Module imports it; Runtime imports neither the
harness, RAG, nor storage. Import contracts in `pyproject.toml` enforce these
directions in source, and the `forbidden` ones in built wheels too (the contract that
the Modules import none of one another is of type `independence`, which the wheel gate
does not read, so it is checked in source only):

```bash
uv run lint-imports
```

Playwright is a runtime dependency with one importer: `adapters/agent_browser`
(contract `playwright-adapter-only`). Its version is pinned in lockstep with the pool
image ([Operations](operations.md#agent-browser-pool)), because client and server
must agree on the protocol.

PDFium has one importer too, `engine/documents/pdf` (contract `pdfium-behind-one-lock`),
which holds the process's lock on it: two threads in it at once, even on different
files, end the process or leave every later PDF unreadable in it.

### Distributions

The UV workspace contains the root DlightRAG wheel and the independently
installable `dlightrag-memory`, `dlightrag-observability`, and host-side
`dlightrag-mineru` distributions. The first two are runtime dependencies; the
MinerU manager is a development tool for a host and never ships in the image
([ADR 0008](adr/0008-lightrag-owned-corpus-storage-composition.md)).

`dlightrag-memory` owns its PostgreSQL schema, retrieval, operation
journal, and stdio MCP server, and imports no DlightRAG, AI, Agent, or RAG
module. It also owns the host-neutral half of the Session Memory Pass
([ADR 0045](adr/0045-profile-memory-is-maintained-per-session-and-owned-across-them.md)):
prompts, eligibility rules, the verdict and the plan it becomes, never a model
call. DlightRAG supplies owner identity, the capability gate, the trigger, the
transcript, the model and the rendering of recall; Memory records are
low-authority, non-citable context. `DlightragConfig` mirrors ownership through
frozen sections: AI owns model settings, RAG corpus settings, and root modules
product settings.

## What a Run is made of

A Run is one durable record, and the Run runtime owns its lifecycle
([Run runtime](run-runtime.md)). An Answer Run is executed by Answer's executor, which
composes the harness's parts with the Modules the Run holds. There is one kind of
Answer Run, the agent, and its caller's only choice about how it runs is its effort.

![One Run of the agent: accept, claim, the loop of assembling a request, calling the
model, running its tools and settling the results, then finish and what follows, with what
a call reaches and the state each step commits to PostgreSQL](diagrams/agent-run.svg)

That is one Answer Run's course, every step committed before the next begins, so another
worker can take over where the last one stopped.

### The harness, the Modules and Answer

The agent harness owns the Run, the Modules are what a Run may hold, and Answer is the
product's use of both
([ADR 0001](adr/0001-application-engine-adapters-architecture.md)).
Where each part is:

| Part | Owns |
|---|---|
| `engine/agent` (`session`, `tools`, `skills*`, `environment`, `context`, `inquiry.py`) | the Kernel: the Session, the Plan, the tools, Skills and the environment; it imports nothing of `engine/agent/run`, the Run runtime or Evidence. An Inquiry drives the same Session runtime for one question with no Run around it ([ADR 0135](adr/0135-a-question-asked-outside-a-run-goes-through-an-inquiry-on-the-kernels-own-loop.md)) |
| `engine/agent/run/contract.py`, `composer.py`, `wrappers.py`, `bindings.py` | the Agent Module contract, the composer that admits, composes and binds Modules, and the connection binding |
| `engine/agent/run/execution`, `engine/agent/run/lanes.py` | the executor's parts: reading back what a Run's records hold, claiming its Agentspace, closing what it held, driving an Agent Operation, and the Lane, Session boundary and Fork Point |
| `engine/agent/run/orchestrator.py`, `effects.py`, `children` | the orchestrator that composes a Run's tools, the effects host, and Child Sessions |
| `engine/agent/run/resources`, `agent_browser`, `agentspace.py`, `history.py`, `compaction.py` | the substrate: Resources, the browsing ports and leases, the Agentspace, history and compaction |
| `agent_modules/<name>` | one Module per capability: `module.py`, `tools.py` where the capability has tools of its own (Environment, Skills and Child Sessions have none: their tools are the kernel's and the harness's), and what the capability owns (publication in `artifacts`, the map from a retrieval result to Evidence in `corpus`, the goal service in `goals`) |
| `engine/evidence`, `engine/web_sources` | Evidence with citation, source and media rendering; the Web search and extraction providers, which the Web Search Module and callers with no Run both use |
| `engine/documents` | the conversion of an admitted PDF, Office, HTML or CSV file to text and its images, which the Resource Registry, Answer's admission and code with no Run all use; the registry turns its errors into its own |
| `application/answer/execution/acceptance.py`, `input.py` | what the door pins (the Plan the Run is accepted with and the history it keeps) and the prepared input a Run executes |
| `application/answer/execution/executor.py` | one attempt of one Run, in order: pin the bindings, read the Session, assemble, restore, open the Lane, claim the Agentspace, run the driver inside the `generate-answer` span, finish; and how each way an attempt can end becomes an outcome |
| `application/answer/execution/assembly.py`, `driver.py` | assembling a Run from its pins, `RunContext` (what a Run hands its driver), and `AgentRunDriver`, which takes the Run's request to its answer on the shared Agent runtime |
| `application/answer/execution/finish.py` | from the answer text to the stored result: the publication plan, the products and the call into finalization |
| `application/answer/context.py`, `application/answer/prompts` | the request context assembler, and the identity, stance and agent prompts |
| `application/answer/service` | the five Answer services `Application.answers` holds, built together by `build_answers`: `runs` (accept a Run, continue it, follow it to its result), `artifacts` (Published Artifacts and a Run's resources), `control` (steer a Run and its Child Sessions), `observation` (the roster, transcripts, overview and searches) and `feedback`; `contracts.py` holds their requests, receipts, errors and ports |
| `application/answer/views`, `application/answer/continuation` | what a reader sees of a Run (timeline, overview, Child roster, Published Artifacts) and what follows a settled Run (goal rounds, goal notices, queued turns) |
| `application/answer/records`, `application/answer/resources` | the durable records Answer owns (the accepted input envelope, the routing record, source snapshots), and Run resources: admission, the image and link conversions, and the resolver that builds a Run's registry |

Answer is product policy: the door, the executor that composes the harness's parts, the
request context and prompts, finishing, the public results, and the service that accepts
a Run and reads it back. It is one package, `application/answer`. It imports Engine and
the Modules, and no Application package that imports it back. Nothing in Answer imports
the executor, which assembles a Run out of the modules below it (import contract
`answer-executor-is-the-top`).

### Agent Modules

A capability a Run may hold joins it as an **Agent Module**: corpus search, Web Search,
Resources, the Agent Browser with its accounts and mailbox, the rooted file and `bash`
tools, the owner's Personal MCP Connections, the owner's other conversations, Artifacts,
Child Sessions, Profile Memory, Goals, Schedules and Skills. Each is one package under
`agent_modules/`, with its Module in `module.py` and, where it has tools of its own, its
tools in `tools.py`, behind the contract in the harness
(`engine/agent/run/contract.py`). The registry is one ordered tuple that the composition
root builds, and the order of the tools a Run is offered is the order of the registry. A
Module has up to four parts:

- *admission*, asynchronous, decides at the door whether the Run holds the Module and
  returns what the Run is pinned to, under the keys the prepared input already used;
- *declaration*, pure, gives the Module's tools, with their traits, and the prompt
  sections it adds, each shown only when the final tool set holds one of its tools;
- *execution* binds a declaration to the Run's services; it is pure and repeatable,
  because a Run's tools are prepared more than once (the pin probe, validation, every
  Child spawn), and it acquires nothing;
- a *process part*, only where a capability must leave shared code: the sandbox layers it
  mounts and what it stops and closes with the process.

A Module may also close what its Run did with it once the Run ends, in the reverse of
registry order, after the registry and the browser and before the sandbox. A Run whose
pin names a capability this process no longer has holds an unavailable stand-in
(Schedules) or is refused as incompatible (Profile Memory, Connections).

The harness's own *substrate* is no Module: the Resource registry and Web chains, the
Agentspace and execution environment, spill and output stages, the access scheduler, the
Evidence ledger, the delivery ledger, and the trace. A Run holds it through its
orchestrator, and a Module reads it through the services its `bind` is handed. Child
Sessions, compaction, steering and the Tool batch are how a Run runs, so the harness
keeps them.

A Module is in-process composition inside one image, not a plugin platform: no entry-point
discovery, no version negotiation, no isolation between Modules, no hot loading, no
dependency solver. A deployment's own Modules take their place in the registry in the
composition root and nowhere else.

## Flows

### LightRAG versus DlightRAG

| LightRAG owns | DlightRAG adds |
|---|---|
| Parser routing and staged ingest | Source staging and metadata governance |
| Document chunks and status | Durable Corpus Mutation, Retrieval, and Answer Runs |
| Vector store and knowledge graph | PostgreSQL BM25 and RRF fusion |
| `mix` retrieval | Filtered/federated retrieval and direct visual alignment |
| Multimodal chunk analysis | Answer orchestration, resources, citations, and artifacts |
| Core RAG data model | REST, MCP, Web, and Application interfaces |

DlightRAG does not reimplement parser sidecars, document status, KG extraction,
or LightRAG `mix` retrieval.

### Ingestion

```text
source
  -> DlightRAG staging + metadata normalization; publish readiness=false
  -> LightRAG parser routing (MinerU or Docling wildcard; native fallback)
  -> LightRAG staged ingest (chunks, KG, vectors, document status)
  -> required DlightRAG maintenance (fused visual vector, BM25 language, metadata/source)
  -> publish readiness=true
```

The last two steps run for each document as soon as LightRAG has settled it,
while the rest of its batch is still in the pipeline.

Both parser adapters converge on LightRAG's shared intermediate representation.
Tables and equations remain structured text. Successful visual chunks keep one
LightRAG chunk identity: when the embedding provider supports fused text+image
input, DlightRAG replaces that chunk's vector with one fused vector combining
its VLM description and image. Text-only configurations retain LightRAG's
semantic text vector. When visual fusion is enabled and applicable, its failure
fails finalization rather than publishing a partially prepared document.
Parser policy applies only to durable workspace ingestion; Answer attachments
never invoke MinerU or Docling.

### Retrieval And Answer

```text
query
  -> planning and optional metadata filter inference
  -> finalized-only LightRAG chunks + direct visual retrieval + PostgreSQL BM25
  -> RRF fusion, provenance hydration, and final rerank
  -> contexts for the caller, or evidence for the agent's citations
```

A top-level `/retrieve` request is accepted as a durable owner-scoped Run: the raw
pipeline above, knowledge base only, with nothing between it and the caller. `/answer`
accepts a durable Answer Run, which drives the product-neutral `AgentSessionRuntime` on
one Lane with a closed run-local tool registry, the tools of the Modules the Run holds
([What a Run holds](retrieval-answer.md#what-a-run-holds)). The agent's corpus search is
that same pipeline as an internal stage of the Run. `RetrievalPlanner` is internal to
retrieval: it may derive lexical terms, metadata filters, and image context but never
receives attachment bytes or rewrites an agent-selected semantic query. Retrieval,
visibility, fusion, and everything the agent does with a Run's tools are in
[Retrieval and Answer](retrieval-answer.md).

### Artifact publication

Artifact publication follows a separate structured authority path:

```text
parent attach_artifact
  -> ToolResult + ArtifactAttachment Host update (one Effect Settlement)
  -> PostgreSQL Root Artifact Attachment authority
  -> fenced terminal raw-digest and safe-dependency validation
  -> Published Artifacts + canonical result
```

`artifact:` links control placement and dependencies but never authorize an
Agentspace file. Child Sessions cannot attach roots
([ADR 0016](adr/0016-one-run-resource-read-surface.md)).

### Answer Resources

Attachments and fetched links become Resources scoped to one Answer Run, read as
bounded text, viewed as images, or, with execution `sandbox`, copied into the
Agentspace, on demand. Accepted uploads and settled Web fetches are owner-scoped
content-addressed blobs, so recovery neither re-fetches nor crosses owners, and
what the [Agent Browser](#agent-browser) rendered, captured or downloaded settles
the same way. Resources never become corpus documents, chunks, vectors, BM25 rows,
or KG data ([Resource reading](resource-reading.md)).

## Where The Agent's Code Runs

Agent execution is `disabled` or `sandbox`. `sandbox` exposes rooted file tools, which run
in the application on the Agentspace volume, and runs every Agent process (`bash`, Skill
scripts, `rg`, `fd`) in a sandbox container of the Run's own, which an OpenSandbox server
creates from the application's image on the first process and kills when the Run settles. A
Schedule's check, a command run at each slot in place of a Run, gets its own sandbox
([ADR 0007](adr/0007-unified-durable-runs-and-execution-lanes.md)). The sandbox mounts
the Run's Agentspace read-write and each layer a capability declares read-only, so the
corpus, configuration, project tree, other Runs' Agentspaces and the application's
environment are not in it, and its egress is a policy pinned into the Run that always
denies non-public ranges. A Run whose sandbox service does not answer defers as a dependency
outage; no path runs an Agent process beside the application
([ADR 0122](adr/0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md),
[Security](security.md#answer-resources-and-execution)). The kernel (the durable, fenced
event loop on PostgreSQL) stays in the application; only processes cross, through a port
the OpenSandbox adapter implements.

Skills come from packaged built-ins (`council`, `office-documents`, `charts`,
`interactive-html`, `skill-creator`), the global root (default `~/.dlightrag/skills`),
and the owner's published Skills (default `~/.dlightrag/owner_skills`), in that
precedence. Parent Sessions may publish, turn off and delete their owner's Skills;
built-in and global Skills are read-only. The image ships the commands the chart Skills
call, `echarts-render` and `html-report`
([Operations](operations.md#agent-chart-rendering),
[ADR 0038](adr/0038-an-interactive-report-is-built-by-a-toolkit.md)).

Outside tools come only from the owner's enabled
[Personal MCP Connections](personal-mcp-connections.md), pinned per Run, and the
deployment's [Agent Browser](#agent-browser), which no owner enables and which is no
Connection ([ADR 0012](adr/0012-personal-connections-and-hot-plug.md)).

## Agent Browser

The Agent renders a page as a browser would when `read_resource` asks with
`rendered=true` or the Extract chain reaches its browser step, and drives a page with
the `browser` tool ([ADR 0032](adr/0032-the-agent-browser.md)). A configured browser
takes a step only where the Run's pinned Extract chain names it. The browser is a
deployment capability in containers of its own, so the Agent's processes gain nothing.

```text
read_resource(rendered=true), the Extract chain's browser step, or a browser(...) call
  -> ResourceRegistry's PageRenderer, or the browser tool's BrowserToolHost
  -> RunAgentBrowser leases on first need (PostgreSQL row bound to the Run lease)
  -> Playwright run-server: one Chromium per connection, a context per render and per Agent Page
  -> Squid egress proxy -> public Web
```

- **One browser per Run.** `RunAgentBrowser` leases a browser on the first render or
  Agent Page and shares it between the Run's Agent Sessions. It gives it back
  `idle_release_seconds` after the last page or render ends, and closes it at
  settlement, so a Run that keeps a page open holds its pool member.
- **An Agent Page per Agent Session.** A render uses a temporary context. The first
  `navigate` opens the calling Session's page, so parent and Children share no cookies,
  storage or page; a Child's page closes when its drive ends.
- **The lease is the Run's lease.** Pool leases are PostgreSQL rows that count as live
  while the holder's Run lease does, so the Run heartbeat renews them and a finished,
  deferred or reclaimed Run frees its browser with nothing to release.
- **A port and one adapter.** The engine states `BrowserProvider`, `LeasedBrowser`,
  `AgentPage`, `BrowserLeases` and `RenderedPage`; only `adapters/agent_browser` imports
  Playwright. `_compose` builds the provider only when `answer.agent.browser` names
  endpoints.
- **Tools and Resources.** `browser` is one tool with an `action`, declared when the Run
  has a browser, with `upload` only where it has an Agentspace
  ([contract](retrieval-answer.md#agent-browser)). Captures and downloads are Resources
  of the call that made them.
- **Agent Accounts and Mailbox.** `login`, `inbox` and, for a Run that may register,
  `register` come with any Agent Browser; acceptance pins `may_register`, and the
  passwords a Session filled are redacted from page and mail text
  ([contract](retrieval-answer.md#agent-accounts-and-the-agent-mailbox),
  [Security](security.md#agent-accounts)). Accounts are rows of the `runs` scope, sealed
  under the [key ring](personal-mcp-connections.md#secret-handling-and-key-ring) that
  Connections share. The `AgentMailbox` port is implemented over `aiobotocore` in
  `adapters/agent_mailbox.py`.
- **Fails closed, and the Run goes on.** A busy or unreachable pool, a failed page or a
  lost browser is a model-visible reason on that call, not a Run failure.
- **Live preview and take-over.** `adapters/http/browser/routes/live_browser.py` serves
  `frames` (WebSocket), `control`, `input` and `screenshot` under
  `/web/api/runs/{run_id}/browser/live/` through `application/live_browser` and the
  Engine's `LiveBrowserPage` port ([interfaces](interfaces.md#web)). One CDP screencast
  per page serves all readers and stops with the last one. While a person holds the
  driving seat, the agent's calls are refused as `taken_over`.

## Model Connections And Bindings

Which endpoint, key and model every use calls is data, not configuration
([ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)).
`application/model_connections/` owns the Connection records and sealed secrets, the Model
Bindings document and its publication (schema, catalogue cross-check, embedding guard, a
live check of new Connections and wires), `models apply` and the first-start seed. PostgreSQL
keeps Connections, immutable revisions and the singleton head, using the same
`RevisionedHeadStore` as the model catalogue overlay, and announces changes with `pg_notify`.

Every process runs one `ModelBindingsRegistry`: the head and any pinned revision, with the
keys their Connections name, following both channels with a periodic resynchronization. A
command line that is no Application (`dlightrag-rebuild-vdb`, a data layer's commands, the
evaluation scripts) starts it read-only (`standalone_registry`). The Engine states what it
needs in `engine/ai/bindings.py` (`Bindings`, `BindingsSource`), which the registry
satisfies.

Acceptance writes the head revision into the Run; execution and recovery resolve every model,
embedding, rerank and Web use through it, so a publication affects later Runs only.
Credentials are not pinned: a rotation reaches a Run's next call and a revocation fails it.
LightRAG's role calls take a fixed argument set, so the revision travels in a context variable
set by the task calling LightRAG (the task that starts an ingestion drain sets its own).
Embedding cannot hot-switch, because vectors are of one model and dimension: a publication
that would change it is refused until a rebuild records it. `config.yaml` keeps what is the
process's: capacity, LightRAG's queues and the endpoint policy.

## Durable Execution

Top-level work across REST, MCP, Web, the Application, CLI, and evaluation is a
PostgreSQL-owned Run. Retrieval and Answer share the Query lane; ingest,
replace, delete, retry, reset, and Workspace Delete share the Corpus Mutation
lane, FIFO within a workspace and concurrent across workspaces. A destructive
step records its upstream handoff first; an ambiguous outcome waits for repair,
and an operator resumes the same Run or supersedes it with a reset or Workspace
Delete. Engine Runtime owns storage-neutral records and ports; `PGRunStore` and
`PGRunBlobStore` implement them. [Run runtime](run-runtime.md) owns the whole
lifecycle.

## Web Frontend Ownership

Vite supplies the static entry, pre-paint theme, locale and built assets. FastAPI serves page
and assets plus same-origin `/web/api/*` commands, queries and SSE; there is no server-side
template UI. The `dl-app` Shell composes light-DOM Lit Features: chat, conversations (with
the Notices and Scheduled rows above them), workspaces and files, the Inspector (Files,
Sources, or one Run's Agent traces), the Artifact Canvas, and Settings (one dialog with pages
for Connections, Agent Accounts, Profile Memory, Skills, Conversation Sessions, Privacy,
Language, Notifications, and, for a permitted caller, Models and Runtime policies).
Light DOM is composition; open Shadow DOM is reserved for design-system primitives with no
domain state ([ADR 0002](adr/0002-browser-wire-validation.md)).

State is divided by lifetime: the History API owns active conversation routing, and focused
stores own conversations, workspaces, Schedules, Notices, attachments, ingest, submissions,
judgements, Child pages and memory notices. `createAppHandles()` builds the bag of stores and
`productionHandles()` holds it for the page; store modules hold no instance of their own, and
sign-out calls the bag's `reset()` once. A Feature works from its `handles` property, so one
handed another bag answers to it alone (`StoreController` takes stores from a function).

Chat owns answer-run intent, following and replay through `RunController`; how far a stream
has been read belongs to the turn view it was folded into. A turn fails only when the server
says its Run failed or no longer holds it: a lost stream, a busy or failing server or a
refused sign-in leave it to reconnect, with a pause doubling to 15 seconds for about a minute
without a new event, waiting while the browser is offline and resuming when the network
returns or the page is shown. `ConversationRouteController` joins address, conversation store
and Chat, and guards moves that would lose an unsent message or an unaccepted question. The
Shell titles the page (`{title} · DlightRAG`), keeps one visually hidden level-1 heading,
and tells the split layouts what is open. A docked panel's default width is a share of its
split (`frontend/lib/panel-share.ts`); dragged widths are kept. Features take properties and
raise typed events; the Shell may query sibling Feature elements, not their internals.

An unsent message outlives the page in browser storage and is dropped when the box is cleared
or sign-in ends. Chat takes a message through a cancelable `dl-composer-submit`; if it
cannot (an earlier failed one waits on Retry, Edit or Discard, or the conversation is loading
or unavailable), the words stay in the box. Edit puts the failed message first and keeps what
was typed since. Staged attachments stay in memory, so leaving with them prompts the browser.

Frontend modules sit in layers, and an import runs one way: toward the layer that
knows less of the product. A type-only import counts as an import.
`frontend/layers.structure.test.ts` locks the matrix, and that no two modules
import one another:

| Layer | May import |
|---|---|
| `api` | nothing of the product, but the pure helpers of `lib` (modules that import only `lib`, such as who an agent is) |
| `lib` | `api`, `design-system` |
| `stores` | `api`, `lib` |
| `i18n` | `lib` |
| `design-system` | nothing of the product |
| `ui` | all of the above |

Wire code lives in `api`: request bodies, the event-stream parser, the agent
efforts the server accepts, and the one reading of a refusal's envelope.

The package design system owns tokens, icons, Shadow primitives and split layout
([Web Theme Design](web-theme-design.md)). Sanitized answer and source HTML is the only
same-DOM HTML sink: only `lib/safe-html.ts` turns unknown markup into nodes and only
`ui/rich-rendering.ts` runs its stages (`frontend/html-sink.structure.test.ts`). Active HTML
Artifacts require explicit consent and render in a destroyed-on-close, opaque-origin iframe
([Security](security.md#answer-artifact-browser-boundary)); an external video plays in one
cross-origin player the reader activates
([ADR 0016](adr/0016-one-run-resource-read-surface.md)). A custom element is a Feature only
when it owns at least two of state, lifecycle, user intent, async work, accessibility or
reusable structure.

A browser test never passes a DOM node to `expect()`: a failing chai assertion serializes the
whole subtree and hangs the suite. It compares first (`expect(element === null).to.equal(true)`),
and `frontend/browser-assertions.structure.test.ts` enforces it.

### Web Conversation Boundary

A Web conversation owns navigation and history, not execution. Each turn links
to the Answer Run that owns input, blobs, events, and result; turn and Run are
inserted in one acceptance transaction. Attachments are stored once as
owner-scoped blobs and linked by Run references; follow-ups re-register them
lazily, newest first within the count limit. Retention and conversation deletion
release blobs only when no surviving Run references them. See
[Interfaces](interfaces.md#web) for browser contracts.

### Web Streaming And Presentation Terms

These browser-transport and UI engineering terms belong to the Web frontend and transport boundary rather than global product vocabulary ([Domain Language](domain-language.md)):

- **Event Cursor**: the position of one turn view in its Answer Run's event stream: the sequence of the last event folded into it, moved in the same update that folds it. A reconnect resumes after it, and a turn rebuilt from storage starts at 0.
- **Attachment Lease**: the exactly-once client ownership settlement of a locally attached file during submission handshake (`accept` keeps it on the stored turn, `restore` returns it to the composer, `discard` releases it).
- **Optimistic Turn**: the transient local turn shown while submission is in flight, swapped for the stored turn on acceptance and dropped on failure.
- **Turn Projection**: the deterministic browser-side fold of one Answer Run's event stream into a presentable turn view.
- **Tool Activity vs Agent Activity**: **Tool Activity** is the ephemeral live viewer rows folded from Tool events while a Run executes; **Agent Activity** is the durable paginated trace projected from an agent's Session transcript (survives reloads and covers Child Sessions).
- **Tool Subject**: the single bounded one-line target a Tool call reports while running (query, Agentspace path, command, pattern, skill name, public URL, or Resource Handle).
- **Wire Format**: the `snake_case` REST/SSE payload spelling, translated once at the `frontend/api` edge and never leaked into UI modules.
- **Artifact Canvas / Active HTML Preview / External Video Playback**: Web presentation surfaces — Artifact Canvas opens presentable Published Artifacts; Active HTML Preview is the opt-in opaque-origin sandboxed iframe for self-contained HTML Artifacts; External Video Playback is reader-activated viewing of a linked video's official player.
- **Conversation History Page / File Panel Page**: sealed keyset pages bounding a single Web history or finalized-file read, never retention or full inventory snapshots.

## Deployment and Storage

| Path | PostgreSQL | Parser | Security |
|---|---|---|---|
| Local Docker | Compose PG19 | Self-hosted MinerU by default, or Compose Docling | Loopback, `auth_mode: none` |
| Native API | Compose or external PG19 | Any reachable MinerU or Docling | Local or explicit auth |
| Shared service | Managed or self-hosted PG19 | Independently operated parser | `jwt`; `simple` is one owner |
| Enterprise | Managed PG19 | Independently operated parser | `jwt` with Access Rules and workspace creators |

The parser runs outside the application container; the checked-in Docker configuration uses
self-hosted MinerU at `http://host.docker.internal:8210`, and Compose Docling or MinerU's
cloud also work ([Parser Sidecars](configuration.md#parser-sidecars),
[Parser Services](operations.md#parser-services)).

Every service process uses the same PostgreSQL 19 primary and embeds LightRAG, which is no
separate node. The default `writer` owns migrations, claims corpus mutations and serves every
interface (the bundled Compose API and MCP are writers). An optional `reader` serves every
read surface and refuses corpus writes at acceptance
([Service roles](postgresql.md#service-roles-and-shared-artifacts)).

| Component | Backend |
|---|---|
| Vectors | `PGVectorStorage` + pgvector |
| Graph | `PGTableGraphStorage` |
| KV | `PGKVStorage` |
| Document status | `PGDocStatusStorage` |
| Lexical retrieval | pg_textsearch BM25 |
| Product and runtime state | DlightRAG PostgreSQL tables |

Agent Browser pool members are Playwright containers on their own internal network whose only
way out is the Squid egress proxy; the application image has the Python `playwright` package
and driver, not a browser.

The Agent's sandboxes come from an OpenSandbox server (`opensandbox` in Compose, a Kubernetes
runtime in a shared deployment). Each Run's sandbox is a container of the application image
with an egress sidecar, on the Docker bridge and not the application's network. The Compose
service holds the Docker socket and publishes each sandbox's `execd` on host loopback only; the
application is its only client, at `answer.agent.sandbox.url` with an API key. A Run and its
sandbox meet only through the mounted Agentspace volume and the Run's lease, which the orphan
sweep checks. Only `adapters/opensandbox` imports the SDK (contract `opensandbox-adapter-only`).

Every process mounts one shared POSIX `deployment.working_dir` at the same absolute path
(corpus files, operator inputs, the [key ring](personal-mcp-connections.md#secret-handling-and-key-ring)
the first writer creates). Every process executing an Answer Run also mounts one shared
`answer.agent.workspace_root` outside it, and the global and per-owner Skills roots, which no
sandbox mounts (a Run's Skills are copied into its Agentspace). See
[PostgreSQL](postgresql.md).

Observability leaves every process over OTLP into ClickStack, which can serve several products
([Observability](observability.md)).

