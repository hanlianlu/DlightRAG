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
([ADR 0001](adr/0001-application-engine-adapters-architecture.md),
[ADR 0128](adr/0128-the-agent-harness-owns-the-run-capabilities-plug-into-it-as-modules-and-answer-is-a-product-use-case-on-top.md)).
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
environment), which stays product-neutral and imports nothing of the Run layer, and the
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

### Distributions

The UV workspace contains the root DlightRAG wheel and the independently
installable `dlightrag-memory`, `dlightrag-observability`, and host-side
`dlightrag-mineru` distributions. The first two are runtime dependencies; the
MinerU manager is a development tool for a host and never ships in the image
([ADR 0054](adr/0054-mineru-is-a-workspace-package.md)).

`dlightrag-memory` owns its PostgreSQL schema, retrieval, operation
journal, and stdio MCP server, and imports no DlightRAG, AI, Agent, or RAG
module. It also owns the host-neutral half of the Session Memory Pass
([ADR 0045](adr/0045-profile-memory-is-maintained-per-session-and-owned-across-them.md)):
the consolidation prompt and the eligibility rules it states, the verdict a model
returns, and the plan a verdict becomes — data and text, never a model call.
DlightRAG supplies owner identity, the capability gate, the trigger, the
Session's transcript, the model that answers that prompt, and the rendering of
recall into a Run; Memory records are low-authority, non-citable context.
`DlightragConfig` mirrors ownership through frozen sections: AI owns model
settings, RAG owns corpus settings, and root modules own product settings
([ADR 0006](adr/0006-configuration-ownership-and-deployment-bindings.md)).

## What a Run is made of

A Run is one durable record, and the Run runtime owns its lifecycle
([Run runtime](run-runtime.md)). An Answer Run is executed by Answer's executor, which
composes the harness's parts with the Modules the Run holds. There is one kind of
Answer Run, the agent, and its caller's only choice about how it runs is its effort.

### The harness, the Modules and Answer

The agent harness owns the Run, the Modules are what a Run may hold, and Answer is the
product's use of both
([ADR 0128](adr/0128-the-agent-harness-owns-the-run-capabilities-plug-into-it-as-modules-and-answer-is-a-product-use-case-on-top.md)).
Where each part is:

| Part | Owns |
|---|---|
| `engine/agent` (`session`, `tools`, `skills*`, `environment`, `context`) | the Kernel: the Session, the Plan, the tools, Skills and the environment; it imports nothing of `engine/agent/run`, the Run runtime or Evidence |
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

A Module may also close what its Run did with it once the Run ends; Modules close in the
reverse of registry order, after the registry and the browser and before the sandbox. A
Run whose pin names a capability this process no longer has either holds an unavailable
stand-in (Schedules) or is refused as incompatible (Profile Memory, Connections).

What the harness owns and no Module does is the Run's *substrate*: the Resource registry
and the Run's Web chains, the Agentspace and execution environment, spill and output
stages, the access scheduler, the Evidence ledger, the delivery ledger, and the trace. A
Run holds all of it, through the orchestrator it composes its tools with; a Module reads
it through the services its `bind` is handed. The harness keeps Child Sessions,
compaction, steering and the Tool batch: they are how a Run runs, not something it holds.

A Module is in-process composition inside one image, as the tools and hooks of an agent SDK
are, not a plugin platform. It imports Engine and the Memory package, never Application,
an adapter, the composition root or another Module, and only the corpus Module imports RAG.
There is no discovery by entry point, no version negotiation between Modules and the core,
no isolation of one Module from another, no hot loading and no solver for dependencies
between Modules. A deployment's own Modules take their place in the registry in the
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
([ADR 0004](adr/0004-structured-artifact-attachment-authority.md)).

### Answer Resources

Attachments and fetched links become Resources scoped to one Answer Run, read as
bounded text, viewed as images, or, with execution `sandbox`, copied into the Agentspace, on
demand ([Resource reading](resource-reading.md)).
Accepted uploads and settled Web fetches are owner-scoped content-addressed
blobs, so recovery neither re-fetches nor crosses owners. A Web Resource can also
hold a page as the [Agent Browser](#agent-browser) rendered it, a second
representation that settles the same way and is restored without rendering again.
A page the browser captured and a file it downloaded are Resources of their own, which
settle with the call that made them and are restored without a browser
([Resource reading](resource-reading.md#browser-captures-and-downloads)).
Resources never become corpus documents, chunks, vectors, BM25 rows, or KG data.

## Where The Agent's Code Runs

Agent execution is `disabled` or `sandbox`. `sandbox` exposes rooted file tools, which run in
the application on the Agentspace volume, and runs every Agent process (`bash`, Skill scripts,
the search tools' `rg` and `fd`) in a sandbox container of the Run's own, created by an
OpenSandbox server from the application's image on the Run's first process and killed when the
Run settles. A Schedule's check, a command run at each slot in place of a Run, runs in a sandbox
of its own, the way a Run's `bash` does ([ADR 0103](adr/0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md)).
The sandbox mounts the Run's Agentspace read-write and each layer a capability
declares read-only, so the corpus, the deployment's configuration, the project tree, other Runs'
Agentspaces and the application's environment are not in it, and its egress is a policy pinned
into the Run that always denies the non-public ranges. A Run whose sandbox service does not answer
defers as a dependency outage; no path runs an Agent process beside the application
([ADR 0122](adr/0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md),
[ADR 0024](adr/0024-the-agent-sees-only-its-workspace.md), [Security](security.md#answer-resources-and-execution)).
The agent kernel (the durable, fenced event loop on PostgreSQL) stays in the application; only
processes cross to the sandbox, through a port the OpenSandbox adapter implements.

Skills come from packaged built-ins (`council`, `office-documents`, which tells the agent
that the Python in its Agentspace can build a requested Word, Excel or PowerPoint file,
`charts`, `interactive-html`, and `skill-creator`), the global root (default `~/.dlightrag/skills`),
and the owner's own published Skills (default `~/.dlightrag/owner_skills`), in
that precedence. Parent Sessions may publish, turn off and delete their owner's
Skills; built-in and global Skills are read-only. The image ships the commands the
chart Skills call: `echarts-render`, and `html-report`, which turns an HTML fragment into one
self-contained interactive report that runs in the Artifact sandbox
([Operations](operations.md#agent-chart-rendering), [ADR 0038](adr/0038-an-interactive-report-is-built-by-a-toolkit.md)).

Outside tools come only from the owner's enabled
[Personal MCP Connections](personal-mcp-connections.md), pinned per Run, and the
deployment's [Agent Browser](#agent-browser), which no owner enables and which is no
Connection ([ADR 0012](adr/0012-personal-connections-and-hot-plug.md)).

## Agent Browser

The agent renders a page as a browser would when `read_resource` asks for it with
`rendered=true`, or when the Extract chain reaches its browser step, and drives a page
through the `browser` tool ([ADR 0032](adr/0032-the-agent-browser.md)): a configured
browser takes a step only where the Run's pinned Extract chain names it
([ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)).
The browser is a
deployment capability in containers of its own, so the Agent's processes gain nothing
and their sandbox's mount list is unchanged.

```text
read_resource(rendered=true), the Extract chain's browser step, or a browser(...) call
  -> ResourceRegistry's PageRenderer, or the browser tool's BrowserToolHost
  -> RunAgentBrowser leases on first need (PostgreSQL row bound to the Run lease)
  -> Playwright run-server: one Chromium per connection, a context per render and per Agent Page
  -> Squid egress proxy -> public Web
```

- **One browser per Run.** `RunAgentBrowser` belongs to one Run. It leases a
  browser the first time a render or an Agent Page needs one, and shares it between the
  Run's Agent Sessions. The browser is in use while any Agent Page is open or a render is
  in flight; the Run gives it back `idle_release_seconds` after the last of them ends, and
  closes it at settlement, before the coordinator's terminal write. A Run that browses
  therefore holds its pool member for as long as an Agent Page stays open, up to the end
  of the Run.
- **An Agent Page for each Agent Session.** A render uses a temporary context that ends
  with it. The `browser` tool's first `navigate` opens the calling Agent Session's Agent
  Page, keyed by its execution scope: the parent's, and each Child's, so no two Sessions
  share cookies, storage, or a page. A Child's Agent Page closes when its drive ends,
  however it ends, which is why a continued Child starts without one; every other closes
  with the browser at settlement. A browser that does not answer a request to open one
  within ten seconds is given up as disconnected, as one that does not close a context is,
  so a wedged browser never holds the Run's other pages or its settlement.
- **The lease is the Run's lease.** The pool's leases are PostgreSQL rows that count as
  live exactly while the holder's Run lease does: the same worker and fencing epoch on
  a running Run whose lease has not expired. The Run's own heartbeat therefore renews
  them with no write of their own, and a finished, deferred, or reclaimed Run, like a
  dead worker, frees its browser with nothing left to release. A recovered Run leases a
  fresh browser on first need.
- **A port and one adapter.** The engine states `BrowserProvider`, `LeasedBrowser`,
  `AgentPage`, `BrowserLeases` (the shared record of who holds each endpoint), and
  `RenderedPage`; `adapters/agent_browser` implements the provider as
  `PooledBrowserProvider` and an Agent Page as `PlaywrightAgentPage`, over the Playwright
  protocol, and is the only module that imports Playwright. The registry receives a
  `PageRenderer` and the tool a `BrowserToolHost`, never a driver; composition
  (`_compose`) builds the provider only when `answer.agent.browser` names endpoints.
- **The tool is composed beside `read_resource`.** `browser` is one tool with an `action`, declared
  when the Run has a browser, with `upload` only where it has an Agentspace
  ([contract](retrieval-answer.md#agent-browser)). A capture and a file a page downloads
  are admitted through the ResourceRegistry as Resources of the call that made them
  ([Resource reading](resource-reading.md#browser-captures-and-downloads)).
- **Agent Accounts and the Agent Mailbox.** `login`, `inbox`, and, for a Run that may
  register, `register`
  ([contract](retrieval-answer.md#agent-accounts-and-the-agent-mailbox)) are composed wherever
  there is an Agent Browser: `AgentBrowserBinding.accounts` carries the account store, the key
  ring's cipher, the mailbox, if any, and the deployment's allowance to register. Each
  Run gets one `RunAgentAccounts` from it (`run_agent_accounts`), with the `may_register` its
  acceptance pinned, which holds the Run's Child-scoped accounts and each Agent Session's inbox
  window in the worker's memory until the Run settles. The set of passwords each Agent Session
  filled lives in `RunAgentBrowser` beside its pages, outlives them, and is what the Agent Page
  and the mailbox's summaries redact through ([Security](security.md#agent-accounts)). An
  owner's accounts are rows of the `runs` scope (`dlightrag_agent_accounts`, behind the
  engine's `AgentAccountStore` port, `PGAgentAccountStore`), and a writer's
  `KeyRingMaintenance` re-seals their envelopes after a key ring rotation, with Connection Grants'
  and Model Connections'. The Application's `AgentAccounts` owns what Settings does with them, the
  list, the owner's switch for new sign-ups, and removal, through its own `AgentAccountDirectory`
  port, which the same `PGAgentAccountStore` implements, and is what acceptance asks for the
  pin. The engine states the `AgentMailbox` port and `summarize_mail`;
  `adapters/agent_mailbox.py` implements it as `S3AgentMailbox` over the existing `aiobotocore`
  dependency, with no vendor code. The key ring is shared with Connections
  ([Secret handling](personal-mcp-connections.md#secret-handling-and-key-ring)).
- **Fails closed, and the Run goes on.** A busy or unreachable pool, a page that fails,
  or a lost browser is a model-visible reason on that `read_resource` or `browser` call, not a Run
  failure.
- **Watching the page, and taking the wheel.** The same lease is what the live preview
  shows. `adapters/http/browser/routes/live_browser.py` serves four routes under
  `/web/api/runs/{run_id}/browser/live/`: a WebSocket of frames (`frames`), the driving
  seat (`control`), the input events a person who took that seat sends back (`input`), and
  the Run's last stored screenshot for a reader with nothing live (`screenshot`). They reach
  the browser through the Application's `application/live_browser` use case and the Engine's
  `LiveBrowserPage` port, which `PlaywrightLivePage` in `adapters/agent_browser/live.py`
  implements over the page the Run already drives; the Web transport imports no driver
  ([ADR 0032](adr/0032-the-agent-browser.md), [interfaces](interfaces.md#web)).
  One CDP screencast per page serves every reader: the first subscriber starts it, the last
  one to leave stops it, and a page nobody is watching is never encoded. Frames are
  latest-wins per reader and acknowledged to the browser when they are superseded, so CDP's
  own flow control — not a growing queue — bounds how far the page may run ahead of the
  stream, and each frame carries its capture time and its sequence number so a reader can
  drop a stale frame and say how far behind it is. The driving seat is one flag on the lease
  (`LiveControl`), read by the `browser` tool so that a person's turn on the page refuses the
  agent's calls as `taken_over` while the Run goes on; taking it mints a credential that only
  the answer to that request carries, and nothing every reader of the stream can see is one.

## Model Connections And Bindings

Which endpoint, key and model every use calls is data, not configuration ([ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)).
`application/model_connections/` owns it: the Model Connection records and their sealed secrets, the typed
Model Bindings document, its publication (schema, the catalogue cross-check, the embedding guard and a
live check of every new Connection and wire), `models apply` and the first-start seed. The PostgreSQL
adapters keep Connections, the immutable revisions and the singleton head, using the same
`RevisionedHeadStore` as the model catalogue overlay, and announce changes with `pg_notify`.

Every process, API, MCP and worker alike, runs one `ModelBindingsRegistry`: it holds the head and any
revision a Run was pinned to, with the keys of the Connections they name, and follows both channels with a
periodic resynchronization. A command line that is no Application (`dlightrag-rebuild-vdb`, a data
layer's commands, the evaluation scripts) starts the same registry read-only against the
database its configuration points at (`standalone_registry`). The Engine states what it needs of a
revision in `engine/ai/bindings.py` (`Bindings`, `BindingsSource`) and imports nothing from the
Application; the Application's registry satisfies it, and the engine's own `ModelSettings`,
`EmbeddingSettings` and `RerankSettings` stay what every provider adapter receives, built from a revision
plus its Connection's opened secret.

Acceptance reads the head once and writes the revision into the Run; execution and recovery resolve every
model, embedding, rerank and Web use through that revision, so a publication moves later Runs and none under
way, and a recovered Run continues on exactly the endpoint, model and parameters it was accepted with.
Credentials are not pinned: a rotation reaches a Run's next call and a revocation fails it. LightRAG's role
calls pass a fixed argument set, so the revision travels in a context variable that the task calling
LightRAG sets and the dispatchers it is handed read; the task that starts an ingestion drain sets its own.
The embedding is the one exception that cannot hot-switch: vectors are of one model and dimension, so it
is the data's, and a publication that would change it is refused until a rebuild has recorded it.
Capability, rerank-breaker and Web cooling caches key on the revision or the account, never on startup
configuration, and what stays in `config.yaml` is the process's: capacity, LightRAG's queues and the
endpoint policy.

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

Vite supplies the static entry, pre-paint theme, locale, and built assets.
FastAPI serves page and static assets plus same-origin `/web/api/*` commands,
queries, and SSE; there is no server-side template UI. In the main document,
the `dl-app` Shell composes light-DOM Lit Features: chat, conversations (with the
Notices row and the Scheduled row above them: Notices opens what needs the owner;
Scheduled opens the dialogs that list, make, show and confirm a Schedule), workspaces
and files, the Inspector (Files, Sources, or one Run's Agent traces), the Artifact
Canvas, and Settings (one dialog whose pages are elements of their own: Connections,
Agent Accounts, Profile Memory, Skills, Conversation Sessions, Privacy, Language,
Notifications, and, for a caller who holds `models.manage`, Models). Light DOM is
composition; open Shadow DOM is reserved for
design-system primitives with no domain state
([ADR 0003](adr/0003-light-composition-shadow-primitives.md)).

State is divided by lifetime: the History API owns active conversation routing,
and focused stores own conversations, workspaces, the owner's Schedules and Notices,
attachments, ingest, answer-event cursors, the answers being submitted, the judgements
this page has seen kept, the child pages each Run's dock has read, and what each answer's
memory notice has read of the memory its Run left. `createAppHandles()`
constructs that bag of stores and `productionHandles()` holds it for the page, so
the Shell and its Features share one set; store modules hold no instance of their
own, and signing out calls the bag's `reset()` once instead of forgetting each
cache by name. A Feature reads, follows, and writes the bag in its `handles`
property, which is the page's bag until a parent hands it another after the
Feature was built (`StoreController` takes its stores from a function for that
reason), so a Feature given another bag answers to that bag alone. Chat owns
answer-run intent, following, and replay through its `RunController`. A
`ConversationRouteController` on the Shell joins the address, the conversation
store, and Chat: it follows the router, opens the conversation a route names,
holds the view the Shell binds to Chat declaratively, and guards the moves that
would lose an unsent message or a question still being accepted. The sidebar
keeps the conversation list and its drawer, and asks the controller for the
rest. The Shell names the page for the conversation it shows
(`{title} · DlightRAG`, plain `DlightRAG` for a new chat) and carries one
visually hidden heading level 1 that says the same; it keeps one class on
`<body>` for each open panel, for the stylesheets to read, and tells the split
layouts what is open directly — including the Inspector's read grain. A docked
panel's default width is a share of the split it lives in, computed in one module
(`frontend/lib/panel-share.ts`, ADR 0068), not a fixed token; the pixels a reader
drags are theirs and are kept. Features receive properties and raise typed
events; the Shell may query sibling Feature elements, not their internals. An
unsent message is the one thing that outlives the page: the composer keeps it in
browser storage, restores it on the next load - a provider return included - and
forgets it when the box is cleared or the sign-in ends. The box is cleared only
for a message Chat has taken: the composer offers each one in a cancelable
`dl-composer-submit`, and Chat cancels it when it cannot take the message - an
earlier failed one still waits on Retry, Edit, or Discard, or the conversation is
still loading or unavailable - so those words stay in the box and in storage, and
the reader is taken to the failure banner, not to a choice in it. Edit puts the
failed message first and keeps what the reader typed since after a blank line.
Staged attachments stay in memory, so leaving with those is still a question the
browser asks.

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

The package design system owns tokens, icons, Shadow primitives, and split
layout ([Web Theme Design](web-theme-design.md)). Sanitized answer and source HTML
is the only same-DOM HTML sink: `lib/safe-html.ts` alone turns a string of unknown
markup into nodes, and `ui/rich-rendering.ts` alone runs its stages, which
`frontend/html-sink.structure.test.ts` locks. Active HTML Artifacts require explicit consent
and render in a destroyed-on-close, opaque-origin iframe
([Security](security.md#answer-artifact-browser-boundary)); an external video
plays in one cross-origin player the reader activates
([ADR 0026](adr/0026-a-video-artifact-plays-and-a-video-link-is-a-card.md)). A custom
element is a Feature only when it independently owns at least two of state,
lifecycle, user intent, async work, accessibility, or reusable structure.

A browser test never hands a DOM node to `expect()`. When a chai assertion fails it writes the value into its message, and for a node
that is the whole subtree: `expect(element).to.equal(null)` on a Lit page takes half a minute to fail and the runner then reports the
suite as not finished instead of the assertion. A test compares in the test, `expect(element === null).to.equal(true)`, and
`frontend/browser-assertions.structure.test.ts` fails on a `*.browser.test.ts` that asserts null, existence or identity of what a DOM
lookup returned (Biome cannot read a chai chain, so the rule is a test).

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

- **Event Cursor**: the client's consumed position in one Answer Run's event stream, carried across reconnects; bounds replay only and never outlives its Run.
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

The parser runs outside the DlightRAG application container. The checked-in
Docker configuration uses self-hosted MinerU at `http://host.docker.internal:8210`;
Compose Docling and MinerU's own cloud remain supported. Which parser a deployment
chooses, and how to run each, is in [Parser Sidecars](configuration.md#parser-sidecars)
and [Parser Services](operations.md#parser-services).

Every service process uses the same PostgreSQL 19 primary and embeds LightRAG;
LightRAG is not a separate deployment node. The default `writer` owns
migrations, claims corpus mutations, and serves every interface; the bundled
Compose API and MCP services are writers. An optional `reader` serves every read
surface and refuses corpus writes at acceptance
([Service roles](postgresql.md#service-roles-and-shared-artifacts)).

| Component | Backend |
|---|---|
| Vectors | `PGVectorStorage` + pgvector |
| Graph | `PGTableGraphStorage` |
| KV | `PGKVStorage` |
| Document status | `PGDocStatusStorage` |
| Lexical retrieval | pg_textsearch BM25 |
| Product and runtime state | DlightRAG PostgreSQL tables |

Each Agent Browser pool member is a Playwright container on an internal network of
its own, and the Squid egress proxy is its only way out. Their leases are rows of the
`runs` scope in the same PostgreSQL ([Agent Browser](#agent-browser)); the application
image carries the Python `playwright` package and its driver, not a browser.

The Agent's sandboxes come from one more service, an OpenSandbox server
(`opensandbox` in Compose, a Kubernetes runtime in a shared deployment). Each Run's sandbox is a
container of the application's own image that the server creates on the Run's first process, with
an egress sidecar beside it, on the Docker bridge and not on the application's network. The
Compose service holds the Docker socket and publishes each sandbox's `execd` on the host's
loopback only. The application is its only client and reaches it at `answer.agent.sandbox.url`
with an API key. A Run and its sandbox meet only through the Agentspace volume the sandbox
mounts and the Run's lease, which the sweep that kills orphaned sandboxes checks; the sandbox SDK has one importer,
`adapters/opensandbox` (contract `opensandbox-adapter-only`), and the engine names a port.

Every process mounts one shared POSIX `deployment.working_dir` at the same
absolute path: it holds corpus files, operator inputs, and the key ring the first
writer creates ([Secret handling](personal-mcp-connections.md#secret-handling-and-key-ring)).
Every process executing an Answer Run also
mounts one shared `answer.agent.workspace_root`, outside the working directory,
and the global and per-owner Skills roots, which no sandbox mounts: a Run's Skills are copied into its Agentspace. See
[PostgreSQL](postgresql.md) for deployment details.

Observability leaves every process over OTLP into ClickStack, and one ClickStack can serve
several products at once ([Observability](observability.md)).

