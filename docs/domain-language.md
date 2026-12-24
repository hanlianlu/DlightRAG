# DlightRAG Domain Language

DlightRAG is a durable agent — frontier RAG and memory in one runtime — joining reusable AI, agent, and corpus capabilities without merging their ownership.

> **Scope**: the concepts below are shared across subsystems; **Core Vocabulary** describes the whole product. Single-subsystem mechanics (connection versioning, memory storage, browser streaming state, acquisition modes, lease recovery) live in their owning documents; see [Where Subsystem-Internal Terms Live](#where-subsystem-internal-terms-live).

## Core Vocabulary (15 Concepts)

**Corpus Workspace**:
A named, authorized corpus scope whose ingestion and retrieval state is owned by one corpus runtime.
_Avoid_: Agentspace (the agent's own files); bare Workspace (工作区) is this term's reader-facing word

**Run**:
A durable submitted operation with one common identity, lifecycle, event log, cancellation path, and terminal result. `run_kind` (`retrieval`, `answer`, or `corpus_mutation`) and `lane` (`query` or `corpus_mutation`) are data on this record rather than separate runtimes.
_Avoid_: job, task, `QueryRun`

**Agent Session**:
The owner-scoped durable parent-linked Entry Tree (`UserMessage`, `AssistantMessage`, `ToolResult`, `ControlMessage`, `Compaction`) shared by a conversation's Answer Runs. Stable Lane heads select branches without copying shared history, and the tree remains durable while at least one routed Answer Run references it; a Web Conversation identity alone is not a second history authority. Bounded model context is projected from one Lane's ancestry using at most one active branch-local compaction summary (continuation memory, never citable Evidence) plus retained turns and re-readable handles.
_Avoid_: Answer Run, linear journal, thread

**Agent Harness**:
The Engine owner that runs a Run, in two parts: the Kernel (Session, Plan, tools, Skills, environment, Inquiry) and the Run layer (the Module contract and composer, executor parts, Child Sessions, orchestrator, and Run substrate). It names no product, no Module, and no RAG; Modules plug into its contract and Answer composes a Run's executor from it.
_Avoid_: agent framework, orchestrator (one part of it), RunRuntime (the durable lifecycle library beside it)

**Inquiry**:
One question with a typed answer, put to a model on the Kernel's own loop by code that has no Run. Its Session is held in memory and gone with the answer; it has no owner, Module, Skill or environment ([ADR 0135](adr/0135-a-question-asked-outside-a-run-goes-through-an-inquiry-on-the-kernels-own-loop.md)).
_Avoid_: Answer Run, Child Session, background agent

**Agent Module**:
One in-process capability an Answer Run may hold behind one contract: admission pins its dependencies, declaration provides its tools and prompt sections, and execution binds them to Run services. Modules are compiled inside one image — not discovered, hot-loaded, or isolated plugins. What the harness owns beside its Modules (the Run substrate) is not a Module.
_Avoid_: plugin, extension, Agent Skill

**Agent Skill**:
A progressively disclosed `SKILL.md` package under a kebab-case name (at most 64 characters) from the built-ins, the operator-global root, or one owner's published Skills. Built-in names override global, which override owner ([ADR 0046](adr/0046-a-skills-documents-are-its-authors-to-publish.md)); an owner may turn off their own Skill. `load_skill` copies its files (a declared `kit` is laid down by `materialize_skill`) read-only into `skills/<name>/` in the Run's Agentspace, which is not carried across Runs, and the framework never executes Skill code. Skill verification has two layers, an in-loop check while the Run can still fix it and an attestation and seal on what ships ([ADR 0057](adr/0057-a-skill-names-what-a-run-must-read.md)).
_Avoid_: Profile Memory, marketplace plugin, Agent Module

**Child Session**:
A first-class asynchronous Agent Session spawned inside one parent Answer Run via `spawn_agent`, with explicit parent/call lineage, bounded depth and concurrency, pinned model/tools/budget, and an independently renewed lease. A Child inherits capability, never Run authority — it holds `ask_parent` and lacks roster controls, Goals, Schedules, durable owner Memory writes, cross-conversation sends, and Artifact publication ([ADR 0019](adr/0019-turn-accurate-forking-and-the-carry-point.md)).
_Avoid_: child run, detached job, background swarm

**Agentspace**:
The model-visible filesystem carried across the Runs of a conversation, leaving a restorable snapshot when each Run settles ([ADR 0008](adr/0008-lightrag-owned-corpus-storage-composition.md)). Each execution attempt mounts a dedicated filesystem generation (epoch) and observes its current inventory; recovery copies a stable observation rather than executing in an interrupted directory. A Resource never appears as a file in Agentspace until `materialize` copies it.
_Avoid_: Corpus Workspace, bare workspace, sandbox

**Resource**:
An Answer-scoped attachment, public HTTP(S) source, spilled tool output or Published Artifact, addressed by a durable Resource Handle and backed by immutable content-addressed Blobs ([Resource reading](resource-reading.md)). Later Runs of the Session may adopt it on first use; `materialize` copies its bytes or extracted Markdown into Agentspace as non-citable working data.
_Avoid_: MCP Resource (a live remote server URI), Agentspace file, Corpus document

**Evidence**:
Citable, run-scoped source material with durable identity and provenance: a typed passage (corpus chunk, Web passage, or read Resource window) or graph row projected uniformly into public `contexts`. Within an Answer Run it enters inside the admitting Tool result; after compaction, text Evidence remains re-readable through its recorded handle.
_Avoid_: Compaction Summary, agent prose, Held Image, Session Note

**Published Artifact**:
An optional owner-visible, run-scoped output surface authorized via `attach_artifact` for a settled Agentspace file (plus its validated transitive `artifact:` dependencies) and committed by fenced terminal publication without exposing Agentspace paths ([ADR 0038](adr/0038-an-interactive-report-is-built-by-a-toolkit.md)). Publication also registers the artifact as a Session Resource (`artifact-<hash>`), allowing later turns to read and publish new immutable versions.
_Avoid_: Answer (default terminal prose), Spill, unattached Agentspace file

**Memory Record**:
An owner-scoped, non-citable remembered item (`preference`, `fact` or `experience`) recalled across conversations ([ADR 0045](adr/0045-profile-memory-is-maintained-per-session-and-owned-across-them.md)). A Session Memory Pass may give it a host-verified **quote** of the owner's words and, for an `experience`, a Skill **scope**. Never Evidence.
_Avoid_: Session Note, Compaction Summary, Evidence, Artifact

**Goal**:
The single durable objective an Agent Session carries across bounded **Goal Rounds** (`active`, `paused`, `blocked`, `complete`). While `active` with rounds remaining, the harness automatically admits the next round — including across process restarts via goal recovery — continuing the Session's committed Agentspace, notes, and history. Pause immediately cancels any running goal round; the Agent decides completion, gated only by any declared `sealed_artifact` not yet attested ([ADR 0007](adr/0007-unified-durable-runs-and-execution-lanes.md)).
_Avoid_: todo, plan, objective stack

**Schedule**:
An owner's durable record of a turn to start on the clock (a cron in an IANA zone, or one instant), with the database as its queue ([ADR 0007](adr/0007-unified-durable-runs-and-execution-lanes.md)). Each slot produces at most one **Fire**, or runs an optional sandbox **Check Command** that starts a Run only when it prints output. A Schedule acts with its owner's current authority (subject to Standing), may start a Goal per Fire, and may be **independent** of other conversations. [Run runtime](run-runtime.md#schedules) owns the Fire states and the **Quiet Turn**.
_Avoid_: external cron job, service account

**Notice**:
A typed, PostgreSQL-backed pointer at something requiring a person's attention (paused Schedule, `flag_for_owner` note, blocked Goal, broken Personal Connection, unavailable models, or operator announcement), rendered in the reader's locale from typed parameters rather than stored prose ([ADR 0042](adr/0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)). Each Notice has a registered **Notice type**, severity (`info`, `action`, `alert`), and **Audience** (one owner or deployment administrators), deduplicates by key while open, and stays separate from the underlying record it points to.
_Avoid_: alert (observability stack), notification (a Child Session's result), toast

## Cross-Subsystem Concepts

### Run Kinds, Continuation, And Execution

**Answer Run** (and **Answer**):
An owner-scoped Run (`run_kind=answer`, `lane=query`) driven by the single answering agent until a turn calls no tools. Its default owner-visible terminal prose is the **Answer**; when a Published Artifact carries the full deliverable, the Answer serves as a concise handoff rather than a duplicate body.
_Avoid_: answer mode (there is only one kind), Published Artifact

**Retrieval**:
An owner-scoped Run (`run_kind=retrieval`, `lane=query`) returning corpus Evidence without generating an Answer. Retrieval inside an Answer Run is an internal Retrieval Stage, never a nested Run.
_Avoid_: inline Retrieval, `QueryRun`

**Corpus Mutation Run**:
A Workspace-scoped Run (`run_kind=corpus_mutation`, `lane=corpus_mutation`) covering ingest, replace, delete, retry, reset, and Workspace Delete. Runs execute FIFO within one Corpus Workspace and concurrently across Workspaces, committing an upstream handoff before non-idempotent LightRAG effects ([Run runtime](run-runtime.md#corpus-mutations)).
_Avoid_: Ingest Job, per-action lifecycle

**Continuation**:
A new durable Answer Run with `parent_run_id` and kind `follow_up` (appends to the selected Lane's tip) or `fork` (opens a new Lane and Web Conversation at a Fork Point). Neither re-injects context its branch already carries.
_Avoid_: in-place run mutation, rewind to an arbitrary Entry

**Fork Point**:
The exact state a Fork branches from: the Lane head and active Context Projection recorded at a Run's terminal settlement, whatever its outcome, so forking an earlier turn branches from that turn rather than the current conversation tip. Every Fork Point satisfies the **stable-checkpoint invariant**: no provider Tool Call anywhere in its ancestry lacks its Tool Result.
_Avoid_: current Lane head, Agentspace snapshot

**Effect Settlement**:
The atomic durable commit of a validated tool operation (**Effect Intent**) together with its ordered result and host-owned updates. Adjacent calls to **Read-only Tools** (explicitly declared by the tool contract, never inferred from names or remote hints) execute concurrently and settle in source order; every other tool call executes alone as a barrier ([ADR 0122](adr/0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)).
_Avoid_: raw tool result, unverified side effect

**Agent Effort**:
The caller-facing selector (`low | high | max`) for an Answer Run's answering agent, bounded by the admin-configured **Effort Ceiling** (`agent_effort_ceiling` Runtime Policy, pinned at acceptance and inherited by all Child Sessions and automatic continuations). A choice above the ceiling or off a model's ladder is clamped rather than refused.
_Avoid_: deployment reasoning default, Web Search effort

### Knowledge, Memory, Access, And Retention

**Ingestion**:
One durable contract for bringing local files, uploads, object storage, URLs and SDK sources into a Corpus Workspace ([Interfaces](interfaces.md#ingestion)).
_Avoid_: import, sync job

**Source**:
The durable provenance and download contract of an ingested corpus document ([Interfaces](interfaces.md#sources)).
_Avoid_: citation, Resource

**Product Document**:
One directly visible corpus consistency unit: a LightRAG document plus DlightRAG metadata/source locator, BM25 labels, retained source/sidecar effects, and enabled visual fusion, visible only while `_dlightrag_finalization_complete` is `true`. Shared graph summaries remain eventually consistent.
_Avoid_: raw LightRAG `PROCESSED` row

**Web Search**:
The optional capability that discovers open-Web sources and admits their passages as Evidence inside an Answer Run, distinct from directly reading a known Web URL via `read_resource`.
_Avoid_: Web Conversation, direct URL read

**Session Memory Pass**:
The background post-Run consolidation of an Agent Session's user and assistant turns into owner Memory Records (`origin_kind=session_pass`), running without tools in bounded batches after each succeeded Answer Run and recovered via periodic sweeps ([Retrieval and Answer](retrieval-answer.md#session-memory-pass)).
_Avoid_: transcript promotion, Session Note, memory daemon

**Session Note**:
A working file the agent writes under `notes/` in its Agentspace so work product survives compaction and carries across turns of the same Agent Session, backed by one authoritative Session note set materialized into each Run's Agentspace. Never citable Evidence and never a cross-conversation Memory Record.
_Avoid_: Memory Record, Evidence, Published Artifact

**Access Rule**:
One deployment-configured allow mapping from a verified JWT claim value to Workspace patterns and Action patterns (or named **Action Presets** `common_user` / `admin`), expanding at admission into the caller's concrete **Authorized Workspace Set**. A **Workspace Creator** additionally holds `common_user` actions plus reset and delete on the Workspace it created ([Security](security.md)).
_Avoid_: database role, stored Workspace membership

**Standing**:
The caller access facts captured at Run acceptance (`policies.standing`) with their confirmation timestamp. Work that runs without a live caller (queued turns, Goal Rounds, woken turns, Schedules, Web Push) re-evaluates Access Rules against Standing and runs only while that confirmation remains within the configured maximum age.
_Avoid_: login session, stored role

**Retention Floor**:
The per-Run durability clock starting at terminal settlement: `runtime.run_retention_days` (default 365 days) for Answer Runs (also bounding routed Agent Sessions and superseded Memory history) and 7 days for Retrieval and Corpus Mutation Runs. Reclamation may happen later, never earlier ([Run runtime](run-runtime.md#retention)).
_Avoid_: SLA deadline, inactivity expiry

### Current execution and Agentspace concepts

**Execution Environment**:
The adapter behind exactly two modes: `disabled` and `sandbox` ([Architecture](architecture.md#where-the-agents-code-runs)). In `sandbox` mode, file tools stay in the application on the Agentspace volume while processes (`bash`, Skill scripts, `rg`, `fd`) execute inside a per-Run **Run Sandbox** container shared by the Run's Child Sessions, mounting only the Agentspace read-write and declared read-only layers under a pinned egress policy — never the corpus, config, or project tree.
_Avoid_: host-process fallback, shell-command filtering as a security boundary

**Agent Browser**:
The optional Run-scoped browser capability leased from a deployment Playwright pool, providing temporary anonymous contexts for rendered reads and one **Agent Page** per Agent Session that drives it ([Architecture](architecture.md#agent-browser)). Deployments may optionally pair it with sealed **Agent Accounts** and an **Agent Mailbox** (minting per-site **Mailbox Aliases**) for third-party sign-in flows.
_Avoid_: Personal Connection, Chromium inside the application container

### Personal Connections

Owner-bound remote Streamable-HTTP MCP integrations ([ADR 0012](adr/0012-personal-connections-and-hot-plug.md)). Internal versioning, grant, catalogue, binding, epoch, server-instruction, and resource-read terms live in [Personal MCP Connections](personal-mcp-connections.md#connection-lifecycle-terms).

**Connection**:
An owner's logical relationship to one remote MCP endpoint and external account context (plus non-secret endpoint headers). Enabling a Connection authorizes all of its current and future discovered tools for that owner's future Answer Runs.
_Avoid_: Model Connection (deployment LLM endpoint), plugin, per-tool allowlist

**MCP Resource**:
A live document a Connection's server exposes through the MCP resources protocol, addressed by URI and read on demand via `mcp_read_resource` rather than declared or pinned at Run acceptance.
_Avoid_: Resource (the Run's own Resource), Capability Catalogue entry

### Schedules

See **Schedule** in [Core Vocabulary](#core-vocabulary-15-concepts) and [Run runtime](run-runtime.md#schedules).

### Notices

See **Notice** in [Core Vocabulary](#core-vocabulary-15-concepts) and [Interfaces](interfaces.md#notices).

### Configuration And Deployment

Non-secret operator settings (`Application Configuration`) and topology glue (`Deployment Binding`) are owned by [Configuration](configuration.md#configuration-ownership).

**Model Connection**:
One deployment-level LLM/embedding/rerank/Web provider account at one endpoint stored in PostgreSQL with sealed interchangeable keys, visible only to callers holding `models.manage`.
_Avoid_: Connection (Personal MCP Connection), API key env var

**Model Bindings**:
The single typed document assigning each chat role (`default`, `extract`, `keyword`, `query`, `vlm`), embedding, reranker, and Web Search/Extract chain to a Model Connection and options. Published whole as immutable SHA-256 **Bindings Revisions**; every Run pins the head revision at acceptance.
_Avoid_: model config, mutable role overrides

**API Family**:
The per-model provider wire of one invocation (`chat_completion` or `response` for OpenAI-compatible models; `interactions` for Gemini). It neither selects a provider/model nor grants remote state authority over an Agent Session ([ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)).
_Avoid_: Provider, Model Profile, ZDR mode

**Runtime Policy**:
An admin-edited deployment setting stored in PostgreSQL and read live on every request (no restart); targeted policies match verified JWT claims against ordered rules with a fallback default ([Interfaces](interfaces.md#runtime-policies)).
_Avoid_: feature-flag service, static config reload


---

## Where Subsystem-Internal Terms Live

| Subsystem | Internal terms moved out of global vocabulary | Owning document |
|---|---|---|
| Personal Connections | Credential Grant, Capability Catalogue, Connection Generation, Run Connection Binding, Connection Activation Epoch, Resource Read, Server Instructions, Outbound MCP Tool | [Personal MCP Connections](personal-mcp-connections.md#connection-lifecycle-terms) |
| Long-Term Memory | Memory Subject, RecallResult, Memory Operation & Vocabulary, Memory Fusion, Memory Undo Addressing, Memory Receipt & Journal, Memory Record Lifecycle; Session Memory Watermark, Sweep & Provenance | [Interfaces (Profile Memory)](interfaces.md#profile-memory-package-internals), [Retrieval and Answer (Session Memory Pass)](retrieval-answer.md#session-memory-pass) |
| Web Streaming & UI | Event Cursor, Attachment Lease, Optimistic Turn, Turn Projection, Tool Activity, Agent Activity, Tool Subject, Wire Format, Artifact Canvas, Active HTML Preview, External Video Playback, Conversation History Page, File Panel Page | [Architecture (Web Frontend Ownership)](architecture.md#web-streaming-and-presentation-terms), [Web Theme Design](web-theme-design.md) |
| Resource Reading & Storage | Resource Handle, Web Resource acquisition modes (Rendered Read, Browser Capture, browser download), Resource Materialization, Held Image, Source Access, Blob, Orphan Blob, Spill | [Resource reading](resource-reading.md#resource-terms-and-acquisition-modes), [Retrieval and Answer](retrieval-answer.md#context-and-model-budgets) |
| RunRuntime & Corpus Mutations | Fencing Epoch, Durable Progress, Prepared Input, Public Request Fingerprint, Routing Record, Upstream Handoff, Waiting For Repair, Reset Supersession, Workspace Delete, Active Run Limit | [Run runtime](run-runtime.md#execution-and-recovery-terms) |
| Privacy, Feedback & Export | Answer Feedback, Conversation Message, Independent Run, Conversation Contribution, Training Dataset | [Web Theme Design](web-theme-design.md#answer-feedback), [Retrieval and Answer](retrieval-answer.md#goals-schedules-and-other-conversations), [Security](security.md), [Interfaces](interfaces.md#runtime-policies) |
| Configuration & Operations | Application Configuration, Deployment Binding, Full Development Reset | [Configuration](configuration.md#configuration-ownership), [Operations](operations.md#full-development-reset) |
