# ADR 0128 — the agent harness owns the Run, capabilities plug into it as Modules, and Answer is a product use case on top

**Summary / 摘要**

The agent harness is the Engine owner `engine/agent`, in two parts: the Agent kernel (Session, Plan, tools, Skills,
environment), which is product-neutral, and the Run layer `engine/agent/run`, which is what a Run is made of and
how it runs (the Module contract and its composer, the executor's parts, Child Sessions, the orchestrator and the
Run's substrate). It names no product, no Module and no RAG. Every capability a Run may hold is a Module, one package
under `agent_modules/` behind the harness's contract, whoever ships it. A Module imports Engine and
`dlightrag_memory` only, no Module imports another, and only the corpus Module imports RAG. Answer is a product
use case, `application/answer`: it composes the harness's parts into its own executor and the Modules into its Runs,
and the harness has no template executor for it. The zones run Adapters, Application, Modules, Engine, in one
direction. `engine.runtime` is a sibling library that the harness depends on and that depends on nothing of it.
Import-linter contracts hold each direction.

agent harness 是 Engine 的 owner `engine/agent`，分两部分：agent 内核（Session、Plan、工具、Skills、环境）保持与产品无关；
Run 层 `engine/agent/run` 是 Run 由什么组成、怎样运行（Module 契约和 composer、执行器的零件、Child Session、orchestrator 和 Run 的底座）。
它不认识任何产品、任何 Module 和 RAG。Run 可以持有的每种能力都是 Module：`agent_modules/` 下的一个包，插进 harness 的契约，
无论谁提供。Module 只 import Engine 和 `dlightrag_memory`，Module 之间互不 import，只有语料 Module 碰 RAG。Answer 是产品用例，
放在 `application/answer`：它用 harness 给的零件拼出自己的执行器，用 Module 拼出每个 Run，harness 里没有给它用的模板执行器。
分区的依赖方向是单向的：Adapters、Application、Modules、Engine。`engine.runtime` 是兄弟库，harness 依赖它，它不依赖 harness。
依赖方向由 import-linter 契约守住。

## Status

Accepted and implemented.

## Context

The harness is the centre of the architecture, and an Answer is one product use of it, next to Schedules, Goals and
the API. Who owns the Run decides who depends on whom. Answer composes Modules (it runs goal rounds, recalls memory,
validates publication), so it cannot be an Engine owner: Engine never imports a Module, and that rule is what makes
the harness a harness that capabilities plug into. The Module contract, the Run's substrate and the executor's parts
are not product policy, so they belong to the harness and not to Answer. What is Answer's is its door,
its prompts and its results.

[ADR 0124](0124-the-agent-is-the-core-one-kernel-runs-every-answer-capabilities-join-a-run-as-modules-and-evidence-is-typed-and-source-neutral.md) decides what a Run is
made of: the Module contract, typed Evidence and the one kind of Run. This record decides which owner holds each part and
what may import what. [Architecture](../architecture.md#the-harness-the-modules-and-answer) lists the files part by
part.

## Decision

### 1. Four zones, one direction

The zones are those of [ADR 0001](0001-application-engine-adapters-architecture.md).

- **Engine** is the agent harness (`engine/agent`) and the libraries it and the Modules are built on:
  `engine/runtime`, `engine/ai`, `engine/rag`, `engine/evidence`, `engine/markdown`, `engine/documents`,
  `engine/web_sources`, and the neutral leaves directly under `engine` (`dependencies`, `sources`, `public_http`,
  `network_admission` and the like). Engine imports neither Modules nor Application
  (`engine-does-not-import-agent-modules`, `engine-application-direction`).
- **Modules** (`src/dlightrag/agent_modules`, one package per Module) are the capabilities a Run may hold, each
  behind the harness's Module contract. A Module imports Engine and `dlightrag_memory`; it does not import
  Application, another Module, an adapter, the composition root or a driver (`asyncpg`, `fastapi`, `mcp`,
  `playwright`, `opensandbox`). Of the Modules, only the corpus Module imports `engine.rag`.
- **Application** holds the product's use cases. Answer is one of them (`application/answer`); it imports Engine
  and the Modules, RAG included.
- **Adapters** implement narrow ports owned by Application, a Module or Engine. The composition root (`_compose.py`)
  builds the registry of Modules and wires the adapters.

The Engine owners form a DAG. AI depends on no other owner; the Markdown grammar on nothing; RAG, Web sources and
Documents on AI at most; Evidence on AI and the Markdown grammar; Runtime on nothing above the neutral leaves; the
harness on AI, Runtime, Evidence, Web sources and Documents, and never on RAG. The harness reaches the Markdown
grammar only through Evidence.

### 2. `engine/agent` is the harness

- **The kernel** is `session`, `tools`, `environment`, `context`, `tool_content` and the Skills files
  (`skills.py`, `skill_*.py`, `sealed_artifact.py`, `builtin_skills`) of `engine/agent`. It is pure: it imports
  nothing of `engine.agent.run`, `engine.runtime` or `engine.evidence` (`agent-kernel-below-the-run-layer`).
- **The Run layer** is `engine/agent/run`, so one rule keeps the kernel below it. It holds:
  - the Module contract and its composer (`engine/agent/run/contract.py`, `engine/agent/run/composer.py`), the
    wrappers that apply a tool's traits (`engine/agent/run/wrappers.py`) and the connection binding
    (`engine/agent/run/bindings.py`);
  - the parts a Run executor is made of (`engine/agent/run/execution`): the Agentspace claim and the Session-head
    stage, closing a Run's resources, lineage, driving an Agent Operation, and restoring what a Run's records hold;
    and Lanes, with the Session's boundary and the Fork Point a
    Run records (`engine/agent/run/lanes.py`);
  - Child Sessions whole (`engine/agent/run/children`; they are how a Run runs and not something it holds), the
    effects host (`engine/agent/run/effects.py`) and the orchestrator that composes a Run's tools
    (`engine/agent/run/orchestrator.py`), which is handed its request composer through a Protocol
    (`RequestContextFactory`) and so names nothing of Answer's;
  - the substrate: the Resource registry and its models (`engine/agent/run/resources`), the browsing ports and
    leases (`engine/agent/run/agent_browser`), the Agentspace, history and compaction, session notes, continuation
    handles, attachment replay, the image budget and the execution settings, one module each in `engine/agent/run`.
- **It names no product.** The harness's classes are named for what they
  are (`RunOrchestrator`, `RunImageBudget`, `RunImagePolicy`, `RunRuntimeControls`, `RunInputError` and its overflow
  subclass `RunInputOverflowError`). Persisted and public names say Answer where they are data: `RunKind = "answer"`,
  every error kind and its public text, every span name (`run-answer`, `generate-answer`) and every class name a
  golden records (`type(exc).__name__`). Answer's error
  classification and the HTTP and MCP handlers test the harness's base class `RunInputError`, so an input error the
  harness raises keeps its public kind and message. A name with Answer in it is about the answer: `PGAnswerGoalStore`
  (the adapter's store of the goal rows), and `FinalizedAnswer` in `engine/evidence/citations`, which holds the answer
  text.
- **It imports** `engine.ai`, `engine.runtime`, `engine.evidence`, `engine.web_sources`, `engine.documents` and the
  neutral leaves, and never `engine.rag`, `dlightrag_memory`, `lightrag`, an
  Application package, a Module or an adapter (`agent-module-independence`).

### 3. The executor is Answer's, built from the harness's parts

There is one kind of agent Run, the Answer. The harness has no template executor with hooks for it. It offers the
parts of §2, and the executor in `application/answer/execution/executor.py` composes them. One attempt of one Run is,
in order: pin the bindings, read the Session, assemble the Run, restore its attachments, open the Lane, claim the
Agentspace, run the driver inside the `generate-answer` span, finish. The executor also owns how each way
an attempt can end becomes an outcome. The trace shell and the `run-answer` span, assembly, the driver
(`AgentRunDriver`) and finishing are Answer's. What a Run hands its driver is a frozen `RunContext`
(`application/answer/execution/driver.py`).

### 4. A Module's per-Run inputs

`RunServices` holds what the harness can name. The Web chains and the browsing session are substrate, so it carries
them in the harness's own types; the Web Search, Resources and Agent Browser Modules build their tool hosts in
`bind` and read whether a browser exists from the substrate (`RunServices.browser_available`), which is also what
their `restore` reads where it needs it. Retrieval is the one capability whose closure the harness cannot type (it
returns RAG's result) and only the product can build (it closes over the Run's workspace, filters, live history and
query images). It travels in `RunServices.hosts`, a typed mapping (`Hosts`, built with `Hosts.of`, read with a
typed `get`) keyed by a host class the corpus Module defines (`CorpusHost`). The corpus Module reads it with
`services.hosts.get(CorpusHost)`, and Answer's assembly fills it. A missing host for an admitted corpus Module is a
programming error at `bind`. The mapping is a typed dictionary, not a service locator: a second entry needs the same
reason this one has.

### 5. `engine.runtime` is a sibling of the harness, and the harness depends on it

`engine.runtime` also runs corpus mutations and retrieval, which must not depend on the agent harness: it imports
nothing of the harness, Evidence, RAG, Web sources, Documents or a Module (`runtime-independence`). Its Session store
is typed by a small Protocol (`SessionRepository` in `engine/runtime/records.py`) that the kernel's repository
satisfies. `DeclaredSource` (a published product's source path and resource id) and `safe_source_filename` are in
the neutral leaf `engine/sources.py`, which the harness, the runtime and RAG all import. The runtime's agent-specific
records (`engine/runtime/settlements.py`, `engine/runtime/agentspace.py`) are in `engine/runtime`, because the Run
store's ports name them.

### 6. Answer is `application/answer`

What is Answer's is product policy: the door (Module admission and re-admission and the Plan the Run is accepted
with, in `application/answer/service/runs.py`; the history budget and `accept_history` in
`application/answer/execution/acceptance.py`; prepared input in the rest of `application/answer/execution`; and Run
resources admission, with its image and link conversions and the resolver that
builds a Run's registry, in `application/answer/resources`); the executor (§3); the request context and prompts
(the context assembler in `application/answer/context.py`, the identity, answer and highlight prompts in
`application/answer/prompts`); the driver; finishing
(`application/answer/execution/finish.py`: the publication plan, the products, the stored result); the records Answer
owns (`application/answer/records`: the accepted input envelope, the routing record, source snapshots); results and
client contracts; model capabilities and model runtime; feedback, highlights and link cards. It imports Engine and the
Modules, and no Application package that imports it back (`answer-independence`).

What a caller does with an Answer is five services in `application/answer/service`, which `build_answers` builds
into one `Answers` (what `Application.answers` is): `runs` (accept a Run, continue it, follow it to its result),
`artifacts` (Published Artifacts and a Run's resources), `control` (steering and Child control), `observation` (the
roster, transcripts, overview and searches) and `feedback` (`AnswerJudgements`, over the record
`AnswerFeedback` of `application/answer/feedback.py`). Their request, receipt and port types are in
`application/answer/service/contracts.py`, the masking and projection of transcripts in
`application/answer/service/transcript.py`, and the one lookup they all start from (`get_answer_run`) in
`application/answer/service/lookup.py`. What a reader sees of a Run is `application/answer/views` (timeline,
overview, Child roster, Published Artifacts), and what follows a settled Run is `application/answer/continuation`
(goal rounds, goal notices, queued turns). `application/provenance.py` derives from a Run's stored records whether a
Skill attested what it published, and reads the Skills catalog; Answer does not import it (`answer-independence`), and
the adapters that present a Run do.

### 7. What goes where among the Modules and below

- Each package under `agent_modules` holds its Module (`agent_modules/corpus/module.py`) and, where the capability has
  tools of its own, its tools in files of its own (`agent_modules/corpus/tools.py`), beside what it owns: publication
  in `agent_modules/artifacts/publication.py`, the map from a retrieval result to Evidence in
  `agent_modules/corpus/evidence.py`, the goal state and service in `agent_modules/goals/goal.py` and
  `agent_modules/goals/goal_service.py`, recall in `agent_modules/profile_memory/memory.py`, the MCP resource host in
  `agent_modules/connections/mcp_resource_host.py`. Environment, Skills and Child Sessions have no tools of their own:
  their tools are the kernel's and the harness's, which the Module admits and declares.
- Publication validation serves the Artifacts tool first, so it is the Artifacts Module's. The three pieces the
  harness reads (`PublicationLimits`, `artifact_read_call`, `artifact_resource_id`) are the harness's, in
  `engine/agent/run/published_artifacts.py`, and Answer's finishing imports the Module's validator.
- The knowledge-base search (`agent_modules/corpus/tools.py`) and Web search (`agent_modules/web_search/tools.py`)
  are separate tools, and `WebSearchInput` does not inherit the corpus input.
- Goal archiving at the end of a Run is the Goals Module's (`archive_completed_goal`); Answer's executor calls it.
- Each Module's guidance sentence is its own `PromptSection`; `application/answer/prompts/agent.py` holds only the
  fixed parts of the agent's prompt, around the sections the Run's Modules offer.
- What a parent reads of a running Child is Child Session rendering that only the Child tools use
  (`engine/agent/run/children/activity.py`), so it is the harness's.
- Citation parsing, indexing, rendering and finalization are `engine/evidence/citations`, which the harness and
  Answer share. `defer_cancellation` is in `engine/dependencies.py`, `carries_pixels` in `engine/ai/messages.py` and
  `writes_run_notes` in the harness's continuation handles, so no owner takes them from a higher one.
- **Web sources** (the Tavily, Exa and DeepSeek clients) are an Engine library, `engine/web_sources`, which the Web
  Search Module and callers with no Run both use. **Documents** (`engine/documents`: the conversion of PDF, Office,
  HTML and CSV files to text and images, and `declared_charset`) is a library on AI in the same way: the Resource
  registry, Answer's admission and the Modules use it, and the registry raises its own `ResourceConversionError`
  (`ResourceConversionRefusedError` for a terminal refusal) from the library's `DocumentConversionError`, with the
  same message, at its one call (`_snapshot_of`).

### 8. The contracts that hold it

The directions above are import-linter contracts in `pyproject.toml`, run by `uv run lint-imports`:

- the harness: `agent-module-independence` (the libraries, but not RAG, a Module, a product or an adapter) and
  `agent-kernel-below-the-run-layer`; `tools-below-agent` (tools are composed per Run: no Module file that declares tools
  and no Child tool file imports the orchestrator, the connection binding, the executor's parts, the request
  context, the Connections' resource host, Answer's execution or Answer's records) and `resources-below-tools`
  (the resource domain imports no Child code and no Module);
- the libraries: `ai-module-independence`, `markdown-grammar-independence`, `rag-module-independence`,
  `evidence-independence`, `web-sources-independence`, `documents-independence` and `runtime-independence`, which
  forbids the harness;
- the Modules zone: `engine-does-not-import-agent-modules`, `agent-modules-below-composition`,
  `agent-modules-are-independent` and `only-the-corpus-module-imports-rag`;
- Answer: `answer-independence` and `answer-executor-is-the-top` (nothing in Answer imports the executor, which
  assembles a Run out of the modules below it), with `application-no-adapters-or-inbound-transports` keeping every
  adapter out of Application.


The contracts that list their source modules by hand (`agent-kernel-below-the-run-layer`, `tools-below-agent`) do so
because the wheel gate (`scripts/verify_workspace_wheels.py`) applies a `forbidden` contract's `source_modules` as
written; `tests/unit/test_import_contracts.py` fails when a kernel module, or a Module file that declares tools (a `tools` module,
or any file that builds a `ToolDeclaration`), is not named.
`agent-modules-are-independent` is of type `independence`, which the wheel gate does not read, so it is checked in
source only. The gate also checks that the installed wheel's orchestrator, Answer's executor and driver,
its context assembler and the corpus and Goals Modules are the classes of the modules named above. The
fresh-interpreter probes (`tests/unit/test_fresh_interpreter_imports.py`) check what an import loads, and those that
name a module path check that it exists, so a module that moves fails a probe and does not leave one matching
nothing.

### What this is not

The limits of [ADR 0124](0124-the-agent-is-the-core-one-kernel-runs-every-answer-capabilities-join-a-run-as-modules-and-evidence-is-typed-and-source-neutral.md) hold:
no entry points, discovery, version negotiation, isolation or hot loading, and the registry is one ordered tuple
in the composition root.

## Considered options

- **A new `engine/harness` beside `engine/agent`** is not adopted because the kernel and the Run layer are one owner
  seen from outside; a second Engine owner would make readers learn which "agent" is which, and a subpackage with
  one rule keeps the kernel below the Run layer.
- **Modules under `engine/modules`** are not adopted because Modules depend on Engine and plug into it; inside
  Engine, "Engine never imports a Module" would be a rule inside one zone. One zone, named `agent_modules` after the
  term it holds so it does not read as Python's modules, holds every Module.
- **Web sources inside the Web Search Module** are not adopted because their clients are also used without a Run, by
  callers that have none and by the model-connection checks. Like `engine/rag` behind the corpus Module and
  `engine/ai` behind every model call, they are an Engine library, and the Web Search Module is the agent's handle
  on them.
- **Answer as an Engine owner** is not adopted because Answer composes Modules, and Engine may not import a Module;
  Answer in Engine would need an exception to the rule that makes the harness a harness.
- **A template executor in the harness** is not adopted because it would generalise over one kind of Run, and its
  hooks (the door, the store, the driver factory, the trace attributes) would be shaped by that one kind. The
  parts are what is shared (§3); a second kind of agent Run is when to see what a shared executor would hold.
- **A typed host per capability** is not adopted because Web and browsing are substrate the harness can type, and
  hosts for them would have Modules import each other to learn whether a browser exists. Only retrieval needs a host.
- **Merging `engine.runtime` into the harness** is not adopted because corpus mutations and retrieval run on it
  without an agent.

## Consequences

- `engine/agent` is the centre of the architecture diagram (`docs/diagrams/architecture.svg`), `agent_modules` lists
  every capability a Run can hold, and `application/answer` is product policy over both.
- What a Run sends a provider does not depend on which owner holds a part: the goldens of
  [ADR 0124](0124-the-agent-is-the-core-one-kernel-runs-every-answer-capabilities-join-a-run-as-modules-and-evidence-is-typed-and-source-neutral.md) pin the requests
  and canonical results of whole Answers, the tool-order record pins the tools and prompts of each recorded
  composition, and the
  import contracts above fail a part that imports from an owner it may not.
- Persisted data carries Answer's vocabulary: the Run kind is `answer` (§2). The
  runtime's agent-specific records are in `engine/runtime` (§5).
