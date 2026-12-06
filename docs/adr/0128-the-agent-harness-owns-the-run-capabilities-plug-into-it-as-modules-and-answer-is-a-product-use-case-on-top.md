# ADR 0128 — the agent harness owns the Run, capabilities plug into it as Modules, and Answer is a product use case on top

## Status

Accepted, 2026-12-05, revised the same day after two independent design reviews (one on ownership and
seams, one on the mechanics and the export). It amends
[ADR 0124](0124-the-agent-is-the-core-capabilities-join-a-run-as-modules-and-fast-is-a-plan.md) §2 (where the
Module contract and the core's Modules live) and §4 (what Answer keeps), and
[ADR 0001](0001-application-engine-adapters-architecture.md) (the zones and the Engine owners). Everything
else in ADR 0124 stands: the contract's shape, the registry as one ordered tuple, typed Evidence, one runtime
with an answer shape per plan. All five parts have landed; [As built](#as-built) lists where the landing
differs from the plan.

**摘要**：ADR 0124 让内核跑每一个 Answer、把能力做成 Module，依赖方向是对的（内核和 RAG 都不依赖 Answer），但归属放错了：
Module 契约和注册表、Run 底座、执行器零件全放在 `engine/answer`，于是 `engine/answer` 有 130 个文件、38,364 行，其中约
1.9 万行是 harness、约 1 万行是能力实现，产品策略只有约 9 千行。Answer 拥有 Run，agent 只是它底下的零件，架构图也就画成了
Answer 在上、runtime/agent/RAG 在下。**决定**：(a) 分区改为 Adapters → Application → Modules → Engine；(b) `engine/agent`
就是 agent harness：内核不动，搬来的 Run 层和底座统一放在 `engine/agent/run`，不认识 Answer、任何 Module 和 RAG；
(c) 所有能力实现（core 和 vertical）放 `dlightrag/agent_modules/<名>`，插进 harness 的契约，Module 之间互不 import，除语料 Module
外都不碰 RAG；(d) Answer 是产品用例，放 `application/answer`，自己用 harness 给的零件拼执行器，不另抽模板骨架；(e)
`engine.runtime` 留作兄弟包，倒转三处 import 后由 harness 单向依赖。只做搬家和依赖反转：不改行为、请求字节、持久化名字、
公开错误和 span 名，不加插件机制。

## Context

ADR 0124 made the kernel run every Answer and gave each capability a Module, and every step kept the provider
request bytes and canonical results of its step 0. The dependency direction it left is right: `engine.agent`
imports neither `engine.answer` nor `engine.rag`, and `engine.rag` imports neither.

The ownership is not. ADR 0124 §2 put the Module contract in `engine.answer` and named the Run's substrate as
Answer's; §4 kept in Answer "the Module contract and registry, the Run substrate"; step 4 split the executor
there. An inventory of `engine/answer` on 2026-12-05 (130 files, 38,364 lines) classes them by what the code
does:

| Owner | Lines | Examples |
|---|---|---|
| Harness | ~19,000 | `agentspace.py`, `resources/` (the registry and its converters), `agent_browser/` (ports, leases), `execution/{operations,restore,lineage,agentspace_claim,connection_binding}.py`, `modules/{contract,composer,wrappers}.py`, `research/{children,effects,persistence}.py`, `tools/subagents.py`, `orchestration/`, `compaction.py`, `history.py`, `lanes.py`, `images.py`, `execution_settings.py`, `resource_settlement.py`, `prompts/compaction.py` |
| Capability Modules | ~10,000 | `tools/*` but subagents, `modules/<capability>.py`, `publication.py`, `goal*.py`, `memory.py`, `corpus_evidence.py`, `execution/mcp_resource_host.py` |
| Answer product policy | ~9,000 | `mode.py`, `router.py`, `client_contracts.py`, `results.py`, `runs/`, `prompts/{identity,answer,highlight}.py`, `fast/`, `research/{context,driver}.py`, `execution/{executor,acceptance,input,mode_resolution,resources,assembly,finish,shape,contracts}.py`, `resources/{admission,images,links}.py`, `image_capability.py`, `synthesis_context.py`, `model_runtime.py` |
| Neutral citation rendering | ~380 | `reference.py`, `markdown.py`, `media.py` |

So Answer owns the Run and the agent sits below it as a part, which is what the step-4 diagram drew. ADR
0124 §4's title ("Answer becomes the thin layer it is meant to be") is not what it describes.

The product's positioning settles the target. DlightRAG is the open, self-hosted agent harness, retrieval
and memory as first-class Modules; DlightRAG is the vertical product on it. The harness is the centre; an
Answer is one product use of it, next to Schedules, Goals and the API.

## Decision

### 1. Four zones, one direction

- **Engine** is the agent harness (`engine/agent`) and the libraries it and the Modules are built on:
  `engine/runtime`, `engine/ai`, `engine/rag`, `engine/evidence`, `engine/markdown`, `engine/web_sources`,
  and a neutral leaf `engine/sources.py` (§4). Engine imports neither Modules nor Application.
- **Modules** (`src/dlightrag/agent_modules/<name>`) are the capabilities a Run may hold, core and vertical alike,
  each behind the harness's Module contract. A Module imports Engine and `dlightrag_memory`; it does not
  import Application, another Module, an adapter, the composition root or a driver (`asyncpg`, `fastapi`,
  `mcp`, `playwright`, `opensandbox`). Of the Modules, only the corpus Module imports `engine.rag`.
- **Application** holds the product's use cases. Answer is one of them (`application/answer`); it imports
  Engine and Modules, RAG included.
- **Adapters** stay as ADR 0001 has them. The composition root builds the registry and wires adapters.

ADR 0001's Engine DAG is rewritten: AI depends on nothing; RAG, Evidence, Markdown and Web sources on AI at
most; Runtime on nothing above `engine.dependencies`; Agent on AI, Runtime, Evidence, Markdown and Web
sources. "Answer may depend on AI, Agent, RAG and Runtime" leaves Engine.

### 2. `engine/agent` is the harness

- **The kernel** stays where it is (`session`, `tools`, `skills*`, `environment`, `context`, `tool_content`)
  and stays pure: it imports nothing of `engine.agent.run`, `engine.runtime` or `engine.evidence`.
- **Everything moved in goes under `engine/agent/run`**, so one rule keeps the kernel below it:
  - the Module contract, composer and wrappers, and the connection binding;
  - the pieces a Run executor is made of: the Fork Point record, the Agentspace claim and session-head stage,
    closing execution resources, the `ShapeDriver` Protocol and `ShapeResult`;
  - Lanes, restore, operations, lineage; Child Sessions whole (`tools/subagents.py` and the children and
    persistence modules: they are how a Run runs, ADR 0124 §2), the Research effects host, the orchestrator;
  - the substrate: the resource registry and its converters, the browsing ports and leases, the Agentspace,
    history and compaction, session notes, continuation handles, attachment replay, the image budget, the
    execution settings.
- **It names no product.** The kernel's `AnswerShape` becomes `RunShape`; harness classes named for Answer
  are renamed for what they are (`AnswerOrchestrator` → `RunOrchestrator`, `AnswerImageBudget` →
  `RunImageBudget`, the input errors → `RunInputError` and its overflow subclass). Persisted and public names
  do not change: the plan's `answer_shape` key and its values, `RunKind = "answer"`, every error kind and its
  public text, every span name (`run-answer`, `generate-answer`) and every class name a golden records
  (`type(exc).__name__`). Answer's error classification and the HTTP and MCP handlers test the harness's base
  class, so an input error raised by the harness keeps its public kind and message.
- It imports `engine.ai`, `engine.runtime`, `engine.evidence`, `engine.markdown`, `engine.web_sources` and
  `engine.sources`; never `engine.rag`, `dlightrag_memory` or `lightrag`.

### 3. The executor is Answer's, built from the harness's parts

There is one kind of agent Run today, the Answer. The harness does not grow a template executor with hooks
for it: it offers the parts listed in §2, and `application/answer`'s executor composes them, as step 4 left
it. The trace shell, the `run-answer` span, the error-to-outcome mapping, mode resolution, assembly, the two
shape drivers and finishing stay Answer's. A second kind of agent Run, when there is one, is the time to see
what a shared executor would hold.

### 4. A Module's per-Run inputs

`RunServices` holds what the harness can name. Web chains and the browsing session are substrate (ADR 0124
§2), so `RunServices` carries them in the harness's own types, and the Web Search, Resources and Agent
Browser Modules build their tool hosts in `bind` and read "is there a browser" from the substrate, which is
also what their `restore` reads. Retrieval is the one capability whose closure the harness cannot type (it
returns RAG's result) and only the product can build (it closes over the Run's workspace, filters, live
history and query images). It travels in `RunServices.hosts`, a mapping keyed by a host class the corpus
Module defines; the Module reads it with `services.hosts.get(CorpusHost)`, typed by the key, and Answer's
assembly fills it. A missing host for an admitted corpus Module is a programming error at bind. The mapping
is a typed dictionary, not a service locator: a second entry needs the same reason this one has.

### 5. `engine.runtime` stays a sibling, and the harness depends on it

`engine.runtime` also runs corpus mutations and retrieval, which must not depend on the agent harness. It
stops importing `engine.agent`, which it does in three places, all in `records.py`:

- `ClaimedRun.pinned_session_id` is read and written nowhere: it is deleted.
- `RunExecutionContext`'s Session repository is typed by a small Protocol in `engine.runtime` that the
  kernel's repository satisfies.
- `DeclaredSource` (path and resource id) moves with `safe_source_filename` to the neutral leaf
  `engine/sources.py`, which the kernel, the runtime and RAG all import. Its serialized keys do not change.

A `runtime-independence` contract that forbids `engine.agent` holds the inversion. The runtime's
agent-specific records (`settlements.py`, `agentspace.py`) stay where they are; see Later.

### 6. Answer is `application/answer`

What stays Answer is product policy: the public Answer Mode and router; the door (acceptance, prepared
input, mode resolution, Run resources admission and its attachment, image and link conversions); the
executor (§3); the request composers and prompts (Fast's composer, Research's context, identity, stance,
highlight, Fast's evidence packing); the two shape drivers and Fast's effects; finishing (publication plan,
products, storing the result); results and routing records; client contracts; model capabilities and model
runtime; feedback, highlights and link cards. It imports no Application package that imports it back.

Of the three files already in `application/answer`, `goal_rounds.py` and `queued_turns.py` orchestrate Runs
through `answer_runs` and move there; `provenance.py` reads configuration and the Skills bundle, which
`answer_runs`' own contract forbids, so it becomes `application/provenance.py`.

### 7. What goes where among the Modules and below

- `publication.py` serves the Artifacts tool first: it moves to the Artifacts Module; the three pieces the
  harness reads (`PublicationLimits`, `artifact_read_call`, `artifact_resource_id`) move into the harness, and
  Answer's finishing imports the Module's validator.
- `tools/search.py` splits into the corpus half and the Web half; `WebSearchInput` stops inheriting the corpus
  input, with its fields in the same order, so the tool schemas do not change.
- `corpus_evidence.py` maps a RAG result to Evidence: it is the corpus Module's.
- Goal archiving at the end of a Run is the Goals Module's; Answer's executor calls it.
- Each Module's guidance sentence in `prompts/agent.py` moves to that Module; the order the prompt assembles
  them in does not change.
- `reference.py`, `markdown.py`, `media.py` render citations and depend only on `engine.evidence`: they move
  to `engine/evidence/citations`.

### What this is not

The same limits as ADR 0124: no entry points, discovery, version negotiation, isolation or hot loading; the
registry stays one ordered tuple in the composition root. It is a move and an inversion of dependencies.

## Considered options

### Leave the layout and redraw the diagram — rejected

The diagram drew the code. A harness-centred picture over an Answer that owns the Run would be a wrong
picture instead of wrong code.

### A new `engine/harness` beside `engine/agent` — rejected

The kernel and the Run layer are one owner seen from outside. A second Engine owner would make readers learn
which "agent" is which; a subpackage and one rule keep the kernel below the Run layer.

### Modules under `engine/modules` — rejected

Modules depend on Engine and plug into it. Inside Engine, "Engine never imports a Module" would be a rule
inside one zone. One zone holds the core's Modules and the vertical's, which today sits in
`src/dlightrag/modules`; the zone is named `agent_modules` after the term it holds, so it does not read as
Python's modules, and the vertical's package moves into it in 5d.

### Web sources inside the Web Search Module — rejected

The Tavily, Exa and DeepSeek clients are also used without a Run, by callers that have none and by the
model-connection checks. Like `engine/rag` behind the corpus Module and `engine/ai` behind every model call, they are an
Engine library, `engine/web_sources`, and the Web Search Module is the agent's handle on them.

### Answer stays an Engine owner, renamed — rejected

Answer composes Modules: it runs goal rounds, recalls memory, validates publication. Engine may not import a
Module, so Answer in Engine would need an exception to the rule that makes the harness a harness.

### A template executor in the harness — rejected

It would generalise over one kind of Run, and its hooks (the door, the store, the driver factory, the trace
attributes) would be shaped by that one kind. The parts are what is shared today (§3).

### A typed host per capability — rejected

Web and browsing are substrate the harness can type; hosts for them would have Modules import each other to
learn whether a browser exists. Only retrieval needs a host.

### Merge `engine.runtime` into the harness — rejected

Corpus mutations and retrieval run on it without an agent.

## Consequences

### Landing order

One branch, in parts, each behaviour-preserving and checked against ADR 0124's records (the 21 answer
goldens, the core and vertical tool-order records) before the next starts:

- **5a, inversions in place.** First, temporary `forbidden` contracts written against today's paths: the
  files bound for the harness may not import those bound for Answer or a Module, and the files bound for a
  Module may not import those bound for another Module or for Answer. They make 5a checkable by machine and
  go when the packages exist. Then: the runtime's three imports and `engine/sources.py`; the host slot and
  the substrate fields of §4; the pieces moved down or across (§2, §7); `tools/search.py`, `errors.py`,
  `prompts/agent.py` and the executor files cut along the owner line; Protocols for what Lanes and restore
  read of Answer's store and request; `mode.ResolvedMode` replaced by the kernel's shape type. No file
  changes owner yet.
- **5b, the harness moves** into `engine/agent/run`, with the renames of §2.
- **5c, Answer moves** to `application/answer`, the three existing files as §6 says, the citation pieces to
  `engine/evidence/citations`. Answer moves before the Modules because it imports them: with Modules still in
  Engine, "Engine never depends on Application" already keeps every Module from importing Answer.
- **5d, the Modules move** to `src/dlightrag/agent_modules/<name>`, the vertical's package with them, and `web_sources` to `engine/web_sources`.
- **5e, the record.** The contracts, ADR 0001 and ADR 0124 where they name the old owners, the architecture
  documents and the diagram redrawn with the harness at the centre.

Every import-linter contract that names `engine.answer` keeps its rule: each forbids both new homes
(`engine.agent.run`, `application.answer`, and `dlightrag.agent_modules` where tools were meant). A contract
whose subject disappears (`tools-below-agent`, `resources-below-tools`, `answer-executor-is-the-top`) is
rewritten for the new paths, not dropped. The contracts that define the Modules zone
(`engine-does-not-import-agent-modules`, `agent-modules-below-composition`) leave the vertical block, with
only the vertical's own line marked, so the core export and DlightRAG keep them; new ones hold "Modules do not
import Application or each other" and "only the corpus Module imports RAG". The same goes for the places that
check paths without failing loudly: pyright's strict list, the fresh-interpreter probes that match
`sys.modules` by prefix, the release gate's wheel check, and the tests that hard-code source paths. The
export's vertical path narrows to the vertical's own package directory, written with its trailing slash.

`make core-check` runs once on the finished branch, with `make test-vertical` beside it because the vertical's
Module changes its imports. Before and after the branch, the OpenAPI document and the MCP tool schemas are
exported and compared; they must be equal.

### What a reader sees

`engine/agent` is the largest owner and the centre of the diagram; `src/dlightrag/agent_modules` lists every
capability a Run can hold; `application/answer` is about 9,000 lines of product policy. Logger names follow
module paths and change; no alert filters on them. DlightRAG receives the same layout in its next export.

### What this costs

About 130 source files move; about 77 source files and 210 test files outside `engine/answer` change their
imports, about 74 of them through string paths in `monkeypatch.setattr`; 20 import-linter contracts change.
The moves are mechanical. The risk sits in 5a's cuts and the substrate fields, which is why 5a lands and is
checked first.

### As built

The rules of §1–§7 hold as written. The landing differs from the plan in these places:

- **Order.** `engine/web_sources` and `engine/evidence/citations` moved in 5b with the harness, not in 5d and
  5c; the harness imports both.
- **The Run layer is flat.** `engine/agent/run` holds `contract.py`, `composer.py`, `wrappers.py`,
  `bindings.py` (the connection binding), `orchestrator.py`, `request_context.py`, `lanes.py`, `effects.py`,
  `execution/` (the executor's parts: `agentspace_claim`, `close`, `driver`, `lineage`, `operations`,
  `restore`), `children/` and the substrate (`resources/`, `agent_browser/`, `agentspace.py`, `history.py`,
  `compaction.py` and their neighbours). There is no `orchestration/` package. The orchestrator is handed its
  request composer through a Protocol (`RequestContextFactory`), so it names nothing of Answer's.
- **`child_activity` is the harness's.** What a parent reads of a running Child is Child Session rendering
  that only the Child tools use: `run/children/activity.py`. The inventory's `tools/*` would have left it among
  the Modules.
- **Web needs no host.** `RunServices.hosts` is a typed mapping (`Hosts`, built with `Hosts.of`, read with a
  typed `get`) and holds one entry, `CorpusHost`. Web Search builds its tool host in `bind` from the Run's Web
  chains. Web Search and Resources read `RunServices.browser_available` in `bind` (to word a refusal and the
  read tool), and only Agent Browser's `restore` reads it too; Web Search's `restore` reads
  `run.web.search_enabled` and Resources' reads `run.resource_reader`.
- **Renames beyond §2's list.** `AnswerImagePolicy` became `RunImagePolicy` and `AnswerRuntimeControls`
  `RunRuntimeControls`. In 5e the Goals Module's `AnswerGoalService` became `GoalService`, the Schedules
  Module's port `AnswerScheduleService` became `RunSchedules`, and the harness's `answer_runtime_event_sink`
  and `drive_answer_operation` became `run_tool_event_sink` and `drive_run_operation`. Names that still say
  Answer say the Answer: the persisted and public names §2 lists, `PGAnswerGoalStore` (the adapter's store of
  the goal rows), `FinalizedAnswer` and `AnswerStream` in `engine/evidence/citations` (they hold the answer
  text). `PreparedRun` and `OrchestratorRun` never said Answer and keep their names, and `mode.ResolvedMode`,
  which 5a kept as an alias of the kernel's shape type, was removed: Answer's modules name `RunShape`.
- **Cuts beyond §7's list.** `writes_run_notes` moved from the Environment Module to the harness's
  continuation handles; `defer_cancellation`, which the executor used from RAG, moved to
  `engine/dependencies.py` and RAG imports it there; `carries_pixels`, a check on the block types of a
  request's messages, moved to `engine/ai/messages.py`, so the Research effects host and the Child runner
  import it there instead of taking it from Answer's request context.
- **A package per Module.** Each package under `agent_modules` has `module.py` (the Module) and, where the
  capability has tools of its own, `tools.py`, beside what it owns: `artifacts/publication.py`,
  `corpus/evidence.py`, `goals/goal.py` and `goal_service.py`, `profile_memory/memory.py`,
  `connections/mcp_resource_host.py`. Environment, Skills and Child Sessions have no `tools.py`: their tools
  are the kernel's and the harness's, which the Module admits and declares. The vertical's package is one
  more, with its own file names.
- **The Engine DAG, exactly.** §1 says RAG, Evidence, Markdown and Web sources depend on AI at most. As built:
  AI imports nothing of the others; RAG and Web sources import AI; Evidence imports AI and the Markdown
  grammar; Markdown imports nothing; Runtime imports only the neutral leaves (`engine.dependencies`,
  `engine.sources`); the harness imports AI, Runtime, Evidence, Markdown and Web sources.
- **Document conversion moved out after landing.** `resources/converters.py` and `docx_assets.py` are
  `engine/documents`, an Engine library on AI like `engine/web_sources`: code with no Run, Answer's admission
  and the Modules use it as the registry does, so it is not the
  harness's. The registry raises its own `ResourceConversionError` (`ResourceConversionRefusedError` for a
  terminal refusal) from the library's `DocumentConversionError`, with the same message, at its one call
  (`_snapshot_of`); `declared_charset` moved with it, and `decode_text` and the text windows stay. The contract
  is `documents-independence`.
- **Contracts.** The rules are import-linter contracts: `agent-module-independence` (the harness uses the
  libraries but not RAG, a Module, a product or an adapter), `agent-kernel-below-the-run-layer` (every
  `engine.agent` module but `run` imports nothing of `engine.agent.run`, `engine.runtime` or `engine.evidence`),
  `runtime-independence` (which now forbids the harness), `web-sources-independence`, `documents-independence`,
  `engine-does-not-import-agent-modules` and `agent-modules-below-composition` (outside the vertical block,
  with only the vertical's own line marked), `agent-modules-are-independent`,
  `only-the-corpus-module-imports-rag`, and, for Answer, `answer-independence` and
  `answer-executor-is-the-top`. The temporary ownership contracts of 5a are gone. Each fresh-interpreter probe
  checks that the path it forbids exists, and the wheel gate names the new packages and the retired ones.
  `agent-kernel-below-the-run-layer` and `tools-below-agent` list their source modules by hand, because the
  wheel gate reads a `forbidden` contract's `source_modules` as written; `tests/unit/test_import_contracts.py`
  fails when a kernel module or a Module's `tools` module is not named. `agent-modules-are-independent` is of
  type `independence`, which the wheel gate does not read: it is checked in source only.
- **One package for Answer.** `application/answer_runs` was the same use case under a second name, and "runs"
  named four things (the generic `RunService`, that package, `answer/runs` and Answer's run records). It is
  gone. The service is `application/answer/service/`, five services that `build_answers` builds into one
  `Answers` (what `Application.answers` is): `runs` (accept, continue and follow a Run), `artifacts` (Published
  Artifacts and a Run's resources), `control` (steering and Child control), `observation` (the roster,
  transcripts, overview and searches) and `feedback` (`AnswerJudgements`: the record it keeps is
  `answer/feedback.AnswerFeedback`). Their request, receipt and port types are `service/contracts.py`, the
  masking and projection of transcripts `service/transcript.py`, and the one lookup they all start from
  (`get_answer_run`) `service/lookup.py`. What a reader sees of a Run is `answer/views` (`timeline`,
  `timeline_index`, `overview`, `child_roster`, `artifacts`), `goal_rounds` and `queued_turns` are
  `answer/continuation`, the records Answer owns are `answer/records` (`envelope`, `routing`, `snapshots`, before
  `answer/runs`) and the resource resolver joined admission, images and links as `answer/resources/resolver`.
  `answer-service-independence` is deleted: `answer-independence` covers the whole package, and
  `application-no-adapters-or-inbound-transports` keeps every adapter out of it; `tools-below-agent` forbids `answer.records` where it forbade `answer.runs`; `resources-below-tools`
  ignores the resolver's one edge to the model runtime, whose Fast composer reads a Module.
- **Records.** After each part the twenty-one Answer goldens and the tool-order records were byte for byte as
  step 0 recorded them. Logger names follow module paths and changed.

### Later

- `engine.runtime`'s agent-specific records (`settlements.py`, `agentspace.py`) could move into the harness
  once `RunStore`'s ports no longer name them.
- The plan's persisted `answer_shape` key could be renamed with the next plan schema change.
- A second kind of agent Run decides whether the executor's parts become a shared executor (§3).
