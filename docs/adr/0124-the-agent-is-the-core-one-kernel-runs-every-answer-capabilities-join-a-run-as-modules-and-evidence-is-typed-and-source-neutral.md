# ADR 0124 — the agent is the core: one kernel runs every Answer, capabilities join a Run as Modules, and Evidence is typed and source-neutral

**Summary / 摘要**

The agent kernel runs every Answer: there is one kind of Run, an agent on one durable runtime, and the caller's only
choice about how it runs is its effort. Three decisions keep the agent, and not retrieval, at the core. Evidence is a typed, source-neutral record owned by
`engine/evidence`: a source maps its own result to `PassageItem`s and `GraphItem`s, retrieval knows nothing of
them, and one projection writes the public `contexts` rows. Each capability a Run may hold is an Agent Module
behind one contract: `admit` decides at the door whether the Run holds it and pins what it depends on, `declare`
gives its tools and prompt sections, `bind` builds the tools from the Run's services. The registry is one ordered
tuple, and its order is the order of the tools. What every Run is built on is the Run's substrate, not a Module,
and a Module is in-process composition, not a plugin platform. The Plan states the tools the Run holds and the
policies it runs under, and nothing that makes one Run a different kind from another.

agent 内核运行每一个 Answer：只有一种 Run，即同一个持久化运行时上的 agent，调用方对它怎样运行的唯一选择是 effort。三项决定让 agent 而不是检索处于核心。
Evidence 是 `engine/evidence` 拥有的带类型、与来源无关的记录：各来源把自己的结果映射成 `PassageItem` 和 `GraphItem`，检索不认识它们，
由一个投影写出公开的 `contexts` 行。Run 可以持有的每种能力是一个 Agent Module，契约只有一个：`admit` 在准入时决定 Run 是否持有它并钉住它依赖的事实，
`declare` 给出工具和提示段落，`bind` 用 Run 的服务构造工具；注册表是一个有序元组，其顺序就是工具的顺序。每个 Run 都依赖的底座是 Run 的 substrate，
不是 Module；Module 是进程内组合，不是插件平台。Plan 声明 Run 持有的工具和它运行所依据的策略，不再声明任何让一个 Run 成为另一种 Run 的东西。

## Status

Accepted and implemented.

## Context

**One kernel runs every Answer.** The Agent Session runtime (`engine/agent/session`) persists each provider request
before it calls the provider and recovers by replaying effects. Every Answer runs as an Operation on it, as the one
kind of Run there is: the agent, with the tools its Modules gave the Run. A caller chooses how hard it thinks
([ADR 0014](0014-caller-chosen-agent-effort.md)), not what kind of Run it gets. A capability a Run gains is gained by
every Run, because there is no second path to keep in step with it.

**Evidence belongs to source material, not to retrieval.** The domain language defines Evidence as citable,
run-scoped source material, whatever produced it. A record shaped like retrieval's rows would make every other
source dress as a corpus chunk to be admitted and would make the answer side import RAG, while `engine.rag` and
`engine.agent` import each other in neither direction.

**Capabilities are units, not switches.** A closed composition function with one switch per capability interleaves
their tools and prompt sections, and the declarations of some capabilities read whether another is present:
`read_resource`'s schema depends on the browser, the browser's on the environment, `materialize` on Resources,
`read_resource`'s text on Artifacts, and the file tools' text on Skills. What a Run depends on is pinned at the door
([ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)), so a capability needs one
place that decides, pins and declares it.

## Decision

### 1. Evidence is a typed, source-neutral record with an owner of its own

`engine/evidence` holds what every source's material becomes:

- `EvidenceItem` is `PassageItem | GraphItem`, both frozen. A `PassageItem` is one citable window of text from one
  document: `chunk_id`, `reference_id` (the number the model cites the document by), `text`, `page`, `relevance`,
  a `source` (`SourceRef`: a source `kind` that the producer chooses (`corpus`, `web_search`, `web_attachment`),
  the document's name and id, and its metadata as ordered pairs), an optional `visual` (`VisualRef`, never bytes)
  and its `provenance` (the corpus workspace, and the Child Session and call it came through). A `GraphItem` is an
  entity or relationship kept as its source returned it.
- Pixels are run-local and are never written: a stored passage keeps that it had a picture (`VisualRef.recorded`).
  A stored passage may still say whether the answer model was sent its picture (`sent`); the key is no part of the
  passage and is read past, as is `answer_image_sent` on a stored evidence image.
- `EvidenceLedger` (`engine/evidence/ledger.py`) is one Run's factual memory: it admits items, numbers sources,
  renders excerpts (`engine/evidence/render.py`), serializes to and from JSON (`engine/evidence/codec.py`), and merges
  a Child's state. A graph row is identified by its whole public row, the Child it came through included, so an entity
  that two Children found appears twice in the merged ledger. The citation indexer, citation parsing, validation and
  finalization are `engine/evidence/citations`.
- The ledger records how each source was reached (`SourceReach` in `engine/evidence/access.py`). A Skill that
  declares a source-access file in its frontmatter has the runtime keep that file current in the Run's workspace
  after every call (`engine/agent/run/source_access.py`); the composer applies this to every tool it binds, so no
  Module does.
- One projection, `public_contexts` (`engine/evidence/public.py`), writes the public row shape for the canonical
  Answer result and for `/retrieve`. It writes the keys the public payload carries, among them ledger bookkeeping
  that reaches the client (`_workspace`, the Web and attachment pseudo-workspaces, `_child_lineage`, the metadata a
  source passed through). Removing them is a versioned API change of its own.

`engine.evidence` imports no retrieval, kernel, Application or adapter code (`evidence-independence`), and
`engine.rag` does not import it (`rag-module-independence`): retrieval is a library that knows nothing of
answers. The corpus Module maps a `RetrievalResult` to items (`agent_modules/corpus/evidence.py`), for every Answer
and for `/retrieve` alike; Web Search, Resources and the other Modules admit their own passages as what they are.

The ledger's durable state is read in the middle of a Run (`restore_ledger_state`), so a version check there would
come too late. The prepared input pins `EVIDENCE_SCHEMA_REVISION`, and `validate_active_answer_input` refuses a Run
whose revision is not the current one before the attempt reads anything: the executor settles it as
`incompatible_answer_run`, the same kind that refuses a changed context policy or a Plan of another schema version.
No reader for another revision is kept.

### 2. A capability joins a Run as an Agent Module

An **Agent Module** is one capability a Run may hold, behind one contract (`Module` in
`engine/agent/run/contract.py`, composed by `engine/agent/run/composer.py`): corpus search, Web Search, Resources,
the Agent Browser with its accounts and mailbox, the environment's file and `bash` tools, the owner's other
conversations, Artifacts, Child Sessions, Profile Memory, Personal MCP Connections, Goals, Schedules and Skills.
Each is one package under `agent_modules/`;
[ADR 0128](0128-the-agent-harness-owns-the-run-capabilities-plug-into-it-as-modules-and-answer-is-a-product-use-case-on-top.md)
says what the harness, the Modules and Answer each own and what each may import.

The registry is one explicit, ordered tuple of Module instances that the composition root builds (`_compose.py`).
A deployment's own Module takes its place there and nowhere else. The tuple's order is the order of the tools a Run
is offered: every Module's tools are contiguous, so concatenating the Modules in registry order gives the order and
no tool carries a rank. The Module that words the group that closes the Child guidance's sentence, Skills, stands
last.


**What a Module is.** A Module has a `key`, and a Run holds it when its key is among the Run's pins. Its parts:

- **Admission** (`admit`, async). Given the `Door` (the owner and caller, whether a person started the turn, what
  the Run's models and Web chains state, the Agent Session the Run continues), it decides whether the Run holds
  the Module and returns its pin, with what to store under the keys of the prepared input. Acceptance asks each
  Module once, before the Run costs a model call, and asks again only the Modules whose answer can go stale
  between two attempts (`RereadingModule`; the Connections), so a refused Run spends no call and a retry after a
  stale binding reads no policy twice. Connections alone also return the bindings written in the acceptance
  transaction. `restore` reads the pin back from the prepared input in whichever process executes the Run.
- **Resolution** (`resolve`, optional, async). A Module that must read the world before the Run composes, once per
  attempt in registry order, says so: a Connection's tools restored under the worker's claim, whether the owner's
  memory may still be used, the goal round this turn is, the messages that came to its conversation. Its answer
  reaches `restore` and `bind` through `RunFacts.resolved`. A Run whose pin cannot be held is refused here as
  incompatible, before a model call.
- **Declaration** (`declare`, pure). The set of held Modules is computed first and every `declare` reads it
  (`Shape.held`), because declarations depend on one another. The door builds the Plan from declarations without
  binding anything.
- **Execution** (`bind`). Pure and repeatable, because a Run's tools are bound for its own Session and again for
  every Child Session, and it acquires nothing. It reads the Run's services (`RunServices`); the one thing a Module
  gives another is typed (`Bound.subject_preparers`, the preparations a Skill's subject names, which the Modules
  bound after it receive). `restore` is total over pins: a Module whose capability is gone from this process says
  what the Run then holds. Schedules answers its tools as unavailable (the Run asked for them and no process need
  have them). A Run whose Connection bindings cannot be restored, or whose owner's memory is no longer usable, is
  refused as incompatible, because its accepted Plan names tools this process cannot compose
  (`validate_pinned_agent_run_plan`).
- **Close** (`ClosingModule.close`, optional). What a Module must let go of when the Run ends is not something
  `bind` took but something the Run's execution did with it, so `close` belongs to the Run: it runs once, from the
  pin and the Run's own substrate, in the reverse of registry order, after the Resource registry and the browser
  close and before the sandbox. A Child never closes anything, because `bind` took nothing.
- **A process part**, only where a capability must act on the process itself: the read-only layers it mounts into
  the sandbox (`DeclaredLayer`, each naming its volume), background work it starts, and a `stop` and a `close`. It
  is a `ProcessPart` (`application/process_parts.py`) that the composition root builds. The Application starts the
  parts with the process, stops them in reverse before the Run coordinator stops, and closes them in reverse after
  Agent execution closes, so a Run still draining may still ask. None of the core's Modules has a process part or
  a `close`. A capability's configuration is a typed section of the configuration model
  (`application/config/sections.py`), and health stays in the composition root.


**What a Module contributes.** Its tools in the order it declares them, each with the traits that would otherwise
be a wrapper applied by name (`ToolTraits`: evidence-backed, spill-bounded, records its execution);
`apply_traits` applies them as the tool is bound. Prompt sections (`PromptSection`), each shown when the Session's
final tool set holds one of its tools, so a Child that narrowed a tool away is not told what it was for. Reference
sections (`ReferenceSection`), data a request carries after the transcript, in a message of its own and never in
the system prompt: a Connection's instructions reach only a Session that holds a tool the Module gave it. The
Child guidance's sentence about the tools a Child may not hold is part of every provider request, so each Module
contributes its fragment verbatim (`ChildExclusion`) and the registry assembles the sentence at every composition
(`child_guidance_sentence`); the process checks it once at start (`check_child_sentence`), which stops the process
when a Module stands where the sentence cannot parse.
A Child never holds a tool the registry's Modules keep from it
([ADR 0025](0025-a-child-inherits-capability-not-authority.md)). A snapshot of the declared and bound tools, the
Plan's digest and the hashes of the prompts of each recorded composition of a Run pins the order, because the Plan
sorts its tools by name and its digest alone would not see a reordering (`tests/unit/test_tool_order.py`).

**What is not in the registry.** What every Run is built on, acceptance included, is the Run's
substrate and not a Module: the Resource registry, the Run's Web chains and browsing session (the registry's
extract chain needs both before any tool is bound), the Agentspace and execution environment, spill and output
stages, the access scheduler, the Evidence ledger, the delivery ledger, the Skills catalog's facts (protected
digests, sealed artifacts), the protected-text index and the trace. A Module reads them through `RunServices`. The
kernel and the harness keep Child Sessions, compaction, steering and the Tool batch (adjacent read-only calls run
at once and settle in source order,
[ADR 0029](0029-read-only-calls-run-at-once-and-settle-in-source-order.md)): they are how a Run runs, not something
it holds. The tools of Child Sessions are the harness's (`engine/agent/run/children`); the Child Sessions Module
declares them, and binds them from the Run's subagent host, where they stand in the registry's order, between those
of Artifacts and Profile Memory.

**What a Module is not.** DlightRAG is a self-hosted product whose administrator is the operator who built the
image. A Module is in-process composition inside that one image, the shape peer agent SDKs give tools and hooks.
There is no entry-point discovery, no version negotiation between Modules and the core, no isolation of one Module
from another, no hot loading or unloading, and no solver for dependencies between Modules. Each of those answers a
third party shipping code into someone else's deployment; if that comes to happen, it is a new decision with its
own record. The test for every field of the contract is the same: a capability needs it to take its place in a Run
without a switch in shared code.

### 3. One kind of Run on one runtime

Every Answer runs as an Agent Operation under `AgentSessionRuntime`, driven by one driver, `AgentRunDriver`
(`application/answer/execution/driver.py`), on the effects the harness gives it (`RunRuntimeEffects` and the
orchestrator that composes the Run's tools). The durable Operation state, recovery, the compaction mechanism
(`CompactionCoordinator`), cancellation and trace belong to the kernel, and the Run's request is composed by one
context assembler (`application/answer/context.py`).

**A Plan states what the Run holds.** `AgentRunPlan` is the tools the Run's Modules composed, the model role, the
model's identity and profile, the prompt and context policy revisions and the bounded policies of a Run: two
provider attempts, a limit of compaction attempts, and the queued steers and follow-ups it may hold. Its schema
version (4) is part of what is pinned: a Run accepted under another version is refused as incompatible. Acceptance pins one Plan, so nothing is decided after the door, and a Run without its Plan is
refused as incompatible. The executor composes the Run's tools and compares them with the Plan before any effect.

**Failures are typed.** The kernel's effects raise only kernel exceptions, so a record that cannot be written or a
failed model call ends the Operation and never faults the Session. The Operation fails with a kernel kind, and the
harness turns that kind into the public kind and message the Run fails with (`incomplete_operation_error`, in
`engine/agent/run/execution/operations.py`; Answer's classification, `public_answer_failure`, covers what is raised
outside an Operation):

- `context_overflow`: the Host found the request over the model's input limit before it was sent, and the Run fails as
  `answer_input_overflow` with the figures, by name;
- `provider_context_overflow`: the provider refused the request as over its window and nothing earlier is left to
  summarize, so asking again would ask the same thing: `answer_context_overflow`;
- `output_truncated`: the provider ended a turn at its output limit before any text or call, and no compaction can
  leave it more room (one that can is run, and the turn is asked again from the shorter history, which is a different
  request each time): `answer_output_truncated`;
- `compaction_failed`: every attempt to compact failed, and the Run fails as `answer_compaction_failed`. The reader is
  told in static words (the Web localizes them); the log and the Operation's detail keep every attempt's reason;
- `model_connection_revoked`, for a revoked Connection.

A transient provider failure, or a transient failure of a dependency elsewhere, defers the Run. A database connection
that drops, or a transaction PostgreSQL rolls back beside another, at the Session store's commit defers the Run as the
`database` dependency, a component of `/health`, and never faults a Session.

- **Compaction cuts at a turn's question or at a tool exchange** (`compaction_starts`, in
  `engine/agent/session/fold.py`), and never between a call and its result: a conversation answered without tools
  compacts like any other, and a User Entry that arrives inside a batch of calls is no boundary.
- A provider's context overflow starts the kernel's compaction (the pending compaction remembers that the provider asked
  for it), up to the Plan's `compaction_attempt_limit`, each attempt with a shorter retained tail, and then asks again.
  A tail that keeps the whole history asks the summarizer for nothing and is tried again shorter. If nothing is left to
  summarize, or the shortest tail still keeps everything (a first turn, or a conversation already summarized as far as
  it goes), the Run ends as `answer_context_overflow` and the refused request is not sent again.
- A history over the compaction trigger that the provider has not refused, and that cannot shrink, goes on as it is,
  and a request that cannot fit still fails on the hard input limit, by name.
- **One rule for a question nobody answered.** A turn that failed or was cancelled leaves its User Entry
  unanswered. Every fold of a Session's history (the agent's working fold, a Child's snapshot, compaction
  transcripts) applies one rule through `fold_entries`, in `engine/agent/session/fold.py`
  (`superseded_questions`): an unanswered question is left out once another question has come after it, except the
  unanswered question directly before the last one, which is the turn the last one continues. The last question is
  never left out.

## Considered options

- **Everything a Run uses is a Module, the substrate included,** is not adopted because the registry, the
  Agentspace, spill, the ledgers and the protected-text index are used by acceptance and by every Module;
  as Modules they would be required by all the others and optional for none, a substrate with extra ceremony.
- **Modules as separately installed distributions found through entry points** are not adopted because one deployer
  builds one image, and an explicit tuple is discovery enough.
- **`engine.rag` producing `EvidenceItem` directly** is not adopted because it would make retrieval depend on the
  answer side's model of citation; the mapping in the corpus Module leaves `engine.rag` free of it.
- **Adopting a framework's plugin or tool model** is not adopted because
  [ADR 0122](0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md) keeps the
  kernel ours, and the Module contract follows from that kernel's durability (pins at the door, effects with
  replay policies, pure preparation). Tool declarations keep their MCP-compatible shape, so an MCP server is one
  more Module and not a second kind of thing.

## Consequences

- An Answer Run has an Agent Operation, so traces and the Inspector show it as one turn. A provider context
  overflow compacts and asks again, and `/health` names the `database` component while a dropped connection or a
  rolled-back transaction at a Session commit defers a Run.
- A Run accepted under a contract this process cannot execute (another Evidence schema revision, another context
  policy revision, a Plan of another schema version or none) is settled as `incompatible_answer_run` and never
  blocks the process from starting.
- The provider requests and canonical results of whole Answers are recorded as goldens.
  `tests/unit/test_answer_goldens.py` drives real Runs through `AnswerExecutor` on a scripted provider and compares
  every model request, the retrieval calls, what the client saw and the canonical result with the files in
  `tests/fixtures/answer_goldens/`; a change to any value of a request sent to a provider (compared as parsed JSON,
  not as the bytes an SDK serializes) or to a field of the public result fails there and names where. The tool-order
  record covers the tools and prompts of each recorded composition. A change that is intended re-records them with
  `DLIGHTRAG_UPDATE_GOLDENS=1`.
- A new capability is a package under `agent_modules/` and one entry of the registry, without a switch in shared
  code. Retrieval is a library: the corpus, ingestion and LightRAG know nothing of the agent, Evidence or the
  Modules.
