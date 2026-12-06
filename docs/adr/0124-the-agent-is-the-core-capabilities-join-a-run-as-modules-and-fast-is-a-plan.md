# ADR 0124 — the agent is the core: capabilities join a Run as Modules, Evidence is typed and source-neutral, and Fast is a plan on the one kernel

## Status

Accepted, 2026-12-04, revised the same day after two independent design reviews (one on the kernel and
Evidence, one on the Module contract and the landing plan), and trimmed once more against the product's
positioning before step 1 (see [What the Module contract is not](#what-the-module-contract-is-not)). All
five steps have landed; [Step 4 as built](#step-4-as-built) lists where the split differs from the plan,
and [Later](#later) what it left.

[ADR 0128](0128-the-agent-harness-owns-the-run-capabilities-plug-into-it-as-modules-and-answer-is-a-product-use-case-on-top.md)
amends where §2 and §4 put things: the harness, not Answer, owns the Module contract, the Run substrate and
the executor's parts; the Modules live in their own zone; Answer is an Application use case.

It replaces the mechanism of [ADR 0020](0020-uniform-environment-fast-inert-workspace.md) (a Fast Answer
that runs outside the Agent Operation and imitates Research's environment piece by piece) and keeps every
property that ADR states: Fast and Research share one environment contract and differ only in capability.
It builds on [ADR 0122](0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md),
which kept the agent kernel ours; this ADR puts that kernel under every Answer. It keeps
[ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md) (what a Run depends on is
pinned at the door), [ADR 0029](0029-read-only-calls-run-at-once-and-settle-in-source-order.md),
[ADR 0015](0015-prompt-prefix-stability-and-cache-anchored-accounting.md), and the public
`auto | fast | research` Answer Mode.

Everything here is core, with no vertical content, so it reaches DlightRAG in its next export.

**摘要**：现在的分层底子是对的（import 契约保证 `engine.agent` 和 `engine.rag` 互不依赖），但还没做到"以 agent 为核心、
RAG 是插件"，有三处挡着：(1) 两条回答路径：Fast 不走 Agent Operation，有自己的 `FastSessionHost`（849 行），`engine/answer`
里有 78 行按模式分叉，ADR 0020 就是两条路漂移后再一项项补齐的记录；(2) Evidence 是 RAG 的无类型行（`dict[str, Any]`），
Answer 有 19 个模块直接 import RAG，web 结果要伪装成语料块才能进账本；(3) 工具组合是 18 个开关的封闭函数，组合顺序交错，
vertical 内容夹在共享代码的标记里。**决定**：(a) 新 owner `engine/evidence`，Evidence 成为带类型、与来源无关的记录，
RAG 不认识它，由语料模块映射；`/retrieve` 和 Answer 对外的 `contexts`/`sources`/引用逐字不变，图谱行保留原始行。
(b) 每种外部能力以 **Agent Module** 接入：进程级阶段（配置段、沙盒挂载层、启停与健康）、准入时 `admit`（异步，按有效模式集
钉住所需事实，沿用现有 pin 键）、执行时 `bind`（纯、可重复，按注册表顺序绑定，少数依赖经绑定上下文传递，对 pin 是全函数）、
按最终工具集产出系统段落和参考消息；工具顺序就是注册表顺序（每个 Module 的工具今天本来就连续），不需要 rank。Run 的底座（资源登记、工作区、spill、账本、trace、交付账本）
归 Answer 所有，不是 Module。契约放在 `engine.answer`，注册表是一个显式的有序元组，vertical 的 Module 占其中一行（带标记），整包导出时剔除。按产品定位（自托管、单运维者），Module 是同一镜像内的组合，不是插件平台：不做入口点发现、版本协商、模块隔离、热加载或依赖求解。
(c) 统一的是**运行时**（持久化、恢复、compaction 机制、trace），不是提示词：plan 带一个 **answer shape**（请求组装方式、
历史投影、compaction 目标、模型调用方式），Fast 的 shape 就是今天的 Fast。Fast 的检索放在第一次请求组装里：先按 Fast 的目标
compact，再检索，再按 Fast 的规则打包，打包后的证据和请求快照在同一事务落库，之前崩溃就整段重做。证据不进 Session Entry。
目标是 Fast 的线上请求逐字节不变，做不到的地方逐条列出再决定。删掉的是 Fast 的那套持久化宿主（`FastSessionHost`、Fast Stages），
不是 Fast 的提示词。分五步落地（第 2 步再拆成 2a/2b），每步用执行层录制的请求字节和规范结果做前后对照。

## Context

### What already holds

The layering contracts in `pyproject.toml` already keep the kernel and retrieval apart: `engine.agent` may
not import `engine.rag`, `engine.answer`, `engine.runtime`, `dlightrag_memory` or `lightrag`, and
`engine.rag` may not import `engine.agent`, `engine.answer` or `engine.runtime`. The kernel is the largest
Engine owner (about 87,000 lines under `engine/agent`, against about 40,000 in `engine/answer` and 13,000 in
`engine/rag`), and in Research it already reaches retrieval as a tool: `answer/tools/search.py` calls a
`KnowledgeRetrieval = Callable[[str], Awaitable[RetrievalResult]]` beside Web Search, Resources, the browser,
Profile Memory, Skills, MCP resources and Child Sessions. Every provider adapter already omits `tools` and
`tool_choice` from a request with no tools (`openai_compatible.py`, `openai_response.py`,
`gemini_native.py`), so a plan with no tools is valid on the wire.

Some capabilities are already shaped like modules. `dlightrag-memory` is its own distribution with its own
schema and a stdio MCP surface. Personal MCP Connections arrive as injected tools. Skills load progressively.

### What keeps the agent from being the core

**There are two Answer paths.** Fast runs `AnswerOrchestrator._fast_answer_stream`, which retrieves and then
calls `AnswerSynthesizer.generate_stream`; its durability is `FastSessionHost` (`answer/fast/session_host.py`,
849 lines), with its own `accept`, `commit_compaction`, `complete` and `fail`, and a `HostTurnReservation`
register on the Session, beside the kernel's `AgentSessionRuntime`. `AnswerExecutor` (3,712 lines) and the
orchestrator (1,530 lines) branch on the mode throughout: 78 lines of `engine/answer` read `resolved_mode` or
compare it with a mode, 45 of them in those two files. ADR 0020 is the record of what two paths cost: a mode
change dropped the Agentspace, Fast never saw Profile Memory, and Fast compaction cleared the fields Research
had written, and each was fixed by making Fast imitate Research one more piece at a time.

**Evidence is retrieval's untyped row.** The domain language defines Evidence as citable, run-scoped source
material, whatever produced it. The code defines it as LightRAG's shape: `ContextRow = dict[str, Any]`
(`rag/retrieval/models.py`) and `RetrievalContexts = dict[str, list[ContextRow]]`
(`rag/retrieval/results.py`), keyed by `chunks`, `entities` and `relationships`. The ledger
(`answer/evidence.py`), the excerpt renderer, the citation indexer and the finalizers all take these dicts, so
19 modules of `engine/answer` import `engine.rag`, 12 of them for `RetrievalContexts`. Every other source
dresses up as a corpus chunk to get in: `web_context_rows` gives a Web passage a `file_path` that is the page
title, a `full_doc_id`, and a `_workspace` that names a pseudo-workspace. Ledger bookkeeping rides in the same
dict under private keys (`_workspace`, `_evidence_key`, `_carried_by_tool`, `_child_lineage`,
`_has_visual_asset`), and some of them reach the public payload. `/retrieve` is not retrieval alone either:
`application/retrieval/_answer_projection.py` projects its result through `build_sources`,
`project_source_payloads` and `project_contexts_for_client` in `engine/answer`.

**Composition is a closed list of switches.** `research_tool_declarations` takes 18 keyword switches and
puts the knowledge-base search first unconditionally. Its order interleaves capabilities (Resources, the
browser, Connections, part of the environment's tools, `materialize`, the rest of them, Artifacts, Child
Sessions, memory, Goals, Schedules, the vertical's tool, Skills), and declarations depend on one another
(`read_resource` is rendered when the browser is present, `view` exists with Resources or the environment,
`materialize` needs both, `attach_artifact` needs the environment and Artifacts). The system prompt has seven
capability sections switched by the final tool set of each session, after a Child's narrowing. Cross-cutting
wrappers are applied by tool name (`_ledger_backed`, `_recording_execution`, `_bounded_injected_result`). The
executor builds the orchestrator with 26 keyword arguments. Pins are spread over the prepared input's top-level
keys, the Run's Connection bindings, and the plan's tool names. The vertical is reached from shared code in 61
marked places across 9 source files (654 lines), among them process start and stop, the sandbox's declared
layers and a configuration section.

### What is not known yet

The local database holds four Answer Runs, all Research (resets cleared the history), so there is no measured
Fast latency to hold a change against. Step 0 records one before anything moves.

## Decision

### 1. Evidence is a typed, source-neutral record with an owner of its own

A new Engine owner, `engine/evidence`, holds what every source's material becomes:

- `EvidenceItem`, frozen and typed: a stable `key`; a `source` (`SourceRef`: a source kind a Module registers,
  the document identity, title, URI and download locator); a `locator` (page, chunk index, region); the `lane`
  it is shown in (`passage` or `graph`); its `text`; an optional `visual` (a `VisualRef`, never bytes); its
  `provenance` (admission origin, acquisition, the corpus workspace when there is one, the Child lineage); and
  the structural facts finalization needs (for example, a chunk that is only headings). A `graph` item also
  keeps its source's row as an opaque value, because entities and relationships reach the public payload as
  they are.
- The ledger, the citation indexer, citation parsing, validation and finalization, excerpt rendering and the
  image budget, moved from `engine/answer` and changed to speak only `EvidenceItem`. The ledger's bookkeeping
  becomes fields of the ledger, not keys in the record.
- One projection from `EvidenceItem` to the public row shape, used by the canonical Answer result and by
  `/retrieve`. It writes today's keys, including the ones that are bookkeeping today (`_workspace`, the Web
  and attachment pseudo-workspaces, `_child_lineage`, the passed-through `metadata`), so `contexts`, `sources`,
  citation markers and `/retrieve` output stay byte for byte what they are. Cleaning those keys out of the
  public payload is a separate, versioned API change, not part of this ADR.

`engine.evidence` imports nothing from `engine.rag`, `engine.answer`, `application` or `adapters`, and
`engine.rag` does not import it: retrieval stays a library that knows nothing of answers. The corpus Module
maps a `RetrievalResult` to `EvidenceItem`s; the Web, Resource and MCP Modules map their own results and stop
pretending to be chunks. Child merging keeps today's behaviour, including an entity that two Children found
appearing twice; changing that is a behaviour change to be decided on its own.

The ledger's durable state is read mid-Run (`restore_ledger_state`), so a version check there would come too
late. The prepared input pins an evidence schema revision, and `validate_active_answer_input` refuses a Run
whose revision is not the current one, at the door, as `incompatible_answer_run`, the path that already exists
for a changed model binding. No reader for the old shape is kept.

### 2. An external capability joins a Run as an Agent Module

An **Agent Module** is one capability that a Run may hold, behind one contract. The contract lives in
`engine.answer` (`engine/answer/modules`), and so do the Modules over the core's own capabilities: they are
Engine code over Engine owners. The vertical's Module lives in `dlightrag/modules/<its name>`, with its
process wiring in a vertical-only composition file beside `_compose.py`; both are in the export's vertical
paths. The registry is one explicit, ordered tuple of Module instances in the composition root; the
vertical's entry is one `vertical: line`, so the export leaves it out and no other shared file names it.
Import contracts: `engine` does not import `dlightrag.modules`; `dlightrag.modules` does not import
`adapters`, the composition root, or a driver (`asyncpg`, `fastapi`, `mcp`, `playwright`, `opensandbox`).
The contracts that name moved files change in the same commit as the move.

*Where this landed differs, by [ADR 0128](0128-the-agent-harness-owns-the-run-capabilities-plug-into-it-as-modules-and-answer-is-a-product-use-case-on-top.md) (2026-12-05): the contract, the composer and the substrate live in
the agent harness, `engine/agent/run`; the Modules of the core and the vertical's live together in
`agent_modules/<name>`, one package per capability, and import no other Module; the registry is still the
one ordered tuple in the composition root. The paragraphs below say where each thing stood on 2026-12-04.*

**What stays out.** What every Run is built on, Fast and acceptance included, is the Run's substrate, owned
by `engine.answer` (the harness's Run layer since ADR 0128): the resource registry, the Run's Web chains and browsing session (the registry's extract
chain needs both before any tool is bound), the Agentspace and execution environment, spill and output
stages, the access scheduler, the Evidence ledger, the delivery ledger, the Skills catalog facts (protected
digests, sealed artifacts), the protected-text index and trace. The kernel keeps Child Sessions, compaction,
steering and the Tool batch: they are how a Run runs, not something it holds; Child Sessions keep a place in
the registry's order only because their tools sit between Artifacts' and Profile Memory's.

**What a Module is.** Today's switches become Modules: corpus (over `engine.rag`), Web Search, Resources
(the tools over the substrate's registry), the Agent Browser with Agent Accounts and the Agent Mailbox, the
environment's file and `bash` tools, Artifacts, Profile Memory, Personal MCP Connections (tools, resources and
server instructions), Skills, Goals, Schedules, and the vertical's Module. Its parts:

- **Admission** (`admit`, async). Given the caller, the valid mode set and the Runtime Policies, it decides
  whether the Run holds it and returns its pin, written under today's prepared-input keys, and, for
  Connections alone, the bindings written in the acceptance transaction with their stale-binding retry.
  `restore` reads the pin back from a prepared input, replacing today's `*_pinned` helpers. The pins keep
  their keys and the plan's serialization does not change.
- **Declaration** (`declare`, pure). Declarations depend on one another in a cycle (`read_resource`'s schema
  on the browser, the browser's on the environment, `materialize` on Resources, `read_resource`'s text on
  Artifacts), so the set of held Modules is computed first and every `declare` reads it. The door builds the
  plan from declarations without binding anything.
- **Execution** (`bind`). Pure and repeatable, because a Run's tools are prepared more than once (the pin probe,
  validation, every Child spawn). It reads the substrate's services and the held set; the one service a Module
  gives another is typed (the vertical's subject preparers for Skills). `bind` is total over pins: a Module
  whose capability is gone from this process says whether the Run then holds an unavailable stand-in
  (Schedules, the vertical), or is refused as incompatible (Profile Memory, Connections). `bind` acquires
  no resource. A Module may close what its Run's execution did with it, once the Run ends: `close` belongs to the
  Run, runs once from the pin and the Run's substrate, and the Modules close in the reverse of registry order,
  before the environment.
- **Process**, only where a capability must leave shared files: the `DeclaredLayers` it mounts into the
  sandbox, each naming its volume, and a `stop` (background work, before the Run coordinator stops) and a
  `close` (bindings, after Agent execution stops), the two points today's code uses. Configuration sections
  stay typed fields of the configuration model, behind markers where they are the vertical's; health stays in
  the composition root. Only the vertical's Module has a process part in this step.

**What a Module contributes.** Tools in the order it declares them, with their traits as declaration fields
(evidence-backed, spill-bounded, records its execution, may a Child hold it), so no wrapper is applied by name.
Tool order is the registry's order: every Module's tools are contiguous today, so concatenating Modules in
registry order reproduces it exactly and no rank is needed. A snapshot of the declared and bound tools for each
Run shape holds it (the plan sorts tools by name, so its pin alone would not see a reordering). System sections,
each shown when the session's final tool set holds one of its tools, and reference messages. The Child
guidance's sentence about the tools a Child may not hold is part of the provider request, so each Module
contributes its fragment of that sentence verbatim and the registry assembles it, process-wide as today.

#### What the Module contract is not

DlightRAG is a self-hosted product whose administrator is the operator who built the image. A Module is
in-process composition inside that one image, the shape peer agent SDKs give tools and hooks, not a plugin
platform. So there is no entry-point discovery, no version negotiation between Modules and the core, no
isolation of one Module from another, no hot loading or unloading, and no solver for dependencies between
Modules. Each of those answers a third party shipping code into someone else's deployment, which no one does
here; if DlightRAG users come to do it, that is a new decision with its own record. The test for every field of
the contract is the same: today's code needs it to take a capability out of a shared file.

### 3. One runtime under every Answer; Fast keeps its shape

Every Answer runs as an Agent Operation under `AgentSessionRuntime`. The Answer Mode stays what callers see,
`auto` still routes, and the Web toggle is unchanged. What is unified is the runtime: durable Operation
state, recovery, the compaction mechanism, cancellation and trace. What is not unified is the prompt.

**A plan carries an answer shape.** `AgentRunPlan` gains the fields that make an Answer what it is, each a
choice the kernel calls through: the request composer (Research's, or Fast's system prompt, Evidence placement,
Profile Memory after the current message and clock line), the history projection (Fast projects the
conversation only, with no re-readable handles), the compaction targets (Fast's planner and generation
targets), the model call (Fast's completion call and reasoning settings, or the agentic tool call), and the
tools. Research's shape is today's Research; Fast's shape is today's Fast with no tools. Acceptance pins a plan
for every mode in the valid mode set, so `auto` routes between pinned plans and nothing is decided after the
door.

**Fast's retrieval is part of its first request.** The kernel already persists each provider request before it
calls the provider. For a Fast plan, assembling the first request is: decide compaction against Fast's targets
first (through the kernel's compaction states, so the retrieval planner reads the compacted history, as it
does today); retrieve, with the query planned as Fast plans it (`preserve_query` unset); pack under Fast's
rules (fit the whole assembled request, drop the reranked tail whole, never truncate or reorder, which is not
what `take_admitted_text` does for Tool results); and commit the packed ledger, with the traces retrieval and
packing reported, together with the request snapshot in one transaction (the ledger travels in the snapshot's
`host_delta`). The raw `RetrievalResult` is not stored: nothing after the commit reads it, because the answer is
finalized against the packed ledger. Until that commit nothing is settled, and a crash before it repeats the
assembly, which only reads. Evidence images must be in that request snapshot or loadable again by key, because
the ledger's durable rows drop image bytes, so a durable row keeps that its passage had a picture and a picture
the model was sent keeps its passage citable; step 0 records a crash at this point to prove it. The packed
Evidence lives in the request, not in the Session: the User Entry stays the question, so a later turn's history
sees questions and answers, as today. The General Knowledge Notice is still written at the head of the stream
when the read admits nothing. Profile Memory recall is unchanged.

**The target is Fast's wire request unchanged, byte for byte, and it is.** Fast keeps its model call: the same
`CompletionModel` stream, with the same messages, `max_tokens`, model kwargs and reasoning settings, so the
expected differences in the call path did not appear, and the expected difference is none. Step 3 compared every
recorded Fast request and client event before and after: `requests` and `client_events` of all nine Fast cases
that existed before are identical, and so are `trace.usage` and the compaction trace keys. "Identical" is
JSON-equal: a request snapshot round-trips through `canonical_json`, which sorts keys, so the records compare as
parsed JSON, not as the text a provider's SDK serialized. What the records do differ in:

| Case | Field | Before | After | Why |
|---|---|---|---|---|
| every completed Fast Run | `trace.agent_operations` | `[]` | one record: `purpose: fast`, `status: completed`, the Operation's usage | A Fast Run has an Operation now |
| `fast_crash_recovery` | first Run's outcome | `failed:ANSWER_STREAM_FAILED` | `lease_lost` | A write by a fenced worker is refused and the Run is left for its next claim, not reported as a stream failure |
| `research_child`, `research_child_restored` | a result chunk's `image_url` and `thumbnail_url` | absent | present | A durable Evidence row now keeps that its passage had a picture, which it dropped with the bytes, so a restored ledger states the picture the Run that wrote it showed (the same change lets a picture the answer model was sent keep its passage citable) |

`fast_with_compaction` is unchanged apart from the first row: the question being answered does not spend the
retained tail's budget, as before, so `accounted_after` is the 8,048 it was. Three cases are new:
`fast_crash_after_commit` (a worker lost after the request committed: nothing is retrieved again, the very request
is sent again, and the answer is finalized against the evidence it was built from, the picture and its address
included), `fast_compaction_fails`, and `fast_overflow_compacts` (the model refuses a request its estimate said
fit: it is the one model call before compaction, then the summary, then retrieval again and the request that is
answered, and the client is told to discard what it was shown of the refused attempt). `fast_retrieval_raises`
ends with the outcome it always had, and its Session is not faulted and its Lane is free. Outside the goldens,
a step's stored `call` now states the Plan's `answer_shape` beside its digest (a Fast answer never stated a
digest), and the Run's terminal row is written by the coordinator, as every Run's is.

**What is new on the failure path.** Fast's effects raise typed failures only, so a failed retrieval, a record
that cannot be written or a model call that failed ends the Operation and never faults the Session. The public
kind and message a Run fails with are the ones it failed with before (`public_answer_failure` is shared with the
executor); the Operation carries them as a failure of kind `answer_failed` with a detail of `{kind, message}`. A
compaction that cannot fit says `compaction_failed`, in words of its own, and its failure keeps every attempt's
reason, bounded. A transient provider failure defers the Run, because Fast's plan sets `provider_attempt_limit`
to 1 and a retry inside the Operation would ask the model twice; a transient failure elsewhere defers it as a
dependency outage; a revoked Connection is `model_connection_revoked`. The same holds of the database: a
connection that drops or a transaction PostgreSQL rolls back beside another, at the Session store's commit,
defers the Run as the `database` dependency (a new component of `/health`) and never faults a Session, Research
included. Behaviours that are new:

- A provider's context overflow starts the kernel's compaction (up to the plan's `compaction_attempt_limit`, each
  attempt with a shorter retained tail) and asks again, where it used to end the Run as a stream failure. The
  retrieval that precedes the request is assembled again, since nothing of the refused attempt was committed to
  keep; the client is told to discard what it was shown, so the General Knowledge Notice is not shown twice. If no
  attempt leaves anything to summarize (a first turn, say), the Run ends as the overflow it was, with its public
  kind and message, and not as a compaction that failed.
- A history over Fast's trigger that cannot shrink goes on as it is, and a request that cannot fit still fails on
  the hard input limit, by name.
- **One rule for a question nobody answered.** A turn that failed or was cancelled leaves its User Entry
  unanswered. Every fold of a Session's history (Fast's, Research's working fold, a Child's snapshot, compaction
  transcripts, routing) applies the same rule, in `fold_entries`: an unanswered question is left out once another
  question has come after it, bar the unanswered question directly before the last one, which is the turn that
  last one continues; the last question is never left out. Before, the host's `acceptance_id` dropped every
  unanswered turn it wrote, Fast kept only the adjacent one, and Research kept all of them. The effect on the
  Sessions the previous release wrote: their Fast turns' `acceptance_id` is no longer read (a decode ignores it,
  nothing writes it), so a continued failed question is kept as it should be, and a failed question that a later
  turn followed is left out of a Research turn's history, where it used to stay. A Fast answer the previous
  release wrote states no `answer_shape`, so the prompt-cache measure of a Research turn takes the last one of
  such a Session for an Agent turn until a newer answer follows it.

**What goes.** `FastSessionHost` and its `HostTurnReservation` register, Fast Stages (and the
`dlightrag_answer_run_stages` table with the run-progress store), the executor's atomic terminal outcome,
`AnswerOrchestrator._fast_answer_stream`, the `acceptance_id` of the host's entries, and the mode branches that
become plan fields. The synthesizer's prompt composition becomes Fast's request composer, and its history
measure becomes that composer's measure at acceptance. A reservation outlives a crashed Run (the next Run on the
Lane reclaims it), so step 3 ships a startup step in `RunStore.initialize`. It takes the registers table's lock,
deletes every reservation, and ends the Runs that held one as `incompatible_answer_run` unless a live lease says
a process of the previous release is still working on them, in which case it refuses to start. It also takes
the old register kind out of the table's check and drops the stages table, so the schema says what the code
writes. That startup step is deleted in the next release, once no stored Session can hold a reservation.

**Measured after landing** (2026-12-05, [the Fast baseline note](../research/adr-0124-fast-baseline-2026-12.md)):
still six model calls per Run, and wall and first-token p50 of 4.54 s and 3.76 s, inside the baseline's spread.
The drop from 8.44 s and 6.87 s comes from faster provider calls that day, not from the refactor. A Fast Run now
writes one Evidence row of about 216 KB, slimmed by evidence compaction as it ages, and no stage rows.

### 4. Answer becomes the thin layer it is meant to be

What stays in `engine/answer` is product assembly: the Module contract and registry, the Run substrate,
resolving modes to plans, the request composers, the identity and stance prompts, publication, and calling
finalization in `engine/evidence`. `AnswerExecutor` splits along those lines; the aim is a file a reader can
hold, not a line-count gate.

*Amended by [ADR 0128](0128-the-agent-harness-owns-the-run-capabilities-plug-into-it-as-modules-and-answer-is-a-product-use-case-on-top.md) §3 and §6: what stays Answer is product policy, and it moves to
`application/answer`; the Module contract and registry go to the harness (`engine/agent/run`), the Modules to
`agent_modules`, and publication to the Artifacts Module. The executor split below stands; its parts are
the harness's, and `AnswerExecutor` composes them.*

## Considered options

### Type Evidence but keep the two paths — rejected

It fixes the leak and leaves the drift. Every capability Research gains stays a question of whether Fast should
imitate it, and the branches stay.

### Unify the prompt as well, so Fast is Research with no tools — rejected

Fast's system prompt, Evidence placement, history projection, compaction targets and call settings are its
product: a cheaper, corpus-grounded answer with a known shape. Making it Research's prompt with no tools changes
every Fast answer, and nothing measured says it would be as good.

### Fast as Research with a forced first tool call — rejected

The Run would write an assistant turn that calls the search tool and then answer from the result. It changes the
shape of every Fast prompt and spends a turn, and providers that sign their own reasoning need workarounds to
accept a call the model never made (a placeholder thought signature on Gemini; the preceding thinking block on
Anthropic with extended thinking). Retrieval inside the first request's assembly puts the Evidence where Fast
puts it now.

### Drop Fast and send everything to Research — rejected

Fast is a mode callers choose and a toggle in the composer. Whether `auto` should ever pick it, and whether a
corpus-grounded Research turn should start with retrieval in its first request, are product questions for later,
to be answered with an evaluation.

### Everything a Run uses is a Module, the substrate included — rejected

The registry, the Agentspace, spill, the ledgers and the protected-text index are used by Fast, by acceptance and
by every Module. As Modules they would be required by all the others and optional for none, which is a substrate
with extra ceremony.

### Modules as separately installed distributions found through entry points — not now

One deployer builds one image, and an explicit tuple is discovery enough. The contract is the same
either way, so this can follow when DlightRAG users ship Modules of their own.

### Let `engine.rag` produce `EvidenceItem` directly — rejected

It would make retrieval depend on the answer side's model of citation. Keeping the mapping in the corpus Module
leaves `engine.rag` free of it.

### Adopt a framework's plugin or tool model — rejected

ADR 0122 kept the kernel ours, and the Module contract follows from that kernel's durability (pins at the door,
effects with replay policies, pure preparation). Tool declarations keep their MCP-compatible shape, so an MCP
server stays one more Module rather than a second kind of thing.

## Consequences

### Landing order

The steps land in order, each on its own, each behaviour-preserving and proven against the records of step 0,
each delegated with a budget and reviewed before the next starts.

0. **Safety net and baseline.** A driver that runs whole Answers at the executor layer (the existing
   `research_rig` stops at the first model call) on `RecordingProvider` (`tests/support/model_provider.py`),
   with the clock and identifiers frozen. It records the exact provider request bytes and the canonical result
   for a fixed set: Fast with and without Evidence and with compaction, Research corpus-only, with Web, with
   Resources, with a Child, with compaction, and `/retrieve`; plus a crash between Fast's retrieval and its
   request commit. The records sit at the executor layer because `test_answer_session_host` goes away in step 3.
   Then the Fast baseline on the local stack with a small seeded corpus: wall time, time to first token and
   model calls per Run over 20 fixed queries. Recorded 2026-12-04 in
   [the Fast baseline](../research/adr-0124-fast-baseline-2026-12.md): 20 of 20 succeeded, six model calls
   each, wall time p50 8.4 s (p90 9.8 s), first token p50 6.9 s (p90 8.5 s).
1. **Typed Evidence.** `engine/evidence`, the mappings, the public projection, the evidence revision at the door.
   Records identical. Runs active across the deploy are refused as `incompatible_answer_run`.
2. **Modules**, in two parts. 2a: the contract and registry, with each capability's Module an adapter over its
   code where it is now, and a tool-order snapshot per Run shape recorded first; records identical. 2b: the
   vertical's Module leaves the shared files (its tools, its process part, its fragment of the Child guidance),
   which removes most of its marked places; the import contracts and the export's path list change in the same
   commits. The core's Modules stay adapters over their code in place: moving their files changes no behaviour
   and nothing in the export, so it is done only where a later step needs it (corpus and Profile Memory, which
   step 3 assembles into Fast's first request). Pins keep their keys and the plan's serialization, so no
   active Run is refused. Before 2a, one separate commit makes acceptance measure the Goals section it leaves
   out today (it measures seven capability flags, not Goals), an intended, more conservative change.
3. **One runtime.** The answer shape in the plan, Fast's first-request retrieval, the reservation migration, the
   deletions. Records identical except the differences step 3 writes into this ADR; no added model call; latency
   within the baseline's spread, reported either way. The plan's schema changes, so Runs active across the deploy
   are refused. Step 2 left two things for it. `RunFacts` still special-cases what the executor resolves
   asynchronously before a Run composes (the Connections' restored tools, the memory setting, the goal round),
   with no hook in the Module contract through which a Module asks for its own facts; step 3, which moves the
   corpus and Profile Memory Modules into Fast's first request, gives it one. And the reference message
   `ContextAssembler` writes for Connections still keys on `RESOURCE_TOOL_NAMES` and `is_connection_tool`, not
   on a section a Module offers. Both landed in step 3, in its first commits.
4. **Thin Answer and the documents.** The executor split; Architecture, Retrieval and Answer, Domain Language
   (Fast Answer, Fast Stage, Evidence, and the new Agent Module and answer shape), Interfaces where traces change,
   the layering diagram (Evidence was drawn in step 1, so a Modules band); the export check, with a tool-order
   snapshot and records for the core export without the vertical's Module. [Step 4 as built](#step-4-as-built)
   says how.

Step 2 as built changed three timings, none of which a client or a record shows. A Run's Modules close after its
stream, registry and browser close and before its environment, so the vertical's data files are handed to the
Application there, not before the registry and browser close. Acceptance asks each Module once, as soon as the
models and Web chains the Door states have resolved and before the Run costs a model call, and again only the
Modules whose answer can go stale between two attempts (the Connections); a refused Run spends no call, and a
retry after a stale binding reads no policy twice. `close` is the Module's own method over the pin it held and the
Run's substrate, so a Child or a pin probe, which bind and acquire nothing, never leave a closer behind.

#### Step 4 as built

*The paths in this section are the ones step 4 left, under `engine/answer`. [ADR 0128](0128-the-agent-harness-owns-the-run-capabilities-plug-into-it-as-modules-and-answer-is-a-product-use-case-on-top.md) moved them: the
executor's shared parts (`agentspace_claim`, `restore`, `operations`, `lanes`, `ShapeDriver`) are in
`engine/agent/run`, and the executor, `mode_resolution`, `assembly`, `shape`, `finish` and the two drivers are
in `application/answer`. The history below is as step 4 left it.*

`AnswerExecutor` keeps what one attempt of one Run is: the outcome of each way it can end, the Fork
Point, and the order of the steps. `_execute` (141 lines, from 951) pins the bindings, reads the Session,
resolves the mode, assembles the Run, restores its attachments, claims its Lane and Agentspace, begins
the shape's driver, drives it inside the answer span, and finishes. `executor.py` went from 3,171 lines to
738, and `research/runtime.py` (1,810) became `research/effects.py` and `research/children.py`.

- **Where things went.** `execution/contracts.py` (what the executor is handed), `mode_resolution.py`,
  `agentspace_claim.py`, `restore.py`, `assembly.py`, `shape.py`, `finish.py` and `operations.py`
  (driving an Agent Operation: its controls, its tool events, what it used, what an Operation that did
  not complete means for the Run), `lanes.py` (the Session boundary, the Lane a Run reclaims and the Fork
  Point, which it reads and records), `research/driver.py`, `research/children.py`, `fast/driver.py`. The
  durable-attachment admission joined `attachment_replay.py` and the spill reader joined `agentspace.py`.
- **The shape driver.** A Plan states its answer shape; `ResearchDriver` and `FastDriver` take a Run's
  request to its answer behind one protocol (`ShapeDriver`), chosen by one test of `accepted.research`.
  The protocol is `begin`, `drive`, `correct`, `reconcile`, `trace` and `settle`, with `carries_workspace`
  and `model_profile`. It has `begin` and `reconcile` beyond what the first sketch had because the shapes
  work in different places: Research does its work before the answer span and reads its answer in it,
  Fast takes its Operation inside it, and only Research shows the client the final text again when
  publication changed it. The span, the phases a Run enters and where each shape recalls memory are as
  they were. What a Run holds is a frozen `RunContext`; what one shape reads is that driver's
  constructor argument. The finalize-and-plan segment the executor wrote twice is one function.
- **Not where the plan put it.** The mode rule is in `mode_resolution.py`, not `router.py`, which
  acceptance imports and which would have to import acceptance's routing resources back. The
  Operation-driving helpers are in `execution/operations.py`, shared by both shapes.
- **Fast builds no orchestrator.** It was handed one with no model and no tools, for the image budget and
  the Modules it would close. The budget is the Run's own, and the orchestrator is built for a Research
  Run only. So what the substrate holds through the orchestrator (the access scheduler, the delivery
  ledger, spill and output stages, the Web chains) belongs to a Research Run; a Fast Run holds the
  Resource registry, an inert Agentspace, the Evidence ledger it packs and the trace.
- **The export.** The core's Answer goldens and tool-order record are committed and name no Module of the
  vertical (its shapes have a record of their own), so `make core-check` holds the stripped core to them
  as they are, where it derived them again before. An export still derives them once after the rename,
  because the digests and hashes in them are of text the rename changes.
- **The proof.** The twenty-one goldens and the tool-order record changed once in this step, in its
  first commit: the core's records no longer list the vertical's three tools, which changed the Child
  guidance's sentence and the token estimate that shortens with it. Every later commit left them byte for
  byte as that one recorded them, and the PostgreSQL suites of the coordinator,
  publication, Forks, attachment replay and Child Sessions pass. One import contract keeps the direction:
  nothing in Answer imports the executor.

#### Later

What step 4 saw and left, so it is decided on its own:

- **Names.** `AnswerOrchestrator`, `OrchestratorRun` and `PreparedRun` still carry the name of the
  orchestrator that routed every answer. The orchestrator now composes a Research session, and a Fast
  Run holds none; a rename touches about a hundred lines of tests for no change of behavior. (Done by
  ADR 0128: `RunOrchestrator`; `PreparedRun` and `OrchestratorRun` never said Answer and keep their names.)
- **The orchestrator's halves.** It holds both a Run's live wiring (the Agentspace it was bound, the
  delivery ledger, the Modules it closes) and a Research session's composition and its request hooks.
  Splitting the two, or moving the hooks into `research/effects.py` that calls them, is a change of
  ownership and not of placement.
- **The large files.** `resources/registry.py` (2,812 lines), `publication.py` (1,666),
  `tools/subagents.py` (1,572), `agentspace.py` (1,550), `tools/browser.py` (1,445) and `research/effects.py`
  (990) each hold one concern, so none was split by this step; each may be, when something needs to change in it.
  (Under ADR 0128 they are in `engine/agent/run` (the registry, Child Sessions, the Agentspace and the Research
  effects host), `agent_modules/artifacts` (publication) and `agent_modules/agent_browser` (the tool).)

### What changes that a reader can see

- A Fast Run now has an Agent Operation: the Inspector and traces show one turn where they showed Fast Stages.
  The progress phases a client sees (`searching`, `generating`) keep their names. A provider context overflow
  compacts and asks again instead of failing the Run. `/health` names one more component, `database`, that a
  dropped connection or a rolled-back transaction at a Session commit marks degraded while the Run waits.
- A Connection's instructions are no longer sent to a Run that holds none of its tools: the reference message
  is a section the Module offers for the tools it gave the Session, and a Fast Run holds none.
- Runs active across the deploys of steps 1 and 3 are refused as `incompatible_answer_run`. A single-operator
  deployment deploys those steps idle; a shared one drains first.

### What this costs

It moves about 17,000 lines in the busiest code and touches about a hundred test files, which is why step 0
comes first, step 2 is split, and every step is checked against recorded bytes rather than by reading. A Fast
Run writes a few more rows (its Operation and its request snapshot); step 3 measures that against the baseline.
Nothing here changes the corpus, ingestion, LightRAG or the public API.
