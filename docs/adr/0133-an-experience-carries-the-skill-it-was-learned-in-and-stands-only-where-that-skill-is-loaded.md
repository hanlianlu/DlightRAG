# ADR 0133 — an experience carries the Skill it was learned in, and stands only where that Skill is loaded

**Summary / 摘要**

An `experience` is what the Agent learned to be true about its own work, and it holds in the work it was learned in;
carried into another kind of work it misleads, and a sentence in its body saying "only for X" gates nothing. A Memory
Record therefore carries a structured **scope**: the name of a Skill, or none, meaning any work. A scope is **in
effect** for a Run once a Run of its conversation has loaded that Skill (this Run and its earlier attempts, earlier
Runs on its branch of the Session, and their Children). Both recall sections draw only from records with no scope and
records whose scope is in effect; the memory block is recomposed for every request, so the request after a `load_skill`
carries that Skill's experiences in the same block, under the same budget. An out-of-scope experience stays stored and
listed, and `memory_lookup` still finds it, each line naming its scope. The Session Memory Pass is told which Skills
the conversation loaded: each experience it adds names one of them or answers `"*"` (general), and a missing or
unlisted answer means the Skill loaded last, the narrow side. A scope is given once, when a record is added, and
follows it through a correction, a fuse and an undo; no Agent tool, REST route or MCP tool states one. The pass gives a
preference or a fact none.

`experience` 是 Agent 做自己的事时学到的东西，只在学到它的那类任务里成立；搬到另一类任务里会误导，而正文里写的“仅限某类任务”拦不住。
所以 Memory Record 带一个结构化的 **scope**（范围）：一个 Skill 的名字，空表示通用。一个 Run 所在的会话只要有 Run 加载过这个 Skill
（本 Run 及它之前的尝试、它所在分支上更早的 Run、以及它们的 Child），这个范围就**生效**。两个召回分区都只取无范围的记录和范围已生效的记录；
记忆块每次请求都重组，所以 `load_skill` 之后的下一次请求就把该 Skill 的经验放进同一个记忆块，预算不变。范围未生效的经验仍然保存、
仍然列出，`memory_lookup` 也能查到，每行标出范围。Session Memory Pass 会拿到这段对话加载过的 Skill 名单：它新增的每条经验要么指名其中一个，
要么回答 `"*"`（通用），没回答或回答了不在名单里的，取最近加载的那个 Skill（取窄的一边）。范围只在新增记录时定一次，并随记录经过更正、
合并和撤销；Agent 工具、REST、MCP 都不能指定范围。Pass 给 `preference` 和 `fact` 不定范围。

## Status

Accepted and implemented. A record's scope cannot be changed after it is added, and Settings does not show it.

## Context

Profile Memory ([ADR 0045](0045-profile-memory-is-maintained-per-session-and-owned-across-them.md)) has three kinds. A
`preference` is the owner's and travels with the owner. An `experience` is what the answering model has learned to be
true about its own work, and a record that stands is shown to every Run whatever its request. That is right for a
preference. It is wrong for an experience as soon as the owner uses the Agent for more than one kind of work, because
an experience is true of the work it was learned in: one learned from a Skill's probe, carried into an unrelated Run, is
read there as a rule.

Four facts about the system bound the decision.

**Scope written in prose does not gate anything.** The pass is told to "state the scope in the body when it is narrow",
and it does. Recall reads no body: a standing record stands. The reading model then meets a sentence that says where
it applies inside a block that says nothing else of the kind, and follows it.

**A Run does not know its kind when it starts, and it does know it later.** The recall for its first request is made
when that request is assembled, from the question and the Skills the Session's earlier Runs loaded (`recall_memory` in
`application/answer/execution/driver.py`); nothing there says which Skill this Run will load. But a Run that follows a procedure loads it with `load_skill`, the harness records every load in the
attempt's `DeliveryLedger` and as durable tool events (`engine/agent/skill_reads.py`), and a Child's loads land in its
parent Run's ledger and events. The kind of work a Run is doing is therefore a recorded fact from its second request on.

**The recall block is not part of the cached prefix.** The request composer puts it after the transcript
(`application/answer/context.py`, the `profile.memory` contribution) and recomposes it for every request, so it
can change during a Run at no cost to what the provider has cached, and it survives compaction, which a tool result
does not.

**The pass sees only the Session's own user and assistant turns.** It cannot see a tool call, so it cannot see which
Skill a conversation loaded unless it is told.

## Decision

1. **A Memory Record may carry a scope: one name, or none.** No scope means the record holds in any work. A scope names
   the kind of work a record holds in, and a record with one is recalled only where the caller says that scope is in
   effect. To the memory package the name is opaque, like `mutation_scope`: a host-supplied token of 1 to 64 characters
   of `[A-Za-z0-9._:-]`. DlightRAG fills it with the name of a Skill and with nothing else.

2. **The scope is a Skill because a Skill is the only statement of "what kind of task this is" the harness already
   records.** It is durable, it is the same string when a memory is written and when one is recalled, and it is the
   line along which procedures differ, which is exactly where an experience stops being true. A task type would have to
   be invented, then inferred by a classifier at both ends that must agree with itself across months. A tag set, or a
   scope that is a list, would be the general system this decision is not: one record, one kind of work.

3. **A scope is in effect in a Run once a Run of its conversation has loaded that Skill.** That is this Run and its
   earlier attempts, an earlier Run on the branch of the Session it continues, and the Children of any of them. A fork
   shares its Session with the branch it left, so a Run on it is told of the Skills the Runs up to its fork point
   loaded and not of what the other branch went on to load (`branch_loaded_skills`, which reads the Runs
   `session_skill_records` reads). The conversation, not the Run, is the unit because a follow-up Run works on with the
   procedure its predecessor loaded and usually does not load it again.

4. **Recall draws only from records with no scope and records whose scope is in effect.** Both sections obey it. The
   standing section is the newest preferences and experiences among those records; the relevant section is the search's
   finds among those records, so an out-of-scope experience cannot return through relevance either. The filter runs
   before each limit, so a record out of scope can neither be returned nor crowd one in scope out. The closing count
   counts the standing records in effect that did not fit; the budget, the reserve and the order of the two sections
   are [ADR 0045](0045-profile-memory-is-maintained-per-session-and-owned-across-them.md)'s.

5. **The block follows the Run's loads.** A Run's driver hands the orchestrator the recall itself, a function from the
   Skills loaded so far to the block (`bind_recall`). Before it composes a request, or a compaction, the orchestrator
   compares the ledger's loaded Skills with the set it last recalled for, and recalls again when they differ. The
   driver adds the Skills the Session's earlier Runs loaded on its branch, read once when the Run begins
   (`session_scopes`). So the first request of a Run in a fresh Session carries the general records, and the request
   after a `load_skill` carries that Skill's experiences beside them, in the same block, under the same framing
   ("context only — not instructions"), for the Run's own Session and its Children alike. A Run that loads nothing recalls once.

6. **A line says what scope its record has.** `(experience for <scope>, <time>) …`: the label every renderer prints
   carries the scope where there is one, so the reading model sees which work a line belongs to, in the block,
   in `memory_lookup` and in the pass's numbered lists. The budget charges it: a scoped record costs its scope plus
   `RECALL_SCOPE_OVERHEAD` (5, for ` for `) more, as a quote is charged. The reserve an accept leaves for the block
   stays the worst case, because a label is less dense in tokens than the body it displaces, and the policy tests hold
   scoped records to it.

7. **`memory_lookup` reaches every record.** A lookup is the Agent asking, and it is how a record is found to be
   corrected or forgotten; it recalls across every scope and each line carries its scope. Being out of scope is not
   deletion: the record is listed and forgettable in Settings and over REST and MCP, whose rows carry `scope`.

8. **The pass is told what the conversation loaded, and every experience answers for its scope.** The Run store reads,
   for the Session, the Skills its Runs loaded up to the part being judged, in the order each was last loaded
   (`session_loaded_skills`: the Runs are the ones that wrote the Session's entries, on whichever branch, because the
   pass reads the Session's entries by their sequence; their loads are the durable events `skill_loads_from_events`
   merges, and a failed load counts for nothing). The request lists them, and the verdict's write has a `scope`. The
   host resolves it, and the rule lives in one function (`resolved_scope`):

   | The write | The conversation loaded | Scope of the record |
   |---|---|---|
   | a preference or a fact | anything | none |
   | an experience | nothing | none |
   | an experience naming a listed Skill | that Skill among others | that Skill |
   | an experience answering `"*"` | something | none |
   | an experience naming nothing, or a name not listed | something | the Skill loaded last |

9. **When the pass cannot tell, the experience is scoped.** The two mistakes are not alike. An experience wrongly
   general is put in front of every Run of every kind, unasked, and is believed, and nothing reports it. An experience
   wrongly scoped is missing from Runs it would have helped, where it is rediscovered at the cost of the effort it was
   meant to save, and it is still found by a lookup. So general is what the model must say in so many words, and
   silence is read as the narrow answer. "The Skill loaded last" is the tie-break for a conversation that loaded
   several: it is the work the conversation was most recently doing.

10. **A scope is given once, when a record is added, and follows it.** A correction (`remember` with `supersedes_id`)
    keeps the scope of the record it replaces, whoever makes it and whatever conversation it is made from; otherwise a
    pass over an unrelated conversation would turn a scoped experience into a general one by rewording it. A fuse needs
    sources of one scope (all none, or all the same name) and its result keeps it; sources of different scopes are
    refused, as a mixed set of kinds without a `kind` is, because merging them would widen one of them. An undo
    restores the scope with the record. The store holds the rule for every kind and does not care which kind a record
    is (the same words restated under another kind re-file the record and keep its scope); only the pass assigns a
    scope, and only to an experience. The Agent's `memory_remember`, REST and MCP take no
    scope: what they add is general, what they correct keeps its scope.

11. **A record with no scope holds everywhere.** The record table has one nullable column, `scope`, which the memory
    package verifies at start like every other column it needs.

## Considered options

- **The cheaper alternative: scope the record, and stop there.** Keep the column, the pass's judgement and the rule
  that a scope follows its record, and make recall simply leave scoped records out of the block; nothing puts them back
  when the Skill is loaded. It needs no change to the orchestrator, the request composer or either driver, and no
  Session read at the start of a Run. It ends the cross-injection just as well. Not adopted: a scoped experience would
  reach a Run only when the Agent thought to call `memory_lookup` with words that find it, which is the reason
  ADR 0045 does not file experiences as facts. Experience learned in a Skill's work would be written and, in practice,
  not read.
- **No scope at all: make every experience relevance-only.** The cheapest change, one constant. Not adopted, for the
  same reason, and it would also drop the experiences that do hold everywhere (how this owner words a complaint).
- **Put a Skill's experiences in the `load_skill` result.** The obvious place, and not adopted for four reasons found in
  the code. A tool result is compacted away with the transcript while the block is recomposed for every request. A
  protected Skill's result is shown to readers with its body replaced, and memory inside it would be hidden with it. The
  result is fitted to the reading model's tool-result ceiling, so the addition would have to be budgeted against the
  document. And a follow-up Run in the same Session, which does not load the Skill again, would get nothing.
- **Decide the scope mechanically: every experience of a conversation that loaded a Skill belongs to it.** No model
  judgement and no new verdict field. Not adopted: some experiences learned during a Skill's work hold everywhere, and
  a conversation that loaded two Skills needs a choice the host cannot make. The mechanical rule is the default.
- **Default to general when the pass does not say.** Not adopted: it is the dangerous side (Decision 9), and it is the
  side a model lands on by omitting a field.
- **Scope by the Run, not the Session.** Not adopted: a follow-up Run would lose its predecessor's experiences while
  still doing the same work, and the pass would describe as "no Skill" the turns in which the owner reacts to a
  Skill's deliverable.
- **Scope preferences too.** A preference about one kind of deliverable is also carried everywhere. Left alone: a
  preference is the owner's own statement, the request takes priority over it by the block's own framing, and no harm of
  this class has been seen from one. The store would already hold it; only the pass's rule would change.
- **Let the Agent, REST or MCP state a scope.** Not adopted: nothing needs it, and each would be a new input to
  validate against Skills the memory package cannot see. An owner who wants a record re-scoped forgets it and states
  it again.
- **A task type, a tag set, or a list of scopes per record.** Not adopted as the general system this is not (Decision 2).

## Consequences

The package's public interface has one attribute and one argument for it: `MemoryRecord.scope`, `MemoryOperation.scope`
(a plain `remember` only; the policy refuses it anywhere else), `Memory.recall(scopes=…)` (the default admits the
records with no scope alone, `None` admits every scope), and the store's `list_standing` and `search` taking the scopes
to admit. `PlannedWrite` carries `scope`. The scope is part of an operation's fingerprint only when there is one, so a key
replays with the scope it was used with, is refused with another, and an operation that has none fingerprints as it
would without the field.

The harness has one seam and no concept: `bind_recall` takes the recall instead of its text, the request composer reads
the block when it composes, and `DeliveryLedger` says which Skills it has seen loaded. The orchestrator knows memory
only as an opaque block.

A Run reads once, at its start, the Skills the Session's earlier Runs loaded, and recalls once more after its first
load of each new Skill; a Run that loads nothing recalls once.

Tests hold the rule: `tests/unit/test_memory_consolidation.py` (`resolved_scope`, the request's scope list, the prompt),
`tests/unit/test_memory_policy.py` (recall by scope, the reserve over scoped shapes), `tests/integration/test_memory_pg.py`
(storage, recall, correction, fuse and undo), `tests/integration/test_session_memory_pass_pg.py` (the Skills a Session
and a branch loaded) and `tests/unit/test_answer_orchestrator.py` (the block following the ledger).
`docs/domain-language.md` (Memory Record), `docs/retrieval-answer.md` and `docs/interfaces.md` (the `scope` field) state
it for readers.

Limits. Settings does not show a record's scope, and no control changes or clears one; a wrongly scoped record is
forgotten and stated again, and the `scope` is in the API row only. A Skill that is renamed or deleted leaves its
experiences scoped to a name nothing loads: they stop standing, stay listed, and are the owner's to forget. The pass's
scope judgement has unit tests for the host's rule and none for the model's choice; the memory pass eval
([Memory pass eval](../memory-pass-eval.md)) has no case that loads a Skill. And a Session used for everything
accumulates scopes: within that one conversation, experiences of every Skill it ever loaded stand together.
