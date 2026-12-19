# Profile Memory is maintained per Session and owned across them

Profile Memory has two writers. The Agent — the model answering in a Run — writes through its memory
tools. A Session Memory Pass runs after a Run of a Session succeeds, reads that Session's own user and
assistant turns, and, in a model call of its own, adds, updates, fuses or drops records against what
the owner already has rather than appending; it adds at most five records a model call. The records
stay owner-scoped rows in the memory package, so recall across conversations is unchanged; what the
pass brings is that a Session may contribute memories without a tool call and without its owner having
asked. The Agent is not that writer, and its tools do not change for it: the pass has its own prompt
and its own role, and holds no tools.

## Status

Accepted and implemented. The memory package (`packages/memory`, `dlightrag_memory`) owns its schema,
`dlightrag_memory_records` and `dlightrag_memory_operations`: a record carries `kind`
(`preference`, `fact`, `experience`), `origin_kind` (including `session_pass`), `last_change_id`,
`quote` and `scope`, and the operation table has the `fuse` action. DlightRAG keeps one progress
table, `dlightrag_session_memory_progress`. The package verifies its columns at start and does not
migrate: a development database is reset rather than migrated
([ADR 0022](0022-session-owned-memory-and-run-owned-products.md)). An experience's scope is decided
here and detailed in
[ADR 0133](0133-an-experience-carries-the-skill-it-was-learned-in-and-stands-only-where-that-skill-is-loaded.md).

## Context

Profile Memory written only when something asks for it has two gaps. A preference stated
mid-conversation is remembered only if the model chose to call a tool at that moment, and nothing
revisits the conversation afterwards. And a profile accumulates: the only bound the package gave is a
*per-Run* mutation cap of ten, which counts settled operations in the operation journal, so it refuses
an eleventh change but never says how many memories an owner should have.

Four properties of the existing model are load-bearing and easy to misread from the outside.

- **A record names the Run and Session that wrote it, and recall ignores both.** `MemoryProvenance`
  carries `run_id` and `session_id`, and every record row stores both. Recall and every owner-facing
  list are owner-scoped. Provenance filters two reads only: the pass lists what its own Session already
  contributed, and a Run's Memory Notice lists what the Run's writers left (`list_session_records`,
  `list_run_changes`). A Session is attributable without being a scope.
- **`mutation_scope` is an opaque bucket.** A caller-supplied string with an indexed count of settled
  `changed` operations behind it (`_COUNT_SCOPE_MUTATIONS` in `_storage/pg.py`). The count has no time
  window: a scope accumulates for as long as its journal rows are retained. The Agent's tools fill it
  with a Run id and a limit of ten, which is safe only because a Run ends.
- **Session entries are removed only with their whole Session**, by the cascade that deletes it, so a
  position in a live Session's entry sequence never points into a gap.
- **The package states its own boundary.** It exposes no scheduler, no watcher, no hook and no
  automatic injection, and it has no LLM dependency: `asyncpg`, `mcp` and `pydantic` are its only
  requirements. This decision respects that boundary rather than widening it.

## Decision

Two actors write Profile Memory, and they stay apart on purpose. The **Agent** holds the memory tools
(the Profile Memory Module, `agent_modules/profile_memory/`); its writes carry `answer_run`
provenance. The **Session Memory Pass** calls a model of its own with its own prompt, holds no tools,
and its writes carry `session_pass` provenance. So a *tool* is something only the Agent has, and a
*verdict* is something only the pass produces.

### The pass

**A successful Answer Run triggers a pass, and the coordinator does not know why.** The coordinator
tells every settlement observer when a Run is terminal (`RunCoordinator.observe_settled`); the pass
runner's observer (`SessionMemoryPassRunner.run_settled`) ignores everything but a succeeded Run of
kind `answer`. A failed or cancelled Run triggers nothing, but what a pass reads is not filtered by the
Run that wrote it: a later pass reads every main-Session entry past the watermark, including those a
failed Run left. The observer only schedules. The pass is a detached task that never rides the
settlement write barrier, because a model call awaited there would hold Run settlement open and push
shutdown past its write grace. Passes go through the model scheduler like other model work
(`model_call_scope`) and are bounded to two at a time per process (`SESSION_PASS_CONCURRENCY`), so a
burst of settling Runs cannot starve live answers. A Run that settles while its Session's pass runs in
this process asks for one more pass afterwards, attributed to the latest Run that asked.

**The pass reads everything new, to the end of the Session.** One progress row per Agent Session,
cascading with it, holds the entry `sequence` the pass has read through (the watermark). Whatever user
and assistant text lies past it is read, however short; a pass with none ends as `nothing_new`. Text is
read in batches of at most `max_batch_tokens` estimated tokens, which bounds one model call: under the
one claim the pass asks the model about a batch, stores the batch's plan, applies it and advances the
watermark, then reads on from there until nothing is left. Twenty-five batches per pass is a safety
valve that logs when reached; the next pass continues from the watermark. What lies past the watermark
is measured from the entries each time, never kept as a count, so it cannot drift from them.

**One pass per Session at a time, across processes.** A pass claims the progress row by a conditional
update that records a holder and an expiry (`SESSION_PASS_CLAIM_SECONDS`, 300), the same shape as the
repository's Run leases; a claim that finds a live holder leaves, and an expired claim is taken over.
The claim is renewed before every batch after the first, so the lease bounds one batch and not the
pass. Every write to the row but the claim itself is fenced by its holder, so a pass whose claim was
taken over can no longer move it. A pass whose renewal fails, or whose plan or watermark the store
refuses, has lost the claim and stops.

**A batch is two-phase, so a model's nondeterminism never meets idempotency.** The package's
idempotency is exact: a key reused with a different payload is refused. A model asked twice about the
same text does not answer twice the same, so a pass that re-ran after a crash would collide with the
writes of its first attempt, and a pass can die halfway through applying its verdict. So the plan is
stored before anything is applied. Under its claim, a pass reads its range, calls the model, turns the
verdict into a plan and commits the plan, its range and the Run it is attributed to (`plan_run_id`) to
the progress row; applies each planned write with an idempotency key derived from the Session, the
range and the write's position (`pass:<session>:<from>-<through>:<n>`); and advances the watermark and
clears the plan. A pass that finds a stored plan resumes it under the Run it was made for and does not
call the model again for that range; a write already applied replays as its stored receipt. A pass that
dies before storing a plan has written nothing, and the next one reads the range afresh.

**The owner's switch governs the pass as it governs the tools.** The capability (enabled, epoch) is
read before every batch. A pass that finds memory off stops, reading and moving nothing. The epoch
taken there guards the batch's writes, each of which rechecks the capability inside the store's
transaction: if the owner turns memory off and on, or clears it, while the model thinks, every write is
refused while the watermark still moves past the batch, because text read under a stale epoch is never
read again. A plan resumed from an earlier pass, whose epoch was not stored, is guarded by the epoch at
resume time. A refused write never stops the rest. When an owner's Profile Memory goes from off to on,
and only then, every one of that owner's Agent Sessions starts afresh: `MemoryService.set_enabled`
calls `restart_session_memory` before flipping the switch, so memory is never on without it, and in one
statement the Run store moves each Session's watermark and its `context_floor` to its latest entry
sequence, never back, leaving a held claim and a stored plan alone. Nothing written while memory was
off is read, or shown to a model as context, ever after.

**The pass reads the Session's own conversation, and nothing else.** Main-Session `user_message` and
`assistant_message` entries with text only, one filter in the Run store (`_OWN_TURNS`) shared by the
batch read, the context read and the sweep. Tool results are excluded: they are most of a Session's
text and hold exactly what a memory must not become, a research claim, an excerpt, a citation. Child
Sessions are excluded: a Child's entries are task output, not the owner's words, and so is what a
Child hands back (the result or question the Run gives its own agent as a `user_message` marked
`origin: child_notification`). Session Notes are a different plane
([ADR 0022](0022-session-owned-memory-and-run-owned-products.md)) and are never Memory Records. The
injected recall block is part of a request rather than an entry, so the pass cannot read its own output
back.

**Each call also shows what came just before its batch.** As read-only context the model gets the last
five rounds before the batch (`CONTEXT_ROUNDS`, after Hy-Memory's history context): the five most
recent text-bearing user turns and every text-bearing assistant turn that follows each of them, under
the same filters and above the context floor. User turns are shown whole; an assistant turn is cut to
its first 500 characters under a trailing ellipsis. The prompt says that part is for reading the newer
one by (what "这样" or "that" points at) and that what it said alone was already judged by an earlier
pass. The candidate search runs on the last 2,000 characters of context and batch together, so a reply
too short to name its subject still finds the memories about what it answers.

**A model decides what is remembered; a counter decides how often it looks.** The pass calls the
`query` role at the reasoning level `memory_consolidation.reasoning` sets (low by default;
`HeadCompletion`, [ADR 0127](0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md))
through the structured-output path. The level is the pass's own, so it follows neither the `query`
role's `reasoning` nor the Agent's; the model profile clamps a level it does not support. A pass that
does not reason recalls none of the owner's real preferences, where the same model thinking recalls
most of them ([the pass eval](../memory-pass-eval.md)). Zero records is the ordinary result and costs
one call. No score is stored: a pass decides at write time and stores the outcome.

**The prompt states the contract** (`consolidation.py`). Record a third-person statement about the
owner or the answering model's own work, never an instruction; save only what is durable, general and
the owner's own, not a task detail, a document's claim, a third party's wish or a secret; look hardest
at the owner's own reactions to how work is done; prefer updating or fusing what exists to adding; and
never put a date or time in a body, since the store keeps the time. A refusal, an error or a limit that
a tool, a Skill, the deployment or a site's status caused is the state of one run's environment, not an
experience. When memories conflict the more recently written one is likelier current.

**The verdict names memories by number.** The memories shown in one request are numbered from 1 through
both lists (what may bear on the batch, then what this conversation already contributed). A verdict is
`{writes: [{action, kind, body, targets, quote?, scope?}]}`, `action` is `add`, `update` or `fuse`,
`targets` are those numbers, and a drop is simply no write. The host maps each number back to its
memory id when it plans the writes (`ConsolidationRequest.handles`, read once by `plan_consolidation`
and never stored) and drops a write that names a number it did not show. The model never sees a memory
id, because a 36-character id is easy to mistype and a small integer is hard to get wrong; the stored
plan (`PlannedWrite.target_ids`) holds real ids, so resume, idempotency keys and fingerprints are
unchanged. Every line a model reads, the injected block, the Agent's `memory_lookup` result and the
pass's numbered list, carries when the record was last written (`updated_at`, else `created_at`) to the
hour in UTC; MCP's `memory_lookup` carries it as `written_at_utc`.

**A pass bounds what it adds per model call, never per Session and never per owner.**
`session_record_limit` (5; at most 50) is the most records one model call may *add*, across every kind.
`plan_consolidation` enforces it, and nowhere else: a write is also left out when it names a number not
shown, names a record an earlier write already replaces, or has the wrong number of targets for its
action (an update has one, a fuse two to ten). Updating or fusing records the owner already holds,
whichever Session wrote them, is maintenance rather than contribution and never counts, so a pass may
reach into an older Session's records even at the limit. A pass of several batches gives each its own
allowance. Every write also uses a `mutation_scope` naming the Session and the range it read, with a
limit of ten (`PASS_MUTATION_LIMIT`): a loop guard, which bounds exactly what the limit is for, a single
pass looping. The Agent's per-Run scope is separate. A Session that yields nothing writes nothing, the
expected outcome for one that only ran tasks. The owner's total profile stays unbounded: a hard
owner-wide ceiling would make a background inference displace a memory the owner stated themselves, the
wrong authority ordering.

**A memory carries the owner's own words behind it.** A write may give a `quote`, a verbatim excerpt of
what the owner said in the part being judged, which the record keeps. The pass words a memory in the
third person, and a paraphrase loses what the owner stressed and how far they meant it; the words are
the evidence the memory rests on, and because they are the owner's they are checked and not trusted.
`plan_consolidation` keeps a quote only if, with whitespace squeezed to single spaces, it is a
contiguous substring of one of the batch's user turns (`ConsolidationRequest.owner_words`: never the
context, never an assistant turn), within 120 characters and free of a citation marker or a credential;
the store enforces the same rule (`is_storable_quote`) on every operation that has a quote. A quote that
fails loses itself and not the write. It belongs to the write that made the record's current form: an
update's or a fuse's is its own and is not inherited, and an undo restores it with the record. Only the
pass writes quotes: the Agent's tools, REST and MCP take none. Recall shows it on a second line under
the memory, `  owner said: "…"` (the framing is English; the words keep the owner's language).

**An experience carries the Skill it was learned in.** A record's `scope` is the name of the Skill
whose work it was learned in, or none. Only an add is given one, and only an experience
(`resolved_scope`): the pass is told which Skills the conversation loaded and answers with one of them
or `"*"` for any work; an answer that names nothing listed is read as narrow, the Skill loaded last. A
scope follows its record through a correction, a fuse (whose sources must share one scope) and an undo.
A preference and an unscoped experience apply to every request (a fact reaches a request by relevance); a scoped
experience is recalled only by a Run whose conversation, on the branch the Run continues, has loaded that Skill.

**A lost pass is recovered, because the database is the queue.** A pass is a detached task of the
process that scheduled it, so a restart cancels the passes pending or in flight, a failed model call
leaves its batch unread, a failed or cancelled Run schedules none, and the batch valve stops a pass
short. `SessionMemoryPassRunner` therefore owns a sweeper, started last in `Application.astart` and
stopped in the runner's `aclose`. Thirty seconds after the process starts and every ten minutes after
(constants, not configuration), it asks the Run store (`pending_session_memory`) for at most twenty
Sessions and hands each to the path a successful Run takes, so the per-process bound, the coalescing and
the claim apply unchanged. "Pending" is read off the tables, with no queue of its own: a main Agent
Session with a succeeded Answer Run and none queued or running, whose latest entry is past its
watermark with at least one own turn past it (a tail of tool results alone is not pending, since a pass
that read nothing would not move the watermark), whose owner's Profile Memory is on, that no pass holds,
and that is not backing off. Its pass is attributed to the Session's newest succeeded Answer Run. A
pass that ends `model_failed`, or by an error nothing expected, counts the failure on the row
(`failure_count`, `retry_after`, written under the claim's holder); the sweep leaves that Session alone
for ten minutes after the first failure, twice as long after each, to six hours, and a pass that moves
the watermark clears both. A claim lost, memory off, nothing to read and a cancellation count nothing. A
pass a successful Run schedules ignores the wait, since a new Run is new evidence. The sweep is staged
to stay cheap as the tables grow: one pass over the Sessions' counters against their progress rows keeps
those that are behind, and every other condition is one index probe for each of them. Processes that
sweep at once may be offered the same Sessions; the claim lets one pass run. Two kinds of unread text
remain, by design: a Session backing off, which waits at most six hours, and any Session whose owner has
memory off, which is never read. A pass may be lost, and is found again.

### The records

**There are three kinds, because a record's `kind` decides how it is recalled.** `preference` is what
the owner wants of an answer, `fact` is what the owner is like, and `experience` is what the answering
model has learned to be true about its own work, carried forward rather than rediscovered. A preference,
and an experience with no scope, apply to every request, so they stand whenever they fit; a `fact`
applies only when a request bears on it, so it reaches a request only through relevance. An experience
filed as a fact would surface only when a question happened to share its words. The store's re-filing
rule (the same words under another kind re-file the record rather than duplicating it) compares kinds
for inequality, so it covers all three.

**One operation, one name, on every surface that exposes it.** A tool takes the name of the package
method it calls, prefixed `memory_`, on both tool surfaces. The prefix is not decoration: the Agent's
tool list also holds `write`, `edit` and `bash`, and a bare `undo` there reads as undoing a file edit.
`lookup` is not `recall`: it is `recall` plus the newest other records with their identities, which is
what lets a caller correct a record recall could not find. REST names resources rather than methods. A
withheld operation is recorded as withheld rather than renamed.

| package method | Agent tool | MCP tool | REST |
|---|---|---|---|
| `remember` | `memory_remember` | `memory_remember` | `POST /memory` |
| `forget` | `memory_forget` | `memory_forget` | `DELETE /memory/{memory_id}` |
| `undo` | `memory_undo` | `memory_undo` | `POST /memory/changes/{change_id}/undo` |
| `fuse` | withheld | `memory_fuse` | `POST /memory/fuse` |
| `lookup` | `memory_lookup` | `memory_lookup` | none |
| `browse` | none | none | `GET /memory` |
| `clear` | none | none | `POST /memory/clear` |
| recall | none: a Run's driver injects it | none | none |

REST also serves `GET /memory/runs/{run_id}/changes` and `GET`/`PUT /memory/settings`; the Web's routes
under `/web/api/memory` serve the same except `fuse`, which Settings has no control for. A write the
store refuses (a validation failure, memory off) answers 409; a conflict with the store's current state
is a receipt whose outcome is `conflict`. A Child holds none of the three tools that change memory
(`ChildExclusion`, `MEMORY_MUTATION_TOOLS`), since durable owner memory belongs to the Run that owns the
answer; it looks up only. `fuse` is withheld from the Agent: collapsing several records at once is not
handed to the model that answers, and the pass that may make that move holds no tool, it applies a
verdict.

**The Agent's `memory_undo` is addressed by record.** `undo` takes a `change_id`, and the Agent's tool
results carry record identities, not the changes that produced them. So `memory_undo` takes exactly one
of `memory_id` or an exact `body`, as `memory_forget` does, and the store resolves the named active
record to the change that produced its current form; MCP and REST keep naming a change. Authority is not
the reason, because it reaches nothing the Agent cannot already reach: undoing a plain remember forgets
the record, undoing a supersession puts the earlier sentence back as `memory_remember` with
`supersedes_id` does, and undoing a forget is out of its reach, since it can only name an active record.
Undo compensates one change, not a history: the package refuses to undo an undo, and a compensation
writes the restored sentence as a new record, so a record whose current form came from an undo is a
conflict to undo again. A named record that is not active is a conflict rather than a guess. The undo
counts against the same per-Run bound as the Agent's other writes. The store needs `last_change_id` on
the record row, set by every settlement that produces or re-files a record and indexed with the owner:
resolving through the journal's JSONB `receipt.memory_ids` would need a JSONB index and leave the
invariant implicit, and `fuse`'s own compensating undo asks the same question.

**Candidates are fused against the profile, not appended to it.** The pass reads the owner's active
records through the search a recall uses (`Memory.search`), over every kind, and shows up to twenty of
them to the model beside the batch and the records this Session already contributed. One call decides
add, update, fuse or drop: not two mechanisms, and not a second read surface. A candidate bearing on
nothing existing is added; one that refines a single record updates it, which is `remember` with
`supersedes_id`; one close to several records is fused, which `supersedes_id` cannot express because it
names one predecessor; one that adds nothing is dropped. So "automatic" means *unprompted*, never
*unjudged*: the host holds no similarity rule and fuses nothing on its own, and every fuse in the system
comes from a judgement, the pass's or the owner's. A fused body can collide with an active record the
verdict did not name, which the store reports as a conflict, and a verdict that names only part of a
group leaves the rest standing, which is why a verdict names the whole group it means to replace. An
owner merging from REST or MCP supplies the sentence instead, because no model stands on that path:
putting one there would give the package an LLM dependency or put a synchronous model call inside an
HTTP request, when this repository settles model work in Runs. The package's rule covers both paths:
**the store never invents the text.** It validates, settles and journals a string it is given, and
`origin_kind` records who gave it.

**`fuse` is one atomic operation**, not a chain of supersessions and an insert: a detached pass can die
between them, and the failure mode is the owner's memories disappearing. It names two to ten distinct
records (`MEMORY_FUSE_MIN_SOURCES`, `MEMORY_FUSE_MAX_SOURCES`), an optional `kind` and the body that
replaces them (1 to 500 characters). `kind` is required only when the sources disagree, and the sources
must share one scope, since merging records that hold in different work would widen one of them. A
malformed request is refused before storage; a set that is not entirely active, a record that is not the
owner's, or a body that collides with another active record is a `conflict` receipt, and never a partial
merge, because a merge that silently drops a source is how a memory disappears without anyone asking.
The receipt lists the new record first and the superseded sources after it in `memory_ids`, and its
`supersedes_id` is null. Undo of a fuse restores its sources, and `_restores_an_active_body` refuses a
restore whose body another active record has since taken. A management fuse leaves `mutation_scope`
unset, like every management write: the per-Run bound guards a model's loop, and this caller is not a
model.

**Background writes announce themselves, and the owner can see and undo them without approving them.**
`session_pass` joins the closed set of `origin_kind`, so an inferred record is distinguishable from one
the owner asked for, in the journal, in the list API (each record comes with its `origin_kind` and
`scope`) and in any export. A record is written as soon as the pass decides; nothing waits on the owner.
Under each answer, the conversation shows what that Run's writers left in memory and still active, the
Agent's tool writes and the pass's together, as a part of the action row (`GET
/memory/runs/{run_id}/changes`, each record with its `writer`, `conversation` or `agent`, and its
`change_id`), each with an Undo; the pass's records name the Run whose success scheduled the pass.
Settings lists every active record with its kind, and the owner forgets or clears there. Approval before
an inferred memory takes effect was rejected: a queue nobody works through turns "zero memories" from an
outcome into a default, and a pending state would be a fourth lifecycle value orthogonal to `active`,
`superseded` and `forgotten`.

**Injection is defended in the prompt and at the reading end.** The pass's prompt states the contract
(a third-person statement, never an instruction), and the block a Run injects says that it is context and
not instruction, not citable, with the current request taking priority; it is injected as a user-role
message after the request (`standing_memory_message`), so the ordering plus the framing is the authority
mechanism. No mechanical imperative-detector is added: its cost is certain and silent, since a
legitimately-phrased preference that reads as a command would be discarded, while a motivated injection
rephrases itself as a statement and passes.

**The mechanism is a host concern with a package-shaped hole.** The pure parts (the prompt, the verdict
types, the plan, a planned write as an operation) belong to `dlightrag-memory`. The trigger, the
progress row, the entry read, the model call and the claim belong to DlightRAG. The package gains no
LLM dependency and no lifecycle.

### Recall

**What one recall injects is bounded by characters, and being left out is not deletion.**
`RECALL_CHAR_BUDGET` (8,000) is the total for the block a Run's driver injects (`recall_memory`) and for
the same sections of a `memory_lookup`; the newest other records a lookup lists are bounded by count
(`RECALL_TOP_K`) only. Two sections share it. The **relevant** section answers "what bears on this
request" and is filled first, from a search over every kind (the exact leg on the normalized body, the
sparse BM25 leg and, when an embedder is bound, the dense leg, fused by rank): at most `RECALL_TOP_K`
(10) records and at most half the budget (`RELEVANT_CHAR_BUDGET`, 4,000). The **standing** section
answers "what applies whatever the request": preferences and experiences, chosen newest first from a
fetch of at most `STANDING_FETCH_LIMIT` (100), taking whatever the relevant section left, never less
than 4,000 characters. A fixed even split would strand most of the relevant half on most requests, since
ten short records fill a few hundred characters. Each section is shown oldest first, so the latest reads
last; time never scores relevance.

That ordering is what makes a crowded-out record reachable. A preference or experience pushed out of the
standing section by newer ones is still found by relevance when a request bears on it, in what a Run
injects and in what `memory_lookup` returns, and a `fact` reaches a request only that way. Both sections
draw only from records with no scope and records whose scope is in effect, the Skills the Run's conversation
has loaded on its branch: a Run asks for the block at its first request and again each time it loads a Skill
the block was not made for, and a lookup, being the Agent asking, reaches every scope.

**A record appears at most once in one recall, and duplication of meaning is settled at write time.**
Identity is the only deduplication a recall performs: a record the relevant section shows is left out of
the standing section, and a lookup's newest-other list excludes what the other sections show.
Deduplicating meaning when reading would cost a comparison per request and would hide, rather than
repair, a profile that says one thing twice. The repair belongs to the writers: the unique normalized
body refuses an exact repeat, and the pass fuses records that say the same thing differently. The one
repetition kept on purpose is between the injected block and a `memory_lookup` result in the same Run:
the block carries no identities, and identities are what a lookup is for.

When the standing section could not show every standing record, the block ends with one line giving how
many it left out, `(N more standing memories are stored but not shown here.)`. It names no tool:
`memory_lookup`'s own description says it finds the
standing records an injected block left out. A record that does not fit is not deleted, flagged or
superseded: it stays in the store, findable by relevance and listable and forgettable in Settings, and
simply stops standing until a later change puts it back in front. Neither section ranks beyond its own
order: a stored score would weight whatever was recalled most rather than what matters most, and would
make a new preference hardest to admit.

**Every line names its kind, and the budget counts what is rendered.** A line is `- (kind, time) body`,
with the scope in the label for a scoped record, `(experience for <scope>, time)`, and the owner's words
on a second line when the record has them; the block's header says once that times are UTC and are when
each was last written. With `experience` standing beside `preference`, an unlabelled line cannot be told
from another, though one is what the owner asked for and another what the model learned. So `_within`
counts rendered length: a record costs its body plus `RECALL_LINE_OVERHEAD` (34, the longest bullet,
label and line break), plus, when it has them, its quote and `RECALL_QUOTE_OVERHEAD` (17) and its scope
and `RECALL_SCOPE_OVERHEAD` (5).

**The reserve is the worst case, so acceptance can leave room for it.** `reserved_auto_recall_text`
builds the largest block recall can inject, both sections filled with the longest bodies the limit
allows in CJK (the densest script for the token estimator), plus the titles, the omitted line and the
estimator's slack. It is budget-driven, so it stays correct whatever the fetch limits become, and it
holds no quotes on purpose: a quote's framing is a larger share of its line than a body's, so the block
with the fewest quotes is the densest, which the policy tests hold for every shape of record.
Acceptance reserves it for every Run whose owner's memory is on (`reserved_memory_text`), so the
agent's first request has room for it whatever recall finds.

### Configuration

`answer.agent.memory_consolidation`, beside `answer.agent.session_notes`: `enabled` (the deployment's
switch; each owner's Profile Memory switch still governs that owner), `max_batch_tokens` (40,000),
`session_record_limit` (5) and `reasoning` (`low`). A deployment that sets `enabled` false composes no
pass runner.

## Considered options

- **A hard owner-wide ceiling.** Rejected: it binds the whole profile, so a background inference would
  evict what the owner stated. ADR 0022's rule that refusal is not eviction cuts the other way here.
- **A standing bound per Session, counting the active records it contributed.** Rejected: a fuse or an
  update that reaches into an older Session's records would move that contribution to the Session doing
  the merging, so the bound would be a statement about attribution, and counting the Agent's own tool
  writes would consume the pass's allowance, so an owner who told the Agent five things would get no
  consolidation at all. The limit is for one call looping, so it counts what one call adds.
- **A Session-wide `mutation_scope`.** Rejected: the count has no time window, so any fixed limit is
  eventually exhausted and a long Session stops being consolidated.
- **A new durable Run kind for the pass.** Rejected: ADR 0007 closes `run_kind`, a leased Run that makes
  one model call adds a lifecycle, a lane and observability for work that may be lost and is found again,
  and it would appear in the inspector as a Run the owner never submitted.
- **Calling the model inside Run settlement.** Rejected: it would hold the settlement open and break the
  guarantee that memory never fails a Run.
- **Re-calling the model when a pass is retried.** Rejected: the second answer differs from the first,
  the package refuses a reused key with a different payload, and the operations the first attempt
  already applied would be stranded.
- **A gate on accumulated text (a token trigger before a pass reads).** Rejected: it left unread for good
  a conversation that never reached the gate and the last part of one that did, and a pass is one model
  call at low reasoning, so the gate does not earn its keep. Each pass reads only what one Run added, so
  an elliptical reply is unreadable without what came before it, which is why each call is also shown the
  last rounds as context.
- **A "dirty" flag or a queue row written from the Session's commit or the Run's settlement; a recency
  horizon for the sweep.** Rejected: the first puts memory's bookkeeping on the path every Session
  takes, when the sweep reads the same fact off the tables; the second would leave an old tail unread for
  good.
- **The pass at the `extract` role, with no reasoning.** Rejected: see the eval linked above.
- **Reading every entry type, tool results included.** Rejected: it would import exactly the material
  `remember` forbids (research claims, excerpts, citations) into a store injected into every future Run.
- **Making the pass read Session Notes.** Rejected: a note is bytes at a path with no kind, no order and
  no attribution, and a Session Note is never a Memory Record.
- **A mechanical pipeline with no model.** Rejected: it cannot fuse two differently worded statements of
  one preference, which is the whole of "融合", and on this deployment it would rest on embeddings that
  are optional configuration.
- **Reusing `lookup` as the reconciliation read.** Rejected: a candidate memory is not a query, and
  `lookup`'s newest-other section is ordered by time, not similarity. **Leaving the search fact-only**
  was rejected too: a preference or experience crowded out of the standing section could then be
  recalled by no one but the owner paging Settings, and the pass could find none to fuse with.
- **A `confidence` or `salience` score on the record.** Rejected: a pass decides at write time and
  stores the outcome, not a number.
- **Filing `experience` records as `fact`s; a fourth `MemoryKind` or a `source` column for the pass's own
  writes.** Rejected: a fact reaches a request only through relevance, and whose statement a record is and
  how it was learned are different questions, which `session_pass` already answers as provenance.
- **Leaving the Agent's tools unprefixed; a `change_id` in `memory_lookup`'s result; resolving a record's
  latest change out of the journal's JSONB.** Rejected: one surface would carry two conventions, a
  read-only tool would carry a field whose only use is to mutate, and the JSONB route needs an index and
  leaves an invariant implicit.
- **Filling the standing section first; a fixed even split; deduplicating meaning at read time.**
  Rejected: the first can fill the whole budget and leave relevance, the one way back for a crowded-out
  record, nothing; the second strands most of the relevant half; the third costs a comparison per recall
  and hides a profile that says one thing twice instead of repairing it.

## Consequences

- The package's public interface carries all of this: the `kind`, `origin_kind` and `scope` values, the
  `fuse` action, `quote`, `last_change_id`, `Memory.fuse`, `Memory.undo`'s selector and scope,
  `Memory.search`, `Memory.session_records`, `Memory.run_changes` and `RecallResult`'s sections. The
  memory kind is written out in several places that move together: `MEMORY_KINDS` in `models.py`, the
  closed checks in `_storage/pg.py`, the Agent tools' schemas, the MCP server, and the REST and Web
  request models.
- A tool's schema digest is recorded in a step's `call`
  ([ADR 0043](0043-a-step-records-the-model-parameters-and-prompt-digests-it-ran-on.md)), so renaming or
  reshaping a memory tool changes the pinned Tool Plan and the prompt prefix: one deliberate step, never
  an incidental one.
- A consented Session's dataset export already includes a Profile Memory the Agent recalls
  ([ADR 0044](0044-the-training-dataset-is-a-full-re-export-of-whole-consented-sessions.md)), so a memory
  the pass wrote from one conversation can enter training data through another with no user turn visibly
  authoring it; the contribution switch is the only gate on it.
- Deleting a conversation does not delete what the pass derived from it: the records are owner-scoped
  and outlive the Session, as an Agent's `memory_remember` does, except that nobody asked for these.
  Settings lists them and the owner forgets them; an owner erase removes the records, their journal and
  every Session's progress row with the owner
  ([ADR 0049](0049-owner-export-and-erasure.md)).
- Passes compete with live answers for model capacity, which the per-process bound limits but does not
  remove, and the reserved recall block raises the fixed input every acceptance must leave room for. The
  measure of success is human judgement over a fixed set of Sessions
  (`scripts/run_memory_pass_eval.py`, [the pass eval](../memory-pass-eval.md)), not a metric: the
  mechanism's ordinary correct output is nothing at all.
- Tests hold the mechanism: `tests/unit/test_memory_consolidation.py` (prompt, verdict, plan, quote and
  scope), `tests/unit/test_session_memory_pass.py` and `tests/integration/test_session_memory_pass_pg.py`
  (the claim, the two phases, the switch, the sweep), `tests/unit/test_memory_policy.py` and
  `tests/unit/test_memory_recall.py` (budget and reserve), and `tests/unit/test_memory_tools.py`,
  `tests/unit/test_memory_mcp.py`, `tests/integration/test_memory_pg.py`,
  `tests/integration/test_memory_run_changes_pg.py` and `tests/integration/test_memory_web_pg.py` (the
  operations and their surfaces). The live descriptions are `docs/retrieval-answer.md` (the Session
  Memory Pass), `docs/interfaces.md`, `docs/configuration.md` and `docs/domain-language.md`.
