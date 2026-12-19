# ADR 0077 — Goal mode continues automatically, and pause stops the running round

**Summary / 摘要**

A goal is one durable objective a Session carries across Rounds. The harness owns it; a Skill never wires
into it. The goal's durable phase is the whole continuation authority: `active` means the platform
continues it, `paused`, `blocked` and `complete` stop. Continuation is driven from the durable row and a
compare-and-set revision, so a settlement in any process can start the next round, and the process that
serves the Web/API surface scans the durable record at startup and about once a minute
(`deployment.goal_recovery`, default true, off in the other services of the bundled stack). A round is
one Answer Run delivered through the same fenced admission path as a human's next turn, and it continues
the same Session: a round is a budget boundary, not a context reset. Pause is immediate: it stops the
goal now, cancels the goal round already running and starts no next round, while a human turn already
running is not cancelled. Resume is a human decision. The model completes or blocks its own goal; a
Skill's sealed delivery that is not attested makes a completion a refusal.

目标是 Session 跨 Round 携带的一个持久目标，由 harness 持有，Skill 不接入其内部。目标的持久 phase 就是
全部继续权：`active` 表示平台会继续，`paused`/`blocked`/`complete` 表示停止。继续由持久行与 CAS revision
驱动：任意进程的 settlement 都能开始下一轮；承载 Web/API 的进程在启动时和之后约每分钟扫描持久记录
（`deployment.goal_recovery`，默认 true，内置栈的其他服务关闭）。一轮是一个 Answer Run，经与人的下一轮
相同的受 fence 保护的 admission 路径送达，并延续同一个 Session：round 是预算边界，不是上下文重置。
**Pause 立即生效**：立即停止目标、取消正在运行的 goal round、不再开始下一轮；已在运行的人类 turn 不会被
取消。resume 由人决定。模型自己 complete 或 block 目标；Skill 声明的封印交付未被证明时，complete 会被拒绝。

## Status

Accepted and implemented. The goal domain, the durable row and its compare-and-set store, the three
tools, the round driver, rounds that are Web conversation turns, the recovery scan, the goal bar and the
`/goal` commands are in place. Machine-enforced completion predicates are not part of it.

## Context

A Run is one message. A deliverable that needs several passes to gather, build and verify can end a Run
with an Answer that says the rest could be done "next round", and the platform had no durable objective to
continue and no point at which the evidence the reader would see could be handed back to the Agent while
the task still had a next step.

The shape follows the goal mode of DeepSeek Harness: one persisted goal per session, a compare-and-set
`revision`, a driver that starts the next round when the agent goes idle, completion decided by the
model's own tool call with no evaluator, an autonomous block accepted only after a threshold of rounds, and
a goal that the model or the user creates but nothing forces. Two things differ here. The reference keeps
the permission to continue in process memory (an `armed` flag that every process start clears and a human
re-grants); this product does not, because the flag parked live work behind a Resume button after every
restart, let a second process disagree about the same goal, and put text in front of the model that
described a permission it could neither see nor change. And the reference's round is a turn of one live
agent, while here a round is a whole Run, so the budget is small and the round boundary must carry the
Session's files.

The product also has two tracks that must stay independent. A Skill is a bundle of text, scripts and
references that must gain monitoring and checkpoints without a harness release; the harness provides the
general points without knowing which Skill is loaded. The Skill-facing surface is already declarative:
`required_reads`, `attestation` and the sealed-artifact claim in frontmatter (ADR 0057, ADR 0058). Goal mode consumes that surface and replaces none of it, and no goal code names a Skill.

## Decision

**The harness owns the goal; its durable phase is the only permission to continue; a round is a
continuation of the Session delivered through the same admission as a human turn.**

1. **Goal state and its transitions are domain objects with no I/O** (`agent_modules/goals/goal.py`). One
   goal per Agent Session: `Goal{id, revision, objective, phase, max_rounds, rounds_started,
   blocked_reason}`, phases `active | paused | blocked | complete`. Every mutation is a compare-and-set on
   `revision`, refused as stale once superseded. `edit` changes only the objective or the round cap and
   the cap may not fall below the rounds already started; an objective and a blocking condition are at
   most 2,000 characters. The cap is any positive integer with no product ceiling, and the default is
   16 (`DEFAULT_MAX_ROUNDS`; the reference's deployment default is 256, but a round here is a whole Run).
   There is no `armed` state, no activation cache and no process-local permission: the phase and the round
   count are the complete continuation state.
2. **The Goals Module owns the service; an adapter implements its one store port.** `GoalService`
   (`agent_modules/goals/goal_service.py`) holds authority and the compare-and-set and is typed by the
   narrow `GoalStore` port (load, insert, replace, replace-completed, delete, list-active).
   `PGAnswerGoalStore` implements it over one current row per Session in `dlightrag_answer_goals`, so a
   lost race is a stale refusal and never a silent last writer. `NoticingGoalStore` wraps the port so that
   every write, whichever caller made it, raises the owner's Notice when it leaves a goal `blocked` and
   resolves it when the goal leaves `blocked` (ADR 0131). The domain, the service and the tools import no
   Skill module, no Child runner and nothing of `application`, and the round driver does not import the
   provenance package; the import-linter contracts `goal-domain-independence` and
   `goal-driver-names-no-skill-provider` hold both.
3. **Three tools, and the model names neither the goal nor its revision.** `create_goal`, `get_goal` and
   `update_goal` are the Goals Module's tools, composed into a Run's own agent, and a Child Session never holds them: a Child
   spends a Run's capability, and the goal is the Run's own authority (ADR 0025). `update_goal` acts on
   the goal the Run last saw: the one it was admitted with (recorded in its prepared input at acceptance,
   for a direct turn as for a goal round) or the one its last goal call returned. A Run admitted with no
   goal has seen none, so its first update is refused with the goal as it now stands; no `get_goal` is
   needed first. A refusal because the goal moved shows the goal as it now stands, and the Run's next
   update acts on that.
4. **Authority is split between the model and the human.** `edit`, `pause` and `resume` act on a direct
   human turn only; `create` is refused from a goal round; `complete` and `blocked` are the model's, also
   from a goal round. An autonomous `blocked` from a goal round is accepted only after
   `BLOCKED_AFTER_ROUNDS` (3) rounds have started; the prompt asks for the same condition across those
   rounds, and no condition streak is persisted. A direct human turn may block at once. A paused goal is
   resumed by the human (the goal bar or `/goal resume`) and the model's tool path refuses it; resuming
   an active goal is an idempotent no-op. A goal that is `complete` may be replaced by `create`
   atomically; an unfinished goal must be paused, blocked or cleared before another takes its place.
5. **Continuation is automatic, from durable state plus the compare-and-set.** `GoalRoundDriver`
   (`application/answer/continuation/goal_rounds.py`) hears the coordinator's settlement. When a
   successful Run settles, the Session is idle and the goal is `active` with rounds left, the driver
   admits the next round under a compare-and-set on the goal's revision, so a settlement may run in any
   process and a retry replays instead of duplicating. A human turn that fails or is cancelled changes
   nothing about the goal. A goal created by `/goal` outside a turn starts round 1 at once, including in a
   conversation with no prior Run, and so does a goal Schedule's fire (ADR 0103); a human `resume` starts
   the next round when no Run is advancing the Session. `rounds_started` counts admitted rounds; an
   admitted round whose Run is never created is given back, and a continuation dropped before it ran
   returns its admission.
6. **Failures are durable phases, never silent retries.** A failed goal round records `blocked` with the
   failure it observed and a resume instruction; a goal round that ends on the model's output token limit
   (the provider stop reason reaches the settlement) records `blocked` with a retry reason; a cancelled
   goal round records `paused`; at the round cap the driver records `blocked` with the round-limit reason
   and a human raises the cap and resumes. A harness stop applies only to the goal revision the round was
   admitted for: a newer human decision (pause, resume, edit, clear) wins and the stop is a no-op. There
   is no abnormal-failure auto-retry: the durable stop waits for a human.
7. **Recovery is a deployment scan, not a permission.** The process that serves the Web/API surface scans
   durable `active` goals when it starts and every 60 seconds afterwards (`resume_after_restart`). For each
   goal whose Session is between Runs it delivers a continuation a previous process left pending, starts
   the next round, or records the cap; for a goal with no answer Run to continue from it starts the round
   through the Web conversation that owns the Session (a Session with no conversation waits for the next
   human trigger); for a goal whose Session already has a Run in flight it does nothing, because that
   Run's settlement is the trigger. A terminal goal round whose settlement was lost is replayed to the
   same durable stop its settlement would have recorded. `deployment.goal_recovery` (default `true`) keeps
   exactly one process scanning: the bundled Compose stack turns it off for its MCP and reader services.
   The pending-continuation row and the compare-and-set fence any overlap. The same scan also starts
   the turns an owner's limit of Answers working held back (a round among them, whichever conversation's
   Run held the place: ADR 0042, "What the limit holds back starts once a place is free"). A round the
   access rules refuse (its owner can no longer query any workspace the goal was started in) is not
   started: its admission is returned and the goal is blocked with that reason, which tells the owner as
   any blocked goal does and waits for them to choose workspaces they can read and resume; so is a round
   nobody has confirmed the identity of for longer than `standing.max_age_days`, whose reason says a
   message from its owner in the conversation renews it.
8. **Pause is immediate.** A human pause records `paused`, drops the continuation still waiting and gives
   its admission back, and asks the Run service to cancel the goal round already running; no next round
   starts. A human turn already running is the reader's own work and is not cancelled. Cancellation is
   best-effort: the phase is already `paused`, so a round the runtime cannot interrupt finishes without
   starting another. A pause that stops spending at once costs the cancelled round's uncommitted work,
   which the resumed round does not carry (only a succeeded Run commits its files). `edit` drops the
   waiting continuation the same way, because a continuation admitted under the old objective must not run.
9. **A round is a same-lane continuation, delivered like a human's next turn.** The driver never accepts a
   turn directly in a Web conversation: it reserves a pending-continuation row
   (`web_conversation_goal_rounds`), admits the round on the goal, and asks the one fenced delivery path to
   deliver it. Delivery admits the round through the Session work head's compare-and-set
   (`dlightrag_session_work_heads`) in the transaction that links the turn, exactly as it admits any
   next turn at rest; a Session that is busy refuses with the typed `session_busy`, and a pending
   continuation waits for the next settlement. Human work has priority: a queued human message is
   delivered first and the continuation only when the human queue is empty, so a goal round and a human
   turn are never two producers contending for one lane. The delivery is idempotent under a key derived from
   the conversation and the request, and a round continues the workspaces the reader selected. A Run with
   no Web conversation (REST or MCP) is accepted as an ordinary Answer Run with the same prompt. Rounds are
   admitted under default policies, not the original caller's (`caller=None`).
10. **One round is one Answer Run, and in-loop continuation is rejected.** A Run is the durable answer
    boundary in five senses at once: the web turn's durable answer, the stream the reader watches, the
    state queue delivery is fenced against, the failure unit that blocks or pauses a goal, and the commit
    that produces one Agentspace snapshot. Carrying several rounds inside one live loop would either give
    one answer for many rounds, dropping the per-round deliverable the prompt and the cap rely on, or need
    a multi-answer turn model and a second continuation path for the queue fence to reason about, which is
    the two-producer shape this decision removes. If rounds inside one loop are ever wanted, that needs its
    own ADR and its own turn model.
11. **A round continues the Session.** The Session owns its Agentspace head (ADR 0075): a Run that
    continues the conversation, a follow-up or a goal round, copies the committed head into its private
    epoch before it starts, everything except `tmp/`, `notes/` and `skills/`; a succeeded Run's files
    become the new head by compare-and-set in the terminal transaction, and a failed or cancelled Run
    never advances it. `notes/` comes from the memory plane (ADR 0022). A single mutable directory shared
    by every Run was rejected for the reason ADR 0019 and ADR 0022 gave: a failed Run would leave
    half-written files the next Run trusts and two live Runs would write the same paths without a lock.
    A round also keeps the conversation history, and it is told so: the round prompt says that it
    continues the same Session and is a budget boundary, asks for a terse `notes/goal.md` handoff when
    work remains, and says that a previous round's `load_skill` is context but that only a load in the
    delivering Run counts for delivery attestation.
12. **Skills declare; they do not wire.** Goal mode adds no Skill-facing surface. A Skill's own checks live
    in its scripts and references and are invoked by the Agent; the harness never executes Skill content
    to monitor it. The check that serves a goal is the pre-delivery checkpoint inside the Run: the
    delivery ledger's findings (`RunOrchestrator.delivery_findings`) become a `DeliveryWarningEntry`
    the model sees before it completes, at most twice per operation, and a failure in the check never
    blocks completion. It is advice, not a gate. The one gate is the sealed claim: while a Skill the Run
    loaded declares a sealed artifact that the Run has not attested (its seal was refused, or none was
    made), `update_goal complete` is a refusal and the goal stays active for the next round
    (`RunOrchestrator.goal_completion_refusal`, which reads the seal's state); `blocked` with the
    concrete condition remains the honest early exit. A final round that loads no sealed Skill is not
    gated, and the reader's record still marks an unattested delivery.
13. **The text states the shape it runs in.** The guidance in the system prompt, the three tool
    descriptions, the round prompt and the terminal results say the same things: the platform continues an
    active goal automatically and a restart does not stop it; there is no re-arm; `update_goal` acts on the
    goal the Run last saw (a Run recovered in another process reads that back as the goal its own last
    write left, since the goal row names the Run that wrote each revision); complete only when the objective is achieved and any sealed delivery is
    attested; block only on a concrete condition across the threshold; pause is immediate and resume is the
    human's; name `max_goal_rounds` when the objective needs more than the default. Where a loaded Skill
    says in its own words when its work is done, that is what achieved means for a goal of that work; the
    platform checks only the Skill's sealed delivery, and a delivery that passes is not the work done. A
    terminal result asks
    the model to write a closing message and stop calling tools: for `complete` the outcome, the evidence
    and verification, the concrete results and what the reader should do next; for `blocked` what is done,
    what remains, the condition, what was tried and what the user must do to continue.

## The reader's surfaces

- **The goal bar** above the composer shows the phase, the round, the objective and a blocked condition,
  and offers pause, resume, edit and clear. It draws nothing while the conversation carries no goal, and
  an `active` goal needs no resume control. Resume is offered for a paused or a blocked goal; when the
  round cap is exhausted it asks for a higher cap and raises it before resuming. A paused, a complete
  and a blocked goal each show one plain line: a pause cancelled the round in progress, starts no next
  round and leaves the reader's own running turn alone; a complete goal starts no further round; a
  blocked goal is resumed, or has its cap raised when the cap stopped it. The bar reads again when the
  conversation changes, after a command, when a goal-writing tool settles and when a turn settles.
- **`/goal` is the same surface without the bar.** The server parses and executes each command
  (`/goal` reads the goal, `/goal <objective>` creates one, `/goal edit <objective>`, `/goal cap <n>`,
  `/goal pause|resume|clear`) and keeps the command event, with its input and result, in the conversation;
  it never reaches the model as a turn. A refused command shows the stable reason of the refusal. It is one
  entry in the composer's command catalog.
- **A goal round announces nothing per round.** A per-round notice would claim the conversation finished
  while the goal is still running; reaching a terminal phase sends one notice, and a blocked goal raises
  the owner's Notice until it leaves `blocked`.
- **A Web conversation is its Agent Session from creation**, so a goal, which is Session-owned state, can
  exist before the first Run.

## Consequences

- A restart continues the work: the serving process's scan takes the durable goal up again, and the reader
  sees an ongoing goal rather than one parked behind a Resume button.
- The goal stack is testable without any Skill installed, and a Skill is testable without a goal.
- The Agent and the reader cannot be shown different facts: the in-run checkpoint reads the same delivery
  ledger as the reader's record, which stays evidence and never a gate.
- Multi-process continuation is grounded in the durable row and the compare-and-set; the only deployment
  switch is whether a process runs the scan.
- A crash can still lose work in two narrow places. On the Web path a crash after the continuation is
  queued is replayed from the pending row and a lost settlement observer is retried by the next scan; a
  crash between `admit_round` and the acceptance of the first round of a `/goal` create burns that
  admitted round, which counts against the cap; and a goal without a Web conversation can lose one
  admitted round between admission and Run creation. A process with `goal_recovery` off does not scan, so
  a goal whose settlement was lost there waits for the scanning process or a human trigger.
- Known limits: no in-loop continuation, no machine completion predicate beyond the sealed-delivery
  evidence of the completing Run, no resource budget beyond the round cap, no concurrent rounds in one
  Session, no second live agent, and no driver-initiated steer of a running goal round. A per-caller
  effort ceiling or active-run limit is not replayed on a round.

## References

- [ADR 0019](0019-turn-accurate-forking-and-the-carry-point.md) — the carry point a fork seeds from.
- [ADR 0022](0022-session-owned-memory-and-run-owned-products.md) — Session-owned memory.
- [ADR 0025](0025-a-child-inherits-capability-not-authority.md) — a Child holds no goal.
- [ADR 0057](0057-a-skill-names-what-a-run-must-read.md) and [ADR 0058](0058-a-skill-declares-the-verifier-of-its-delivery.md)
  — the declarative Skill surface goal mode reads.
- [ADR 0075](0075-workspace-names-the-corpus-and-agentspace-names-the-agents-files.md) — the Agentspace.
- [ADR 0103](0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md) — a goal Schedule.
- [ADR 0131](0131-what-needs-the-owner-is-a-typed-notice-kept-in-postgresql-shown-in-the-web-and-pushed-to-their-devices.md)
  — the Notice a blocked goal raises.
