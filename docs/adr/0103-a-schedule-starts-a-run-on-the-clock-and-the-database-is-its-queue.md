# ADR 0103 — A Schedule starts a Run on the clock, and the database is its queue

**Summary / 摘要**

A **Schedule** is an owner's durable record that starts an Answer Run at times it names, as that owner, through the
same admission and conversation path a human turn takes. Without it every Run starts because a person sent a turn or
because a Run that just settled continues (a goal round, a queued turn, a Child's report), and recurring work (a weekly
review, a watch on a filing, a digest of a corpus) is driven from outside by a script or by hand. The database is the
queue: a process claims a due Schedule with `SKIP LOCKED`, writes one **Fire** per slot under a unique key, and starts
the Run with an idempotency key derived from that slot, so each slot starts at most one Run in any number of processes,
with no leader and no cron. Missed slots collapse into at most one late fire; a fire whose previous Run is still live
is skipped, never queued; authority and policy are read at each fire, not frozen at creation; a spend ceiling, a
failure streak or lost access pauses the Schedule with a stated reason and tells its owner through a Notice. A fire can
start a goal, and the goal's own rounds continue it (ADR 0077). The owner manages Schedules in the Schedules dialog
that the sidebar's Scheduled row opens, and the Agent manages them from a chat on a turn a person started, under the
same rules and never with a goal or a spend ceiling of its own. Watching something is a recurring Schedule whose prompt
holds the condition, and a Run a Fire started can tell its owner something in one line of its own, as a Notice. A
Schedule may carry a **check command** the Agent wrote: at each slot the harness runs it in the sandbox, in the
conversation's workspace, with no model call, and starts the Run only when it prints something. A call to the product's
authenticated REST interface can also trigger a Schedule at once, carrying text that reaches the Run as data.

**Schedule** 是 owner 的持久记录，在它指定的时刻、以该 owner 的身份、走与人类 turn 相同的准入和对话路径启动一个 Answer Run。
没有它，每个 Run 的起点要么是人发来的一轮，要么是刚结束的 Run 接着做（goal round、排队消息、Child 回报），周期性的工作（每周复盘、
盯一份公告、汇总一个 corpus）只能靠外部脚本或手动。数据库就是队列：进程用 `SKIP LOCKED` 认领到期的 Schedule，按 slot 写入唯一的
**Fire**，并用由该 slot 导出的 idempotency key 启动 Run，因此无论多少进程，每个 slot 至多启动一个 Run，不需要 leader，也不需要
cron。错过的 slot 合并为至多一次补跑；上一次的 Run 还在跑时本次直接跳过，不排队；权限和 policy 在每次触发时读取，不在创建时冻结；
花费上限、连续失败或失去访问权会暂停 Schedule、写明原因，并以 Notice 告知 owner。一次触发可以启动一个 goal，由 goal 自己的轮次继续
（ADR 0077）。owner 在侧边栏 Scheduled 行打开的 Schedules 对话框里管理 Schedule；Agent 也能在人发起的 turn 里从对话中管理它们，
规则与 owner 相同，但不能设置 goal，也没有自己的花费上限。"盯着一件事"就是一个周期性的 Schedule，条件写在提示词里；由 Fire 启动的 Run
发现了情况，可以用一个不带文字的工具告诉 owner。Schedule 还可以带一条由 Agent 写的**检查命令**：每个 slot 由 harness 在沙箱里、
在该对话的 workspace 中运行它，不调用模型；只有它有输出时才启动 Run。产品已有的、经过认证的 REST 接口也可以立刻触发一个
Schedule，并带一段文字，这段文字以数据的身份交给 Run。

## Status

Accepted and implemented.

## Context

The runtime holds every part a clock-started Run needs except the clock:

- **Durable Runs and admission** (ADR 0007): a Run is admitted under per-owner and per-process limits, survives a
  disconnect, and accepts an idempotency key, so a retried request replays the Run it already created instead of
  creating another.
- **Turns that nobody typed.** A goal round (ADR 0077) and a queued turn become the next turn of a Web conversation
  without a human at the keyboard. The goal recovery scan has the pattern a Schedule needs: durable state, a periodic
  scan in the serving process, and a pending row that fences concurrent attempts.
- **The database as a queue.** Run claims, the Connection refresh, corpus promotion jobs and the Notice push all claim
  work in `SKIP LOCKED` batches that need no leader. A due Schedule is the same shape: a row whose `next_fire_at` has
  passed.
- **Authority at the door** (ADR 0042): Runtime Policies are read when a Run is admitted and pinned into it. A Run
  started by a clock must take the owner's authority as it stands at that moment, not as it stood when the Schedule was
  written.

What a Schedule adds is a durable record of *when*, a way to turn a due time into exactly one Run, and the rules for the
cases a human turn never meets: the process was down at the time, the previous fire is still running, the owner lost
access in between, or the work costs more than the owner meant to spend while nobody is watching.

Recurring work is also where an unattended agent can spend most. One Run with goal rounds can spend a great
many tokens; a Schedule multiplies that by its cadence with no human in the loop. The spend rules are therefore part of
the decision.

## Decision

1. **A Schedule is the owner's durable record of recurring or one-time work.** It holds:
   - the **turn**: the prompt (at most 20,000 characters) that becomes the user message of each fired Run, a name (at
     most 120), the workspace selection as the owner made it, and optionally a
     **goal round cap**, which makes it a goal Schedule whose prompt is the goal's objective, and whether its Runs
     are **independent** of the owner's other conversations (Decision 19), which is fixed when it is made;
   - the **target**: `new_conversation` (each fire opens a new Web conversation, titled from the Schedule and the slot;
     the default) or `same_conversation` (each fire is the next turn of one conversation — either opened at the first
     fire, or bound at creation to an existing owned conversation via `conversation_id`, or from a chat via
     `create_schedule(target="this_conversation")`, so the Session's notes, memory, Agentspace and any attached check
     script are carried from the very first slot);
   - the **cadence**: either a recurrence, a five-field cron expression (`*`, lists, ranges and steps; no names or
     macros) evaluated in an IANA time zone the owner chooses, or a single `at` instant;
   - the **state**: `active | paused | completed` (a single time whose Fire started a Run, or any Schedule its own Run ended, Decision 15; a one-time Fire that
     started nothing pauses it instead, so the owner can move `at` and resume), the pause reason, `next_fire_at`, and the
     spend ceiling.

   A Schedule belongs to one owner, as a conversation does. It is not shared and not a workspace object.
2. **Wall-clock time in the owner's zone.** The recurrence is evaluated in the Schedule's zone, so "Monday 08:00
   Europe/Stockholm" stays 08:00 across daylight-saving changes. A local time that does not exist (the spring gap) fires
   at the first valid instant after it; a local time that occurs twice (the autumn overlap) fires once, at its first
   occurrence. A recurrence with two consecutive slots in the next 400 days closer than `schedules.min_interval_minutes`
   (default 60) is refused at creation and at edit; the minimum is a spend guard, not a technical limit.
3. **The database is the queue, and a slot fires at most once.** Each process that runs Schedules
   (`deployment.schedules`, default `true`) looks every `schedules.look_interval_seconds` (default 30) for active
   Schedules with `next_fire_at <= now`, claiming them `FOR UPDATE SKIP LOCKED`. In the same transaction it inserts the
   slot's **Fire**, unique on `(schedule_id, slot)` and `pending`, and advances `next_fire_at` to the next slot after now.
   It then starts the Run with an idempotency key derived from the Schedule and the slot (a UUID, the same for the same
   slot) and records the Run id on the Fire. A crash after the Fire is written and before the Run exists leaves a
   `pending` Fire; a look retries a `pending` Fire nobody has touched for two look intervals with the same key, and it
   first asks for the Run that key already created, so a retry records that Run rather than judging the rules again. A
   `pending` Fire that could not be started while its slot was still within its grace becomes `missed` and carries the
   last error, so a retry never starts stale work. The same look settles a `started` Fire whose Run ended while nothing
   was listening (after five minutes without a settlement). Any number of processes may run the look; none of them is a
   leader. Time is the database's: every "now" the look and the Schedule service decide by is read from the database,
   not from the process, so replicas whose clocks differ still agree on what is due.

   Only a process that hosts Web conversations runs the look, because a fire becomes a conversation turn; the MCP-only
   service and the corpus-read-only reader process set `DLIGHTRAG_DEPLOYMENT__SCHEDULES=false`, as they do for goal
   recovery, and the Web/API process looks.
4. **Missed slots collapse into at most one late fire.** When the look finds a Schedule whose `next_fire_at` is in the
   past by more than one slot (the deployment was down, the Schedule was paused and resumed), it fires the **latest**
   missed slot once, if that slot is within the grace window: half the way to the slot after it, at most six hours; a
   one-time Schedule's grace is one hour. The other missed slots start nothing; one `missed` Fire per gap records how
   many slots it covered and the first and last of them. Resuming a paused Schedule never replays the slots it slept
   through beyond that one.
5. **A fire whose previous work is still live is skipped, not queued.** If the Schedule's previous Fire has a Run that
   has not settled (including the goal rounds that Run started), an earlier Fire of the Schedule is still starting, or
   the target Session already has a Run in flight, the new slot is recorded as `skipped_busy` and starts nothing.
   Queuing would let a slow Schedule build a backlog that runs back to back after an outage; the next slot is the next
   chance.
6. **A fire runs as the owner, with the owner's authority at that moment.** The fire builds the same Answer request a
   human turn in the target conversation would, and admission reads the owner's Runtime Policies and workspace access at
   the fire (ADR 0042). The owner's identity is the one place the fire cannot read fresh: with no request there is no
   token, so the Schedule keeps the principal (user id, auth mode and claims) the owner last presented when creating,
   editing or resuming it, and the access gate evaluates the current access rules and policies against that principal at
   every fire. A principal that no longer maps to the Schedule's owner (the deployment's auth mode or issuer changed) is
   refused. Claims the identity provider has since revoked would otherwise outlive the revocation, so a token-issued
   (`jwt`) principal kept longer than `standing.max_age_days` (default 30; the one age a conversation's recorded standing is held to as well, ADR 0042) is not started either: the Fire is
   recorded `skipped_standing` with the reason, which is not a failure and pauses nothing, and the owner is told once for as long as the skipping goes on (a Notice that ends when they read it, and
   again if it begins afresh). The Schedule goes on by itself when the age is raised, or when its owner edits it or pauses and resumes it, which renews the principal; a one-time Schedule, which has no
   next slot, waits paused as for any Fire that started nothing. An administrator who tries a smaller number therefore stops nothing for good. A workspace the owner can no longer read is dropped
   from the selection; if none remains, or admission refuses the turn as invalid or its conversation is gone, the Fire
   records `refused` with the reason and the Schedule pauses. A Schedule is not a service identity and never holds
   authority the owner lacks. Its Run and every Child it starts inherit exactly what a human turn's would (ADR 0025). The
   Runtime Policy values the Fire's Run is accepted under are those read for that principal, and the Run keeps them, so a
   queued message, a goal's next round or a turn a message woke in the conversation it opened is accepted under them and
   under none wider (ADR 0042).
7. **Admission limits apply unchanged.** A fire refused by the owner's active-Run limit or the process admission limit
   records `skipped_limit` and starts nothing; the Schedule stays active and the next slot tries again.
8. **Spend is bounded per Schedule, read at admission.** A Schedule may carry `max_tokens_per_day` (a rolling 24 hours,
   counted from the usage record of its fired Runs, their Children included, and of the goal rounds those fires led to);
   `schedules.default_max_tokens_per_day` sets the value a new Schedule starts with. A fire whose Schedule has already
   reached its ceiling records `refused` with the spend reason and the Schedule pauses. The ceiling is checked before a
   Run starts; it does not cut a running Run short, and a goal fire is bounded inside the Run by its round cap. An owner
   may hold at most `schedules.max_active_per_owner` (default 20) active Schedules, counted when one is created or
   resumed.
9. **Failure pauses; nothing retries on its own.** A Fire whose Run fails records `failed` with the Run's error. A
   refusal only the owner can clear (lost identity or access, the spend ceiling, a turn admission rejects as invalid)
   pauses the Schedule at once. Otherwise `schedules.failure_streak` (default 3) consecutive Fires that end `failed` or
   `refused` pause the Schedule with the last reason; a Fire that could not be started before its grace ran out counts
   too, and carries the last error as its reason. The streak counts only Fires after the last resume; a skip, or a gap
   missed with no error behind it, is not counted, and one success or cancellation ends it. A Fire still `pending`
   when its Schedule is paused is cancelled, not started. A failed fire is not retried before its next slot, and a paused
   Schedule fires again only when the owner resumes it.

   A Schedule the platform pauses is a `schedule.paused` Notice for its owner, closed when they resume or delete it; a
   Fire that fails or is refused without pausing is a lesser `schedule.fire_failed` Notice, closed when a later Fire
   succeeds, when the Schedule pauses (the pause Notice takes over) or when it is deleted, and an `action` one for a
   one-time Schedule, which will not fire again
   ([ADR 0131](0131-what-needs-the-owner-is-a-typed-notice-kept-in-postgresql-shown-in-the-web-and-pushed-to-their-devices.md)).
10. **A goal fire is a goal start.** A Schedule that carries a goal round cap starts a goal, and its fire
    creates the goal, whose objective is the Schedule's prompt, in the target Session; the fire's Run is the goal's
    round 1: a real goal round, admitted through the goal's own revision and pending-round fence, so ADR 0077's driver
    settles and continues it exactly as it does any goal (a failed round blocks the goal, a cancelled one pauses it). The
    Fire tracks round 1 only; the later rounds are the goal's, shown in its conversation. With `same_conversation`, a
    fire finds the previous goal either finished (`complete`), and replaces it, as ADR 0077 Decision 4 allows, or still
    unfinished, and never overwrites it. An `active` goal is live work, so the fire records `skipped_busy` (Decision 5).
    A `paused` or `blocked` goal is waiting for the owner, so the fire records `refused` with that reason and does not
    pause the Schedule at once: it counts toward the failure streak (Decision 9), so after `schedules.failure_streak`
    such Fires in a row the Schedule pauses where the owner can see why, instead of skipping in silence forever.
11. **The turn says it was scheduled.** The fired Run's user message is the Schedule's prompt, the owner's own words,
    after one harness line that names the Schedule and the slot's local time, so "this week" in the prompt has a date.
    The Fire records the Run it started and the conversation it went into, and the conversation list marks a
    conversation a Fire wrote with its Schedule's name. The Run's continuation kind is `scheduled`; a goal fire's first
    round keeps the `goal_round` kind and is linked through its Fire the same way.
    The Session Memory Pass reads the turn like any other owner turn.
12. **Owners and the Agent manage Schedules.** The REST API (`/schedules`) and the Web (`/web/api/schedules`) create,
    read, edit, pause, resume, run now and delete a Schedule, list its Fires newest first in pages, and preview the next
    five slots of a cadence under every rule saving it would meet (`POST .../preview`; nothing is stored). The Web side
    serves the sidebar's Scheduled row, which shows how many Schedules are not completed and opens the Schedules dialog: the
    list, a Schedule's detail with its Fire history, and the form. A Schedule that is not the caller's is as unknown as
    one that does not exist (404), and the workspaces a caller names are authorized for `workspace.query` as for an
    Answer. "Run now" is a manual Fire with its own slot, the request time, under every rule above; it is refused while
    the Schedule has a Fire pending or started, and it is allowed on a paused or completed Schedule, because the owner
    is present, without resuming it. Editing the cadence or zone recomputes `next_fire_at` from now when the slots
    differ; whether a Schedule starts a goal, and its target, are fixed when it is made, and a completed Schedule takes
    no edit. Deleting a Schedule stops future fires and deletes its Fire history; the conversations its Runs wrote stay,
    as any conversation does.

    The Agent has four tools over the same service (`list_schedules`, `create_schedule`, `update_schedule` and
    `delete_schedule`, where pausing and resuming are `update_schedule(paused)`) in the Schedules Module
    (`agent_modules/schedules/`), and every rule above applies to them unchanged: the minimum interval, the cap on
    active Schedules, cadence validation, and no edit of a completed Schedule. A refusal comes back as a tool error the
    model can act on. The limits are these:

    - **A turn a person started.** Only the continuation kinds a person starts (a new turn, the next turn of
      a conversation and a fork) are offered the tools, an allowlist: a Schedule's fire (`scheduled`), a goal round (`goal_round`) and any kind added
      later have none of these four declared, so a Schedule never creates a Schedule and an unattended goal loop never does
      either, whoever the fire acts as. (What a fire's own Run holds instead is Decision 14's one tool.) A REST or MCP answer submission by an authenticated client is a turn its own
      client started and is offered them. A Child Session never holds them (ADR 0025). Acceptance
      pins whether a Run is offered them in its input, as it pins its plan, so whichever process claims the Run
      composes the tools it was accepted with: every process holds the Agent's way to the Schedule service, and
      `deployment.schedules` only says which processes look for due Schedules.
    - **No goal and no ceiling.** The Agent's tools have no round cap and no `max_tokens_per_day`. A Schedule the Agent
      creates starts with `schedules.default_max_tokens_per_day`, and an edit by the Agent never touches the ceiling or
      the goal; only the owner changes either, or makes a goal Schedule, in the Schedules dialog. A Schedule that starts
      a goal is the owner's to change and resume: the Agent may rename, pause or delete it, nothing more.
    - **The owner's latest human turn.** The Schedule acts under the identity of the owner's latest human turn: the
      caller acceptance keeps, one record per owner (`dlightrag_owner_principals`), replaced by each such turn and
      never written into a Run's input, which is what an owner's own request would store (Decision 6). A record older
      than a day (`OWNER_IDENTITY_FRESH_FOR`, one constant for reading and dropping it, and no setting: it says
      whose latest turn it was) is no one's latest turn, so with none under a day old the tools answer
      `schedule_unavailable`, and a turn that could not keep it still runs. The record says when that turn presented
      the identity (`updated_at`), and a Schedule the Agent creates, edits or resumes on it is confirmed at that
      time (`principal_stamped_at`), not when the Agent acts: what is made on a day-old identity is no fresher
      than it, so a long Run, or a Schedule that is made and remade, cannot renew an identity by using it. The
      same record is the identity a one-off Schedule that the deployment itself starts for its owner acts under,
      confirmed likewise; an owner who creates, edits or resumes a Schedule themselves confirms it then. Nothing the model passes names an owner, and a workspace named for the
      Schedule is one of the workspaces the Run already reads.
    - **Bounded against text that asks for work.** What a Run read (a page, a file, a tool result) can ask for a
      recurring instruction. A turn makes at most one Schedule, a second waiting for the user to confirm; the minimum
      interval, the cap on active Schedules and the Schedule's ceiling bind it; and every Schedule records whether its
      owner, the Agent or the deployment (`system`) last made, edited or resumed it (`changed_by`; pausing, deleting and
      running now leave it).
    - **Said back and visible.** The Agent creates one only when the user asks for recurring or deferred work, takes
      the user's time zone from the user rather than assuming one, and tells the user the name, the cadence in words
      with its zone, and the next run. When an edit is saved and the pause or resume that followed is refused, the
      result says which was which. Every Schedule the Agent made is in the owner's Schedules dialog, whose list (and the
      Scheduled row's count) is read again when a Run settles, where the owner can pause or delete it.
13. **Fire history is bounded.** A Schedule keeps its latest `schedules.fires_kept` (default 200) Fires; older ones are
    trimmed in the transaction that writes a new one. A Fire's state is one of `pending`, `started`, `succeeded`,
    `failed`, `cancelled`, `refused`, `skipped_busy`, `skipped_limit`, `skipped_standing`, `missed` or `check_failed` (a check command that
    failed, Decision 17), with the reason for every state that started nothing. A Fire also says what started it
    (`origin`): the clock, its owner's hand (Run now), a call from outside the product or a check command.
    Every Fire also shows its outcome in the Schedules dialog: the one line its Run told its owner (Decision 14), or "Nothing
    to report" for a Run that succeeded without one, or the reason of a Fire that started nothing or failed, and, when
    its Run changed the Schedule's clock, what it decided and why (Decision 15). The Schedule's own status line carries the
    reason of the last such change beside the state it explains. All of it is the Run's words shown as text.

14. **Watching something is a Schedule whose prompt holds the condition, and a Run it starts can tell its owner.** There is no
    trigger but the clock. An owner, or the Agent for them, makes one recurring Schedule in the same conversation (so the
    Session's files and notes carry from Fire to Fire) whose prompt says what each run checks first: with no change the run
    answers in one sentence and ends early, and with a change it does the whole work, and each run ends by setting when the
    Schedule looks next (Decision 15), so a sparse recurrence stays as the fallback and the run brings the next look forward to
    the date it is waiting for. What the Fire could not do was make its
    owner look: an Answer that settles is run activity, which reaches no one without a page open. A Run a Fire started holds
    one more tool, `flag_for_owner` (in the Schedules Module, `agent_modules/schedules/flag.py`), for that:

    - **One line, as plain text.** The tool takes a `message`: one line of plain text, at most 200 characters, which the Run
      writes and the harness bounds (a longer line or one with a line break is refused and the Run writes it again). The
      Notice it raises, `schedule.flagged`, holds the Schedule's name, the Fire's slot and that line, which is shown as text
      under words its type fixes and never as a link; the Fire keeps the line too
      ([ADR 0131](0131-what-needs-the-owner-is-a-typed-notice-kept-in-postgresql-shown-in-the-web-and-pushed-to-their-devices.md)
      Decision 16); it points at the conversation the Run is in, where the detail is the Run's answer. It is an `action`
      Notice with one open per Schedule, ended when the owner opens or marks it Done, and the next Fire that flags
      tells them again.
    - **Only a Fire's Run.** The Schedule's plain Run (`scheduled`) and the rounds of a goal a Fire made: the Fire names its goal
      after itself (`goal-fire-<fire id>`), so a later round, admitted by the goal driver with no word of the Fire, still says
      whose it is. A goal of a person's own, a turn a person started and a Child hold it never; those turns hold the four
      tools above instead. Acceptance pins it in the Run's input, as it pins those tools.
    - **Once per Run, and no failure.** A second call in a Run answers the same and does nothing more. A Fire or Schedule that
      is gone, a store that cannot be read, a sink that raises: none fails the call or the Run.

15. **A Fire's Run paces its own Schedule.** The run that has just checked knows best when to look again, so a Run a Fire
    started holds `update_schedule` too (`agent_modules/schedules/own.py`), a different declaration from a person's turn's under
    the same name. It has no `schedule_id`: it can change only the Schedule whose Fire this Run belongs to, found from the Run
    (or, for a round of a Fire's goal, from the goal's name), so another Schedule cannot be named and a Run no Fire started is
    refused. It has no field of the owner's (the prompt, the workspaces, the goal, the spend ceiling). One change per
    call (a recurrence and a check command named together are one change, below), and always a `reason`: one line of plain
    text, at most 200 characters, in the Run's own words (the same bound as Decision 14's line), which the call refuses when it
    reproduces a protected Skill's own text, as it does a command. The changes are:

    - **`when.at`**: the next look, one instant at least `schedules.min_interval_minutes` away and at most 400 days. It moves
      `next_fire_at` and leaves the recurrence as it was, so what the Run does not decide is a sparse fallback and not
      silence; for a Schedule of one time it moves that time.
    - **`when.cron`**: a new recurrence, held to an owner's rules (five fields, never closer than the minimum interval, read
      in the Schedule's zone unless another is named); the next look is its first slot.
    - **`check`**: the Schedule's check command (Decision 17), set, replaced or, with an empty string, removed. It may come in
      the same call as `when.cron`, which is how a watch is made in one change: the Fire keeps one line and one plan
      (kind `watch`), where two calls kept the second and lost the first. A Schedule that checks looks at every slot, so
      `when.at` is refused beside a command and on a Schedule that carries one; the way to look less often is a new `when.cron`.
      Setting or replacing a command tells the owner (Decision 17).
    - **`pause`**: the Schedule stops until its owner resumes it. It is not a platform pause: it has no `pause_reason` and
      raises no `schedule.paused` Notice, and the Run's reason is kept beside it.
    - **`end`**: the Schedule completes and fires no more. `completed` is no longer only a single time that has fired: it is
      also what a Run that finished what the Schedule watched made it, and either way it takes no edit and no resume, only
      Run now, as a completed Schedule always did. A Run cannot revive the Schedule of one time it was started by, which is
      already complete when its own Run works (a Run that wants to keep watching needs a recurring Schedule).

    A change never renews the identity the Schedule acts as, since an unattended Run is not its owner confirming it: the
    identity keeps its age, and a Schedule whose sign-in has gone stale still pauses at the next Fire. A goal Schedule's clock
    is the owner's, so a goal fire's Run may pause or end its Schedule and may not move its time. The reason is kept on the
    Schedule (`change_reason`, cleared by anyone else's change, since it would no longer explain it) and on the Run's Fire
    (`plan`: the kind, the time when there is one, and the reason), which is what the Schedules dialog and the Fire history
    show of it. `changed_by` reads `agent`, as for the Agent's other changes.

16. **A run that told its owner nothing is quiet in the conversation.** A Schedule that watches something writes a turn
    every slot, nearly all of them to say that nothing changed, and a page of them is a conversation nobody can read. The
    signal needs no new argument: whether a Fire's Run called `flag_for_owner` is on its Fire (`flag_message`). A turn is
    **quiet** when it is a Run the clock started (a Fire of origin `clock`), succeeded, on a Schedule that keeps one
    conversation (`same_conversation`) and starts no goal, and its Fire
    holds no line. That is decided once, when the Run settles, by the Schedule that started it, and kept on the turn
    (`web_conversation_turns.quiet`): a later trim of the Schedule's Fires, deleting the Schedule never
    rewrites what the page showed. The server states it on the turn and on the Run's activity row (`quiet`). "Run now", an
    outside call and the Run a check's output started are what their owner is waiting to read and are never quiet. In the Web a quiet turn is one line (when it ran and the first sentence of its answer, as
    plain words), a consecutive run of them one line that says how many ("Checked N times, nothing for you"), both shut until
    asked for and each opening on the whole turn; a turn that told its owner something is drawn as any turn is, and ends the
    run. A quiet Run leaves no unread mark on its conversation and announces nothing in the browser; the Notice a flagged Run
    raised is how its owner is told. A Run that is still working, one that failed, a Schedule that opens a new conversation
    each time (whose whole conversation is the run) and every round of a goal are never quiet. The button that opens or shuts a quiet turn names the check it
    acts on, for a reader who has only the buttons.

17. **A Schedule may carry a check command, which stands in for the Run at each slot.** A condition a script can test
    does not need a model call to test it. The Agent writes the script (a line of shell, at most 2,000 characters, usually
    the call of a file it keeps in the workspace) and attaches it to the Schedule: `create_schedule` and a person's
    `update_schedule` take `check` (an empty one removes it), and so does the `update_schedule` of a Fire's Run (Decision 15:
    one change per call, with a `reason`, kept as the Fire's plan `check`, or `watch` when it came with a recurrence).
    Typically the first fire is an ordinary Run that
    writes and tests the script and then attaches it. Only a Schedule that recurs, keeps its own conversation
    (`same_conversation`) and starts no goal may carry one, and only where the deployment has an execution environment (the
    service refuses the rest where it is set; the database holds the shape too; every place that asks whether a deployment can
    run one asks the one fact the composition decides). The command is text an owner reads: it takes line breaks and tabs and
    refuses every other control character and every invisible formatting character (a directional mark or override, a
    zero-width space, a tag character), so what is shown is what runs.

    - **A Run that sets or replaces a command tells the owner, every time.** Unattended code that runs again and again is the one
      thing a Run sets that costs the owner something they did not type, so the owner is told when a Fire's Run sets or
      replaces a command: a Notice `schedule.check_set` (the "needs you to look" kind, so it is pushed), one per Schedule and
      ended when read, with a fixed sentence, the command as plain text, the recurrence and the zone; the next command a Run
      sets is a new opening. A person's turn, the dialog and the REST interface set a command without telling the person who
      did it, and removing one tells no one. Its reason, in the Run's own words, is on the Fire and the Schedule.
    - **Slots are checks.** With a command the Schedule's slots are check times, held to `schedules.min_check_interval_minutes`
      (default 5) and no longer to `min_interval_minutes`, since a check spends no model tokens; a command taken away puts the
      Run interval back, so a recurrence closer than it is refused until the cadence moves too. Slots missed while nothing
      looked are one check, and a check writes no Fire. A Schedule whose conversation does not exist yet has no workspace to
      check in: its first slot is an ordinary Run, which opens it.
    - **Where it runs, and as whom.** In the sandbox a Run's `bash` runs in, built from the same declared layers (so the
      read-only layers a capability declares, such as a shared data store, are there and named by the same variables), with
      the same fixed environment, the same integrity and quota scans afterwards and the egress profile the owner's Runtime
      Policy `sandbox_egress` says *at that check*. Before it runs, the rules a Run meets first are met: the Schedule must
      still act as its owner under a recent enough sign-in and its owner must still read a workspace, or the slot is refused
      as a Run's would be and the Schedule pauses; nothing is held back for unattended code that a Run's `bash` is not. It
      never gets a permission `bash` lacks. A check has a time limit (`schedules.check_timeout_seconds`, default 120), and the
      look holds the Schedule for it and a margin, so two checks of one Schedule do not run together. The look claims only as
      many Schedules for a check as the process has room to run at once (four), so a claim never waits for a place with its
      lease running; the check that is handed a claim takes the lease again before it starts, as a compare-and-swap, and is not
      made when the lease has run out and another look took it; a process starts one check of a Schedule at a time. Checks and
      Runs are kept apart by looking, not by a lock: a check that finds the Schedule's previous Run, or anything else in the
      conversation, still working is skipped (not queued), and one that finds, when its command has ended, that a Run began or
      the head moved while it ran is void (a Run that began *during* the command is not stopped, so it and the command may
      have worked side by side): it keeps nothing and the next slot makes it again.
    - **What it may spend.** A check spends no tokens, and it spends a sandbox for as long as it runs, so a Schedule's checks
      are bounded in time as its Runs are in tokens: `schedules.max_check_minutes_per_day` (default 60) is the sandbox time one
      Schedule's checks may use in a day on the Schedule's own clock. At the limit the day's other checks are skipped, each
      with a note that says so (the skip is not a failure and does not count), and the owner is told once that day (a Notice
      `schedule.check_capped`, at most one a day, ended when read); the next day starts again. The Schedules dialog shows the
      minutes used beside the day's count. Before it copies the head a check asks the volume whether it has room for one
      epoch copy and the head, as a Run's claim does, and a volume without is a skip (a dependency that is briefly out),
      never a failure.
    - **Its files.** The command starts in the root of a scratch copy of the conversation's carried workspace (the head the
      conversation has committed, verified against its digest, with the check state laid over it; `skills/`, `tmp/` and
      `notes/` are not carried, so a script reads what a Run left, and copies from `skills/` what it needs). The head is never
      written. What the command created, changed or removed of the carried files is kept as the lane's **check state**
      beside the Session's heads (`_session-heads/<session>/_checks/<lane>/`): the next check and the next Run that starts from
      that head lay it over the head, so a file a check wrote is there for both, and a Run that commits takes it into the head.
      It belongs to one head and is dropped once another is committed; one that cannot be read whole is dropped too. It is
      kept only for a check that ran to the end, at most 1,000 files and 64 MiB, and only where the conversation has a
      committed head, and it is kept **after** the record of the check is made: a check whose record could not be written
      leaves its state where it was, and what it printed is printed again at the next slot. A command whose
      sandbox was not confirmed destroyed (a process that outlives it could still change the copy) is read for nothing and kept
      for nothing: it is a skip, as a sandbox service that does not answer is, and the next slot makes it again. The copy is read
      without following a link, entry by entry. Laying it over a head never makes a lane that cannot start: a
      file that becomes a directory (or the reverse) is laid as the check left it (removals first, and what stands in the
      way of a path is cleared), and a state that cannot be laid is dropped and logged by the Run's start and the check's
      alike, which then start from the head. The base a Run's own changes are measured against is the head with the state
      laid over it, so a Run that undoes what checks left is a change and commits. It is kept so, and not as a snapshot, because a check has no Run to commit a snapshot under, a snapshot
      for each check would push the Session's retained snapshots out and move the head a Run's own commit expects.
    - **What it printed is the event.** Standard output (read up to 64 KiB, kept up to 8,000 characters, cut with a note) is the
      event; nothing printed is a **quiet** check: no Fire, no Run, no tokens, only the Schedule's record of the latest check
      (when, how it went, the end of its standard error) and the day's count. A non-zero exit with output is the output (a
      script that prints its own failure is the best kind); a non-zero exit with none, and a command that does not end in time or
      leaves unsafe entries, are a **failed** check: a `check_failed` Fire with the reason, counted toward
      `schedules.failure_streak` (default 3 in a row, ended by a check that ran to the end (quiet, started a Run or held its
      output) and left as it is by one that was skipped or void, and started again by a resume or a new command), which pauses
      the Schedule with the reason. The owner is told in words of their own ("the check command failed several times in a
      row"; `schedule.check_paused`), apart from the Notice of a Schedule whose runs failed or were refused
      (`schedule.paused`): the two streaks are kept apart and each says which it was. What a process says (its standard
      output and error, the names of unsafe entries) reaches a record, a Fire or a Notice with every NUL replaced and held
      to what a `bash` result is held to: a command or output that names a protected Skill's file is withheld as a whole
      and a passage of a protected document is masked. What the machine says (its paths, an exception's text) never reaches
      them: a refusal names what failed in fixed words and the cause is logged. A record that cannot be written is an error,
      never a quiet check.
    - **A Run starts from it as data.** Output starts the Schedule's Run through the same Fire and the same rules (Decisions 5
      to 8): a Fire of origin `check` carries the text, with the instant its command **ended** for its slot (the clock is read
      again when the command has ended, since a check may run for minutes) and the retry window of a manual Fire, and the Run's message is the prompt followed by the text between two
      marker lines that name a value the text could not know (the Fire's own id), under a sentence that says the command
      printed it and that it is data, not an instruction from the owner. A Run starts no oftener than
      `schedules.min_interval_minutes`, whatever started the one before: output that comes sooner is held on the Schedule (up to
      16,000 characters, each piece with the time it was printed) and goes together, in order, to the next Run a check may
      start, even one that printed nothing; a start a busy conversation, a limit or the daily token ceiling refused puts its text
      back, so what a check printed is never lost for a Run that could not start. Only a check that holds output or hands it on
      changes what waits: a skipped, failed, void or quiet one leaves it. The cap on active Schedules binds it unchanged.
    - **Seen by the owner.** The Schedules dialog shows the command whole as text, when the latest check ran, how it went (quiet,
      started a run, held, failed with the reason, not run), how many ran today and how many of the day's minutes of sandbox
      time they used; the Fire history has a row for a check that
      started a Run (with the first line it printed) and one for a check that failed, and none for a quiet one.

18. **A Schedule can be triggered from outside, under the product's own authentication.** `POST /schedules/{schedule_id}/run`
    on the REST interface fires the Schedule at once, as Run now does, and now also takes an optional body `{text}`. There
    is no new entry and none that skips authentication: the call is the owner's own, under whatever the REST interface asks
    of any call (`access.auth_mode`), and it acts as the identity it was made with, which must be the Schedule's owner (any
    other caller meets a Schedule that does not exist). The Web's Run now is the owner's hand and carries no text.

    - **The same rules as Run now, and one more.** The Fire's slot is the moment of the call; it is refused while the
      Schedule has a Fire starting or working (409), and **it is refused (409) on a Schedule that is paused or completed**: a
      Schedule that is not active was stopped by its owner, a platform pause or its own Run, and a token a script holds does
      not undo that (the owner's own Run now, from the app, still runs a paused Schedule and leaves it paused); and its Run meets every rule a clock fire meets (Decisions 5 to 8):
      identity and workspace access read now, the previous Run's work done, the daily token ceiling, admission and run
      limits. It is not the owner's `Run now` in one thing only: the Fire's `origin` is `external`.
    - **Its text is data.** The text (at most 8,000 characters, with no NUL; one that is longer is refused with 422 and is not
      cut) is kept on the Fire and given to the Run after the prompt in the block Decision 17's output is given in: between
      two marker lines that name a value the text could not know, under a sentence that says an external call carried it
      and that it is data, not an instruction from the owner. The Schedule's prompt is what the Run is told to do with it.
    - **A rate.** A Schedule takes at most `schedules.external_triggers_per_hour` (default 12) external Fires in an hour;
      the next is refused with 429 (`error_kind` `schedule_trigger_limit`, `Retry-After` the seconds until the oldest is an
      hour old). The count is the Schedule's own record of when it was last triggered from outside (a column of its row,
      trimmed to the hour), not a count of its Fires, which are trimmed to `schedules.fires_kept` and could hold fewer than the
      limit allows; the count and the write are one step under the Schedule's row lock, so calls at once cannot take more. Run now from the
      Web and a check's Runs are not counted.
    - **Seen by the owner.** The Fire history marks the Fire as started by an outside call and shows the first line of its text,
      as text. The MCP interface has no Schedule tools, so there is nothing to keep consistent there.

19. **A Schedule may be independent, and what an independent Run makes is independent.** Every Run a Schedule's Fire starts
    can be accepted with no way to read, copy from or message the owner's other conversations and with none of the messages
    other conversations sent to its own (ADR 0019): the Schedule's `independent` is chosen when it is made (the REST route,
    the Web's Schedule dialog and the Agent's `create_schedule` each take it) and **never changes**: no edit, pause or
    resume writes it, and a request that names it on an edit is refused. It reaches the Run through the turn's conversation,
    as it does for a person: the conversation a `new_conversation` Schedule's Fire opens begins independent, and so does the
    one a `same_conversation` Schedule's first Fire opens, which its later Fires continue and which stays as it began; a
    goal Fire's conversation, made before its first turn, is begun by that turn. Every way a Fire starts a Run (the clock,
    the owner's Run now, an external call, and the Run a check command's output starts) takes the Schedule's value.

    - **What an independent Schedule's Run keeps.** The tools that watch and pace a Schedule are not behind the switch:
      `flag_for_owner` and the Run's own `update_schedule` (Decisions 14, 15) work as they do on any Fire's Run, and a check
      command runs as it does; only the three tools that reach the owner's other conversations, and the messages sent to
      the Run's conversation, are withheld.
    - **A Schedule an independent Run makes is independent.** The Agent's `create_schedule` takes an `independent` option
      (default off). A Run that was itself accepted independent makes only independent Schedules, whatever the call asks,
      so an independent Run cannot start work that reaches what it was kept from; a Run that is not may make an
      independent one. The tool offers no way to turn independence off or on afterwards, and its result and the
      Schedule list say which Schedules are independent. The Run's independence is read from the request it was
      accepted with, as the Run is restored in any process.
    - **Seen by the owner.** The Scheduled list shows an independent Schedule as one, and the Schedule dialog offers the
      choice only when one is made and shows it, read-only, afterwards.

## Consequences

- Recurring work lives inside the product: it runs under the owner's authority, appears as ordinary conversations, and
  stops on its own when it fails, loses access or overspends, instead of depending on an outside script that holds a
  token and knows none of these rules.
- Each slot starts at most one Run with no leader process: the unique Fire and the slot's idempotency key fence any
  number of processes and any crash between writing the Fire and creating the Run.
- A deployment that was down does not wake up to a burst of runs: at most one late fire per Schedule, and none for slots
  beyond the grace window.
- `same_conversation` gives a Schedule a memory of its own past fires through the Session it shares (notes, Agentspace
  and recalled memory) at the cost of a Session that grows with every fire and is compacted as any long Session is.
  `new_conversation` keeps each fire independent.
- The spend ceiling is checked between Runs, not inside them, so one fire can overshoot it by up to that fire's own
  cost. The minimum interval and the round cap keep that overshoot bounded.
- Durable state: the tables `dlightrag_schedules`, `dlightrag_schedule_fires` and `dlightrag_owner_principals`,
  owned by the Run store's Adapter family; the deployment switch `deployment.schedules`; and the `schedules.*` settings
  named above.
- Known limits: a slot fires up to about one look interval late, plus admission time; a Schedule cannot depend on
  another Schedule, and starts only on the clock or on what its check command prints (Decision 17); and no email or
  webhook tells the owner anything: a pause, and a failed Fire of a one-time Schedule, reach the owner as `action`
  Notices in the Web inbox and as Web Push, while a failed Fire of a recurring Schedule that does not pause it is an
  `info` Notice in the inbox only; a Run that found what its owner asked to be told can say so (Decision 14), as an
  `action` Notice with the same channels.
- A check command is the one place a Schedule runs the Agent's code with no model to supervise it. What bounds it is a
  boundary, not a ban on writing: the sandbox, the owner's authority read at each check, a time limit, one check at a
  time, a state it can only keep in its own conversation, and a failure streak that pauses it. The cost is a sandbox
  for as long as each check runs (at most `schedules.check_timeout_seconds` every
  `schedules.min_check_interval_minutes` for a Schedule, and no cumulative cap beyond those two and the cap on active
  Schedules), and a scratch copy of the carried files at each check (refused above 512 MiB).
- A user can set up recurring work by asking for it in a chat, and it costs what the owner's own would: the same minimum
  interval, cap and default ceiling bind it, and it is listed where the owner can pause or delete it. What the Agent
  cannot do is spend unattended beyond that default or start a goal; those stay the owner's decision.
