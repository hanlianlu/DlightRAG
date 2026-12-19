# Schedules, watches and telling the owner: what Claude's own agent tools do, and what this product takes from them

Date: 2026-12-18. Sources: the Claude Code documentation as fetched that day (`code.claude.com/docs/en/`:
`desktop-scheduled-tasks`, `routines`, `scheduled-tasks`, `tools-reference`, `channels`, `headless`, `hooks-guide`,
`github-actions`; `claude.com/docs/cowork/scheduled-tasks`) and the tool descriptions a Claude Code session is given
for `ScheduleWakeup`, `CronCreate`, `Monitor`, `PushNotification`, `RemoteTrigger` and the desktop scheduled-task
tools. Where a statement comes from a tool description and not from a published page it says so.

The reason for this note: three designs of 2026-12-18 for this product's Schedules were more rigid than what Claude's
own harness does (a registry of typed signals, a Notice of fixed words, a target made for one case). The rule taken
from the comparison is the first section; the rest is the evidence and the list of what is built.

## The rule

A harness gives the agent general primitives and leaves the judgement to it. The agent writes the content: a prompt, a
script, a sentence for the owner, the reason for the next run. The harness owns execution, timing, authority, spend and
what the owner can see. Safety comes from boundaries (a sandbox, plain text, a length, a target inside the application,
one owner), not from forbidding the agent to write.

## What Claude's tools do

| Mechanism | What starts a run | State between runs | Who decides the next run | A run with nothing to report | Telling the user |
|---|---|---|---|---|---|
| Desktop scheduled task | a preset, a cron expression, one time, or by hand | a fresh session each run; the prompt and the approvals the user granted persist | the user's schedule | not stated | the app's own notification when a session finishes |
| Cloud scheduled task (routine) | a schedule, one time, an API call to the task's own endpoint with a bearer token and an optional text, a GitHub event with filters | a fresh session each run | the schedule or the outside event | not stated | a push written by the run (tool description: the first sentence is the phone banner) |
| In-session loop, fixed interval (`CronCreate`) | a cron expression | the same session | the user | one sentence | visible in the session |
| In-session loop, self-paced (`ScheduleWakeup`) | the model schedules its own next wake | the same session | the model, with a one-sentence `reason` shown to the user | `noop: true`; consecutive ones are collapsed and counted as a streak (tool description) | the reason of each tick; a push when the model decides |
| `Monitor` and background commands | a line a script prints, a command that exits, a WebSocket frame | the same session | the outside event, as the script expresses it | the script prints only what is worth acting on | the event enters the conversation; the model may push |
| Channels | an outside service pushes into a session that is open | the same session | the outside event | not stated | in the session |

Details that matter to a design:

- **A scheduled prompt is self-contained.** "Each run starts fresh, so put everything the task needs in its
  instructions."
- **A saved prompt is not live consent.** A routine's stored prompt "can't act as approval or consent"; the text an API
  call carries is wrapped as untrusted data, and the prompt must say what to do with it.
- **The model writes the notification.** `PushNotification` takes one `message`, under 200 characters, one line; its
  description says to err toward not sending, never to notify for routine progress, and to lead with what the user
  would act on. It is skipped when the user is already looking.
- **The model paces itself.** `ScheduleWakeup` asks the model to match the delay to what it is waiting for and to give a
  specific reason; it may end the loop; it must not poll with short wakes for work the harness will report by itself.
- **A watch is a script the model wrote.** `Monitor`: each stdout line is an event; lines within 200 ms are one
  notification; exit ends the watch and the exit code is reported; a deadline ends it with one notice; too many events
  stop it. Its description tells the model how to write the script: print only the lines worth acting on, cover every
  terminal state ("silence is not success"), tolerate a transient failure in a poll loop, give a specific description
  because it appears in every notification. For one condition, a background command with an until-loop that exits when
  the condition holds.
- **An outcome is how a run ended, not whether the work was done.** The routines page says so of its run history.
- **Catch-up is at most one run.** The desktop app runs the most recently missed time once and discards older ones; a
  session cron has no catch-up at all.
- **Guards.** A routine fires at most hourly; accounts and tasks have hourly caps on runs; an in-session loop expires
  after 30 days; a session holds at most 50 cron jobs.

## What this product already matched

A Schedule is an owner's durable record that starts a Run as the owner (ADR 0103): a cadence or one time, a new
conversation each fire or one conversation of its own, authority read at each fire, a late fire collapsed to one, a
fire skipped while the previous Run is live, a spend ceiling, a pause with a Notice after failures. The Agent creates
and edits Schedules from a turn a person started.

## What it takes from the comparison

1. **The Run writes one line to the owner.** `flag_for_owner` carries a message of one plain-text line, at most 200
   characters, which the Notice shows and pushes. The title stays the Schedule's name in fixed words, the line is
   rendered as text and never as a link, and the Notice opens the conversation the Run wrote in. The description says
   when not to send.
2. **A Run a fire started manages its own Schedule.** It may set when the Schedule fires next, pause it or end it, with
   a one-line reason the owner sees. The minimum interval, the cap on active Schedules and the spend ceiling bind it as
   they bind a person.
3. **A fire with nothing to report is quiet.** A scheduled turn that was not flagged is drawn collapsed, and
   consecutive ones as one group with a count; it does not mark the conversation unread.
4. **The fire history says how each fire ended**: the line it sent, or that there was nothing to tell, and the next
   time it set with the reason.
5. **A watch is a command the Agent wrote.** A Schedule may carry a check command. At each slot the harness runs it in
   the sandbox, in the Schedule's conversation's workspace, with no model call. Output starts the Schedule's Run and is
   given to it as data; no output is a quiet check that costs no tokens; a failure or a timeout counts toward the
   failure streak. The command keeps whatever state it needs in the workspace. A check may run more often than a Run
   may start, because it spends no tokens; the Runs it starts stay under the Schedule's interval and ceiling.
6. **A fire can be asked for from outside**, on the product's existing REST surface and under its existing
   authentication: one call that fires a Schedule now, with an optional text that reaches the Run as untrusted data.
   No endpoint outside the product's authentication is added.
7. **What one conversation made, another conversation of the same owner can fetch.** A Run can list the owner's
   published Artifacts across conversations and copy one into its workspace, so a Schedule's own conversation, or a
   conversation opened months later, starts from the earlier result (ADR 0023).

## Not taken

- **Avoiding the round minute and a deterministic offset.** They spread a fleet's load on one API; a self-hosted
  deployment has no fleet.
- **A 30-day expiry of a recurring Schedule.** The spend ceiling and the failure streak already stop one nobody reads.
- **A registry of typed signals contributed by Modules.** Item 5 gives the same result with a script the Agent writes.
- **A Notice of fixed words for a flagged Run.** Item 1 replaces it.
- **A Schedule that fires into the conversation it was created in.** Item 7 makes the files reachable from any
  conversation, which is the general form of what that target was for.
