# Runtime Policies are read at the door and pinned into the Run

A Runtime Policy decides an Answer once, when it is accepted, and the Answer
carries what the policy said. A change to a policy reaches the next submission
of every process and no Run already accepted. Two policies decide an Answer
this way and are the subject here: `agent_effort_ceiling`, the highest effort
any of its agents may run at, and `active_answer_runs`, how many Answers one
owner may have in progress. A third, `sandbox_egress`, how far the processes of
its Agent may reach from the Run Sandbox
([ADR 0122](0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)),
follows the same rule: the door states it (`Door.egress`), the Environment module
pins it into the prepared input as `sandbox_egress`, and acceptance reads all three
together. A Run nobody submits is accepted under the narrower of the values of the Run it
continues and the person's or Run's that triggers it, instead of reading any of them
(see "An acceptance something triggers is no wider than what triggers it").

## Status

Accepted and implemented. It revises
[ADR 0014](0014-caller-chosen-agent-effort.md) in one place: a Run's child
agents now run under the same ceiling as its own agent. Everything else that
decision says stands, including that a caller's choice reaches the Run's own
agent only.

## Context

A Runtime Policy is a setting an administrator changes while the deployment
runs. It is one JSON document per key in PostgreSQL, replaced whole, and read by
every request that depends on it, so a change holds on the next request of every
API process with no restart and no cache to invalidate. A policy is *targeted*:
a default and ordered rules, each naming a verified JWT claim and giving the
callers it matches another value; the first match decides. A deployment that
verifies no JWT cannot tell its callers apart, so only the default applies
there. Reading and replacing policies is one deployment-wide action,
`runtime_policy.manage`, because a policy lists the people it targets. The
application registers each policy by its key, with the shape its document must
have and the value that holds until one is written, and a stored document that
no longer fits is never read as that default: a policy can switch something off
for the people it names, and a default would switch it back on. The first policy,
`answer_feedback`, is read when a reader rates, so a change takes effect on
their next request. That is the right moment for it.

An Answer is different, and two things an administrator asks for show how. They
want to lower how much effort a group's Answers spend, since a high reasoning
level is the cost the product most easily lets one person raise
([ADR 0014](0014-caller-chosen-agent-effort.md) lets a caller choose `max`
and names a per-owner cap on high-effort Runs as the thing to add if misuse
shows). And they want to bound how many Answers one person has in progress at
once.

A Run is durable. It is accepted once, may wait in the queue, may be deferred for
a dependency and claimed again, and is recovered after a crash, and none of
that reads current configuration: its input is the audit surface, and recovery
runs what was accepted
([ADR 0007](0007-unified-durable-runs-and-execution-lanes.md),
[ADR 0014](0014-caller-chosen-agent-effort.md)). A Run that read a policy each
time it was claimed would run at one effort before a crash and another after.
And a submission is keyed so that a retry returns its Run: if the policy a Run
was accepted under were part of what the key is compared by, an administrator's
edit between a submission and its retry would turn the retry into a conflict.

## Decision

**A policy is read once for a submission, at its door, and the Run is pinned to
what it said.** `AnswerRuns.accept` reads both policies for the submitting
caller after it has answered a replay and before it prepares the input. It is
the one pipeline Web, REST, MCP, follow-up and fork all pass through, and
it takes the caller as a required argument beside the owner, so no transport
can omit it. The caller is whoever submits, with the claims their token
verified; it is the identity a policy names people by, and the owner id it
projects to is not. A replay is answered before any policy is read, so a retried
key returns its Run whatever the policies have become, and no unreadable
document can refuse it.

**The effort ceiling is pinned into the Run's input.** `agent_effort_ceiling`
is `low`, `high` or `max`; `max` is no ceiling at all and is what holds until an
administrator writes one. The accepted Run's input carries `effort_ceiling`
beside `effort`, which still holds exactly what the caller asked for. The ceiling
is not part of the idempotency fingerprint, which is taken from the request, so
a policy changed between a submission and its retry leaves the retry a replay.
Replays, retries, deferrals and recovery run the pinned ceiling and never read
the policy.

**Every agent of the Run runs at the level it would have, no higher than the
ceiling.** The level is what the caller chose, else what the role was configured
with, lowered to the ceiling on the model's own reasoning ladder: the highest
level the model offers that is at or below the ceiling. The ladder is walked
downward and not rounded, which `resolve_reasoning` does for a level the model
lacks, because a rounding that crossed the ceiling would be no ceiling. `off` is
never a target of the clamp. A model that offers nothing at or below the ceiling
runs at its lowest level, and the trace says it is above the ceiling. A model
left on its provider's own level, with nothing configured and nothing chosen,
cannot be bounded by leaving it alone, so under a ceiling below `max` it is
asked for the ceiling's level. This applies to the Run's own agent and, by the
same function, to each child agent, which runs at the lower of the level its
role was configured with and the ceiling. A caller's choice still reaches the
Run's own agent only. A role that owns its reasoning through raw
`agentic_model_kwargs` takes no typed level, so neither the choice nor the
ceiling reaches it: the trace records `ignored: raw_kwargs`, as it does for a
choice. The Run's trace states `agent_effort: {requested, ceiling, effective,
ignored?, above_ceiling?}`.

**The offer follows the ceiling.** What a caller is offered, in the bootstrap
`agent_effort` and in MCP `get_capabilities`, is computed for that caller: the
levels above their ceiling are removed, and `default` is the level their Answers
run at when they choose nothing, so the control marks what is true. The
frontend needs no change: a stored choice the offer no longer lists is read as no
choice, and the server lowers one that arrives anyway, which is what a page left
open across an edit sends.

**The active-run limit is pinned at admission and counted under the lane's
lock.** `active_answer_runs` is a whole number of at least one, or none, which is
no limit and holds until an administrator writes one. At acceptance the store
counts the owner's Answer Runs that are `queued` or `running` while it holds the
lane's acceptance lock, which also admits the Run, and after a replay has been
answered. At the limit it refuses the new Run and stores nothing. The count and
the insert cannot be separated by another submission of that owner, so racing
submissions admit exactly the limit. The count includes Runs deferred for a
dependency, which are queued still. A limit lowered below what an owner holds
refuses more and cancels nothing. The limit is a condition of one acceptance and
is enforced anew by each; the value a Run was accepted under is kept in its accepted
input, for the Runs that continue it ("An acceptance something triggers"). The refusal is HTTP 429 with `error_kind:
active_run_limit` on REST and the Web command envelope, and `Error
[active_run_limit]: ...` on MCP. It stays the Web's retryable command kind, so
the browser keeps the draft and offers Retry. It is a different thing from the
503 a lane at its deployment-wide limit answers: the caller is over their own
limit, and the deployment has room. A partial index,
`idx_dlightrag_runs_owner_active` on the owner's active Answers, serves the
count (see Consequences).

**An acceptance something triggers is no wider than what triggers it.** A message the reader queued behind
a live Run, a goal's next round, a turn a message woke and a goal a person resumed have no caller to read
the three policies for the way a person's own message has, and read for no one they give the defaults, which are
the widest values a rule can tighten: an administrator who tightens a group's ceiling, limit or egress would
find the Runs those paths start outside it. Each is accepted instead under the **narrower** of two sets of values
(`narrowest` and `accepted_under` in `application/answer/accepted_policies.py`, which every path calls and none writes
again): what the conversation's newest Run was accepted under, and what the trigger holds now. The rule is that **a
Run started by a person or by another Run is never accepted under a policy wider than either of them**; narrower is
the lower effort ceiling, the smaller active-run limit (`null` is no limit, so any number is narrower), and an
egress allowlist rather than open.

- *What is kept.* Every acceptance records the values it was accepted under, whichever way it got them, as `policies`
  in the Run's accepted input (`{effort_ceiling, active_run_limit, sandbox_egress, standing}`; `active_run_limit` is a
  whole number or `null`, which is no limit; `standing` is what the access rules looked at, below). The accepted input
  outlives the Run's execution, so the record is there once the Run is over, which the prepared input (where the
  ceiling and the egress also sit, as pins to execute with) is not. The limit, which was a condition of one
  acceptance and kept nowhere, is kept here too, and a Run that continues is held to it: it is admitted only while
  the owner has fewer Answers working than that, so a limit of one holds for the words queued behind a Run as it held
  for the Run. The words a reader queues keep what that reader was under when they sent them
  (`web_conversation_queue.policies`), and a goal round a person's command made keeps the same and their browser's
  zone (`web_conversation_goal_rounds.policies`, `.timezone`), so delivery narrows the conversation's record against
  the person who queued and not against whoever comes after.
- *The trigger.* A person's own message and their `/goal` creation read the three policies for them: a new start of
  a chain, which a person's next turn always is. Queued words take the narrower of the conversation's record and what
  the reader was under when they queued them. A goal a person resumes takes the narrower of the record and the
  policies read for that person now (so a goal the owner resumes after losing a group runs within what they are now),
  and the resume confirms the person's identity again; it may name workspaces (the page sends its current
  selection), checked as a message's are. A turn a message woke takes the narrower of the conversation woken and the
  Run that sent the message (`sender_run_id`), never the sender's alone. A goal's own next round, and a queued turn or
  sweep retry that only comes due, are pure continuations of the record: nobody holds anything that could narrow
  them. A conversation a Schedule opened has the values its first Fire was accepted under, which the Fire read for
  its Schedule's identity (the identity its owner last presented, held to the Schedule's principal age). A goal round
  of a Run that has no Web conversation (REST or MCP) takes the values of the Run it continues.
- *What is fixed.* The values are the ones the person's Run was accepted under, not what the policies say when the
  automatic Run starts: a rule an administrator writes later changes the next person's turn and no Run that continues
  one already accepted. A person's next turn reads the policies anew and is the new start of the chain.
- *Where there is no record.* A Run accepted before the values were kept, or one whose record cannot be read whole,
  is not read as the defaults. A trigger that a person holds (queued words, a goal round a person's command made)
  stands alone when the record is missing, since the person's own values bound it; a wake, which only another Run
  triggers, fails closed: it is delivered without waking, until a person's turn records the values. A conversation
  leaves that state with its next person's turn.
- *What the access rules say is asked again.* The access rules are not a Runtime Policy, and a rule withdrawn is
  meant to reach a Run nobody submits. The record therefore also keeps what the rules looked at of the person
  (`standing`: the claims the rules name, no others, and which claims were looked at), taken when a Run is accepted
  for a person or for a Schedule's identity, and a Run nobody submits asks the rules as they stand then, with that
  and the owner, which of the workspaces it was started in the owner still may query. It takes those, and none left
  refuses it (`WorkspaceAccessRevokedError`): nothing starts, a goal's round blocks the goal, queued words stay
  queued and a wake stays unanswered, and the owner is told. A claim the identity provider has withdrawn is invisible
  until a token carries it, so what was seen is trusted only for a time: `standing` also says when its person
  confirmed it (`confirmed_at`: their turn in the conversation, or for a Schedule's identity when its owner last
  confirmed that), and a Run nobody submits is refused past that age (`StandingExpiredError`), the same age a
  Schedule's identity and a push subscription's principal are held to. The age is the Runtime Policy `standing`
  (`max_age_days`, default 30): one document for the whole deployment that takes no rules, since what it judges is an
  identity kept with no one present, so there is no caller to tell apart (a document with `rules` is refused, and
  says why). Unlike the values a Run is accepted under it is not pinned: each of the three places asks for it at the
  moment it judges, on the database's clock, so an administrator who lowers it makes an identity already recorded
  untrusted from the next judgement of every process, and raising it trusts it again; a document that no longer fits
  is never read as the default, and the three fail closed until it is replaced. A record taken before the access
  rules named a claim, or under no rules, cannot be asked of the rules that name it: that is its own refusal
  (`StandingUnconfirmedError`), which tells the owner a message from them in the conversation renews it, where the
  workspaces were not lost. A refusal is handled as a loss of the workspaces is (a goal blocked, queued words and a
  wake kept, the owner told once). The Runs of a chain keep the time of the person's turn, since a Run nobody
  submits confirms nothing. **A chain lives at most `max_age_days` after the last human confirmation** where there
  are access rules; a deployment with no access rules keeps no time, because it kept nothing of anyone, so the
  policy values of a chain have no age cap there, and every signed-in user holds `runtime_policy.manage` as well (the
  Runtime policies page says so in the server's words).
  A Schedule is held to the same age but is **skipped, not paused**: past it, a Fire is recorded as
  `skipped_standing` with its reason (not counted as a failure, nothing paused), its owner is told once for as long
  as the skipping goes on, and the Schedule runs again by itself when the age is raised or its owner edits it or
  pauses and resumes it (ADR 0103). A goal blocked by it stays blocked until its owner resumes it.
- *What the limit holds back starts once a place is free.* A turn the limit refuses (the reader's words queued
  behind a Run, a goal's round, a message's wake) is not dropped: the words stay queued, the round stays pending,
  the wake stays unanswered, and nothing about that conversation changes when another one's Run ends, so a look for
  them is made. A goal created in a conversation that holds no turn when the limit is already reached is held the
  same way: its first round is written pending, with the person's own values, and not lost to a warning every
  minute. The look is made when any Run of the owner ends (settled, failed or cancelled; the place that Run held
  is free), after the Run's own conversation has continued, and starts at most one turn for the place: the
  conversation of the owner's that has waited longest, whichever kind of turn it holds. The first turn the limit
  (the owner's, or the deployment lane's) refuses ends the look, so a newer turn never starts ahead of an older one
  the limit keeps waiting. The recovery sweep makes the same look for every owner each time it runs, paged by
  `(since, id)` with no bound but the limit, so a settlement no process was left to observe does not leave a turn
  waiting for a person. Only a conversation something could start is looked at: no Run working in its Session (that
  Run's settlement delivers what is held back there), a newest Run that kept the values above, and no mark that the
  rules already refused it. The mark (`refused_under`, `refused_run_id` on the conversation) is the rules and the age
  in force and the newest Run when the refusal was told; a look skips such a conversation, which is what makes the
  owner told once without a process remembering it, and a new message, queued words, goal round, wake or a change of
  rules or age clears it. What waits for a wake is a column the message sets and the next turn clears
  (`wake_since`), indexed, so the sweep reads the conversations that have an unanswered wake and not every message
  ever sent. The owner's identity record is not read for any of this.
  Two things stay as they are, by design: a turn the owner's own freed place started can be taken at once by an
  automatic turn, so a present person's retry may lose to it; and a turn the limit blocks blocks the later ones
  of that owner behind it, with no overtaking.
- *An owner's identity record is not read for this.* The identity the Agent's Schedules act under
  (`dlightrag_owner_principals`, a day's, ADR 0103) is no longer how a message's wake chooses its
  policies: that identity said whose latest turn it was in any conversation of the owner and not
  how this one was accepted, and it was gone after a day.

**An unreadable document fails a submission closed and never the page.**
Acceptance raises `PolicyUnreadableError`, which every transport maps as it maps
any outage: 503, with the policy named and the document never repeated. The
bootstrap and `get_capabilities` degrade as `answer_feedback_enabled` does: the
page loads and offers no effort at all, since the document that would have
lowered it for someone is the one that cannot be read, and an administrator
replaces it to restore both.

**`none` and `simple` authentication have one owner.** Every caller they admit
is the deployment's owner, so the limit there is the deployment's: how many
Answers it may have in progress. Only the default of a targeted policy applies.

**An administrator edits every policy on one page, drawn from the policies' own definitions.** Settings, Runtime
policies, offered to a caller who holds `runtime_policy.manage` (the bootstrap's `can_manage_runtime_policies`, a hint:
every route checks the action). `GET /web/api/runtime-policies` lists every policy the application registers, and
nothing about a policy is written in the page: each `Policy` carries its title, its description (what it is and
governs), the consequence of a change to what is already there, and its word for nothing ("no limit"), in both
languages the Web speaks (a policy missing either is refused when it is registered); the form is the `shape` derived from
the pydantic model that validates the document, in a closed vocabulary (switch, bounded number, text, choice, a value
that may be nothing, list, object, a default with rules, and JSON text for what no field draws), and a field's title and
description sit on the model with the Chinese words beside the English. So a policy added to `POLICIES` appears on the
page with a form and no change to the page. The words are the server's, as Notices' are: they are asked for in the
reader's language and asked for again when it changes. Each text says one thing: the description what the policy is,
a field what its value counts (the range is drawn from its bounds), the consequence what a change does, and what holds
for every policy (a saved change applies at once, to every user) the page says once.

**A write names the version it read, and every write is kept.** `PUT` takes `If-Match: <version>`, the time of the last
write to the microsecond (`"0"` for a policy nobody wrote). The store reads the row, compares, replaces it and adds the
change to `dlightrag_runtime_policy_changes` in one transaction under an advisory lock of the policy's own, so of
writers who read the same version exactly one writes (the first write of a policy, which has no row to lock, included)
and the rest are refused with 409 and shown what it holds now; a write is always later than the state it replaces, so a
version names one state. A write that names no version replaces whatever is there: the last writer wins, as before, for a
script that reads nothing first. The history keeps who, when, and the documents before (the code default, for the first
write) and after; it is the deployment's record, so it has no `owner_id` and an owner's export and erase do not touch it,
and it is bounded to a policy's newest 100 changes and a year, pruned by the write that adds a row. A stored document
that no longer fits is listed with no document and the reason and replaced by writing a valid one, and is never read as
its default.

**What is deliberately not a policy.** The deployment-wide cap on a lane's
nonterminal Runs, worker and model concurrency, the number of children one
Run runs at once, and the bound on how often a Run may be deferred stay
configuration and code
([RunRuntime](../run-runtime.md#admission-limits)). They bound the machine and
are decided with the deployment; a policy bounds a person and is edited while
people use it. A per-owner policy is not a second spelling of the lane cap: in a
deployment with one owner it bounds that owner, which is the whole deployment's
Answers, and the lane cap still bounds Retrieval and the rest.

## Considered options

- **Read the ceiling when a Run executes.** Rejected. A Run could run at different
  efforts across a recovery, and a policy edit would change a Run already
  paid for. The pin is the Run's own record of what it was allowed.
- **Put the ceiling in the idempotency fingerprint.** Rejected. An edit between a
  submission and its retry would make the retry a 409.
- **Refuse a request above the ceiling.** Rejected. A chosen effort never fails a
  Run ([ADR 0014](0014-caller-chosen-agent-effort.md)), and a page left open across an
  edit would otherwise fail submissions the server can serve.
- **`resolve_reasoning` to round a level down.** Rejected. It rounds a tie up, so
  a level the model lacks can land above the ceiling.
- **Treat `off` as the floor of the clamp.** Rejected. `off` is an explicit,
  hard request everywhere else, and a ceiling that switched reasoning off for a
  model without a low level would be a different feature.
- **Re-level every role's children by the caller's choice.** Rejected, as in
  ADR 0014: a caller's pick for the Run's own agent says nothing about a child.
  Only the ceiling reaches a child.
- **Count the owner's Answers in the application, before the store.** Rejected.
  Two submissions would both read the room that is left. The count belongs under
  the lock that admits the Run.
- **Count every Run of the lane, or Retrieval too.** Rejected. The limit is on
  Answers, the Runs a person waits on and pays for.
- **Cancel the newest Runs when a limit drops.** Rejected. An accepted Run is
  the caller's, and the limit is a condition of admission.
- **No index.** Measured and rejected. On a database of 558,000 Runs with
  28,000 queued or running (near the default lane cap of 30,000) and one owner
  holding 250,000 finished Answers, as a deployment with no tell-apart owners
  would, the count walked the active rows of the whole lane: 28,236 buffers,
  6.8 ms, under the lane lock that every Answer acceptance waits on. The
  partial index reads the owner's active rows only: 0.07 ms and no heap. The
  lane-wide count that already ran on each acceptance reads 272 buffers in
  2.4 ms, so without the index the limit would have read a hundred times as many
  buffers as the cap it sits beside. This is a vacuumed table, which an index-only
  scan is costed against. On one never vacuumed, and for an owner that holds most
  of the table, the planner estimates the owner's active Runs from the table's
  statistics, finds them many, and keeps to the lane's claim index: the cost
  the limit would have had without an index, never more.
- **A policy for the deployment-wide cap.** Not built. It is a capacity
  decision made with the deployment, and in a one-owner deployment this policy
  already is it for Answers.
- **Fail the bootstrap on an unreadable document.** Rejected. The page must load
  so an administrator can sign in to replace the document.
- **Read an unreadable document as its default.** Rejected, for the reason the
  mechanism has always given: a default would admit what the document restricts.

## Consequences

- A policy edit holds on the next submission of every process and never on a
  Run already accepted. A Run's agents all stay within the ceiling it was accepted
  under through its deferrals and recoveries, and the trace says what ran.
- Children run lower under a ceiling than they were configured to. A Run
  accepted before ceilings existed carries none, and runs as it always did. The
  spawn tool's model guidance, which the Run's Agent Plan pins as text, keeps
  listing each role's configured reasoning request. Under a ceiling below `max` it
  adds one sentence that names the ceiling as the most a Child runs at, and with
  none it is the text it always was. Acceptance and execution render it with one
  function from the same pins and ceiling, so the plan comparison cannot drift.
- A page open across an edit may offer a level the server then lowers. The trace
  states `requested`, `ceiling` and `effective`, so it is seen.
- A role whose reasoning is raw model kwargs is not bounded by the ceiling, and
  says so in the trace. The deployment owns that role's reasoning; the ceiling
  cannot reach what it cannot name.
- `PreparedRunEnvelope` carries `active_run_limit`, a condition of one
  acceptance that is neither stored nor fingerprinted, and `AnswerRuns.accept` takes
  a `caller`. The store refuses the new `ActiveRunLimitExceededError`, which
  admission names `ActiveRunLimitError`, an unavailable-family error with its own
  429 mapping.
- The schema gains `idx_dlightrag_runs_owner_active` on
  `dlightrag_runs (owner_id) WHERE run_kind = 'answer' AND status IN
  ('queued', 'running')`, in the baseline and as one more migration, so a
  database made before it gains the index at the next writer start.
- `error_kind: active_run_limit` joins the answer error vocabulary; the Web
  localizes it and the vocabulary test holds its words to the server's.
- Tests hold the rule at the product's boundaries: a provider that records the
  request is sent no level above the ceiling for the Run's own agent or any
  child, and the Run's own agent, a child and a role that owns its reasoning each
  get what they should; the Run's input carries the ceiling and the request keeps
  the choice; a policy edit between a submission and its retry leaves a replay; a
  replay at the limit is answered and an unreadable document never refuses one;
  several connections racing for an owner's last places admit exactly the limit
  and another owner is unaffected; a limit lowered cancels nothing; an edit made
  on another connection holds on the next request; the 429 and the 503 reach a
  browser as retryable commands that keep the draft; the bootstrap and MCP
  offers differ by caller and survive an unreadable document; and the count is
  served by the index.
