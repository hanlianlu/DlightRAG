# RunRuntime

Every top-level Retrieval, Answer and Corpus Mutation is one durable Run: one identity,
lifecycle, event log, cancellation path and terminal result, shared by REST, MCP, the Web, the
Python Application and evaluation. This document owns the Run lifecycle, lanes, admission limits,
the Schedule look, Corpus Mutation semantics, cancellation and repair, retention and worker
scaling. [Domain Language](domain-language.md) defines the terms,
[Interfaces](interfaces.md#run-lifecycle-and-answer-endpoints) the wire contracts,
[Configuration](configuration.md#runruntime-lanes-and-retention) the fields and defaults,
[PostgreSQL](postgresql.md#durable-run-state) the tables, and
[ADR 0007](adr/0007-unified-durable-runs-and-execution-lanes.md) the decision.

## Lifecycle

```text
accept  -> Run row + bounded immutable prepared input
claim   -> oldest lane-eligible row; fencing epoch + 1; lease
execute -> executor-owned phases, checkpoints, and durable events
finish  -> result or error + exactly one terminal event, in one transaction
recover -> reclaim an expired lease and continue from durable state
```

[One Run of the agent](diagrams/agent-run.svg) draws that course for an Answer Run, loop included.

A Run's status is `queued`, `running`, `succeeded`, `failed` or `cancelled`; its `phase` is a
label its executor owns. `run_kind` (`retrieval`, `answer`, `corpus_mutation`) and `lane` are data
on the one Run record. An Answer's internal Retrieval Stage runs under that Answer's lease and
capacity, never as a nested Run.

**Acceptance.** Application use cases authenticate, authorize, normalize and bound a request, then
hand RunRuntime an opaque prepared envelope (at most 8 MiB of canonical JSON); one executor per run
kind owns behavior and result. The Run is stored before its descriptor is returned, nothing
executes inline, and a process accepts only while its coordinator runs. The terminal transition
clears the input and keeps a bounded accepted envelope for status and history.

**Idempotency.** Run ids are UUIDv7. Every Run has a submission key, unique per run kind and
submitter: the caller's idempotency key, else the Run id. A repeated key with the same normalized
input returns the existing Run; different input is a conflict. The key lives as long as the row.
The fingerprint covers only the normalized public request (query, Workspaces, options, history,
ordered Resource descriptors), never headers, temporary paths, projected URLs, secrets or output.

**Pins.** The prepared input pins what a recovered attempt needs to behave the same, and execution
rechecks the pins and fails closed:

- Retrieval: the normalized request, authorized Workspaces, model fingerprints and profiles, the
  context-policy and Model Bindings revisions. Query-image bytes are kept only while nonterminal;
  the terminal envelope keeps their count and SHA-256 digests.
- Answer also: routing, Agent Session and Lane, history, Resources, image descriptions, Agent Plan,
  the requested effort and the policy ceiling, the request's time zone, independence, a random
  resource identity that mints every Resource handle and cursor (so handles survive credential
  rotation), and the sandbox egress profile of its acceptance.

**Outcomes.** An attempt ends in success, failure, a deferral, or (Corpus Mutations) a wait for
repair.

- A transient interruption of corpus storage, parser, model provider, Agentspace volume, Agent
  sandbox service or operational database (a dropped connection, or a serialization rollback at a
  Session commit) defers: the Run checkpoints, releases its slot and is claimable at
  `next_attempt_at`, with backoff from 5 seconds (2 for Corpus Mutations) doubling to 60. It has ten
  deferrals across all dependencies (about six to seven minutes); the next outage fails it as
  `dependency_unavailable`. Waiting behind a Workspace's partition-promotion write fence or for
  LightRAG's pipeline to settle spends none.
- Invalid input, unsupported capability, rejected credentials, deterministic operation failures
  and a misconfigured endpoint (certificate or TLS protocol failure) are terminal.
- An exception no executor classified fails the Run as `run_execution_failed`; it is not retried.

Answer has no run-level timeout. A top-level Retrieval's `corpus.retrieval.timeout` starts at
claim and bounds planning and search, not queue residence; expiry fails it as `retrieval_timeout`.
Model, embedding, rerank, URL, resource and parser calls keep their own timeouts. Disconnecting a
client or abandoning a caller-awaited Application call only detaches the observer; only explicit
cancellation cancels. RunRuntime does not promise exactly-once execution of an interrupted
read-only tool batch, or exactly-once token generation before a final result is staged.

### Events

Each Run's events carry a gap-free increasing sequence. An append locks the Run row, takes the next
sequence and succeeds only for the lease owner at its epoch; database triggers refuse a
nonterminal event for a Run not running with a lease owner and a terminal event that does not
match the stored status and result. Retrieval and Corpus Mutation emit `progress` and one terminal
event. Answer also emits tokens, reasoning, `reset`, Tool and memory events
([payloads](interfaces.md#run-lifecycle-and-answer-endpoints)), batching token or reasoning text at
512 characters or 250 ms after its first batch and committing one stream before buffering the
other, so readers see the order written.

The terminal transaction stores the status with the result or error and appends exactly one
terminal event (a unique index enforces it): `done` with the result, `done` with `status:
cancelled`, or `error` with a public kind and message. A subscriber replays committed events after
its cursor and follows until that event: a commit in the same process wakes it, and it polls
PostgreSQL every second for others. The log, not the stream connection, is authoritative.
`progress` is last-writer-wins and may move back after recovery. Only a successful `done` is result
authority: Retrieval publishes no contexts before it, and Answer `reset` invalidates the draft text.
A resumed Answer that had committed events emits `reset` before its first new token. The log states
no child agent's work; the Web draws a Child from the pages it reads.

Stored results and events hold transport-neutral identities, never projected URLs or image bytes;
every read projects URLs for the caller's current permissions.

### Execution And Recovery Terms

These mechanics belong to `RunRuntime`, not to product vocabulary
([Domain Language](domain-language.md)):

- **Fencing Epoch**: the increasing write-generation of one Run lease; every durable write is
  predicated on the current epoch and lease owner, and only a reclaim bumps it.
- **Durable Progress**: an increasing Run fact advanced only by live fenced execution boundaries
  that recovery must not repeat.
- **Prepared Input & Public Request Fingerprint**: the immutable bounded execution envelope
  accepted after authorization and pinning; the digest of the normalized caller request used for
  owner-scoped idempotency.
- **Routing Record**: the Answer's 1:1 record mapping a Run to its Agent Session, Lane, pinned model
  fingerprints and Fork Point.
- **Upstream Handoff / Waiting For Repair / Reset Supersession**: Corpus Mutation durability
  boundaries. Handoff commits before destructive or non-idempotent LightRAG effects; ambiguous
  state after it enters `waiting_for_repair` for operator repair or supersession by a Corpus Reset
  or Workspace Delete.

### Agent Session Recovery

An Answer's routing row maps the Run to one Agent Session and Lane. Session Entries are immutable
and parent-linked, and Lane registers select a branch head without copying history. Recovery
restores the persisted typed `RunOperationState` and drives the same pure `next_action` interpreter as
live execution (only the transient flag that a compaction was declined is not persisted, so it is
asked again). Recovery and Fork rebuild from the local Context Projection, never a remote
conversation id.

**Lanes of a Session.** A Lane is held while it has an active Operation and names the holder Run. A
recovered attempt drives the held Operation to its end before taking new follow-ups, controls or
Child results, takes no input twice and never succeeds while an Operation it accepted is open. A
Run that finds its Lane held by another nonterminal Run fails. A holder that has ended (cancelled,
swept, abandoned, out of deferrals, incompatible) can never release it, so the next Run closes the
Operation it left, as a cancellation does.

**Commits.** The exact request snapshot and attempt commit before each provider call. Assistant
settlement records the response, its ordered Tool Batch Plan and, in the same transaction, the
`call` that made it (model, parameters, prompt digests, timings; a Compaction Entry records its
summarizer's the same way), which takes no part in usage, cost, digests or resume checks
([ADR 0039](adr/0039-observability-is-always-on-and-the-seam-masks-private-data.md)). Tool
clearance, effect settlement, ToolResult placement, deltas and progress commit under lease and
epoch. A model call interrupted before settlement, compaction included, runs again.

**Compaction** cuts only at a turn's question or an assistant's tool exchange, keeping whole units
(never splitting calls from results) and always the newest. Its summary carries the twenty newest
committed spills, up to eight published-Artifact handles and Evidence citation handles (forty
handles at most), plus up to eight note paths
([ADR 0015](adr/0015-prompt-prefix-stability-and-cache-anchored-accounting.md)).

**Tools and providers.** A call runs alone unless its Tool declares it read-only; up to sixteen
adjacent read-only calls run at once and settle in source order, so Evidence, citations and deltas
match one-at-a-time execution
([ADR 0122](adr/0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)).
Provider-native items are replayed only to the same pinned provider, model, endpoint and API
family; other invocations get canonical text and calls. Claude 5+ thinking a provider has refused
(a 400 for the thinking history) is dropped for one retry of that request and never sent again
([ADR 0015](adr/0015-prompt-prefix-stability-and-cache-anchored-accounting.md),
[ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)).

**Loop guard.** A repeated call is refused instead of executed: it settles as a synthetic
`repeated_call` ToolResult saying why. It reads each Tool's declared repeat guard and read-only
flag, never names or argument text, over the current question's work:

- An identical `bash` or `search_web` call is refused when it returned or failed within the last
  six turns, other Tools' only when it failed; a refused call counts as neither. A different
  mutating call that succeeded after it lifts this, except for `search_web`: one of a later turn, or
  one later in the same turn that is not proposed again too, so a batch repeated whole stays refused.
- Waiting is not repeating: an identical `bash` call runs again once Tools have run ten seconds or
  more since the earlier one was issued (read from durable timestamps, so model time never counts).
- A cycle of one to four turns returning the same results is refused after three or four rounds
  when its Tools are read-only or guarded, four to six otherwise, and twelve when the Tools of its
  last round ran ten seconds or more. So is a read-only call that found nothing new for sixteen
  turns.

Only after three turns in a row with every call refused does more happen: the next such turn is
refused too and the model gets one turn with tools off to answer with what it has; if it calls a
Tool or says nothing, the Operation fails (`kind: repeated_call_loop`). A turn ceiling forces an
answer the same way (`turn_budget_exhausted`). A forced answer says so: the Operation state records
the cause, the trace carries `wrap_up` (`cause`, `detail`), the result and browser presentation
carry `ended_early` (shown by the Web and the terminal client) and a Child's report ends with a
note. A later steer that gives a normal turn clears it.

**Pending effects.** A `replayable` effect reconciles or dispatches again if its contract is
unchanged, else settles `tool_contract_changed`; a pending `never` effect settles
`outcome_unknown`. Pending read-only calls close one by one in source order, undispatched positions
close as `interrupted`, and cancellation settles the group's pending calls as `outcome_unknown`.
`attach_artifact` is replayable (result and attachment authority commit together), and so is
`spawn_agent`: child ids derive from the effect intent and roster rows persist before handles are
visible, so replay starts no extra child and a reclaim rebuilds running children. Entries,
Evidence rows and child pins hold identities, never data URIs (only the transient snapshot does),
so a recovered Run re-renders no corpus pixels and a missing or mismatched attachment blob fails it.

**Sandbox.** A Run's processes run in one sandbox, created at its first process and killed before
it settles ([ADR 0122](adr/0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)).
No process state is durable: a recovered attempt starts a new one on first need over the same
Agentspace epoch; `bash` is `never` (an interrupted call is `outcome_unknown`), while `grep` and
`find` are replayable reads. An unanswering sandbox service defers the Run as an `agent_sandbox`
outage. A periodic sweep kills a sandbox whose Run holds no live lease at its epoch, and a TTL
ends it otherwise.

**Forks and workspaces.** A Fork opens its Lane at the parent's recorded Fork Point, not the source
Lane's head, and a parent with none refuses the Fork with a remedy. A Run's first bind
materializes the Session's notes into its Agentspace Epoch, recorded as that epoch's Agentspace
Inventory in the transaction that sets the epoch; a recovered attempt copies the recorded epoch,
verified, never materializes again, and unrecorded epochs below the current fencing epoch are
discarded ([ADR 0019](adr/0019-turn-accurate-forking-and-the-carry-point.md)). A volume that does
not answer while binding (I/O error, source changing during the copy, no room for one maximum
epoch) defers as an `agent_workspace` outage with nothing recorded changed. Content that recovery
refuses (a link or special file, a copy unlike its stable source, a missing or altered committed
spill) fails the Run as `workspace_integrity_error`.

## Lanes

| Lane | Run kinds | Workers |
|---|---|---|
| Query | `retrieval`, `answer` | every process |
| Corpus Mutation | `corpus_mutation`: `ingest`, `replace`, `delete`, `retry`, `reset`, `delete_workspace` | writer processes |

Each lane has its own per-process worker bound and deployment-wide
[admission limit](#admission-limits). A worker reserves a slot before it claims, so it never holds a
lease while waiting for capacity. Claims take the oldest eligible Run; one deferred to later or
with cancellation pending is skipped.

Corpus Mutations are FIFO within a Workspace and concurrent across Workspaces: a mutation is
eligible only when no earlier nonterminal mutation of its Workspace exists, so at most one owns a
Workspace. A deferred or waiting-for-repair mutation releases its slot but keeps later ones queued.
The owning Run holds lease and slot while LightRAG's in-process pipeline runs, which owns its
internal concurrency. This order is unrelated to the Agent's process-local, conflict-based
`AccessScheduler`.

Query Runs execute during a mutation and see LightRAG's eventual consistency: success promises that
every projection converges, not an atomic snapshot, and no gate separates Queries from mutations. A
document becomes visible only once finalized
([visibility](retrieval-answer.md#product-document-visibility-and-metadata-in-filtering)). Provider
concurrency (`ModelScheduler`, per process) and LightRAG's pipeline stages have bounds of their own.

## Admission Limits

Each lane caps nonterminal Runs deployment-wide with `runtime.query.max_nonterminal_runs` and
`runtime.corpus_mutation.max_nonterminal_runs`
([defaults](configuration.md#runruntime-lanes-and-retention)). Acceptance counts `queued` and
`running` (deferred and waiting-for-repair included) under a lane-wide lock. At the limit a new Run
is refused before anything is stored ([response](interfaces.md#health-and-errors)); accepted Runs
stay durable, and a repeated key still returns its Run. Queue residence has no timeout.

An administrator may also bound one owner's Answers in progress with the `active_answer_runs`
[Runtime Policy](interfaces.md#runtime-policies)
([ADR 0042](adr/0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)), which is
not a lane limit:

- Under the same lock, after a repeated key has been answered, the store counts the owner's
  `queued` and `running` `answer` Runs (deferred included) and refuses with 429 `active_run_limit`
  at the limit. Racing submissions admit exactly the limit, a lowered limit cancels nothing, and an
  ended Run makes room.
- The value is read once at acceptance and kept (`policies.active_run_limit`), so turns nobody
  submits (queued messages, a goal's next round, a woken turn) are held to the values of the Run
  they continue.
- A refused turn waits (words queued, round pending, wake unanswered). When any Run of the owner
  settles, fails or is cancelled, the conversation waiting longest starts one turn for the place,
  and the first refusal ends that look, so a newer turn does not pass an older one. The goal
  recovery sweep looks for every owner each time it runs
  ([`deployment.goal_recovery`](configuration.md)), so an unobserved settlement leaves nothing
  waiting.
- A conversation whose newest Run kept no `policies` starts nothing on its own until a person's
  turn, nor does one whose access standing no rule can satisfy (accepted with no access rules,
  some exist now) or was last confirmed over `standing.max_age_days` ago. A goal created at the
  limit in a conversation with no turn is held as a pending round with the person's values.
- The look pages candidates by `(waiting since, id)`, skips those already refused under the rules
  in force (which also makes the owner told once) and stops at the first turn the owner's or the
  lane's limit refuses. A wake is a column the message sets (`wake_since`). The count uses the
  partial index `idx_dlightrag_runs_owner_active`.
- Under `none` and `simple` authentication every caller is one owner, so the limit is the
  deployment's.

There is no aggregate byte or tenant quota and no fairness between owners beyond this opt-in
limit. Monitor PostgreSQL and blob growth and rate-limit acceptance at ingress
([Security](security.md#ingress-responsibilities)).

## Schedules

A Schedule starts an Answer Run at times its owner named, through the admission and conversation
path of a typed turn ([ADR 0007](adr/0007-unified-durable-runs-and-execution-lanes.md);
[settings](configuration.md#schedules); [fields and routes](interfaces.md#schedules)). The database
is the queue: no leader, no cron outside the product.

Every process that hosts Web conversations with `deployment.schedules` on looks about every
`schedules.look_interval_seconds`, in this order:

1. **Retry.** A Fire written but never started (a death between Fire and Run, or an unnamed error)
   is taken by one process after two look intervals. It first asks whether its Run exists under the
   Fire's idempotency key and records it if so; else the Fire is judged and started under that key.
   A Fire still unstarted past the grace below is `missed` with the last error as reason, and one
   missed after an error counts toward the failure streak.
2. **Settle.** A Fire `started` five minutes after it was last looked at, whose Run has ended, is
   settled from the Run (the observer does this at once in the process that ran it; a working Run is
   looked at once per five minutes).
3. **Claim.** `SELECT ... WHERE state = 'active' AND next_fire_at <= now ... FOR UPDATE SKIP LOCKED`,
   twenty at a time. In one transaction each due Schedule's Fires are written under a unique
   `(schedule_id, slot)` and `next_fire_at` moves to the first slot after now, so a slot is taken
   once across processes. Slots that passed unobserved are one `missed` Fire; only the latest may
   still run, within half its interval (at most six hours; an hour for a single time). Fires past
   `schedules.fires_kept` are trimmed there. `now` is the database's clock. A Schedule with a check
   command is claimed the same way but writes no Fire: its slot is a [check](#checks), unobserved
   slots are one check, and the claim holds it for `schedules.check_timeout_seconds` plus 90
   seconds. A process claims no more than it has room to check (four at once), and checks a
   Schedule once at a time.

Each pending Fire is then decided; the first rule that holds ends it:

| Rule | Fire ends | Schedule |
|---|---|---|
| Paused or deleted after the Fire was written (an owner-asked Fire is exempt) | `cancelled` | as it was |
| The identity is no longer its owner, or the owner reads none of its workspaces (unreadable ones are dropped from the turn) | `refused` | paused with the reason |
| A signed-in identity last confirmed over `standing.max_age_days` ago (creating, editing or resuming renews it, as of when the owner presented it) | `skipped_standing` (not a failure) | stays active, owner told once, goes on when the age is raised or confirmed; a one-time Schedule waits paused |
| The previous Fire's Run or its goal is still working, or an earlier Fire is still starting | `skipped_busy` | stays active |
| The Runs of its Fires, their Children and goal rounds used `max_tokens_per_day` in the last 24 hours | `refused` | paused with the reason |
| A goal Schedule's conversation holds an `active` goal | `skipped_busy` | stays active |
| A goal Schedule's conversation holds a `paused` or `blocked` goal | `refused` | stays active; the failure streak pauses it |
| The target conversation has a Run in flight | `skipped_busy` | stays active |
| The owner's active-Run limit or the deployment's admission limit is reached | `skipped_limit` | stays active |
| The turn is refused for something only its owner can change (conversation gone, invalid request) | `refused` | paused with the reason |
| A dependency is briefly out, or Connections changed while admitting | stays `pending` for retry | stays active |
| Otherwise the Run starts | `started` | |

- The Run's user message is a line naming the Schedule and the slot's local time, then the owner's
  prompt, accepted as the Schedule's identity, so Runtime Policies are read for it at the door.
- A Fire's Run that fails ends `failed`; nothing retries it. `schedules.failure_streak` (3)
  consecutive `failed` or `refused` Fires since the last resume pause the Schedule; a success or
  cancellation ends the count, and a skipped Fire or a missed gap with no error is neither.
- **Run now** is a manual Fire whose slot is the moment asked. It meets the rules as the asking
  owner, works on a paused or completed Schedule without resuming it, is refused while a Fire is
  starting or working, and is worth starting for at least five minutes.
- **External call** (`POST /schedules/{schedule_id}/run`,
  [contract](interfaces.md#schedules)) is a Fire of origin `external` meeting the same rules as the
  calling identity. It is 409 while a Fire is starting or working or the Schedule is paused or
  completed, and 429 beyond `schedules.external_triggers_per_hour`, counted from the Schedule's own
  record under its row lock, so neither trimming nor concurrent calls change the count. Its text (at
  most 8,000 characters, refused if longer) is data after the prompt between marker lines naming
  the Fire ([Security](security.md#agent-schedules)).
- A turn the clock started in a Schedule's one conversation (no goal), whose Run succeeded without
  `flag_for_owner`, is kept as a [Quiet Turn](domain-language.md#schedules); Run now, external
  calls, check Runs, failures and goal rounds never are.
- A single time is done only when its Fire started a Run; otherwise the Schedule is paused with
  the reason and no time, for the owner to edit and resume.
- A **goal Schedule** (`goal_max_rounds`) makes a Goal at each fire with its prompt as objective,
  in a conversation made if needed, replacing a finished goal and never an unfinished one. The
  Fire's Run is round 1 (a `goal_round` Run), admitted like `/goal`'s first round; a failed round blocks the goal and a
  cancelled one pauses it. The Fire follows round 1 only; later rounds are the goal's and count
  toward the ceiling. The goal id comes from the Fire's key, so a retried Fire admits no second
  round, and a goal whose round 1 never started is cleared.
- The ceiling is counted from each Run's own totals (the Inspector's, with Children) plus the goal
  rounds the Session ran after it; a provider stating no total is read as prompt tokens (cache reads
  and writes included) plus output, and a failed or cancelled Run is counted from its model calls.
  It is checked before a Run starts and never cuts a running one.

### Checks

A check command runs at each slot in place of a Run, with no model call
([ADR 0007](adr/0007-unified-durable-runs-and-execution-lanes.md) §3;
[what bounds it](security.md#agent-schedules)). The first step that does not hold ends it:

1. The check takes its claim's lease again (compare-and-swap).
2. A Schedule whose conversation does not exist yet has no workspace to check in: an ordinary Fire,
   whose Run can write the script and attach it.
3. Identity and workspace access are asked as for a Run, before any code runs: failing ends as a
   `refused` Fire and pauses the Schedule.
4. A gone conversation also makes it an ordinary Fire, which pauses the Schedule. A deployment with
   no execution environment fails the check.
5. A Schedule that used `schedules.max_check_minutes_per_day` of sandbox time on its own day is
   skipped until the next, and the owner told once that day.
6. A check that finds a Run of the Schedule or anything in its conversation working is skipped,
   never queued.
7. The command runs in a scratch copy of the conversation's carried files (the committed head is
   never written), in the sandbox of a Run's `bash`, under the owner's current egress policy, for at
   most `schedules.check_timeout_seconds`.
8. A head that moved or a Run that began voids the check, which is made again at the next slot. A
   sandbox service or volume outage is a skip.

The output (at most 8,000 characters) is the event. Nothing printed is a quiet check: no Fire, Run
or tokens, only the record. Output writes a Fire of origin `check` and starts the Run through the
look's rules, with the text as data after the prompt. A Run starts no sooner than
`schedules.min_interval_minutes` after the Schedule's last; output that may not start one, or
whose start a rule refused, waits on the Schedule (at most 16,000 characters, stamped with times) for
the next check that may. Changed files (at most 1,000 files and 64 MiB, over one head) are kept only
once the record is written, beside the Lane's head, which does not move: the next workspace seeded from
that head has them laid over it.

A check fails when it did not end in time, left unsafe entries or too much change, could not get its
workspace, or exited non-zero having printed nothing; it writes a `check_failed` Fire and counts
toward its own streak, separate from the Runs': `schedules.failure_streak` in a row pause the
Schedule. A check that ran to the end ends the streak, a skipped one leaves it, and a clean exit
with no output is never a failure.

## Corpus Mutations

A Corpus Mutation Run is scoped to one Workspace and records its submitter. It shows to its
submitter and, through `workspace.list_files`, to others
([Security](security.md#workspace-creators)); cancelling or resuming needs the Run's own action on
the Workspace at that time.

Every mutation needs a Workspace the catalog lists, and only a writer accepts one (a reader refuses
corpus writes before staging a byte: [PostgreSQL](postgresql.md#service-roles-and-shared-artifacts)).
A writer accepts while its coordinator runs and the lane has room, without reaching LightRAG, the
parser or a model provider; an unavailable dependency defers later. When it runs, every action but
Workspace Delete checks the catalog again, so a Run queued behind a Workspace Delete fails as
`workspace_not_found` before any effect.

Each Run keeps one stable LightRAG `track_id` (`dlightrag-corpus-<run id>`), checkpoints its
phases, and commits `handoff_started_at` before its first destructive or non-idempotent LightRAG
effect. Ingest, replace and retry first read LightRAG's documents for the `track_id`. A resumed
ingest reconciles the upstream documents it finds, or runs again under the same `track_id` (a gone
staged source fails it as `corpus_source_unavailable`); a resumed replace with upstream documents
reconciles the same way. Any other destructive action resumed after handoff without a checkpointed
outcome waits for [repair](#repair).

Sources are staged per Run and documents keep source copies in the Workspace's corpus directory
([layout](interfaces.md#ingestion)). Requested physical deletion is a completion condition: a delete
or reset that cannot remove files waits for repair. A multi-document mutation with any failed
document is `failed` and keeps every per-document outcome.

### Ingest And Replace

Ingest commits the handoff and runs LightRAG's pipeline under the Run's `track_id` in its slot. Each
document is finalized, and becomes visible, as LightRAG settles it (a replacement that retires
another document's identity finalizes after the pipeline call ends, since undoing it deletes through
LightRAG). A provider failure in a document's pipeline fails that document. A parser outage defers
the Run once every attempted document has settled, and resuming retries only those not ready
([Parser Services](operations.md#parser-services)); a ready document is not processed again.

Replace is non-atomic and resumable: it places the new parser input, hides the old document, deletes
it through LightRAG's public delete, then enqueues the replacement. It removes the old parser files
only after LightRAG confirms, and never reconstructs LightRAG status from a snapshot.

### Delete

Delete hides each document (finalization marker false), then calls LightRAG's `adelete_by_doc_id`.
`success` or `not_found` completes the upstream leg and DlightRAG removes its projections and the
document's source and parser files. A `not_allowed` rejection (LightRAG wrote nothing) restores
visibility and fails that document. Any other or uncertain result waits for repair, so an ambiguous
delete can lose recall but never leaves a half-deleted document visible.

### Retry

Retry takes explicit document ids or `selector: all_retryable` and seals its cohort on first
execution, so recovery never absorbs later failures: LightRAG `FAILED` documents and `PROCESSED` ones
DlightRAG has not finalized (which replay only finalization). A failed document is hidden, deleted
through LightRAG's public delete and enqueued again from its retained source under the Retry Run's
`track_id`, in pipeline passes of up to 64. A document with a gone source or incomplete source
metadata fails at once. An uncertain outcome waits for repair, and resuming retries the same cohort.

### Corpus Reset

`reset` is a FIFO barrier: earlier mutations finish first and later ones run against an empty corpus.
It drops the Workspace's LightRAG storage, DlightRAG metadata, remaining corpus rows, promotion
jobs, ingest counters and corpus files except Run stages, and keeps identity and access, Run history,
Conversations, Agent Sessions and historical Artifacts. A reset reporting any error waits for repair.

### Workspace Delete

`delete_workspace` is a Workspace's final mutation: a full Corpus Reset, removal of its catalog
identity (first, so no new submission joins), then cancellation of every mutation queued behind.
Each step is idempotent; an ambiguous reset waits for repair with the identity still registered.
The default Workspace cannot be deleted. Owner-scoped history remains, and a Workspace later made
under the same name starts empty.

## Cancellation, Repair, And Supersession

### Cancellation

A queued Run ends `cancelled` at once. For a running one, `cancel_requested_at` is set and the worker
notified through a PostgreSQL channel; it interrupts its executor (which also checks at stable
boundaries) and commits the cancelled terminal, or the sweeper ends it if the lease expires first.
Cancelling a terminal Run changes nothing. A success or failure commits only with no cancellation
pending. Settling an Answer cancels its running Child Sessions and retires pending guidance requests.

Steer instructions enter an ordered inbox consumed at stable checkpoints as `ControlMessage` entries.
A steer or follow-up racing the terminal transition starts a fresh linked Operation, and a Fork opens
a new Lane in the same Agent Session
([Interfaces](interfaces.md#run-lifecycle-and-answer-endpoints)).

A Corpus Mutation's cancellation closes at its handoff: the first of cancel and handoff to commit on
the Run row wins, and once `handoff_started_at` is set cancellation is rejected (deferred or waiting
for repair included) and nothing rolls back. Cancelling a queued mutation removes its stage.

### Repair

A destructive action (`replace`, `delete`, `retry`, `reset`, `delete_workspace`) waits for repair when
its upstream outcome is ambiguous after handoff, or it resumes after handoff without a checkpointed
outcome (except a replace that finds its upstream documents). A parser outage needs no repair. A
waiting Run stays `running` with `phase=waiting_for_repair` and bounded `repair_reason` and
`repair_remedy`. It releases lease and slot but keeps its Workspace's barrier and counts toward the
admission limit. An authorized operator repairs the upstream state and resumes the same Run (REST,
Web or Application `RunService`), which requeues it with the same id and `track_id` at its FIFO
place ([Operations](operations.md#repairing-an-ambiguous-mutation)).

### Supersession

A Corpus Reset or Workspace Delete may name the waiting Run as `supersedes_run_id`. Accepting it
fails the waiting Run with `repair_superseded` and records `superseded_by_run_id` in the same
transaction, and is refused unless the named Run is that Workspace's waiting mutation. The superseding
Run removes its stage. Nothing unlocks a waiting Run while keeping unknown corpus state; a Workspace
Delete naming no Run waits behind it like any mutation.

## Retention

Retention starts when a Run finishes: the terminal transition sets `purge_after` from the retention it
was accepted with.

| Run kind | Kept after finishing |
|---|---|
| Answer | `runtime.run_retention_days` ([default](configuration.md#runruntime-lanes-and-retention)) |
| Retrieval | seven days |
| Corpus Mutation | seven days |

Nonterminal Runs are never pruned. Every process with a coordinator runs the pass hourly (after a
small random delay) in bounded `SKIP LOCKED` batches. It trims expired Runs' event logs, then deletes
the rows; in between, a trimmed Run's event stream answers 410 while its status keeps the result.
Deleting a Run cascades its events, turns and artifact references, and a blob goes only when no
reference of its owner survives ([ADR 0010](adr/0010-separate-run-blob-plane-from-operational-state.md)).

| What | Removed |
|---|---|
| Agent Session | when no routed Run references it; its head trees (`workspace_root/<owner shard>/<owner tag>/_session-heads/<session id>`) right after the transaction that removes its last Run (a Session a fork routes to keeps them) |
| A pruned Answer Run's Agentspace root (`workspace_root/<owner shard>/<run id>`) | with the Run; an orphan sweep removes roots with no Run row |
| Head trees with no Session row | untouched for the `working_tree_days` of the Runtime Policy [`agentspace_retention`](interfaces.md#runtime-policies), 7 by default (deleted only if canonical shard, owner tag and Session id, no link, path under the root; a page the database cannot answer for is left) |
| The root of a Run over for as long | by the same sweep, while row and events keep the retention above; a working Run keeps its tree (bounded by the Agentspace quota: past `WORKSPACE_MAX_ENTRIES` or `WORKSPACE_MAX_BYTES` a write is refused) |
| Corpus Mutation stages (writer) | when the Run ended, or with no Run a day after its request began |
| Web conversations with no turns and no message another sent them | hourly; a turn lives and dies with its Answer Run, and a reused emptied conversation starts a fresh `main` Lane and Session |

The sweep follows the configured root, not the execution mode. Before judging trees by "no row names
it", each sweep asks whether the database holds any row of the kind (any Agent Session for head trees,
any Run for run roots and stages). None, or no answer, means it removes nothing, warns that the
database and the volume may not belong together, and asks again an hour later (so a deployment that
deleted its last Run or Session and failed to remove files is told until a new one appears). No run
root is judged by age alone.

No finished Run's tree is needed: notes are Session rows, carried files were copied to the Session
head on success, published Artifacts are Blobs, spills are read only by their own Run. A head is also
read by the owner's other conversations (`read_conversation`, `copy_from_conversation`, through its
snapshot manifest, never written); every Run is accepted with `conversation_tools_offered` and the
`conversation_messages` limits, and one without them is refused as incompatible
([ADR 0019](adr/0019-turn-accurate-forking-and-the-carry-point.md)). Deleting a conversation deletes
its Runs in the same transaction, so no worker can append to them.

## Workers And Scaling

Each process runs one coordinator: Query workers everywhere, Corpus Mutation executor and workers
only on a writer. Each lane reserves a slot, then claims the oldest eligible Run with
`FOR UPDATE SKIP LOCKED`, so processes add their slots and row locks keep two from claiming one Run.
An idle worker is woken by a local completion or a PostgreSQL notification that a Run was queued, and
looks again every 12 seconds in case one was missed. A process claims only once its cancellation
listener listens ([Operations](operations.md#runruntime-and-durable-query-and-corpus-mutation-runs)).

Before claiming, a process checks every active Run for what this release must still execute: its
stored input reads, an Answer pins all five model selectors, a Retrieval its `extract` role (and `vlm`
with query images), and context policy and Evidence schema are this release's. A Retrieval or Corpus
Mutation that fails stops startup until drained or cancelled. An incompatible Answer does not: it
settles `incompatible_answer_run` when claimed, before any effect (a Run also re-checks its Agent Plan
before every provider and Tool effect), so an upgrade drains in-flight Answers first
([Upgrading](upgrading.md)).

Which models a Run uses is not checked: a Run pins the Model Bindings revision at its door and
resolves every model, rerank and Web use through it to the end
([ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)),
so a publication needs no draining. Keys are not pinned: a rotation reaches the next call, a revoked
Connection ends the Run as `model_connection_revoked`, and keys the ring cannot open defer it. An
input naming no revision is incompatible (`incompatible_answer_run`,
`retrieval_input_incompatible`: "start a new Run"), as is a model-calling Corpus Mutation.

### Leases And Fencing

A claim sets a 300-second lease and increments the fencing epoch; the worker renews every 30 seconds
and each fenced write extends it. Every worker write (event, checkpoint, settlement, terminal) needs
its own lease owner and epoch on a running Run, lapsed window or not: only a reclaim, which bumps the
epoch, takes a Run. The first write matching no row means the lease is lost: the worker stops and
frees its slot. A heartbeat the store fails to answer is retried, not treated as loss.

A free worker reclaims a `running` Run whose lease expired. `durable_progress_version` advances with
each fenced settlement (model turn, compaction, effect, Corpus Mutation checkpoint), not with a write
that commits no entry (a provider attempt beginning, a phase). The fourth consecutive reclaim without
progress fails the Run as `run_abandoned` (fixed bound), so a request that kills its worker each time
is recovered three times. The sweeper runs every 12 seconds without a slot: it ends cancel-pending
Runs with expired leases and abandons those past the bound. Cancellation beats both reclaim and
abandonment.

### Graceful Shutdown

On shutdown the coordinator stops claiming, interrupts running work and waits up to five seconds for
in-flight fenced writes. An owned Run with cancellation pending ends `cancelled`; others return to
`queued` with the lease cleared and durable state kept (not a reclaim). A Corpus Mutation never
abandons an in-process LightRAG call: shutdown waits and records its outcome.

### Scaling Out

Deployment configuration owns the process count: worker bounds limit each process, admission limits
the deployment. Leases, claims and Workspace order live in PostgreSQL, so processes on several hosts
share one primary. They share one POSIX `deployment.working_dir` at the same absolute path, and every
process executing Answers shares one `answer.agent.workspace_root`, because a reclaimed Run resumes
wherever it is claimed ([Architecture](architecture.md#deployment-and-storage)). DlightRAG owns Run
lifecycle, admission, recovery, Workspace mutation order and health signals; infrastructure owns
database, parser, provider, ingress and filesystem capacity, replica count and autoscaling, TLS, rate
limits, DDoS protection, backup and disaster recovery.

### Load Evidence

`make load-runtime` (part of `make validate-runtime`, outside CI) submits 10,000 Query Runs
(Retrieval over 1, 10, 50 and 100 Workspaces, and Answer) and 1,000 Corpus Mutation Runs over 100
Workspaces to fake executors in one process against one database, with 16 Query and two Corpus
Mutation slots. It passes only when every accepted Run is stored and drains with exactly one terminal
event, both lanes fill their slots, Workspace FIFO holds and the Corpus Mutation admission limit
refuses a Run before inserting, within loose ceilings (900 s total, 300 s to drain, 2 GiB memory
growth) that catch collapse rather than set latency targets. It writes measurements and claim-plan
`EXPLAIN` output to `.test-results/load-runtime/`. It does not exercise the Query admission limit,
several processes or hosts, provider throughput or real parsers.
