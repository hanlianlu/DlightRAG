# ADR 0007 — Unified Durable Runs, Execution Lanes, Goal Mode, and Schedules

**Domain**: Architecture & Storage

## Status

Accepted and implemented. One storage-neutral `RunRuntime` governs all Retrieval, Answer, and Corpus Mutation Runs across two execution lanes, with durable Goal Mode continuation and database-queued Schedules built directly on the same fenced admission path.

## Context

Separate lifecycle engines for Retrieval, Answer Runs, Corpus Mutations, multi-round autonomous tasks, and recurring background jobs fragment overload protection, recovery, cancellation, authorization, and spend control. Multi-step deliverables require durable continuation across budget boundaries without process-local arm flags that stall across restarts, and recurring or watch-style work needs clock-, script-, and API-triggered execution governed by the product's own authority, workspace, and spend rules rather than external cron scripts holding static tokens.

## Decision

### 1. Unified `RunRuntime` and Two Execution Lanes

One storage-neutral `RunRuntime` owns the lifecycle of the closed `run_kind` values `retrieval`, `answer`, and `corpus_mutation` (actions `ingest`, `replace`, `delete`, `retry`, `reset`, and `delete_workspace`) on one Run record, keeping `engine/runtime` independent of Answer and RAG types ([ADR 0001](0001-application-engine-adapters-architecture.md)).

- **Admission and closed states**: creation routes stay use-case-shaped, return 202 and enforce idempotency keys with input fingerprints (an identical retry returns the existing Run, changed input conflicts). Every Run shares `/runs/{run_id}` status, cancellation and events with the states `queued`, `running`, `succeeded`, `failed`, `cancelled` ([Run Runtime](../run-runtime.md#lifecycle)).
- **Mutation failure semantics**: Multi-document Corpus Mutations fail as a whole if any document fails while retaining per-document results. Ambiguous destructive mutations remain `running` with `phase=waiting_for_repair` until safely resumed or superseded by an administrator-confirmed Corpus Reset or Workspace Delete ([ADR 0008](0008-lightrag-owned-corpus-storage-composition.md)).
- **Two lanes, independent bounds**:
  - **Query Lane**: executes top-level Retrieval and Answer Runs (an Answer's internal retrieval runs as a Retrieval Stage directly under the Answer's own lease and capacity, not a nested Run).
  - **Corpus Mutation Lane**: executes every corpus mutation action with its own per-process worker bound and deployment-wide nonterminal admission limit, independent of the Query Lane.
- **Topology and Workspace barrier**: every process runs Query workers, only writers run Corpus Mutations, and one fenced lease per Workspace allows one mutation at a time (distinct Workspaces run concurrently). A deferred or waiting Run frees its worker slot but keeps the barrier.

### 2. Goal Mode: Durable Multi-Round Continuation

A **Goal** is one durable objective carried by an Agent Session across Answer Runs (**Rounds**), owned by the Goals Module (`agent_modules/goals/`) with zero Skill-specific wiring:

- **Durable state and CAS**: `dlightrag_answer_goals` stores one current row per Session (`id`, `revision`, `objective`, `phase`, `max_rounds`, `rounds_started`, `blocked_reason`; `objective` and `blocked_reason` <= 2,000 chars; default `max_rounds = 16`, no product ceiling). Phases are `active | paused | blocked | complete`; durable `phase` and `rounds_started` are the entire continuation authority (no process-local `armed` flag). Every mutation uses compare-and-set on `revision` behind `GoalStore` (`NoticingGoalStore` raises an owner Notice on entering `blocked` and resolves it on exit).
- **Tools and split authority**: Parent Runs hold `create_goal`, `get_goal`, and `update_goal` (Children never hold them, [ADR 0019](0019-turn-accurate-forking-and-the-carry-point.md)); `update_goal` acts implicitly on the revision the Run last saw. Direct human turns own `edit`, `pause`, `resume`, and immediate `blocked`; goal rounds own `complete` and autonomous `blocked` (permitted only after `BLOCKED_AFTER_ROUNDS = 3` started rounds) and may not call `create_goal`. A `complete` goal can be replaced atomically by `create_goal`.
- **Same-lane fenced rounds**: One round is one Answer Run continuing the Session's conversation history and committed Agentspace head ([ADR 0008](0008-lightrag-owned-corpus-storage-composition.md), [ADR 0019](0019-turn-accurate-forking-and-the-carry-point.md)); in-loop multi-round continuation is rejected. When a successful Run settles on an idle Session with an `active` goal and remaining rounds, `GoalRoundDriver` reserves a pending row (`web_conversation_goal_rounds`), increments `rounds_started` via CAS, and delivers through the same `dlightrag_session_work_heads` CAS fence as a human turn. Queued human messages strictly preempt pending goal rounds.
- **Immediate pause and durable stops**: Human `pause` writes `paused`, drops pending continuations (returning round admission), and issues best-effort cancellation of any in-flight goal round while leaving any running human turn untouched. A failed goal round, output-token truncation, exhausted round cap, lost workspace access, or expired `standing.max_age_days` records `blocked` (never silent auto-retry); a cancelled goal round records `paused`. Harness stops apply only to the admitted revision via CAS so concurrent human edits win.
- **Recovery scan and Skill boundary**: Processes with `deployment.goal_recovery` enabled (default `true`; off on MCP/reader services) scan active goals at startup and ~every 60s to deliver pending continuations, replay lost settlements, and start concurrency-held turns ([ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)). Goal mode reads Skills' declarative surface ([ADR 0057](0057-a-skill-names-what-a-run-must-read.md)): `DeliveryWarningEntry` advises at most twice, while an unattested declared sealed artifact refuses `update_goal complete`. The Web exposes a Goal Bar and server-executed `/goal` commands; terminal phases emit one Notice rather than per-round alerts.

### 3. Schedules: Database-Queued Clock, Check, and API Runs

A **Schedule** is an owner's durable record that starts Answer Runs as that owner through standard admission and
conversation delivery, so it lives under the product's authority, workspace and spend rules instead of an
external cron holding a static token:

- **Leaderless database queue**: enabled processes poll PostgreSQL with `FOR UPDATE SKIP LOCKED`, record one
  unique Fire per (Schedule, slot), recompute the next fire time and submit the Run under a slot-derived idempotency key. An outage collapses
  its missed slots to at most one late Fire, and busy or capped slots are recorded as skipped, never queued.
- **Door-time authority**: every Fire is judged against the current Runtime Policy and workspace access for the
  owner's stored principal ([ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md));
  unrecoverable refusals pause the Schedule, and repeated failures pause it after a streak.
- **Who may change it**: owners manage Schedules over REST and Web; a human-started turn may make and edit them;
  a Run a Fire started may only flag its owner and change its own Schedule's next look, each change with a reason the
  owner reads. A Schedule's
  `independent` flag withholds cross-conversation tools ([ADR 0019](0019-turn-accurate-forking-and-the-carry-point.md)).
- **Sandbox check commands**: a recurring `same_conversation` Schedule without a goal may run a shell check in
  its own sandbox ([ADR 0122](0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)):
  empty output is a quiet check that costs no Run or tokens, and output starts a Run that reads it as fenced
  data.
- **External triggers**: an authenticated API call starts a Fire with optional fenced text.

Behaviour and limits are in [Run Runtime](../run-runtime.md#schedules), [Interfaces](../interfaces.md#schedules),
[Configuration](../configuration.md#schedules) and [Security](../security.md#agent-schedules).

## Consequences & Boundaries

- **Unified durability**: Overload bounds, cancellation, crash recovery, and inspection share one runtime across every Run kind. Multi-process Goal continuation and Schedule firing require zero leader election or external cron.
- **Known limits**: No ingress-only or worker-only process modes exist. Goal mode provides no machine completion predicate beyond declared sealed-artifact attestation, no resource cap beyond `max_rounds`, and no concurrent rounds per Session; a crash between `admit_round` and first-round creation on a non-Web goal can burn one admitted round. Schedule spend ceilings check between Runs (allowing at most one Run's overshoot), slots fire up to one look interval late, and Schedules cannot chain on other Schedules.
