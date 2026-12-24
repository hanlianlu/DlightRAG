# ADR 0042 — Runtime Policies and Owner Notices

**Domain**: Models, Policies & Observability

## Status

Accepted and implemented. Live PostgreSQL Runtime Policies pinned at Run acceptance (with policy
narrowing and standing expiry for unattended Runs) and typed PostgreSQL Owner/Deployment Notices
delivered through the Web inbox and self-owned Web Push are live.

## Context

A running deployment has two needs that no restart should be required for:

- **Live governance without Run drift**: administrators adjust effort ceilings, concurrent Answer limits,
  sandbox egress, message-wake caps, standing expiry and notice delivery across replicas, while durable Runs
  ([ADR 0007](0007-unified-durable-runs-and-execution-lanes.md)) execute and recover under the snapshot
  accepted at their door, and unattended continuations never widen it or outlive revoked access.
- **Asynchronous attention**: paused Schedules, blocked goals, expired Connections, unavailable models and
  Fire flags wait on a person with no tab open, so the product needs a durable deduplicated inbox and push
  without embedding mail infrastructure or leaking Run text to lock screens.

## Decision

### 1. Live Runtime Policies and Optimistic Management

- **Storage and targeting**: each Runtime Policy is a validated JSON document in PostgreSQL, deployment-wide or
  a default plus ordered verified-JWT claim rules; edits need deployment-wide `runtime_policy.manage`.
- **Fail closed, versioned writes**: an unreadable or drifted document never falls back to defaults
  (submissions get 503 naming the policy, while sign-in still works so it can be fixed); writes can require a
  version (`If-Match`, 409 on conflict) and are audited.
- **Schema-driven Settings UI**: the page renders from the registered `Policy` metadata, so a new policy needs
  no frontend change ([Interfaces](../interfaces.md#runtime-policies)).

### 2. Door-Pinned Answer Policies

Acceptance reads the policies once for the caller and pins them with the Run:

- **`agent_effort_ceiling`** (`low`, `high`, `max`; default `max`): caps the Agent and every Child downward,
  without rounding up, and is kept out of the idempotency fingerprint so an edit never turns a retry into a
  conflict.
- **`active_answer_runs`** (an integer of at least 1, or none): counted atomically at acceptance; over the cap
  is a retryable 429 `active_run_limit`, and lowering it cancels nothing.
- **`sandbox_egress`**: the Run's sandbox egress
  ([ADR 0122](0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)).
- Other registered policies are `answer_feedback`, `conversation_messages`
  ([ADR 0019](0019-turn-accurate-forking-and-the-carry-point.md)), `standing` (`max_age_days`, default 30,
  evaluated live) and `notices`. Machine capacity stays in deployment configuration.

### 3. Unattended Continuations: Policy Narrowing and Standing Expiry

- **Narrowest wins**: every accepted Run records its policy snapshot, and a triggered continuation (queued
  words, goal rounds, wakes, Schedule Fires) is accepted under the narrowest of the conversation's record and
  the trigger's, never wider than either. A missing record refuses a non-human trigger.
- **Access re-checked**: before any unattended Run, workspace access and `standing.max_age_days` are
  evaluated again; revoked access or expired standing refuses cleanly (a goal blocks, queued words wait, a
  Schedule records `skipped_standing`), and the owner is told once.
- **FIFO draining**: turns held by the active-Run limit drain oldest first when a Run of that owner ends.

### 4. Typed Owner and Deployment Notices

- **Pointer to durable truth**: a Notice is a typed pointer to state elsewhere, never the record itself, and
  is distinct from run activity ([ADR 0002](0002-browser-wire-validation.md)), `/health` and observability
  alerts ([ADR 0039](0039-observability-is-always-on-and-the-seam-masks-private-data.md)).
- **Severities and audiences**: Audiences are one `owner` or deployment administrators
  (`deployment_notices.read`). Severity models what action is asked of the recipient:

| Severity | Meaning | Unread Badge | Web Push |
|---|---|---|---|
| `info` | For the record; no action needed | Not counted | Never |
| `action` | Waiting on the person (decide, resume, authorize) | Counted | Coalesced (`push_coalesce_seconds`) |
| `alert` | Broken now and requires intervention | Counted (danger tone) | Immediate (under hourly cap) |

- **Registered types, strict text**: each type registers typed parameters, severity, resolution, audience,
  server-rendered `en`/`zh` templates and a closed internal target, never an external URL. Free text is banned
  except the operator's note, a Fire's flag (one line of at most 200 characters, checked against protected
  Skill text, [ADR 0046](0046-a-skills-documents-are-its-authors-to-publish.md), framed as a quote) and a
  Fire-set check command.
- **One port**: producers use `NoticeSink` only, emit after commit (a failure never fails the producer) and
  reconcile at writer start and hourly. Extension modules register their own types the same way.

| Core Notice Type | Audience | Resolution | Target |
|---|---|---|---|
| `schedule.paused`, `schedule.check_paused` | `owner` | `producer` | `schedule` |
| `schedule.check_set`, `schedule.check_capped`, `schedule.fire_failed` | `owner` | `reader` (`ends_when_read` on `check_*`) | `schedule` |
| `schedule.flagged` | `owner` | `reader` (`ends_when_read`) | `conversation` |
| `goal.blocked`, `conversation.turn_refused` | `owner` | `producer` / `reader` (`ends_when_read`) | `conversation` |
| `connection.needs_authorization` | `owner` | `producer` | `settings` (`connections`) |
| `models.unavailable`, `models.embedding_mismatch` | `deployment` | `producer` / `reader` | `settings` (`models`) |
| `operator.note`, `notices.overflow` | `deployment` / either | `reader` / sweep | none |

- **Deduplication, cap, retention**: one open Notice per audience and key (repeats count, severity can only
  rise, a key resolved within a day reopens), an audience caps at 200 open ones, resolved ones purge after
  `notices.retention_days` (default 90), and owner export and erasure cover them.

### 5. Web Inbox and Self-Owned Web Push

- **Web inbox**: Web routes only (no REST or MCP), with a sidebar badge.
- **Self-owned Web Push** (RFC 8291/8292, no relay or mail account): one VAPID key sealed under the key ring;
  subscriptions are sealed, restricted to `https` hosts in `notices.push.endpoint_hosts` (the browser vendors'
  push services by default, no redirects) and belong to whoever is signed in on that browser. `alert` pushes at
  once, `action` coalesces, `info` never pushes, hourly caps apply, and dead endpoints are pruned. The service
  worker handles push and clicks only, with no caching. The `notices` Runtime Policy governs delivery.

## Consequences & Boundaries

- **Operational guarantees**: Policy edits apply immediately to new submissions across all replicas
  without destabilizing active Runs; unattended continuations cannot widen policies or bypass revoked
  workspace access; owners and administrators receive bounded, deduplicated push alerts without exposing
  secrets or arbitrary web text.
- **Trade-offs and limits**: Limit-blocked turns drain strictly FIFO per owner; unattended chains in
  deployments with access rules expire `standing.max_age_days` after the last human confirmation; without
  a key ring or with `notices.push=false`, Web Push disables cleanly while the inbox keeps working.
- **Non-goals**: SMTP email, third-party chat/webhook relays (Slack, Telegram, ntfy), per-type mute rules
  or quiet hours, offline service-worker page caching, and arbitrary Run-authored Notices outside
  Fire-only `schedule.flagged` and `schedule.check_set`.
