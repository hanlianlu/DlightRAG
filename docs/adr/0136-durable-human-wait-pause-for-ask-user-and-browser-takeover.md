# ADR 0136 — Durable Human-Wait Pause for `ask_user` and Browser Takeover

**Domain**: Agent Harness, Context & Tools

## Status

Accepted and implemented. Defines a single durable human-wait primitive shared by parent-agent `ask_user` clarification turns and interactive Live Browser takeover ([ADR 0032](0032-the-agent-browser.md)), replacing ad-hoc tool errors and long-lived in-process waits without adding per-write approval popups.

## Context

Two high-leverage general-agent interactions both require the Agent to stop, hand control to the owner, and resume cleanly with what the owner did:

1. **Structured clarification (`ask_user`)**: when an ambiguous user request has material forks (scope, target format, missing account/preference), today the Agent must either guess or end the entire Answer Run and lose in-flight subagent/tool context.
2. **Interactive Live Browser takeover**: when a site presents SSO, 2FA, or a human check ([ADR 0032](0032-the-agent-browser.md) §2), returning an immediate `taken_over` error causes the model to loop or terminate the Run and destroy the Playwright context in the human's hands, whereas holding an in-process async wait pins a worker slot and does not survive worker restarts.

Building two separate pause mechanisms would duplicate state transitions, notice delivery, timeout recovery, and UI controls. Conversely, introducing a generic per-tool "approve every write" gate would recreate modal fatigue and contradict existing boundaries ([ADR 0012](0012-personal-connections-and-hot-plug.md), [ADR 0045](0045-profile-memory-is-maintained-per-session-and-owned-across-them.md)); write-safety for external tools is instead governed structurally via per-Connection read-only mode.

## Decision

### 1. One Closed `WaitingForHuman` State in `RunOperationState`

Extend the durable operation state union (`engine/agent/session/operation.py`, [ADR 0007](0007-unified-durable-runs-and-execution-lanes.md)) with one closed variant, `WaitingForHuman`:

- **Fields**: `operation_id`, `turn_number`, `batch`, `source_index` (the waiting `tool_call` inside the committed `AssistantMessageEntry`), `wait_id`, `wait_kind: Literal["ask_user", "browser_takeover"]`, `prompt_payload` (typed JSON: question/options for `ask_user`, or active URL/reason for `browser_takeover`), and `expires_at` (evaluated against PostgreSQL `clock_timestamp()`).
- **Pure interpreter**: `next_action(WaitingForHuman)` returns `SuspendForHuman(wait_id, wait_kind, expires_at)` — never spinning the model loop, never burning turns, and never releasing the Lane with unpaired `tool_calls`.
- **Single-wait barrier**: both `ask_user` and `browser` execute sequentially (`read_only=False`), so at most one `WaitingForHuman` state can be active per Operation.

### 2. Unified Resume Protocol and Durable Tool-Result Settlement

Resuming a paused Operation flows through one authenticated, idempotent control endpoint (`POST /web/api/answer/{run_id}/human-response`, keyed by `wait_id` with owner + CAS fencing):

- **`ask_user` resume**: writes the owner's structured selection or free-text reply as the paired `ToolResultEntry` for `call_id`, transitions atomically from `WaitingForHuman` back to `ToolBatchReady` / `ReadyForProvider`, and wakes the Run via PostgreSQL `NOTIFY`. Prompt prefixes and provider thinking/cache state remain untouched ([ADR 0015](0015-prompt-prefix-stability-and-cache-anchored-accounting.md)).
- **`browser_takeover` resume**: when the owner clicks "Hand back to the agent" (or releases the takeover seat), the runtime captures the current active page observation (tracking popups/new tabs) as the paired `ToolResultEntry` and resumes the Operation seamlessly.
- **Cancellation & timeout**: cancelling a waiting Run enters the existing `Cancelling` path, settling the open `call_id` as `interrupted` cleanly. Exceeding `expires_at` settles the `call_id` with a deterministic timeout `ToolResultEntry` (or transitions `browser_takeover` to an explicit hand-back timeout) and emits a single owner Notice ([ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)).

### 3. Resource, Admission, and Authority Boundaries

- **Worker slot release vs. browser lease**:
  - `ask_user` releases the in-process worker slot immediately (same yield pattern as deferred Runs in [ADR 0007](0007-unified-durable-runs-and-execution-lanes.md) §1), allowing long human think time (default TTL up to 24 hours) with zero worker or DB-pool consumption.
  - `browser_takeover` keeps the leased headed browser member alive under bounded takeover activity heartbeats (default idle TTL 15 minutes) so the session cannot disappear mid-login; once the owner hands back, normal execution resumes on that live page.
- **Person-started Parent Runs only**: `ask_user` is admitted **only** when `door.person_started` is true and `not shape.child` ([ADR 0019](0019-turn-accurate-forking-and-the-carry-point.md)). Unattended Schedule Fires and Child Sessions never receive `ask_user` (Children continue using `child_guidance` toward their Parent), preventing deadlocked background runs.
- **Owner Notice**: entering `WaitingForHuman` emits a single owner Notice (and Web Push when enabled) so an owner who switched tabs is notified immediately, and resolves the Notice when the wait settles.

### 4. Non-Goals

- **No per-write confirmation modals**: mutating Personal MCP risk is controlled by per-Connection `read_only` mode rather than interrupting every tool call with approval prompts.
- **No automated CAPTCHA solving**: `browser_takeover` lets the human resolve human checks directly when present; the Agent itself still refuses to bypass or outsource CAPTCHAs ([ADR 0032](0032-the-agent-browser.md) §2).
- **No external chat/email delivery**: waiting prompts surface in the Web UI and existing owner Notices/Web Push only ([ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)).

## Consequences & Boundaries

- **Single durable abstraction**: crash recovery, SSE reconnection, multi-tab state sync, owner notices, and unpaired `tool_call` invariants are solved once for both `ask_user` and `browser_takeover`.
- **Phased rollout**: until `WaitingForHuman` lands in PostgreSQL operational state, Live Browser takeover uses bounded in-tool waiting (preventing browser teardown during human takeover) while keeping the wire/tool surface compatible with promoting takeover into `WaitingForHuman`.
- **Residual limit**: while a `browser_takeover` wait holds a headed browser member, that member stays bound to the Run's process (which must be an API writer, never `dlightrag-mcp`) and counts against the headed pool until hand-back or idle expiry.
