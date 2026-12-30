# ADR 0045 — Profile Memory and Skill-Scoped Experiences

**Domain**: Skills, Delivery & Memory

## Status

Accepted and implemented. Owner-scoped Profile Memory, the asynchronous Session Memory Pass, atomic
record fusion, budgeted recall, and Skill-scoped `experience` records are live across `packages/memory`,
the runtime, and all transports.

## Context

Owner preferences, facts, and operational experiences learned by the answering model must persist across
conversations without relying solely on explicit tool calls, without accumulating redundant entries, and
without injecting narrow workflow lessons into unrelated Runs. Four constraints define the architecture:

- **Package boundary**: `packages/memory` (`dlightrag_memory`) owns storage, policy, recall, and pure
  consolidation contracts (`asyncpg`, `mcp`, `pydantic`) with zero LLM, scheduler, or background
  lifecycle dependencies.
- **Run isolation**: Memory maintenance must never block Run settlement or fail a Run, yet must handle
  model nondeterminism cleanly under exact idempotency keys and recover automatically after process
  restarts.
- **Experience cross-contamination**: Prose caveats ("only for Skill X") do not stop standing recall from
  injecting a narrow lesson into unrelated work, whereas making every experience relevance-only hides
  generally applicable lessons.
- **Prompt prefix stability**: the Run-start recall is frozen into the Run's own user turn
  ([ADR 0015](0015-prompt-prefix-stability-and-cache-anchored-accounting.md)), so memory a Skill unlocks
  mid-Run must append rather than rewrite, while acceptance reserves worst-case token capacity.

## Decision

### 1. Memory Model, Dual Writers, and Surface Contract

- **Schema and provenance**: `dlightrag_memory_records` stores owner-scoped records carrying `kind`
  (`preference`, `fact`, `experience`), `origin_kind` (including `answer_run` and `session_pass`),
  `last_change_id`, optional verbatim `quote`, and optional `scope`. `dlightrag_memory_operations`
  journals every mutation including `fuse`. DlightRAG keeps per-Session pass state in
  `dlightrag_session_memory_progress`. Provenance (`run_id`, `session_id`) supports Session-pass
  attribution and per-Run Memory Notices without narrowing owner recall.
- **Two separated writers**: The **Agent** writes through the Profile Memory Module
  (`agent_modules/profile_memory/`, `answer_run` provenance, per-Run `mutation_scope` cap of 10); the
  **Session Memory Pass** calls a dedicated model with no tools and applies structured verdicts
  (`session_pass` provenance). Child Sessions hold only `memory_lookup` and no mutation tools
  ([ADR 0019](0019-turn-accurate-forking-and-the-carry-point.md)).
- **One operation, one name**: Tool names use `memory_<method>` across Agent and MCP surfaces; `fuse` is
  withheld from the Agent so collapsing multiple records never occurs mid-answer:

| Package Method | Agent Tool | MCP Tool | REST Endpoint |
|---|---|---|---|
| `remember` | `memory_remember` | `memory_remember` | `POST /memory` |
| `forget` | `memory_forget` | `memory_forget` | `DELETE /memory/{memory_id}` |
| `undo` | `memory_undo` (by `memory_id` or exact `body`) | `memory_undo` (by `change_id`) | `POST /memory/changes/{change_id}/undo` |
| `fuse` | withheld | `memory_fuse` | `POST /memory/fuse` |
| `lookup` | `memory_lookup` | `memory_lookup` | none |
| `browse` / `clear` | none | none | `GET /memory`, `POST /memory/clear` |

- **Visibility without approval queues**: REST also serves `GET /memory/runs/{run_id}/changes` and
  `GET`/`PUT /memory/settings` (Web `/web/api/memory` mirrors all except `fuse`). Agent `memory_undo`
  resolves an active record via `last_change_id` (undoing an undo is refused). Background writes apply
  immediately and surface under the Answer's Memory Notice with Undo.

### 2. Asynchronous Session Memory Pass

- **Detached, bounded trigger**: a succeeded `answer` Run schedules a pass that never blocks or fails the
  Run, coalesced per Session and capped per process (`answer.agent.memory_consolidation`).
- **Leased, watermarked, two-phase batches**: one pass per Session runs cluster-wide under a fenced lease on
  its progress row. It reads only main-Session user and assistant text past the watermark (no tool results,
  Child Sessions, notifications, Session Notes or recall), shows a few earlier rounds as read-only context,
  and stores each batch's verdict as a plan before applying it with deterministic idempotency keys, so a
  crash resumes the plan instead of calling the model again.
- **Verdict bounds**: the model has no tools, never sees a memory id, adds at most `session_record_limit`
  records per call (updates and fuses are maintenance and do not count; owner totals stay unbounded), and a
  `quote` is kept only if it is a verbatim stretch of the owner's own words.
- **Profile consolidation**: after five records have been added (counted in the process), and once an owner
  has at least twelve active records, the pass also asks the model to fuse or update duplicates across the
  whole profile (up to 100 records); these writes carry `session_pass` provenance.
- **Owner switch and recovery**: capability is checked per batch and inside every write; turning memory back
  on restarts every Session from its latest entry, so text written while off is never read. A periodic sweep
  in each process reschedules Sessions whose watermark is behind, with backoff after failures; PostgreSQL is
  the queue.

The batch limits, context, sweep and backoff are in
[Retrieval and Answer](../retrieval-answer.md#session-memory-pass).

### 3. Atomic Fusion

- `Memory.fuse` atomically replaces 2–10 distinct active records
  (`MEMORY_FUSE_MIN_SOURCES`..`MEMORY_FUSE_MAX_SOURCES`) sharing one scope with a supplied body (1–500
  chars; `kind` required if source kinds differ). The store never invents text and returns `conflict`
  rather than executing a partial merge. Undoing a fuse restores its sources unless another active record
  now holds a restored body.

### 4. Budgeted Recall and Worst-Case Reserve

- **Shared character budget**: `recall_memory` and `memory_lookup` share `RECALL_CHAR_BUDGET = 8,000`
  across two sections (each rendered oldest-first and deduplicated by record ID):
  1. **Relevant** (filled first): exact + sparse BM25 + optional dense search across all kinds, capped at
     `RECALL_TOP_K = 10` and `RELEVANT_CHAR_BUDGET = 4,000`.
  2. **Standing** (remaining budget, always >=4,000 chars): newest `preference` and in-scope `experience`
     records from up to `STANDING_FETCH_LIMIT = 100`. Overflow appends `(N more standing memories are
     stored but not shown here.)` without evicting records.
- **Rendered accounting and reserve**: Each line displays kind, UTC hour (`updated_at` else
  `created_at`), optional scope (`(experience for <scope>, time)`), and optional `owner said: "…"` quote;
  budget counts full rendered overhead (`RECALL_LINE_OVERHEAD = 34`, `RECALL_QUOTE_OVERHEAD = 17`,
  `RECALL_SCOPE_OVERHEAD = 5`). Folded into the Run's `<run_context>` on its own request, as
  non-authoritative user context. Acceptance reserves the worst-case CJK block (`reserved_auto_recall_text`)
  whenever memory is enabled.

### 5. Skill-Scoped Experiences

- **Opaque Skill scope**: `MemoryRecord.scope` is a nullable token (1–64 chars `[A-Za-z0-9._:-]`) set
  exclusively by the Session Memory Pass on newly added `experience` records to name a loaded Skill.
  Agent tools, REST, and MCP take no scope.
- **Fail-narrow resolution (`resolved_scope`)**: The pass receives the Session's loaded Skills
  (`session_loaded_skills`), resolving scope strictly:

| Pass Write | Conversation Loaded Skills | Resulting Record Scope |
|---|---|---|
| `preference` or `fact` | any | none |
| `experience` | none | none |
| `experience` naming a listed Skill | includes that Skill | that Skill |
| `experience` answering `"*"` | one or more | none (general) |
| `experience` omitting or naming an unlisted Skill | one or more | most recently loaded Skill (narrow default) |

- **Lifecycle immutability and branch-scoped recall**: A record's scope persists unchanged through
  `supersedes_id` corrections, re-filing, `fuse` (all sources must share one scope), and `undo`. A scope
  is in effect for a Run once any Run on its Session branch (this Run, earlier attempts, prior branch
  Runs, or their Children) has loaded that Skill (`branch_loaded_skills` + live `DeliveryLedger`). Both
  recall sections filter to unscoped plus in-effect scopes before limits; when a Run loads a new Skill, its
  scoped records are appended inside that `load_skill` result, at no prompt-cache cost. `memory_lookup`,
  Settings, REST, and MCP inspect records across all scopes.

## Consequences & Boundaries

- **Operational guarantees**: Unprompted consolidation runs durably and idempotently without adding
  settlement latency; crowded-out preferences/experiences stay reachable through relevance search;
  Skill-specific experiences activate automatically after `load_skill` (and across branch follow-ups)
  without leaking into unrelated Runs.
- **Trade-offs and limits**: Deleting a conversation keeps owner-scoped memories derived from it (owner
  erasure removes records, journal, and progress rows); Settings does not expose a scope editor
  (re-scoping requires forgetting and restating); renaming or removing a Skill leaves its scoped
  experiences inactive until forgotten; a single multi-purpose conversation accumulates all Skills it
  ever loaded.
- **Non-goals**: Owner-wide hard eviction ceilings, pre-write owner approval queues, stored
  confidence/salience scores, and LLM dependencies inside `packages/memory`.
