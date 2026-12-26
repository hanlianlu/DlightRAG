# ADR 0015 — Prompt-Prefix Stability, Context Accounting, Compaction, and Preserved Thinking

**Domain**: Agent Harness, Context & Tools

## Status

Accepted and implemented. Every model request strictly extends the prior turn's byte-stable prefix, Claude 5+ preserved-thinking prefix integrity is enforced across all prefix mutations, context accounting anchors on provider-billed tokens with a one-third per-result reserve, and Compaction Summaries plus `notes/` Session Notes maintain one continuation narrative.

## Context

Prefix caching needs byte-identical leading requests across a Run's turns and across the follow-up Runs of a
Session. A clock in the system prompt, a re-rendered evidence pack after the transcript, per-Run metadata
placed ahead of history or after `tool_result`, and Claude 5+ cryptographic binding of replayed thinking to
the prefix each broke that. Character-based estimators also undercount real transcripts, flat reserves starve
small windows, and long Runs need durable handles without a second narrative that could contradict the
transcript.

## Decision

### 1. Append-Only Request Topology and Anchored `<run_context>`

`ContextAssembler` (`application/answer/context.py`) and `ContextProjector` (`engine/agent/context.py`) enforce one prefix-stable authority order:

1. **`system`**: Fixed identity, loop/module guidance, and (for Child Sessions) stable `child_instructions`. Contains **no clock** and no per-turn prose. Tool usage guidance lives inside each tool's pinned description (`AgentToolPlan.definition_json`).
2. **`reference`**: Session-static Skill catalog, Module external instructions and the list of tools a Run loads when wanted ([ADR 0137](0137-seldom-used-tools-are-listed-by-name-and-loaded-when-wanted.md)), placed ahead of the transcript in a dedicated user-role message so every turn and follow-up Run reuses them from cache.
3. **`conversation`**: Stateless caller `history` and `episodic_summary`, injected only until the Session holds turns of its own.
4. **`working`**: The append-only Session transcript, ending cleanly on `role: "tool"` during tool loops.
5. **`visual`**: The volatile run-local evidence image lane, trailing **only when non-empty** and bounded by the Run's image budget.

- **Anchored per-Run `<run_context>`**: the Session-notes listing, resource manifest, Run-start memory recall,
  the Run's fixed start clock (in the request's `timezone` and UTC), explicit Skill directives and attached
  images are folded into this Run's own user message and persisted with it, so later Runs replay it
  byte-for-byte while the message a reader sees stays clean. Skill-scoped memory unlocked mid-Run is appended
  inside `load_skill`'s result ([ADR 0045](0045-profile-memory-is-maintained-per-session-and-owned-across-them.md)).
  A question covered by compaction is restated right after the summary.
- **A tool load extends the prefix**: a load ([ADR 0137](0137-seldom-used-tools-are-listed-by-name-and-loaded-when-wanted.md)) is appended to the transcript with the
  definitions it asked for beside its result, so the tool array and everything before it stay as they were.
  Compaction puts the covered loads back right after the summary.
- **Deterministic replay, frozen evidence**: tool arguments are serialized with sorted keys, so memory and
  PostgreSQL reloads match; admitted evidence text is frozen once into the admitting tool's result (oversized
  passages become re-readable handles), Child evidence merges as handles only, and there is no per-request
  evidence pack.

### 2. Claude 5+ Preserved Thinking Prefix Integrity

Claude 5+ binds replayed thinking to the exact system prompt, tools and prefix it was produced under, so the
harness strips invalidated thinking at every point where it rewrites the prefix: a turn committed over a
volatile suffix, tool elision and compaction, answered delivery-warning pairs and superseded questions, a
follow-up after a Run with inline images, and Child Sessions with inherited history. Only Claude 5+ (direct,
cloud and OpenRouter) is affected (`engine/ai/replay.py`); other models' replay state is left alone.

Official Anthropic requests that replay thinking also send `block_binding` drop-on-mismatch with the
`thinking-binding-controls-2026-08-01` beta as a server-side safety net. Other routes recover at the model
boundary: a Claude 5+ call refused (HTTP 400) for a mismatched or invalid thinking block is retried once
without replayed thinking, and the Session then never sends the refused history again.

### 3. Provider-Scoped Prompt Caching: Anthropic, OpenAI, and OpenRouter

- **Automatic prefix caching** (DeepSeek, Gemini Interactions, gateways): no cache markers; byte-stable
  prefixes are enough, and DeepSeek tool turns keep full `reasoning_content`.
- **Official OpenAI**: a deterministic `prompt_cache_key` per Session, Lane and role, and 24h retention on
  eligible generations (retried once without it if refused).
- **OpenRouter**: the affinity key becomes `session_id` for sticky routing; explicit-cache families also get
  `cache_control` marks.
- **Native Anthropic**: up to four breakpoints in prefix order (last tool definition, system, the last block
  before the last assistant turn, the last stable block). The two transcript breakpoints keep hits past
  Anthropic's 20-block lookback; verified 1-hour-capable endpoints get `ttl: "1h"`, others the 5-minute default.

### 4. Wire-Accurate Estimation, Proportional Provider Anchoring, and One-Third Reserve

- **Estimate what is sent**: replay envelopes are unwrapped, duplicated content is not double-counted,
  readable reasoning is counted and opaque ciphertext is not.
- **Proportional anchor**: the ratio of billed prompt tokens to the last estimate (clamped to 0.5-2.0, from
  requests without pixels) corrects the next estimate both ways.
- **Per-tool-result reserve and ceiling** (`CONTEXT_POLICY_REVISION =
  "agent-v7-reserve-capped-at-a-third"`):

| Hard Input Limit | Reserve and `tool_result_ceiling` | History Trigger Retained |
|---|---|---|
| >= 180,000 tokens | 60,000 (configured cap) | `hard_input_limit - 60,000` |
| < 180,000 tokens | `hard_input_limit // 3` | At least two thirds of `hard_input_limit` |

The ceiling is per tool, never divided across a batch, so a batch can never create an uncompactable turn.
Trimmed results are marked `observed_truncated`, pages are uniform (2,000 lines or 50 KiB), and large Skill
scripts execute in place ([ADR 0046](0046-a-skills-documents-are-its-authors-to-publish.md),
[ADR 0057](0057-a-skill-names-what-a-run-must-read.md)). The Run trace records cache reads and writes, and a
turn is `cold` only when a reusable prefix of at least 8,192 tokens missed by more than half within its TTL.

### 5. One Continuation Narrative: Compaction Summary and Session Notes

The typed `CompactionSummary` (a strict nine-field schema) plus the verbatim retained tail is the only account
of what happened.

- **Session Notes** (`notes/`): mutable, non-Evidence files whose paths the summary names (at most 8, ahead of
  the plan so evidence cannot crowd them out); when to write them is said once in the prompt, not per turn.
- **Durable handles** (at most 40): re-readable identities with reserved shares, committed spills first (20),
  then Published Artifacts ([ADR 0016](0016-one-run-resource-read-surface.md)), then evidence handles.

Behaviour is in [Prefix Cache](../retrieval-answer.md#prefix-cache) and
[Compaction](../retrieval-answer.md#compaction).

## Consequences & Boundaries

- **Cost and correctness**: tool turns strictly append to the previous prefix, keeping `[user] -> [assistant] ->
  [tool]` topology and avoiding Claude 5+ thinking-signature errors.
- **Accepted limits and stop conditions**: compaction is the one deliberate prefix invalidation; covered
  evidence stays reachable by handle. Revisit this decision if providers stop matching append-only prefixes,
  batches routinely pass the trigger, follow-up first turns go cold on an unchanged prefix, or Session Notes
  turn into deliverables or per-turn logs.
