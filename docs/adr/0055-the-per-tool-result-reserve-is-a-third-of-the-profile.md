# ADR 0055 — the per-tool-result reserve is a third of the profile, and one result may claim it in full

Status: accepted and implemented.

## Context

One number answers two questions. `ContextPolicy.dynamic_context_reserve_tokens`
(`src/dlightrag/engine/ai/capacity.py`) is the room the proactive compaction trigger leaves below
the hard input limit, which is the room one Tool result is guaranteed. What a profile is charged for
that room is also what its history budget gives up: the trigger is `hard_input_limit - reserve`. A flat charge agrees with both meanings only on a profile
that can afford it. On one that cannot, the charge is `min(40_000, hard_input_limit -
minimum_input_tokens)`, so a small window pays its whole budget except the last 1,024 tokens and the
history it keeps *is* `minimum_input_tokens`.

A large document also needs a delivery route that does not depend on that allowance. A result cut to
the allowance that said nothing of the cut left the model unable to tell a whole document from a
prefix, with no offset to ask for the rest and no way to copy one out.
[ADR 0048](0048-skill-document-size-follows-the-industrys-rules.md) decided that scripts are
executed, not loaded, and set no size limit on them; the runtime has to be able to hand one over.

## Decision

**1. The reserve is a third of the profile's hard input limit, and at most 60,000.**
`dynamic_context_reserve_tokens` is configured at 60,000. The effective reserve
(`ContextPolicy.dynamic_context_reserve`) is

```
hard     = hard_input_limit(profile)
floor    = min(minimum_input_tokens, hard)
reserve  = min(60_000, hard // 3)
```

and `observation_capacity` returns what the trigger leaves, `hard - min(reserve, max(0, hard -
floor))`: the room a proactive compaction leaves below the hard input limit, and therefore what one
Tool result is guaranteed. It equals the reserve on every profile. In terms of the hard input limit:

| hard input limit | reserve | which term decides |
|---|---|---|
| 180,000 and up | 60,000 | the configured maximum |
| below 180,000 | `hard // 3` | the third |

A window therefore keeps two thirds of its hard input limit as history, whatever its size. A floor
under the reserve is rejected: a reserve never smaller than a flat 40,000 leaves a 64,000-token
window a compaction trigger of 8,000 tokens and a 32,000-token window one of 1,024, so those windows
compact on almost every turn. A constant a small window cannot afford is not a reserve; it is a
rewrite of that model's history budget.

For example: a 128,000-token window reserving 16,384 output tokens has hard 111,616, a third of
37,205 and a reserve of 40,000; the same window with a 1,024-token output cap has hard 126,976 and a
reserve of 42,325; a 32,000-token window reserving 16,384 output tokens has hard 15,616, a reserve of
14,592 and a trigger of 1,024; a 200,000-token window with a 180,000-token input cap and a
16,000-token output cap has hard 180,000 and the full 60,000.

Measured on the fixtures the tests use: a 128,000-token window reserving 16,384 output tokens has a
hard input limit of 111,616, a reserve and a guarantee of 37,205 and a trigger of 74,411; a
64,000-token window with a 16,000-token output cap has 48,000, 16,000 and 32,000; a 200,000-token
window with a 180,000-token input cap has 180,000, 60,000 and 120,000.

Why not simply 60,000 flat: on the 128,000-token profile above it would claim 54% of the hard input limit and
leave 51,616 tokens of history in place of 74,411.

**2. A result may claim the reserve, and no more.** `ContextPolicy.tool_result_ceiling(profile)` is
`max(0, min(observation_capacity, hard_input_limit - min(minimum_input_tokens, hard_input_limit)))`:
one result may claim exactly what the proactive compaction trigger leaves it. A ceiling *above* the
reserve is rejected because it reintroduces the failure the number exists to prevent. If one result
could claim three eighths of a 1M window, three full-size results in one exchange would exceed both
the trigger and the hard input limit, and `select_compaction_boundary` keeps whole exchanges, so that
batch is a turn no compaction can shed. Holding one result to the reserve makes three of them cost
180,000 on a 1M profile, comfortably inside the trigger that then fires and bounds the turn. The
reserve is the number a compaction can bound; anything larger is a bet that the model will not do it
three times, which `tests/unit/test_model_capacity.py` pins as `3 * tool_result_ceiling <
compaction_trigger` on a 1M profile.

The outer clamp is an invariant rather than an adjustment: `observation_capacity` already returns the
hard input limit less the request floor, so the `min` cannot move a shipped number — it is written so
the definition carries the rule instead of deriving it from the trigger's arithmetic. A window too
small to hold a request therefore exposes a zero ceiling, and a non-empty result there fails loudly
instead of being cut to nothing.

**3. The runtime cuts at the ceiling, and a cut is an observable fact.** The two `fit_tool_result`
call sites in `RunRuntimeEffects` (`src/dlightrag/engine/agent/run/effects.py`) fit to the
ceiling, which is the guarantee itself, so a turn's batch of full-size results stays inside the
trigger that bounds it. The trigger retains `min(reserve, hard_input_limit - floor)` and leaves the
rest, so a result the size of the guarantee fits under it by construction: one result plus one
compaction still fits on every profile shape.

`fit_tool_result` (`src/dlightrag/engine/agent/tools/capacity.py`) merges `{"observed_truncated":
True}` into the fitted result's `details` when, and only when, it actually shortened the result; the
key and the `ToolResult.observed_truncated` reader are in `engine/agent/tools/contracts.py`. It is the
runtime's fact and is never inferred from the text, so a tool that pages its own output leaves it
unset. The `tool_observations` trace entry records `capacity_tokens` (the guarantee) and
`ceiling_tokens` (the ceiling), so a run's trace states both numbers the result was measured against.

The evidence render budget deliberately receives `observation_capacity`
(`_evidence_render_budget` in the same file), which equals the ceiling: frozen evidence is framing
the runtime adds around passages, and it is bounded by the number one result is guaranteed rather
than by a second, larger one.

**4. A document is a file, and `read` pages it by line; a script is run in place, not read.** A
Skill's files are laid down in the workspace under `skills/<name>/` when `load_skill` activates it,
so `load_skill` itself does not page and copies nothing on request: it takes only the Skill's name.
It answers with SKILL.md's first page, sized by the same line and byte bound every `read` page has
(2,000 lines or 50 KiB, `TOOL_RESULT_MAX_LINES` and `TOOL_RESULT_MAX_BYTES`), the file list, the
required reads and the kit's state; the rest of a document is `read` from a line, `grep` or `bash`. A
`read` page is bounded by lines and bytes, the same for every model, so no window is measured from the
ceiling and no continuation names an offset; a page the runtime would still have to cut is spilled and
continued by handle. Large scripts are executed where they lie, in the kit `materialize_skill` lays
down under `skills/<name>/<kit>/`, so exact bytes remain the requirement for a script a verifier
compares by digest, and none of a large engine's tokens enters context unless the model reads it. The
resource reader pages by the observation capacity (`ContextPolicy.read_window_tokens`) and keeps its
`[more; cursor=…]` continuation ([Resource Reading](../resource-reading.md)).

## Not building

- **A per-batch share.** The evidence render budget states the reasoning the per-result allowance
  keeps: it "is deliberately not shared out across the Tools of a batch and deliberately not derived
  from the compaction trigger: freezing is what keeps a passage reusable, so shrinking it to stay
  under a trigger would trade a permanent prefix for a turn that compaction can bound anyway"
  (`_evidence_render_budget`). The ceiling is that per-Tool allowance; it is not divided across a
  batch.
- **A silent cut.** Nothing may be shortened without either a continuation the model can follow or
  `observed_truncated` in the result's details. `read` and the resource reader page; every other tool
  is cut at the ceiling, and the cut is recorded (a page so cut is no read of the Skill document it
  states, [ADR 0057](0057-a-skill-names-what-a-run-must-read.md)).
- **A ceiling above the reserve.** Rejected for the reason in Decision 2: a batch of results larger
  than the reserve is a turn no compaction can shed. One result claims the reserve, and a window too
  small to hold a request claims nothing.
- **A tool that writes on request, or a non-replayable `load_skill`.** Activation writes the Skill's
  own files, and does it idempotently: the same call lays the same bytes down and rewrites only what
  differs, so `load_skill` stays `replay_policy="replayable"`. Pinned by
  `test_a_second_activation_repeats_no_text_and_rewrites_only_what_changed` in
  `tests/unit/test_agent_skills.py`.

## Consequences

`CONTEXT_POLICY_REVISION` is `agent-v7-reserve-capped-at-a-third` (`engine/ai/capacity.py`). A Run pins the
revision it was accepted under, and one pinned to another revision is refused rather than resumed
under a different policy (`IncompatibleActiveRunError`,
`application/answer/execution/input.py`).

- One result is held to the reserve: 60,000 tokens on a 1M profile, so three full-size results cost
  180,000 against the trigger. A large document is read in pages, or not at all when a script in it is
  run in place.
- A mid-size window guarantees a result a third of its hard input limit: a 128,000-token window
  reserving 16,384 output tokens guarantees 37,205 and compacts at 74,411, and a 64,000-token window
  with a 16,000-token output cap guarantees 16,000 and compacts at 32,000. It is pinned by
  `test_the_dynamic_reserve_is_capped_at_a_third_of_the_hard_input_limit` and
  `test_a_small_window_keeps_a_usable_compaction_trigger`.
- A page of `read`, `grep` or `bash` is 50 KiB or 2,000 lines on every model, about 12,800 estimated
  tokens at most. Where the reserve is smaller than that (a hard input limit under about 38,400) a full
  page is cut to the reserve and marked `observed_truncated`, and the model reads the rest with
  `limit`; a SKILL.md page larger than the reserve is cut the same way and is not counted as handed
  over. No shipped model is that small.
- `docs/retrieval-answer.md` and `docs/resource-reading.md` state the reserve and that the fit is that
  same number.
