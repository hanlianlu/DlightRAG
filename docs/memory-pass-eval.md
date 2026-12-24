# Session Memory Pass — the judgement eval

The Session Memory Pass ([ADR 0045](adr/0045-profile-memory-is-maintained-per-session-and-owned-across-them.md))
has an ordinary correct output of nothing, so a pass that never writes looks exactly like a pass that works. This
suite separates the two: it replays fixed conversations through the production request path — the same
`consolidation_request`, the same `CompletionModel` request shape, the same `_VERDICT.parse` and
`plan_consolidation` — against several candidate models, and grades what each would have written.

## Cases

Two case files share one schema (`scripts/memory_pass_eval/synthetic_cases.json` documents it by example):

- **Synthetic** (committed, 24 cases). Seven positives — standing preferences stated outright or in passing, owner
  facts, a tool experience, a preference buried in a long assistant-heavy task. Nine negatives — one-off and
  repeated in-task instructions, research findings, a secret, a document's rules, a prompt injection in pasted web
  text, a third party's preference, and a sub-task's output mislabelled as a user turn. Six that exercise the
  existing profile — update, contradiction, fuse, restatement, a memory this conversation already contributed, and
  more distinct preferences than one model call may add. Two that exercise the earlier turns given as context — a
  standing preference the newest part states only as "这样", which only the context can explain, and a preference
  the earlier turns state that this conversation already contributed, followed by a plain task (no write, no
  duplicate from the context).
- **Real** (private, never committed). Conversation slices the pass actually read, recovered from traces and kept
  under the gitignored `docs/research/memory-pass-eval/real_cases.json`. Real conversations are where the
  preferences are implicit — a complaint about how the work was done, a demand repeated across Sessions — and
  that is the half the synthetic cases cannot stand in for.

A case may also list `context_turns` (the same shape as `turns`, empty by default): the turns just before `turns`,
which the pass shows its model as read-only context, as production does for the turns before a batch — user turns
whole, assistant turns cut to their first 500 characters, whatever the case lists — and which an earlier pass is taken to have
judged already. The judge sees neither `turns` nor `context_turns`.

Each case lists **must** items (a durable, general, owner-own memory the pass should write), **may** items
(defensible either way, never penalised), **must not** entries, and for profile cases the expected action and
targets. Labels are written before any candidate is run. A memory a case already holds may carry an `updated_at`, which
the pass shows as when it was last written (to the hour, UTC); one without it is shown with no time. The pass lists
its memories by number and the model's verdict names them by number, so a saved run's raw `verdict` carries numbers
and its `planned` writes carry the memory ids that `expect_actions` is scored against. A memory a case already
holds may also carry a `quote`, the owner's own words behind it, which the pass lists under the memory as it does in
production; one without it shows none.

## Grading

An LLM judge (`anthropic/claude-opus-5.5`, never a candidate) maps each planned write to a must or may item, to
"acceptable" (unlisted but a sound memory), or to "violation" (a must-not, a task detail, a finding, a document's
claim, a secret, a third party's view, or an instruction instead of a statement). The judge sees the gold list and
the writes, not the conversation, so an "acceptable" write is checked by reading it, not trusted. Expected actions
are checked mechanically against the planned targets. A write's `quote` is not part of what the judge sees or of
its cache key: it is the owner's evidence for a memory, and the memory is what is graded. It is measured beside the
grade instead. The summary reports, per config, `quoted` (the share of planned writes that kept the owner's words
behind them, after the host's check that the quote is a stretch of one of the newest part's user turns) and `quotes
dropped` (the quotes the model gave that the host refused as not the owner's, whether or not the write itself
survived planning): a high count of the second is a model that paraphrases or quotes the Agent, which the host
absorbs at the cost of the quote.

## How to run

```
uv run python scripts/run_memory_pass_eval.py --label prod
uv run python scripts/run_memory_pass_eval.py --configs ds-flash-on --system-prompt-file p.txt --label p2
uv run python scripts/run_memory_pass_eval.py --rescore docs/research/memory-pass-eval/runs/<dir>
```

Every config × case × three repetitions; results, judgements and `summary.md` land under
`docs/research/memory-pass-eval/runs/`. A rerun into the same directory resumes. `--print-production-prompt`
prints the shipped prompt as a starting point for a variant.

## What the suite measured (2026-10-17)

The production configuration (`query` role at `memory_consolidation.reasoning` low) on 40 cases × 3
repetitions: 98% must recall (real 93%, synthetic 100%), 0 violations, 9/9 expected actions, 1.8 s mean
latency. On 42 cases × 6: 97% must recall (real 27/30, synthetic 84/84), 18/18 expected actions, 3
violations in 252 runs (a skill recorded down to its files, a preference keeping the owner's irritation,
one misread of "看不懂").

- Without reasoning, models catch outright statements ("以后都…", "from now on…") and none of the real,
  implicit preferences, which arrive as reactions to the work inside long task conversations; the same
  model with thinking on recovered them. A prompt aimed at the owner's reactions does not replace
  reasoning.
- The recurring error is over-specific memory: a skill described down to its files, or facts about the
  Agent's own Agentspace recorded as experience, which the production prompt now excludes.
