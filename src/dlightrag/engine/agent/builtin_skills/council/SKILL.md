---
name: council
description: Use when the user wants a judgment or go/no-go call on something with real stakes — pricing, a deal, compliance, contract terms, strategy — where the evidence is two-sided or sources disagree, or wants an independent review, second opinion or red-team critique. Skip lookups, summaries and simple factual questions.
---

# Council

A recipe, not a runtime: it grants no tools or permissions. You run it with ordinary children.

1. Tell the user in a sentence why independent scrutiny helps, then call `spawn_agent` with children whose objectives are independent and concrete, each able to change the answer, for example the strongest case for, the strongest case against, and a check of the key evidence. Keep working on your own meanwhile.
2. Once your own parallel work is done, end your turn so the Run wakes you automatically with every settled child's result (or call `wait_subagent` if you need to block on one child mid-turn). One failed child does not stop the others; decide whether to replace it.
3. If a material dispute remains that child evidence could settle, send one focused challenge with `message_subagent` to the same children. Skip this when nothing material is disputed.
4. Write the answer from what the children found: your recommendation, which claims you accepted or rejected and why, and the dissent that remains. Cancel children you no longer need.

The user's veto, cancellation or narrowed scope ends the recipe at once. Children cannot spawn further children.

| Path | Read it when |
|---|---|
| `references/routing-cases.md` | Only before changing the `description` above — it is the test set for that line, and a change to it ships only with a re-run |
