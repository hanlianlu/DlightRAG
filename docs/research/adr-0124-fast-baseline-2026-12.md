# ADR 0124 step 0b: the Fast Answer latency baseline (2026-12-04)

> The path this record measured, the Fast Answer, has been removed; it stays as a dated record of what that path cost.

What a Fast Answer costs today, measured before [ADR 0124](../adr/0124-the-agent-is-the-core-one-kernel-runs-every-answer-capabilities-join-a-run-as-modules-and-evidence-is-typed-and-source-neutral.md)
moves Fast onto the agent kernel. Step 3 of that ADR re-runs the same measurement and is held against these numbers.

## How it was measured

- A one-off script, not kept now that both measurements are made, run in-process inside the local `dlightrag-api` container (Application facade, no REST credentials), owner `adr0124-baseline`, a dedicated Workspace deleted afterwards (`workspace_gone: true`).
- Running image built from `aa41b059` (package 0.5.0); run at 2026-12-04T02:56:41+00:00.
- Corpus: `architecture.md`, `retrieval-answer.md`, `run-runtime.md`, `security.md` from `docs/`, 205,262 bytes, 43 chunks, ingested in 96.3 s by LightRAG's in-process legacy parser. File hashes (sha256, first 16): `architecture.md` 0c92b17bcdc69a7f, `retrieval-answer.md` f19e60e32ec2f557, `run-runtime.md` 05a2af80fe98ba59, `security.md` 74a5d31d2b5b9d9f. Both runs used this text.
- 20 fixed queries (10 short factual, 10 multi-part), run one after another with mode `fast`. Model calls are read off the telemetry seam, attributed to the Run whose span encloses them.
- Models as deployed: embedding `voyage-multimodal-3.5`; llm `deepseek-flash` (reasoning off); rerank `rerank-3-lite`.

## Results

20 of 20 succeeded. Seconds:

| | p50 | p90 | min | max |
|---|---|---|---|---|
| wall (accepted to terminal) | 8.44 | 9.791 | 6.417 | 10.292 |
| first token a subscriber sees | 6.868 | 8.494 | 4.791 | 8.831 |
| model's first chunk | 6.621 | 8.224 | 4.538 | 8.575 |
| queued | 0.007 | 0.01 | 0.004 | 0.017 |

The subscriber's first token trails the model's first chunk by up to 0.25 s because the Run coordinator commits tokens in 0.25 s batches. Without the first (cold) Run, wall p50 is 8.351 s and first-token p50 6.773 s.

Every Run made exactly 6 model calls: the retrieval planner, a LightRAG keyword call, two query embeddings (one outside any retrieval span), a rerank, and the answer generation. LLM tokens per Run: input p50 30,203 (p90 31,012), output p50 446 (p90 888), cache-read input p50 2,816.

## Per Run

| # | kind | wall | first token | plan | retrieve | rerank | generate | LLM in / out |
|---|---|---|---|---|---|---|---|---|
| 1 | short | 9.043 | 8.831 | 1.27 | 5.72 | 0.645 | 8.598 | 30,129 / 121 |
| 2 | short | 8.732 | 8.134 | 1.146 | 5.231 | 0.719 | 8.413 | 32,052 / 295 |
| 3 | short | 9.788 | 8.406 | 0.806 | 6.107 | 0.848 | 9.469 | 30,365 / 485 |
| 4 | short | 9.82 | 8.817 | 0.736 | 6.612 | 1.356 | 9.492 | 29,986 / 215 |
| 5 | short | 8.351 | 7.352 | 0.594 | 5.245 | 0.738 | 8.004 | 30,025 / 407 |
| 6 | short | 7.011 | 6.963 | 0.997 | 4.152 | 0.559 | 6.618 | 30,194 / 123 |
| 7 | short | 7.998 | 7.077 | 0.797 | 4.359 | 0.69 | 7.698 | 30,189 / 384 |
| 8 | short | 8.529 | 8.458 | 0.733 | 4.995 | 0.451 | 7.181 | 29,764 / 109 |
| 9 | short | 6.461 | 6.332 | 0.592 | 3.985 | 0.698 | 6.129 | 30,150 / 179 |
| 10 | short | 6.97 | 6.59 | 1.054 | 3.932 | 0.635 | 6.621 | 30,638 / 205 |
| 11 | multi | 7.887 | 5.799 | 1.053 | 3.214 | 0.672 | 7.51 | 29,668 / 589 |
| 12 | multi | 10.292 | 5.849 | 1.336 | 3.0 | 0.649 | 9.976 | 30,608 / 1362 |
| 13 | multi | 9.348 | 7.155 | 1.206 | 3.789 | 1.007 | 8.886 | 30,958 / 694 |
| 14 | multi | 9.249 | 6.773 | 0.843 | 3.966 | 0.648 | 8.816 | 30,881 / 885 |
| 15 | multi | 7.339 | 6.507 | 1.092 | 3.651 | 0.729 | 6.86 | 30,813 / 308 |
| 16 | multi | 8.915 | 5.965 | 1.033 | 3.175 | 0.558 | 8.582 | 29,362 / 916 |
| 17 | multi | 9.277 | 6.983 | 1.142 | 3.634 | 0.516 | 8.924 | 29,741 / 622 |
| 18 | multi | 7.425 | 5.371 | 0.91 | 2.923 | 0.746 | 7.128 | 30,213 / 677 |
| 19 | multi | 6.417 | 4.791 | 0.716 | 2.442 | 0.856 | 6.082 | 31,503 / 567 |
| 20 | multi | 7.359 | 4.899 | 1.068 | 2.236 | 0.759 | 7.007 | 30,592 / 730 |

Stage seconds nest: `retrieve-context` includes planning and reranking, and `generate-answer` encloses retrieval and runs to the last token, so generation alone is `generate` minus `retrieve`.

## What a comparison must hold

Step 3 adds no model call (still six per Run), and its wall and first-token p50 and p90 stay within the spread above on the same corpus and models; the difference is reported either way.

## Step 3 re-run (2026-12-05)

The same script, corpus (the four files taken from `aa41b059`, hashes as above), queries and models, on the local stack built from `879bd7d4`, where Fast runs as an Agent Operation. 20 of 20 succeeded and the Workspace was deleted afterwards.

| | p50 | p90 | min | max | baseline p50 / p90 |
|---|---|---|---|---|---|
| wall (accepted to terminal) | 4.54 | 6.66 | 3.793 | 6.837 | 8.44 / 9.791 |
| first token a subscriber sees | 3.755 | 4.525 | 3.395 | 5.29 | 6.868 / 8.494 |
| model's first chunk | 3.498 | 4.263 | 3.141 | 5.029 | 6.621 / 8.224 |

Every Run again made exactly 6 model calls, one per role as before. LLM tokens per Run: input p50 30,620 (baseline 30,203), output p50 412 (446), cache-read input p50 2,816 (2,816).

The step held: no added model call, and wall and first token are inside the baseline's spread. They are well below it, but the drop is not the refactor's. The stages that wait on providers fell the most: `retrieve-context` p50 1.62 s against about 3.9 s, and generation alone, `generate-answer` minus `retrieve-context`, about 2.7 s against about 4.2 s. The provider calls themselves were faster on this day. A comparison that wants the code's own cost needs both versions measured back to back.

Rows a Fast Run now writes, across the 20 Runs: one `dlightrag_answer_evidence` row, about 216 KB of content (the packed ledger and its retrieval and pack traces, inline image data included), two Session entries (the question and the answer), and four Session registers. The Evidence row stays with the Run and is slimmed by the existing evidence compaction once it ages. Before step 3, a Fast Run wrote its result into the stages table, which step 3 drops.
