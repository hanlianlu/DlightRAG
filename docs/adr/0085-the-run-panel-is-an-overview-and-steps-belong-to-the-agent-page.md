# ADR 0085 — the Inspector's Run panel is an overview, and steps belong to the agent page

**Status**: Accepted and implemented. The Inspector reads a Run at two grains and operates nothing; the
Run grain is an overview, and the only page of steps is the agent page.

**Summary / 摘要**

The Inspector is the product's only trace surface, and it reads a Run at two grains. The **Run panel** is
a dossier of what only a *Run* can state: what the Run delivered, who did what, what went wrong, where
the decisions were. The **agent page** is one agent's readable record: its transcript at message grain,
its brief, its evidence and attachments, and the words that matched a search. The Run panel never
renders one row per step, because the agent page already lists the same stored entries and a wide dock
that listed them in both columns showed the same work twice. Search across every agent is the one step
list the Run panel keeps. The Inspector reads and never commands: steering, continuing, cancelling and
answering a child belong to the conversation. The Run grain is served from a derived, versioned,
process-local index of the Run, so a read costs the page or the overview it states and never a rebuild
of the whole Run.

Inspector 以两个粒度读取一个 Run，且不做任何操作。**Run 面板**是一份案卷，只陈述 Run 才能陈述的事：交付了什么、
谁做了什么、哪里出了问题、决策点在哪。**Agent 页**是单个 agent 的可读记录：消息粒度的 transcript、brief、
证据与附件，以及搜索命中的文字。Run 面板从不逐步骤列行——agent 页已经列出同样的存档条目，宽屏两栏都列会把同一份
工作展示两遍；跨所有 agent 的搜索是 Run 面板保留的唯一步骤列表。Inspector 只读不写：steer、continue、
cancel、回答子 agent 的提问都属于对话。Run 粒度由一份带版本的、进程内的派生索引提供，因此一次读取只付它所陈述
的那一页或那份概览的代价，不会重建整个 Run。

## Context

The Inspector is where a Run's children are watched ([ADR 0037](0037-a-runs-children-are-watched-in-the-inspector.md)).
The two surfaces differ in grain, scope, content, and operations, and neither is a copy of the other:

| | Run panel | Agent page |
| --- | --- | --- |
| Read | `GET /web/api/answer/{run_id}/overview`, `GET /web/api/answer/{run_id}/steps/search` | `GET /web/api/answer/{run_id}/transcript` (with `child`, `before`, `since`; and its search) |
| Grain | the whole Run: aggregates, structure, outcome | one message, readable body |
| Scope | every agent of the Run | one agent's Session lane, including earlier Runs of its conversation |
| Operations | none | none; a child's question is a state, not a box |
| Live | re-read with the roster, revalidated by ETag | `since` delta reads per agent, following the tail |

The product's readers are web consumers, not operators of the trace pipeline. What a consumer needs from
a Run surface is a different set of questions: did this Run deliver anything, is the deliverable
attested, which sources back it, who did the work, and is there anything I must look at. A step list
answers none of those; it makes the reader do the aggregation. The data for the Run-level answers is
held already: the roster carries per-agent status, objective, tokens, timings and result; the derived
step index holds every step's agent, instant, kind, tool duration and decision marks; the Run result
holds root, child and inclusive usage; the answer presentation holds the artifacts with their
per-artifact attestation record and the artifact outcome. The one Run-level fact a step list carried that
a per-agent page cannot — order and overlap across agents — has a compact form: a span per agent, not a
row per step.

A step list is also the most expensive thing to serve. Reading the whole Run's entries to cut one page
made page *k* as expensive as page one, and a live watch that re-read the head page repeatedly moved
megabytes for a Run that gained a few dozen steps. A Run grain that states aggregates needs none of the
paging, delta and on-demand step-detail machinery a list needs.

## Decision

**1. The Run panel is a Run overview, and it never renders one row per step (search excepted).** The
left column states, top to bottom:

- a one-line header: Run state, duration, agents, steps, tokens;
- a composition bar with a two-mode toggle — by step kind (default) and by agent — under a legend that
  names every segment (colour alone states nothing). Every part states its share on hover; in the agent
  mode a part is a control that selects that agent's page. The agent on show is marked current for
  assistive technology in the bar, the legend and the ledger, but no element wears a permanent
  highlight there: the switcher line and the page beside it already state which agent is on show, and a
  surface where one agent is always current must not dress that fact as a selection;
- a delivery card: Run state, sources, artifacts with their attestation record, artifact-outcome
  issues, and the token composition when the Run states one. It states only what exists (a text-only
  answer says so in one quiet line instead of two zeroes) and no count of "delivery checks": a delivery
  step is a pre-delivery note for the quality details, not a tally;
- an agent ledger, one row per agent: name or objective, state, duration, tokens, step and tool counts,
  and its span over the Run's clock with the decision instants marked (the span and a mark state their
  own detail on hover). A row is one control that opens that agent's page, and the row of the page
  already on show carries only the accessible current mark — no fill, no chevron. This is what keeps
  cross-agent order and overlap in a form that is not a second copy of the steps;
- a Run-quality line written for the Run's reader rather than its operator: a calm sentence says whether
  the Run recorded anything to flag, and the section head's trailing `dl-text-action--disclosure` folds
  the whole Run's mark counts and findings (failed, degraded, redirected, repeated, delivery notes) into
  a bounded, keyboard-focusable scroll region under it, so opening the detail never grows the dossier to
  the length of its list. Each finding still selects its agent and focuses that step in the agent page;
  the ledger carries no mark vocabulary, and a clean Run states that confidently rather than drawing an
  empty box.

The rule is stated so later work cannot reintroduce the duplication: **the Run panel renders aggregates,
structure, outcome facts and links; a row that is one step belongs to the agent page.**

**2. Search is the one step list the Run panel keeps.** Searching words across every agent is a Run-level
task; typing switches the panel to matching steps, paged, with a count and the words it read. Clearing
returns to the overview. The search rows are an index, not a reading surface: they carry a one-line
excerpt and select the agent whose page holds the step; they do not expand in place.

**3. The agent page is the only full step surface.** It keeps its transcript, reasoning, tool results,
brief, attachments and questions; a finding or a search result hands the reader to it, and the page
focuses the step the Run panel named. A step's own content is read there, through the same bounded,
masked reader projection as every other transcript read; no payload class crosses to a reader without
that gate ([ADR 0061](0061-a-protected-skills-text-is-masked-at-the-readers-edge.md)).

**4. The Inspector reads; it does not operate.** The agent page has no steer, continue, cancel or reply
composer, no reauthorize box, and none of the command-outcome states that existed to drive them
(`inspector-traces-readonly.browser.test.ts` asserts it for both layouts). An `ask_parent` question
reads as a status line (who it asks, when it expires), not as a box; the parent agent answers it, and
the owner who wants to steer continues in the conversation's own composer. A review surface that also
writes has a second command surface to keep correct (ids, idempotency keys, outcomes, authorization),
and the conversation is already the place a reader states what they want. The API's child control
routes (`POST /web/api/answer/{run_id}/children/{child_session_id}/control` and the REST twin) keep
their contract for clients that call them directly; the Web Inspector does not present them.

**5. The Run grain has its own two reads.**
- `GET /web/api/answer/{run_id}/overview` serves the Run's aggregates: step totals by kind, decision
  count and mark split, tool time, per-agent rollups, the bounded findings list with its uncapped total,
  and the Run result's usage triple. It applies the reader content gate to every text field at emission.
  It carries a strong `ETag` over the index version and the reader's view (`ReaderView.tag`), is
  `private, no-cache`, and answers `If-None-Match` with `304` and no body, so an unchanged Run costs a
  round trip and no payload, and a reader whose role changed is not told `304` over the page the other
  view was shown.
- `GET /web/api/answer/{run_id}/steps/search` serves the search mode: `q` is required (1 to 200
  characters), `before` pages older matches with a cursor the route stated (any other is a `422`), and
  `limit` is at most 200 (default 100). It excludes thinking steps, because a result names the
  actionable step and a thought is how a turn was reached; each row carries a one-line excerpt of at
  most 120 characters and the marks the whole Run gives that step, and the answer states the whole match
  count beside the page. A search answer is `private, no-store`.

There is no paged timeline of steps and no on-demand step-detail read: the agent page reads a step in
full, so a second path to a step would be legacy rather than a contract.

**6. Both reads are cut from one derived index, keyed by a Run version.** The Answer observation service
(`application/answer/service/observation.py`) keeps, per `(owner, run)`, the merged step index (`TimelineIndex`: agent identities, steps, and the whole Run's
decision marks) under the version token it was built from (`RunTimelineToken`). The token is the Run's
`durable_progress_version` (bumped once per durable entry transaction, never by a token or reasoning
batch), its lifecycle `status`, the child-roster fingerprint (each Child's id and objective, in roster
order), and each Session's highest stored sequence, which catches a recovery write that appends without
moving the progress version. A read compares the token the store states now with the index's; a mismatch
is a rebuild, never a stale answer. `updated_at` or the progress version alone were rejected as the key:
the Run's lease heartbeat renews `updated_at` on every beat, and the progress version does not move when
a Child joins the roster. The cache (`TimelineIndexCache`) is a process-local LRU of eight Runs and it is
disposable: losing it costs one rebuild, never correctness, and it creates no durable second truth
([ADR 0069](0069-the-web-reads-run-activity-from-the-runs-it-keeps.md)). Because the index is process-local,
each worker of a deployment with several keeps its own copy; nothing in the wire contract depends on a
shared cache.

**7. A read scoped to one Run uses the Run's entry index, not the conversation's ancestry.** A transcript
read states its scope (`TranscriptScope`): `run` reads the messages the named Run wrote through the
`(owner_id, run_id, sequence)` index and never walks the conversation's parent-entry ancestry; `lane`
reads the Session's whole lane across its Runs, which is what a conversation projects, and only that
read pays for the history before the Run. A short Run's cost does not scale with how long its
conversation is.

**8. Missing facts are stated as missing.** The overview never invents a verdict: usage absent is `null`
and is not drawn as zero; a Run that has not settled says so instead of showing an empty delivery, and a
payload with no attestation record draws no verdict. No dollar cost is shown: the repository holds no
price table, and only a provider-reported charge or a web-search cost exists.

**9. Panel defaults are proportions of their split,** not fixed tokens
([ADR 0068](0068-panel-widths-open-at-a-share-of-their-split.md)); the two-column dock reaches its
two-column width before it can be read as two columns.

## Considered options

- **Keep the step list and add the dossier above it.** Rejected: the list is the duplication; a panel
  that keeps it keeps the payload, the paging, the delta read and the "where do I look" work the reader
  should not have to do.
- **Merge both grains into one surface that carries message bodies.** Rejected: the Run panel's step is
  one line and the transcript's is a message, so one surface must either ship whole message bodies with
  every page (the index is lost) or reduce the agent page's readable content to a step line (the
  reading surface is lost). The Inspector is the only trace surface, so the cost of getting it wrong is
  a reviewer with no place to read.
- **Delete the cross-agent order outright.** Rejected: the merge is the one fact a per-agent page
  cannot state. The ledger's spans and marked instants carry it as a picture instead of a list.
- **Put the steps only in the agent page and drop search too.** Rejected: "find these words across every
  agent" is a Run-level read real readers use; without it a reader searches by opening agents.
- **Expand a step in place in the Run panel, or keep an on-demand step-detail read for the search
  rows.** Rejected: a result row should take the reader to where the step happened, not grow a second
  reading surface in the Run panel.
- **Make the Run panel a monitor or dashboard** (cost, latency, percentiles, phase timeline, agent DAG).
  Rejected: a single Run is one sample, most of it is fleet or operator content, and the parts worth
  having (phase history, per-call model latency, dollar cost) need reads or a price table that do not
  exist. The overview is the surface those modules can join later.
- **Serve the overview from the client's loaded pages.** Rejected: the client holds one page of steps,
  so any number computed there would describe the pages loaded, not the Run; the derived index is the
  only whole-Run read.
- **Keep the child controls in the Inspector.** Rejected: steering is a conversation act, and the
  Inspector should not grow a second composer with its own idempotency, reauthorization and outcome
  vocabulary. The controls are removed rather than moved.
- **Make the derived index durable** (a cache-aside table keyed by `(run_id, version)`, or a projection
  written on entry append). Rejected: it adds a migration, retention, and a second durable record of
  facts the canonical tables own ([ADR 0069](0069-the-web-reads-run-activity-from-the-runs-it-keeps.md)),
  and a write-path projection would touch the Run's lease and fencing hot path
  ([ADR 0007](0007-unified-durable-runs-and-execution-lanes.md)). Revisit when reads run in more than one
  process or Runs reach thousands of steps, where a per-process rebuild becomes the remaining cost.
- **Cache the rendered JSON instead of the merged index.** Rejected: the overview, the search and the
  agent roster read the same merge, and the marks and totals must be the Run's whatever page is asked
  for; the merge is the common input, so that is what is kept.
- **Push steps over the durable event stream instead of a versioned GET.** Rejected: the durable event
  payload does not carry the step's agent identity or kind, so the client would have to re-derive merge
  order, marks, excerpts and totals, duplicating server rules and the reader content gate on the
  reader's side.

## Consequences

- The wide dock reads as a dossier beside a record instead of two step lists: the Run's delivery and
  trust facts, its agents and its decisions first; the selected agent's steps where they belong.
- The Run panel's facts are server-derived; no Run-level number is computed from a page the client
  happens to hold. The first read after a Run changes rebuilds the index once; every read of the same
  version is a lookup.
- Live following re-reads the overview with the roster (one coalesced read, revalidated by ETag) instead
  of appending step deltas.
- Search results exclude thinking steps; a thought is read in the agent page.
- The feedback loop a step list made cheap — scan a Run's steps to find a failure — is replaced by the
  Run-quality line and its folded findings, which name what the Run's own marks state; a failure the
  marks cannot see is read where it happened, in the agent page. The line is the default view because
  the panel's reader is the Run's consumer, not its operator.
- Masking stays a display action ([ADR 0061](0061-a-protected-skills-text-is-masked-at-the-readers-edge.md)):
  the index holds derived structure, not a durable masked copy.
- `docs/interfaces.md` states the two reads of the Run grain and the transcript read of the agent grain.
