# A Child Session inherits its parent's capability, not its authority

`spawn_agent` admits a Child Session that shares its parent Run's working copy. Its
tool set is pinned per child, and it defaults to the parent's composed set minus the
tools that spend the Run's authority. The default matches what a child actually
does (compute, fetch, build), and the line it may never cross is stated here.

## Status

Accepted and implemented. It refines the Child Session contract in
[domain language](../domain-language.md#current-execution-and-agentspace-concepts)
and complements [ADR 0024](0024-the-agent-sees-only-its-workspace.md): a child's
processes are confined by the same policy as its parent's, because the working
copy they run in is the same one.

## Context

A Child Session is one parent Run's worker, not a second Run. It has its own
Session, plan, model, budget, and lease, and it shares the parent's working copy:
`run_child_session` states that a Child "shares its parent Run's working copy", so
a note it writes is promoted from the child's own Tool settlement under the same
lease rather than waiting for the parent to settle another batch.

Some authorities are out of a child's reach, each by a different mechanism:

- **Splitting.** The spawn controls (`spawn_agent`, and the subagent roster's
  `wait_subagent`/`read_subagent`/`cancel_subagent`/`message_subagent`/`reply_subagent`)
  are not composed for a child, so a parent cannot grant them either.
- **Durable owner memory.** The Profile Memory tools that change memory
  (`memory_remember`, `memory_forget`, `memory_undo`) are withheld the same way: a child
  may look memory up (`memory_lookup`) and never change it, and compensating a change is
  changing it ([ADR 0045](0045-profile-memory-is-maintained-per-session-and-owned-across-them.md)).
  Session Notes are a different plane and stay writable: the plane is owned by
  the Session, and a child's contribution reaching it is the point.
- **Publication.** `attach_artifact` is not composed at all when the run is a
  child, and the skills bundle offers a child only `load_skill` (and not
  `materialize_skill`), never `publish_skill`, `delete_skill` or `set_skill_enabled`.
  A product belongs to the Run that owns the answer, and so does the owner's set of
  Skills: a Skill that is off is not served to any later Run of its owner, so a child
  that turned one off would change what its parent and every Run after it find.
- **The Run's goal and the user's Schedules.** The goal tools (`create_goal`, `get_goal`,
  `update_goal`) and the schedule tools (`list_schedules`, `create_schedule`,
  `update_schedule`, `delete_schedule`) belong to the Run that talks to the user.

What a default that withheld more would take away is capability rather than authority.
A read-only default set (search, read, view, memory lookup, `load_skill`) leaves a child
asked to count pages, parse a fetched document, compute a statistic, or assemble a file
with no way to run code, so every caller would have to grant it `bash` by name.

## Decision

**A tool is either forbidden to a child or granted by default. There is no state
in which a child could be given it but is not.** A middle state, present in the
parent's composition, withheld from the child, restorable by name, makes the
default encode a guess about child work and makes every caller negotiate
capability one sentence at a time. The rule partitions the tool surface once:

*Forbidden, because it spends the Run's authority:*

| Authority | Tools |
|---|---|
| Splitting and the roster | `spawn_agent`, `wait_subagent`, `read_subagent`, `cancel_subagent`, `message_subagent`, `reply_subagent` |
| Durable owner memory | `memory_remember`, `memory_forget`, `memory_undo` |
| Publication | `attach_artifact`, `publish_skill`, `delete_skill`, `set_skill_enabled` |
| The Run's goal | `create_goal`, `get_goal`, `update_goal` |
| The user's Schedules | `list_schedules`, `create_schedule`, `update_schedule`, `delete_schedule` |
| Messages to the owner's other conversations | `send_to_conversation`, which is not declared to a Child: it reports to its parent, which speaks for the Run ([ADR 0019](0019-turn-accurate-forking-and-the-carry-point.md)) |
| A Fire's own Schedule and its owner | `flag_for_owner` and the Fire's own `update_schedule`, which only a Run a Schedule's Fire started is declared, and no Child is ([ADR 0103](0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md) Decisions 14 and 15) |

*Granted by default, because it is capability:* every other tool the parent's
composition offers: the path tools (`bash`, `write`, `edit`, `read`, `find`, `grep`), reading and copying the
owner's other conversations (`read_conversation`, `copy_from_conversation`; [ADR 0019](0019-turn-accurate-forking-and-the-carry-point.md)),
retrieval and reading (`search_knowledge_base`, `search_web`, `read_resource`, `view`,
`materialize`, `browser`), `memory_lookup`, `load_skill`, the child's own `ask_parent`,
and every tool a Connection contributes (`mcp__<connection>__<tool>`), which the
owner's enabling of that Connection authorizes for that owner's Runs.

**The default is computed, not listed.** A child's set is the parent's composed
set minus the forbidden set, computed in one place (`compose` in
`engine/agent/run/composer.py`, with `child_forbidden_tools`), instead of a hardcoded
read-only mask. Each Module declares what it keeps from a Child (`child_exclusions`), so
the rule holds for a tool nobody has written yet: a new capability is a child's
capability the moment the parent has it, and withholding it becomes the explicit act of
adding an exclusion to its Module rather than the accident of not adding it to a list.
The `spawn_agent` description carries one sentence about what a child may not hold,
assembled from the same declarations, so the caller reads the rule the composition
applies.

**The line is authority, not side effects.** A child writing files in the shared
working copy is the work it was spawned to do; a child publishing a product,
steering its siblings, or writing durable owner memory is spending authority that
belongs to the Run that owns the answer. That is the rule a reader should carry,
because it decides the next case without another decision.

**`tools` narrows, and that is its only use.** A caller that wants a strictly
read-only investigator or a child without a shell passes that narrower list. It
can never restore what the table above withholds, and where a tool is structurally
absent (publication is not composed for a child at all, the skills bundle offers
a child only `load_skill`) no list can reach it either. Two mechanisms therefore
express one rule, and the tests assert the composition rather than the table: a
name may be added to the table for a tool composition already withholds, and the
two must agree. Naming `read` keeps `read_resource` with it, and a narrowed child keeps
`ask_parent`.

The list never fails a spawn. The child holds the tools its Run composed, minus the
table, restricted to the names listed; a name the Run does not offer (no web
provider, no execution environment) or one the table withholds is left out rather
than refused. A refusal cost more than it protected: the table already withholds
what must not be held, a bad name would fail the whole `spawn_agent` call, siblings
named correctly included, and a recipe that listed tools by name would fail in every
deployment that did not offer one of them. Every child of a call is prepared
before the first is persisted, so a child that cannot be prepared leaves no
sibling behind.

**A Skill's recipe does not narrow a child.** The built-in `council` Skill runs ordinary
children and grants no tools. A user's explicit `/skill:` request goes to the Run's own
agent and is not sent to its children, which keep the Skill catalog while they hold
`load_skill`; a child narrowed away from it is not shown Skills it cannot load.

**Parallel children share one tree, so scratch is per child.** The child's
instructions tell it to keep intermediate and scratch files under
`tmp/children/<its own child session id>/`, which is the one convention that keeps
simultaneous children from overwriting each other's work. The id needs no new
identity: `spawn_agent` already derives a child's session id deterministically
before the child runs, and the instructions are composed where that id is in hand
(`child_instructions`). They hold for every request of the child's Session, so they ride
with its system prompt, while its objective is stated once, as the child's own User Entry,
before any steer that redirects it
([ADR 0015](0015-prompt-prefix-stability-and-cache-anchored-accounting.md)). Nothing
enforces the convention: two children that write one path are last-writer-wins, the same
rule Session Notes have, and it is recorded here rather than discovered later.

**A child's findings reach its parent as a report and source handles.** What a child
read is admitted into the parent's evidence when the parent claims its result, with
the dispatching call as lineage, and stays citable there under the parent's own
numbering. The parent's context gets the child's report and one line per source it
read, in the result that claims the child; the text of those sources is frozen into
no Tool result, so a parent that reads sixty documents through children pays for
sixty lines, not sixty documents. The report's own citation markers are the child's
numbering, which a parent's never matches (a child's `[1-1]` names the parent's first
source once the parent holds one), so the result that claims a child states the report
with every marker read under the parent's numbering: a document `[a]` becomes the
parent's `[n]` and a passage `[a-b]` becomes the parent's label for that same passage.
The mapping is read off the passages both ledgers hold, which carry both numberings
(`_child_tags`), and nothing is guessed from the text. A marker that maps to nothing (the
child wrote it wrong, or it names a passage that was not admitted) is removed, since left
as written it could name another source of the parent's; and where a document's places
cannot be reproduced (the child numbered them while it held a picture-only passage, which
a durable state does not keep) every marker of that document becomes the document's
`[n]`. A parent can therefore cite the report's markers as written, and reads a source
again when it wants the text: by the `[resource: …]` handle on its line, with
`read_resource`, when the child read a Resource (an upload, a fetched page), and by
retrieving it again when it is a knowledge-base document, which has no handle. The lines
are for passages only: the knowledge-graph entities and relationships a child retrieved
are held in the parent's evidence and never rendered into its context, and a parent that
wants them retrieves them itself. A source the parent then reads itself is shown to it
like any it read, with its citation label. A parent's own evidence is unchanged:
[ADR 0015](0015-prompt-prefix-stability-and-cache-anchored-accounting.md) freezes it into
the Tool result that admitted it.

**The set is pinned.** A child's granted tools are part of its pinned plan
(`_child_agent_plan`), so what a child could call is answerable from its own durable plan,
the same way a Run's tool plan is.

## Considered options

- **Keep the read-only default.** Rejected: it encodes a shape of child work that
  does not exist. Every child whose objective needs a computation, a parse, or a
  generated file must spend a sentence of the parent's prompt asking for `bash`,
  and a caller that forgets gets a child that reports it cannot do the task.
- **Give a child everything the parent has, including authority.** Rejected: a
  child that can publish can spend the parent's product authority, and a child
  that can write owner memory can leave durable facts the parent never reviewed.
  Neither is recoverable from the child's own record.
- **Isolate each child in its own working copy.** Rejected: children are workers
  of one Run, and their work product has to land where the Run's memory
  promotion, quota, and observation already look. A per-child copy would need its
  own promotion and its own answer to who merges the trees: structure this
  product does not need.
- **Leave the default read-only and treat `tools` as the normal path.** Rejected
  as the *default*, not as a mechanism: per-spawn improvisation makes the common
  case verbose and the rare case no safer, since the danger was never the tool.
- **Keep a Skill recipe read-only with a list of tool names, or give `spawn_agent` an
  `exclude` list for the same purpose.** Rejected: the list encodes a restriction the
  rule above says protects nothing (a child's `bash` is confined like its parent's), fails
  in every Run that does not offer one of its names, and leaves out every Connection tool
  and every tool added later. An `exclude` parameter would be a second way to state what
  the withheld table already states, would cost a schema, digest and contract change, and
  would have no first user once recipes stopped restricting children.
- **Keep a grantable-but-withheld middle state for the workspace tools.** Rejected
  by the rule above: it leaves the default wrong for every child that needs to
  compute something, and it makes "what can a child do" a per-spawn answer that
  nothing can audit against a single table.
- **Withhold a Connection's tools from a child until it names them.** Rejected:
  the owner's enabling of a Connection authorizes its discovered tools for that
  owner's Runs ([ADR 0012](0012-personal-connections-and-hot-plug.md)), and a
  child is part of its Run; withholding them would put a child's ability back
  behind per-spawn negotiation, which is the state this decision removes.
- **Freeze a child's sources into the parent's next Tool result, as the parent's own are.**
  Rejected: a child's whole reading arrived in the parent's context at once. One claimed
  result measured 214,804 characters, 34.7K of them the report and the rest the 63
  documents the child had read; another child's 56 sources rode on the next `write`, whose
  receipt was 45 characters followed by 178K of evidence. Isolating a child's context is the
  point of spawning it, and the report with the handles is what the parent asked for.
- **Let a child publish into the parent's Run.** Rejected: the Run that owns the
  answer owns its products; a child contributes findings, and the parent decides
  what becomes a deliverable.
- **Decentralized peer-to-peer Agent Swarm (shared message board / autonomous @mentions among sibling workers).**
  Rejected: $O(N^2)$ peer chatter inflates token cost, dilutes context, and degrades
  decision rigor compared to durable hub-and-spoke delegation with parallel fan-out,
  heterogeneous model roles, `message_subagent` / `ask_parent`, and single-round read-only
  adversarial challenge. The parent orchestration tool surface stays bounded to 6 orthogonal
  tools (`spawn_agent`, `wait_subagent`, `message_subagent`, `read_subagent`,
  `cancel_subagent`, `reply_subagent`) — polling-only `subagent_status` is excluded so parents
  rely on reactive end-of-turn wakeup, and `message_subagent` atomically routes running vs.
  settled children without a steer/continue race.

**Unbounded default child work with a high safety fuse and graceful tool-free wrap-up.**
`ChildRequest.max_turns` defaults to `None` so standard and deep-research children finish
naturally without artificial turn limits (matching the parent Run). Callers may still set an
explicit `max_turns` (up to `CHILD_SAFETY_MAX_TURNS = 200`) for quick bounded probes, and the
runtime always enforces `CHILD_SAFETY_MAX_TURNS = 200` as a watchdog safety fuse against
non-repeating divergent loops. When either ceiling is reached while the model still requests
tools, the runtime never hard-kills mid-research: it settles paired synthetic
`turn_budget_reached` tool results and runs one tool-free synthesis turn (`tool_choice="none"`,
preserving tool definitions and prefix cache) so gathered findings are returned cleanly. Only
if that wrap-up turn itself fails to produce a final answer does the child settle as
`turn_budget_exhausted` with its collected evidence handles attached.

## Consequences

A new tool is classified by the tests that hold the forbidden set and the default set
disjoint and together covering the parent's composition, rather than by inspection: an
explicit `tools` list cannot restore a forbidden name and cannot fail the spawn; a child
runs a command and writes a file with the default set, and a note it writes reaches the
Session's note plane; the artifact and skill-publication tools are absent for a child.

Residual risks, recorded rather than solved: parallel children writing one path
are last-writer-wins, and the convention is guidance rather than enforcement; a
child's `bash` consumes the Run's workspace quota and its output can spill like
any other command; and a child's capability set is a broad default, so a
parent that wants a strictly read-only investigator must ask for it, which is
the one case where `tools` narrows, and the description says so. The `council`
Skill does not ask for it.
