# Memory belongs to the Session and products belong to the Run

The agent's file plane splits by kind. The reserved `notes/` set is Session-owned memory
that every Run of that Session materializes when it binds and promotes back under its own
lease; artifacts, scratch and spills stay Run-owned, and the files a Run leaves travel as
the Session's committed Agentspace head. Memory therefore never depends on how a Run
arrived.

## Status

Accepted and implemented. This decision fixes what [ADR 0018](0018-run-notes-and-one-continuation-narrative.md)
(the note path rule and the one-narrative rule) and
[ADR 0019](0019-turn-accurate-forking-and-the-carry-point.md) (Fork Points and the carry
point of the files) build on.

## Context

Three kinds of state share one plane, and their lifetimes differ. A *published product* is
byte-compared against the Run's Agentspace at publication and needs that Run's provenance.
*Scratch and spills* are working state that should die with the Run. *Memory* is what a
later turn must still be able to read, and it is the only one of the three that has to
outlive its Run.

Had memory been Run-owned, the only way to keep it would be to copy it from a parent Run
into the next one, all-or-nothing and digest-verified, refusing when the parent's tree, its
Inventory or its byte comparison disagreed. Memory availability would depend on how a Run
arrived: only a continuation that named a parent Run could receive the previous turn's
notes, so a Fork would carry them and a composer turn would not. That is what this decision
avoids.

Reference harnesses do not have this problem, and the reason is ownership rather than failure
handling. Pi keeps one working directory per Session, memory is files at stable paths beside
the project's own instructions, and compaction and branch summaries are derived from the
Session log; a fork seeds a new session file over the same tree. DeepSeek's harness is an
append-only event log whose surface fold is the only source of model messages, with
compaction replacing a span by a single summary node and a fork seeding a child from an
existing log; its session and compaction subsystem has no Workspace, filesystem or carry
concept at all. Both design around the Session for context and let files be files.

**Why the Session is the scope a note belongs to.** A coding harness's memory outlives a
conversation because its working directory is the artifact the agent edits: a file left in
the repository is still there for the next session, and the harness never had to design
cross-session recall. DlightRAG's corpus is read-only input, not something an agent edits,
and a conversation's products are its Run-owned Answers and Artifacts. The conversation is
therefore the project: one conversation is one line of work over a corpus, its forks share
it, and a new conversation is a new one. Continuity *between* conversations is a different
mechanism with different semantics, owner-scoped long-range memory (Profile Memory), not a
wider scope for this plane.

What Run-owned trees buy is real, and none of it is about memory: per-Run provenance for
publication, safe deletion at retention, per-lane fencing for writers, and an Agentspace
quota. Those belong to products and scratch.

## Decision

**Durable memory is Session-owned.** One authoritative note set per Agent Session, keyed by
the reserved `notes/` path, holding each note's bytes, size, digest, revision, writing Run
and update time (`dlightrag_answer_session_notes`). The bytes ride in the row, bounded by
the plane's own budget, so a note never depends on a Run reference for its bytes to survive.
The rows live in the operational store beside the Session's entries and registers and
cascade with the Session. A Session is the unit a Web conversation, its forks and a stateless
caller's continuation already share.

**Products and scratch stay Run-owned.** Publication and Artifact authority read the Run's
own Agentspace and keep their byte comparison; spills die with the Run; Agentspace Epochs,
fencing, quota and per-Run reclamation are the Run's, and reclamation never touches memory.
The files a Run leaves are carried by the Session's committed head and the per-Run snapshots
([ADR 0077](0077-goal-mode-continues-automatically-and-pause-stops-the-running-round.md), decision 11,
and [ADR 0019](0019-turn-accurate-forking-and-the-carry-point.md)), and that tree excludes `tmp/`,
`skills/` and `notes/`: scratch is not state, a Skill's files are laid down again by each
activation, and notes are the memory plane's.

**A file under `notes/` is a note, whatever wrote it.** No Tool schema and no pinned Tool Plan
carries notes, so `write`, `edit`, `bash` and `grep` keep agreeing with each other about one
path. The Run's Agentspace holds a materialized working copy: the Session's notes are laid
down when a fresh epoch binds, and a recovered attempt copies its own recorded epoch instead of
materializing again, because that Run may have written notes of its own since. The Run's
changes are promoted at each Tool settlement under its own lease: `SessionNotesPlane`
compares the working copy with the baseline this Run materialized and promotes the difference.
A promoted deletion removes the row, because deleting a note is a correction, but only while
the plane still holds the bytes this Run materialized, so a sibling's newer rewrite is never
removed by the Lane it replaced.

**Memory never fails a Run.** Materialization, promotion and integrity failures degrade with
one typed reason (`plane_unreadable`, `working_copy_unreadable`, `materialize_failed`,
`budget_refused`, `promotion_refused`, `lease_lost`), recorded on the Run's trace under
`session_notes_degraded` and the log, and the Run proceeds; a note that cannot be promoted
lives and dies with that Run's working copy. Fork Point resolution keeps its fail-closed
refusals, because those bound the transcript and the branch's products rather than memory.
Nothing is copied from a parent Run, so nothing is required.

**A fork shares its Session's memory.** Branch-accurate state is the transcript's and the
products'; memory is live and shared, so a fork from an earlier turn reads memory as it stands
now rather than as it stood at its Fork Point.

**Bounds belong to the plane, and refusal is not eviction.** The plane bounds count and bytes
per Session, 64 notes and 256 KiB by default (`answer.agent.session_notes.max_count` and
`max_bytes`), and refuses an over-budget promotion for that note with the same typed reason
rather than truncating or evicting memory. A compaction summary names at most eight notes
(`MAX_NAMED_SESSION_NOTES`). Notes stay non-Evidence, never citable, and never a second
statement of what happened; ADR 0018's one-narrative rule holds.

**Framework summary fields are recomposed per Run.** Each compaction names the compacting
Run's own Evidence, spills, published Artifacts and Agentspace Inventory. A spill handle
cannot cross Runs; a note path can, because memory is the Session's.

**Reclamation follows the root, not the execution mode.** `agentspace_reclaimer` is built
whenever a workspace root is configured, even when execution is `disabled`, so turning
execution off still removes the trees earlier enabled Runs left. Without a configured root
`disabled` builds none and invents no default path. A Run still holds an Agentspace only when
there is a root: `disabled` means no root, no bind, no notes.

## Considered options

- **Keep a carry of the parent Run's notes and choose its strictness per kind** (required for
  a Fork, best-effort for a lane append). Rejected: the defect is ownership, and both reference
  harnesses show it. Memory would still depend on a parent link and on a tree that retention
  reclaims.
- **A Session-scoped shared working tree.** Rejected: two lanes writing one directory without a
  lock is a fencing problem. A notes table whose writes settle under each Run's own lease and
  whose rows are per path has no shared tree to race in, and the files a Run edits stay in its
  private epoch.
- **Route reads and writes of `notes/` through framework Tools only**, as a virtual directory.
  Rejected: the model's `bash` and `grep` would stop seeing what its `write` produced, and the
  working copy keeps files being files for no more machinery than it costs.
- **A filesystem plane per Session instead of rows.** Rejected: it reintroduces the fencing,
  recovery and reclamation questions the rows answer for free, for bytes that are small and
  bounded.
- **Notes in the Run blob plane**, addressed by digest like other bytes. Rejected: that plane's
  reclamation follows Run references and orphan sweeps, and a note must outlive the Run that
  wrote it; its bytes may not be collected because no Run still names them. The plane's own byte
  budget is what bounds them instead.
- **Copy memory at Fork to keep as-of memory.** Rejected: memory is not a checkpoint. A copy
  would need digests, staleness rules and a second narrative to explain disagreements, and a
  fork in either reference harness shares its tree.
- **Notes as Session Entries**, reusing the transcript's own machinery. Rejected: they would
  join compaction and the narrative, and a note is live memory.
- **A `remember`-style Tool for notes.** Rejected: a Tool schema change breaks the pinned Tool
  Plan and the request prefix, and the path rule needs no new API.
- **Leave reclamation gated on execution mode.** Rejected: turning execution off would strand
  every earlier Run's tree.

## Consequences

The vocabulary moves with the ownership: the durable unit is a **Session Note**, and what a
Run holds under `notes/` is its working copy of the Session's notes.

Residual risks, recorded rather than solved. Two Runs writing one path (in sequence, since a
takeover is the only way two lanes are ever alive on one Session: the fence refuses a second
live Run) is last-settled-wins, which suits prose memory and is observable through the row's
writer and revision, but it is a lost update, not a merge. Promotion takes the Session row's
lock, which serializes the budget admission of two Runs of one Session against the newest
state.

**Memory is not fenced by the Session lease, and that is the decision rather than a gap.** A
Session's own rows (entries, registers, host deltas) are written under the fencing epoch, so a
worker whose claim was taken over cannot append to a Session's durable history. A note is not
history: a Run that has lost the Session fence while still holding its own Run lease may
promote once more from the Tool batch in flight, and the successor's next settlement
supersedes it, because memory is last-settled-wins and a note is prose written to be read
again rather than a record that must never be lost. Promoting *inside* the settlement
transaction would let a refused note poison that transaction and fail the Run, breaking the one
guarantee this decision makes; and a continuation takes the Session fence in its first
transaction, after bind, so requiring it on promotion would not close the window either. The
reference harnesses set the proportion: neither fences a session at all (Pi is one process
appending to one session file; DeepSeek's harness records one narrow in-log lock for
compaction), because neither has multi-worker durable execution. This decision adopts that
proportion for memory while the fence keeps doing what it is for on history.

A fork reads memory that may have moved after its Fork Point. The plane's rows outlive
individual Runs, so its bounds and the degradation reason are the only guards against memory
becoming a second transcript. A stateless REST or MCP caller keeps memory across calls only by
continuing the Run, because naming a Session is not part of `/answer`.

A disabled execution environment
with no configured root still builds no reclaimer, so trees left under the default path by an
earlier enabled deployment are not swept unless the operator names that path.
