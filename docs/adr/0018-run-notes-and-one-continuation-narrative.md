# Session Notes are re-readable handles, and the compaction summary stays the only continuation narrative

A long Run's work product can only survive compaction if the model may write it somewhere
durable, and only one thing in this system is allowed to say what happened. A file under the
reserved notes path of the Agentspace is a Session Note: a re-readable, non-Evidence handle
that the Context Projection carries as a continuation identity, and never a record that can
contradict the Session.

## Status

Accepted and implemented. The note set belongs to the Session and each Run holds a working
copy of it ([ADR 0022](0022-session-owned-memory-and-run-owned-products.md)); this decision
says what a note is to the compaction summary, how a note is declared, and who writes the habit
down. Live specs name the terms.

## Context

Continuation memory is exactly two things, both of them the Context Projection: the typed
compaction summary (goal, constraints and preferences, progress, decisions, next steps,
critical context, `paths`, `durable_handles`, `run_notes`) and the retained tail kept
verbatim. What the next turn may re-read is `durable_handles` and the notes field.

Two gaps follow from that. First, the Run already has a second class of re-readable identity
besides Evidence, and the summary has to name it: a committed spill is durable on the volume,
durable as a row, digest-recorded, carried across an Agentspace Epoch handoff and explicitly
taught to the model (`read_resource(resource_id=…)`), and it becomes unreachable by identity
the moment the prefix carrying its handle is covered. The bytes survive; the name does not.
Second, the agent's own work product has no home at all: the glossary already makes
`Compaction Summary`, `Resource Handle`, `Artifact Attachment` and `Memory Record` mean four
different things, and none of them is "what this Run worked out and must not lose".

Read-only context injection is not the fix. `CompactionSummary.paths` is declared, rendered
when present and passed `None` at its only call site, and that is correct: a path list
describes a mutable plane with no staleness check, while every other continuation identity in
this system is a digest-addressed identity that a read re-authorizes. An Inventory listing
would also have to decide which paths matter, which is the semantic judgement the framework
cannot make and the model does not need.

External review of two memory systems informed the shape and is not a template for it. A
coding-agent memory plugin with agent-authored Markdown memory forbids persisting current-task
plans (route them to the current task only), keeps agent-written knowledge for durable
repository-scoped reuse maintained by a separate policy job, and gates its memory writes behind
a verification bar rather than a nag. A memory-OS service never lets the model write its store
at all: extraction happens post-turn, inside the framework. Neither injects a workspace
manifest. The lesson taken here is the gate, not the machinery, and the requirement to measure
before claiming.

The summary's field set is fixed. `COMPACTION_SUMMARY_FIELDS` names nine fields, and
`CompactionSummary.from_canonical_json` refuses a summary whose fields are not exactly those,
with none defaulted. A change to the set therefore changes how every committed projection
decodes, and recovery of any Run that has compacted would fail closed: it is a migration, never
a quiet tightening.

## Decision

**One continuation narrative.** The Session projection remains the only statement of what
happened. A Session Note is a re-readable artifact, never a competing narrative: there is no
arbitration rule between a note and the Entries, so the note must never be able to assert
something the Entries do not.

**Notes are declared by path, not by a tool argument.** A file under the Agentspace's reserved
`notes/` directory, outside `artifacts/` (whose meaning is publication authorization for
user-facing deliverables), is a Session Note, whichever tool wrote it. There is no second
registry and no Tool schema change, so no pinned Tool Plan changes. The summary names the notes
from what the Run's own working copy holds, as the Agentspace Inventory the framework observes
records it (`compose_session_notes`): the next turn reads that working copy, and a name composed
from the Session's plane could name a file this Run cannot open. That makes the Inventory's own
completeness a precondition rather than a detail, so a verified epoch handoff records the copied
epoch's observation instead of emptying the table. A note's identity is its path with the size
the Inventory states, never a digest it may not have, because a `bash` call re-observes the
whole workspace without digests and only the paths this framework wrote itself carry one.
Rewriting a note keeps that identity and replaces its size, which is the same replace-by-path
rule an Artifact Attachment already uses for a reattached path.

**Notes render in their own typed field, and non-Evidence handles join the existing list.** The
summary's `run_notes` field has a small cap (eight notes, `MAX_NAMED_SESSION_NOTES`), is ordered
by path so a note the Run keeps updating holds its place, and names each note by the call that
reads it again and the moment to use it: a path, not a resource handle, because the file is the
Run's own working state. It renders as "Session notes (re-readable, not evidence)" ahead of the
plan, as does `durable_handles`, so a step that needs a value the summary does not state has the
call that reads it in hand while it is still choosing what to do next. The deliberately written
continuation files therefore cannot be crowded out by a retrieval-heavy Run's Evidence handles.
`durable_handles` keeps its role and its cap (forty) and receives every re-readable non-Evidence
handle the Run holds, in reserved shares: committed spills first (twenty), then published
Artifacts ([ADR 0023](0023-a-published-product-is-a-resource.md)), then Evidence in admission
order, because the omission of a spill or a product handle is a defect rather than a design
choice (`compose_durable_handles`).

**Reading a note is non-Evidence by construction.** A note is read as a workspace file, which
admits no Evidence row and mints no citation handle: a note is continuation memory, never a
source. The committed-spill read path has the same property.

**The habit is stated once, not repeated.** The environment Module's guidance
(`RUN_NOTE_GUIDANCE`) tells the model to write a value into `notes/` before a step that uses a
value it established earlier and before it looks something up a second time, with where it came
from and any choice it made where sources disagree, and to write conclusions rather than a
running log. These are triggers a model can check for itself; "when a task runs long enough that
earlier steps stop being visible" is not, because the model knows neither its own token count
nor the compaction trigger. `tmp/` is stated as scratch that nothing carries, and the Agentspace
pre-creates `notes/` beside `artifacts/` and `tmp/` so the one plane the framework carries is as
visible as the publication plane and the scratch plane. There is no per-turn or every-N-turns
framework reminder: a framework-authored reminder is not an accepted Steer and would need a new
Session Entry variant, and per-turn prose breaks the prompt prefix the request shape exists to
preserve ([ADR 0015](0015-prompt-prefix-stability-and-cache-anchored-accounting.md)). The
framework's half of the bargain is deterministic instead: a written note is in the working copy,
so the next compaction carries its handle whether or not the model remembers writing it.

**Admission has a floor.** The guidance's rule is conclusions, decisions, paths and numbers the
next turn cannot cheaply re-derive, not a narrative of the work. The render cap bounds it
mechanically.

## What was measured

The notes field was measured at the seam and against a live provider (DeepSeek Flash at the low
agent level) before and after Session ownership and the confined shell, and the measurements are
what the decisions above rest on.

- **The read side holds.** A registered note is carried by every later compaction and rendered as
  the call that reads it again; it stays bounded (227 to 5,777 bytes against 0.5M to 1.8M prompt
  tokens); and a later Run of the Session starts with it materialized and reads it when it needs a
  value, through `bash` as readily as through `read(path=…)`, because a note is a file and the
  call in the handle is a suggestion rather than the only door. The read is conditional on need:
  in the Runs whose context already carried the answer there was no read at all. Memory is where
  a value lives, not a ritual performed on every compaction.
- **The write side depends on the shape of the task.** Across unsteered Runs, no Run wrote a note
  before a compaction until the two triggers above replaced the unobservable one and `notes/` was
  pre-created: a stage table went to `tmp/`, which nothing carries. After that, a fixture that
  asks for corpus facts gathered one after another and quoted later saw an unsteered Run write its
  note on its sixth turn, before the first of four compactions, and all four named it. A staged
  task whose values are re-searchable crossed four compactions without a note, re-deriving the page
  numbers by searching again, while its steered twin wrote the note and kept it current. So the
  habit fires on the shape the guidance names, a value a later step depends on, and not on a Run
  that never stops searching. **That shortfall is accepted as measured, and the write side is not
  strengthened.** A framework sentence at compaction time was considered and refused: it would
  arrive after the values were already lost, and it cannot make a retrieval sweep cheaper, because
  what such a Run re-searches for is the source's own citable text. Reading a note costs a Tool
  call while the summary is already in the request, and an Evidence handle for retrieved corpus
  text carries no `read_resource(resource_id=…)` identity, so a note is the model's own paraphrase
  rather than the authority. The deterministic half is what this decision owes, and it held on
  every run.
- **A value that existed only in a note was read back.** A Run asked to generate
  random ids into `notes/ids.txt` without pasting them into the chat went back to the file after a
  compaction named it, read the lines it was asked for, and answered with values that matched the
  bytes on disk exactly; it also flagged, unprompted, that a later edit of the note would change
  both the lines and their hash, which is the live-file property recorded below.

## Considered options

- **Populate `paths` with an Inventory listing.** Rejected: a locator list over a mutable plane
  with no staleness check, next to identity-bearing handles that are re-authorized on every read;
  and the "which files matter" judgement is semantic, so the framework would either list junk or
  guess.
- **A parallel agent-authored record of the Run, alongside the summary.** Rejected: two
  narratives with no arbitration rule. The Session Entry tree is the only record of what
  happened, and a note that can contradict it is worse than no note.
- **A per-turn or cadence framework reminder to write notes.** Rejected: it needs a new Entry
  variant (`ControlMessageEntry` is an accepted Steer), it puts moving prose after the
  transcript, and the external evidence favours a gate over a nag.
- **Register every `write`.** Rejected: deliverables, generated reports and scratch files would
  flood the cap and the notes would become the second transcript that compaction exists to
  prevent.
- **Delete the inert `paths` field instead of leaving it.** Rejected: it is a change to the
  summary's field set, which strands every committed projection at recovery (see Context), for a
  field that costs nothing.
- **Adopt the external cadence-reminder-plus-gate design wholesale.** Rejected: its gate governs
  durable repository-scoped knowledge maintained by a separate job, not current-task progress, and
  importing it would bring a second agent-authored memory plane this design refuses.

## Consequences

The claim this decision makes is narrow and testable, and it is the only one: after forced
compactions (a) the summary carries the note handle, (b) the model can and does read the note
back at a later turn when it needs the value, and (c) the note stays bounded rather than growing
into a second transcript, measured against total input tokens and prompt-cache hits. Answer
quality and summarizer quality are out of scope and may not be argued from it.

Residual risks, to revisit rather than extend silently. Models may under-use the habit, and the
deterministic reward only guarantees that a note that exists survives: the measurement says how
often one is written, not how enthusiastically. A note is a live file, so a re-read serves the
bytes it holds now rather than bytes frozen at the compaction that named it; that is deliberate,
because the writer is the same conversation and the newest content is what the next steps want.
If a note ever misleads a turn by having moved on, revisiting it means recording the projection's
note digests and refusing a changed note explicitly, which is a new decision and not a quiet
tightening of this one. The working copy counts toward the Run's Agentspace quota, and the plane's
budget (ADR 0022) bounds what is kept across Runs.

Stop conditions: Session Notes being used for user-facing deliverables (that is what Artifacts
are for), the notes field displacing Evidence handles or the reverse, or notes degenerating into a
per-turn log.
