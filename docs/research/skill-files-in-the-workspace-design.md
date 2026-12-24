# Design: a Skill's files live in the workspace, and `load_skill` only activates

2026-12-18. Follows finding 1 of `harness-tool-audit-2026-12-18.md`.

Built: all three steps. Step 1 (protection), step 2 (landing: `load_skill` activates, `materialize_skill` lays the kit
down, the Skill texts follow) and step 3 (the required read per Session: `load_skill` states an activation, a read
counts in the Session at the activation's digest, a Run recorded before the activation is not judged, and a SKILL.md
the conversation was handed is not handed again; `engine/agent/skill_reads.py`).

## Decision

`load_skill(name)` activates a Skill: it lays every file of the Skill that is not kit down under `skills/<name>/` in
the Agent Workspace, records the activation, and returns the owner-layer line, the first page of SKILL.md, the file
list, the required reads and the kit's state. Its character paging, `write_to` and window facts go. The model reads a
Skill with the general tools: `read` by line, `grep`, `bash`.

`materialize_skill(name, subject)` keeps its job (prepare the subject, then lay the kit down), with the kit at
`skills/<name>/<kit>/`, so "no subject, no scripts" still holds.

`skills/` is not carried by the Session: each Run lays it down at the current version on activation, so it is in no
snapshot and not in the Inspector.

A required read is satisfied by reading the file to its end with `read` in this Session (line coverage of the whole
file at the same digest); it holds across compaction and across goal rounds.

## Why

Measured on real Runs: one Run loaded 682,000 characters of Skill text in 17 `load_skill` calls, 235,000 of them one
reference; a goal round re-read SKILL.md and five gate cards (58,000 characters) before attaching. The mechanisms that
exist only because the documents are not on a filesystem: character paging and its continuation line, the
`observed_truncated` voiding rule, `write_to` and "a copy is not a read", three window facts, the reader fast path keyed
on the tool name `load_skill`, and the declaration of the global and owner Skill roots as read-only layers.

Two things the design found that differ from what was assumed:

- A required read never blocks. `goal_completion_refusal` looks only at the sealed state; the docstring and
  `goals/module.py` say an unread document refuses `complete`, and the code does not. The goal round's re-read came from
  the round's instruction to load again before attaching, and from the attach preview's "not read" note.
- In the container image the sandbox can already see the built-in Skills: the package is installed non-editable under
  `/app/.venv`, which the isolation profile makes readable. Only a run from source hides them.

Public reference, checked on the day: Anthropic's Agent Skills keep only a name and a description in context at start,
the model reads SKILL.md from the filesystem with bash when the Skill triggers, and other files only as needed; the
documentation describes no loading tool (https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview).

## Placement and cost

- A Skill's relative path P is at `skills/<name>/P`. Non-kit files land on activation, the kit on `materialize_skill`.
  No lazy per-file landing: a read through bash could not trigger it.
- Sizes measured for the largest built-in Skill, without `__pycache__`: SKILL.md and hosts 39 KB (3 files), references
  2.05 MB (59), kit 5.94 MB (106). The other built-in Skills total about 0.17 MB. The kit already lands every Run in
  about 0.2 s; the documents are the same order of work.
- `skills` joins the top-level names a Session head does not carry. A second `load_skill` in a Run lays down only the
  files whose digest changed.
- `write` and `edit` refuse `skills/`; bash is not fenced (the seal already compares the engine's digest). A second
  activation or materialisation restores a changed file.
- Owner and global Skills land the same way, so the read-only layers for the Skill roots go.

## Protection

Already covers the new files: the attach check on bytes and on text, zip members included; fingerprint masking
(ADR 0046); workspace files show the user only path, digest and size, with no route to their content.

Present before this change: bash can reach the network, the kit is in the workspace, the image's venv is readable.

New, and built first:

1. Reader-side masking by path. Today a `load_skill` result is masked whole and other tool output only in runs of 80
   characters or more, so a card's short lines and table rows read through `read` or `grep` would reach the reader. A
   result that comes from a protected Skill's non-kit file is marked at settlement and replaced whole on the reader
   side: by the path of a `read`, the paths a `grep` matched, and for `bash` by the command's text (a path token that
   starts at `skills`, or a climb beside a protected Skill's path, or a protected tier's source directory) and by what
   it printed (the concrete path of a protected non-kit file, colour codes and a leading `../` dropped), either of
   which withholds the whole result. A spill keeps the mark in its resource id. The mark is also what the store
   indexes. This replaces the four special cases on the tool name. An administrator is shown the text as the record holds it; the
   checks that carry a file out of the product do not depend on who is watching.
2. The browser's `upload` and the goal's workspace archive pass the check an Artifact passes; the archive leaves a
   failing file out and names it in a note.
Line numbers in `read` output would break fingerprint matching, so item 1 lands before any such change.

## Required reads

ADR 0057 made "was it read" a record because a model often skips the references; the record is evidence and blocks
nothing. `read` emits general facts (`line_start`, `line_end`, `total_lines`, `sha256`) and knows nothing of Skills;
`load_skill` states the activation (the Skill, its tier, the digest of its SKILL.md, the digest each required document
has in the Skill, and whether the call handed the model SKILL.md's first page). `skill_reads` maps the `skills/<name>/`
prefix and decides "every line covered at the digest the Skill's latest activation recorded". A copy `bash` changed has
another digest, so reading it is no read; a page the runtime cut to the model's residual capacity is void.

The count is the Session's. Each Run's ledger starts from the durable events of the Session's earlier Runs (the
activations and the `read` calls on files under `skills/`), and the attestation of a Run reads the Runs before it the
same way, so they apply one rule to one set of records; it holds across compaction, goal rounds and a restart. A Skill
that was upgraded records new digests in its next activation, which is why the earlier reads then stop counting. A Run
recorded before the activation was stated has no activation to compare with and reads as "cannot be determined"
(`required_reads_missing: null`, drawn as no line), with no compatibility code. A Child Session's reads count, as its
events are the Run's; what a Child was handed of a SKILL.md does not count as handed to the Session's own model (its
events carry `child_session_id`).

The activation also tells `load_skill` whether the conversation was already handed this SKILL.md: a later load of the
same digest lists the files and does not repeat the text. The largest card is 9.2 KB and a `read` page is 50 KiB or
2,000 lines, so a card is one call; required reads are already capped at 20,000 tokens at publication, and a
declaration whose activation would not fit a result's facts is not served. The statements that a required read blocks
(`goals/module.py`, `goal_rounds.py`) are corrected.

Not done: counting a `cat` as a read; removing the rule.

## Without an execution environment

With `execution_environment: disabled` there is no workspace, `read` or bash. `load_skill` returns SKILL.md and says
the other files cannot be read. A Skill that declares a kit or required reads is hidden in that deployment, since it
cannot be followed there.

## What changes in a Skill's own text

A Skill's commands and reading instructions name paths under `skills/<name>/` (a script's own hint prints its path
from `__file__`); a `write_to` copy becomes `cp`, and a `load_skill(path=…)` becomes a `read` under `skills/`. The
largest built-in Skill's list of sentences is kept with that Skill's research notes.

## Order of work

1. Protection (reader masking by path, upload check, write refusal): about 250 lines; first.
2. Landing and the tool rewrite, with the Skill texts in the same commit: about −400/+200 lines.
3. Required reads per Session: the riskiest step (a durable fact changes shape, provenance spans a Session). Built.

ADRs rewritten: 0024, 0046, 0048, 0057, 0059, 0061, 0066, 0107. Goldens: tool-order shapes and the answer goldens.

Verified by one real Run of the largest built-in Skill with a goal round: Skill text entering context (baseline 682,000 characters in a
Run, 235,000 in one call; target about 60,000 plus what is read on demand); re-reads before delivery (baseline 58,000;
target none); a short line of a card searched in the Inspector shows as masked.
