# ADR 0058 — a Skill declares the verifier of its delivery, and the platform attests the artifacts it produced

## Status

Accepted and implemented by reuse. The platform's Skill Artifact Attestation, derived from the Run's own records, is the delivery record; the one artifact a Skill declares as sealed is also re-verified on its bytes at attach.

## Context

A Skill whose deliverable has a validator is supposed to hand the reader a file that validator
accepted, and a Run that hands over prose instead has not delivered. The platform has the
pieces that make that claim inspectable:

- `SKILL.md` frontmatter declares `attestation: <skill-relative script>`, which
  `SkillCatalog.discover` parses and validates into `SkillMetadata.attestation`.
- `application/provenance.py` derives a per-Run `ArtifactAttestation` from the Run's own durable
  events: which Skill it loaded, whether a command executed the declared verifier, and which declared
  `required_reads` it skipped. The Artifact projections of the REST and Web transports stamp it on
  every Artifact.

The platform builds on that and adds nothing beside it. Three activation schemes were considered: a
caller-declared `delivery_contracts` field, activation from the run's own `load_skill` trace fact,
and a ledger that claimed a contract for a separate finalization gate. Each re-derives a verdict the
attestation already carries, adds a second judge of delivered bytes, and adds a request/transport/claim
surface the platform does not need. None is built.

## Decision

**1. The Skill declares its own verifier.** `SKILL.md` frontmatter takes
`attestation: <skill-relative script path>`; discovery validates the path and refuses a Skill whose
declaration leaves the Skill or names a file it does not carry, and `publish_skill` rejects such a
payload. The Skill is the single source of truth for what should verify its delivery. The declaration
names the command the Run is told to run, not an inner helper that command calls: the record is
derived from recorded command lines, so a Run that followed the Skill and ran its entry point would
otherwise be recorded as `skill_loaded_without_verifier`.

**2. The platform derives the record from the Run's own records.** `provenance.py` reports, beside
each artifact, a status (`attested`, `unattested`, or `unknown`), the Skill, the declared verifier, a
reason when not attested (the closed vocabulary `ATTESTATION_REASONS`), a `basis`, and the
`required_reads_missing` entries ([ADR 0057](0057-a-skill-names-what-a-run-must-read.md)).
`attested` means a command recorded in this Run **executed** the Skill's verifier and did not fail
(`executes_verifier` in `engine/agent/skill_delivery.py`); its `basis` says so in one token,
`named_in_a_recorded_command`, because it is evidence the verifier ran, not proof it ran over this
file. A command that only names the file (`cat`, `grep`, `cp`, a `read` of it) is no run, and neither
is one whose exit code is a pipeline's, `;`'s or `||`'s rather than the verifier's. The verdict is
decided in this order, and a positive finding outranks every gap:

| Finding | Status and reason |
| --- | --- |
| a command executed the verifier and exited clean | `attested` |
| it executed and exited non-zero | `unattested`, `verifier_reported_failures` |
| a load cannot be named | `unknown`, `skill_name_unavailable` |
| the log is incomplete (trimmed by retention, or past the reader's bound) | `unknown`, `records_pruned` |
| no Skill was loaded | `unattested`, `no_skill_loaded` |
| a loaded Skill is no longer in the catalog | `unknown`, `contract_unavailable` |
| a verifier is declared and no command executed it | `unattested`, `skill_loaded_without_verifier`, or `unknown`, `arguments_truncated` when an executed command's recorded line is cut at the runtime's bound |
| the loaded Skill declares no verifier | `unattested`, `skill_has_no_verifier_contract` |

`unknown` is used where the records cannot settle the question, and an empty `required_reads_missing`
means the records settle it. A Skill that declares no verifier publishes no record beside its
artifacts, unless a declared read is missing (`ArtifactAttestation.publishes_record`).

**The full recorded command is read.** An event publishes a Tool's subject as one bounded line
(`TOOL_SUBJECT_MAX_CHARS`), while the arguments the call was executed with are durable in the Session
transcript's Assistant entries. Reading only the event log would make a verifier named after that
bound indistinguishable from one that never ran. The derivation reads both records and joins them by
`call_id`: the event log says which calls ran and how each ended, the transcript says what each of
those calls was. A transcript entry with no matching event, or one whose Tool name disagrees for the
call id, is not evidence and is never read, so a model cannot attest a file by writing a command it
never got executed. `arguments_truncated` therefore means part of the Run's record is missing (a
transcript the store cannot return, an entry trimmed by retention).

**3. The record is told, never enforced.** Every Artifact is handed over with the record its Run's
durable records settle, always. No deployment setting withholds an Artifact for it, and a Run is
never failed for its provenance. The gate's job is done in the loop: a Skill that declares a verifier
states its own delivery contract, and its validator refuses the document while the Agent can still
fix it. The platform's part is the record: what the Run did and did not do, told beside the files.

**4. No separate delivery contract, claim, gate or report.** There is no `delivery.json`, no claim
field in a delivered document, no finalization gate, no stored `delivery` report, no
`delivery_contracts` request field, and no transport surface for any of them. Loading or browsing a
Skill has no gating effect; the record comes from the Run's own tool calls.

**5. The attempt's evidence is returned to the Agent while it can still act.** The record is derived
when a reader asks, after the Run can no longer correct anything, so the same evidence is also given
to the Agent in the loop, and it withholds nothing.

- **At attach.** A successful `attach_artifact` result carries a *delivery record preview*
  (`DeliveryLedger.preview_text`): the declared reads the Session has not covered, the files of an
  activated Skill that a command has changed (their digest is no longer the one the activation
  recorded; `load_skill` puts the Skill's own copy back), whether a command executed a Skill's
  declared verifier and whether it failed, a sealed gate's refusal, and, for an HTML page of a Run
  that loaded a Skill, whether the document carries the toolkit's `report-source` block
  ([ADR 0038](0038-an-interactive-report-is-built-by-a-toolkit.md)). An Artifact attached by a Run
  that loaded no Skill says so, since the reader's record will publish it as `unattested`. It states
  evidence, not the reader-facing status: that verdict and its reason stay the durable derivation's,
  because a preview that re-derived them would be a second implementation of the verdict and the two
  would drift. It is worded as a preview ("recorded so far") and changes no Artifact's status, bytes
  or availability. The reader's own words are reused where they fit (`not read: <path> (<when>)`,
  with the path a `read` takes from the workspace root and a note that a read to its last line is
  what counts), and the tone is neutral.
- **Before the answer ends.** When the model proposes a final response, the runtime asks the ledger
  for its findings (`RunOrchestrator.delivery_findings`). If the attempt attached an Artifact and
  there are findings, the Session adds them as a `DeliveryWarningEntry` and gives the model another
  turn to correct the record, at most twice per operation and not when the turn answers a Child's
  result. It is advice and never a gate: a failure in the check never blocks completion. Separately,
  the answer opens with the declaring Skill's own label (`unsealed_labels`) whenever a loaded
  sealed-artifact Skill's gate has not attested a sealed artifact; the label follows the ledger on
  every proposal, whether or not a warning was issued.
- **What feeds the ledger.** The ledger is an in-memory record of the current attempt, written where
  the Run's calls are already observed: the activation `load_skill` states, the lines a `read`
  returns (both recorded at settlement, with the runtime's cut) and the command line of each
  execution Tool (`recording_delivery`). A new attempt, and a new Run of a Session, starts the ledger
  from what the Session's earlier Runs recorded of loads, activations and reads, and from the sealed
  artifacts the gate attested (`SkillsBundle.restore_loads`, `DeliveryLedger.restore_session`,
  `restore_run`). It reuses the one read rule in `engine/agent/skill_reads.py` and the one
  verifier-execution rule and execution-Tool set in `engine/agent/skill_delivery.py`, which the
  durable derivation imports, so the preview and the derivation cannot disagree about which calls ran.
  A command that ran before a continuation left no durable event the ledger can read, which is why the
  preview says "so far". A fresh derivation mid-Run is not done: `read_run_tool_calls` derives from a
  Run's settled events.

**6. The one declared sealed artifact is re-verified on its bytes.** A built-in Skill (and only a
built-in one) may declare `sealed_artifact: {name, gate, unsealed_label}` together with an
`attestation`. `attach_artifact` sends every
candidate under that name, a file or a zip member, to the Skill's read-only gate, which reports `sealed`,
`unsealed` or `none`: an `unsealed` claim is refused with the gate's reasons, a `sealed` one attaches,
and `none` attaches as an ordinary document. The gate runs on the bytes in the same workspace hold as
the Artifact check, so a hand-forged file or one edited after sealing does not pass on the strength of a
recorded command line. A goal that loaded such a Skill may not mark itself complete while that delivery
is unattested (`goal_completion_refusal`).

**7. Re-verifying an ordinary artifact is not done, and is a real gap.** Attestation is evidence, not
proof: a hand-forged document, or one edited after the validator saw it, is still attested because a
command in the Run executed the verifier. Running the declared verifier against the *delivered bytes*
and recording its outcome would close that gap, but it needs a durable record of those bytes and a
policy for what a failure does to an already-succeeded Run. Only the declared sealed artifact is
re-verified, only on the attach path; the durable per-Artifact attestation is unchanged.

## Considered options

**A reader-time `require` mode that withholds an Artifact whose verifier claim the records cannot
confirm.** Rejected. A deployment setting must not reach back into
Answers already served: the derivation runs when a reader asks, so turning it on would hide files earlier
Runs had already handed over, though nothing the Run did was wrong. The failure would also be silent and on
the wrong side: a Run finished, its files existed, and the reader, not the Agent, would meet the refusal,
when the Agent could no longer correct anything. A gate placed after delivery is not a gate, it is a
disappearance. If a deployment later needs a delivery contract, it belongs at publication time and to
the Run, not to a reader's read of an Answer that already exists.

**A separate delivery contract, claim and finalization gate.** Rejected, as the three activation
schemes in the context were: each re-derived a verdict the attestation already carries and added a
second judge of delivered bytes.

## Consequences

- A reader can see on every artifact whether the Skill's verifier was recorded and which declared
  reads the Run skipped; the record says evidence, not proof.
- A Skill that declares no verifier publishes no record beside its artifacts, unless a declared read
  is missing.
- One source of truth (the Skill's frontmatter) and one derivation (the Run's durable records) replace
  three activation schemes, a claim format, a gate process, a results field and a transport surface.
- The evidence-not-proof gap remains visible in this record for every artifact except the declared
  sealed one.
