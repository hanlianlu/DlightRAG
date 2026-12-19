# ADR 0057 — a Skill names what a Run must read, and whether it did is a recorded fact

## Status

Accepted and implemented. A read is a fact about the Session, counted in the Session whose Runs made it.

## Context

A Skill is progressive: its hub is loaded first and its references are loaded on demand, and the
hub tells the model when each is due. Whether the model then reads them cannot be assumed: a model
tends to read an imperative placed in the hub at the point of use ("before writing, read
`references/x.md`") and to skip the references that are only there to be consulted, and a Skill that
says "read this" has no way to learn which happened unless the record holds the fact.

The record has to hold it itself. A tool call's durable event carries a subject and the facts the
settlement states, so which file a call answered, and how much of it, is only knowable if the call
states it. The Session transcript, which does hold the arguments, is not a record a transport-facing
read exposes whole (the attestation derivation in `application/provenance.py` names the same limit
for a command line), and a score taken from a transcript's bounded tail is a lower bound that says
nothing about the rest of a Run. So a Skill could say "read this", a Run could skip it, and nothing
anywhere said which had happened.

Three properties of the design decide the shape of the answer:

- **A Skill's documents are files `read` pages by line, not by the model.** A Skill's files lie in
  the workspace under `skills/<name>/` ([ADR 0024](0024-the-agent-sees-only-its-workspace.md)),
  laid down when `load_skill` activates the Skill, and a `read` page is bounded by lines and bytes
  (2,000 lines or 50 KiB, `TOOL_RESULT_MAX_LINES` and `TOOL_RESULT_MAX_BYTES`), the same for every
  model, so how much of a document was read is a count of lines.
- **A model that is told to read a card may have read it a Run ago.** A goal's rounds, a compaction
  and a restart all continue one conversation, and a card read in the first round is in the
  conversation's record for the rest. A count that is the Run's makes every round read the cards
  again, and a derivation that is the Run's accuses a round that had no need to.
- **An attestation is evidence, not proof, and is never a gate.** `application/provenance.py`
  derives, from the Run's own durable events, whether a Skill's verifier ran
  ([ADR 0058](0058-a-skill-declares-the-verifier-of-its-delivery.md)). A second kind of finding
  must not change what the product withholds.

## Decision

**1. A Skill declares what must be read.** `SKILL.md` frontmatter takes an optional
`required_reads` list:

```yaml
required_reads:
  - path: references/fragment.md        # one Skill-relative file that must be read, OR
    when: before writing the fragment   # the step or condition, in the author's words
  - any_of:                             # several files; reading ANY ONE satisfies the entry
      - references/example-brief.html
      - references/example-dashboard.html
    when: before writing, the example nearest the request
```

Each entry is a mapping of exactly `when` and one of `path` (one file) or `any_of` (a non-empty list
of at most 8 files, no duplicates). `when` is required text, collapsed to one line and at most 120
characters. Every path is Skill-relative, passes the same check as `publishable` and `attestation`,
is normalized (`./x` is `x`), and is not `SKILL.md`: the hub is what loading the Skill hands over,
so requiring it would be requiring the load. A Skill declares at most 16 entries (`_MAX_REQUIRED_READS`)
and at most 20,000 tokens of required reading in all ([ADR 0048](0048-skill-document-size-follows-the-industrys-rules.md)).
A key outside `path`, `any_of` and `when` is refused, because a typo (`paths:`, `whn:`) would
otherwise be a declaration that silently declares nothing, and a Skill that believes it requires a
reading and does not is the failure this field exists to make visible. Any violation is a
`SkillFrontmatterError` that names the entry and the rule.

Like `attestation`, `required_reads` is a claim the Skill makes about itself, so a declaration naming
a file the Skill does not carry is refused where it is made: discovery does not serve the Skill (it
stays the tier's document and stays protected, like one whose frontmatter fails), and
`publish_skill` rejects the payload. So is a declaration the activation cannot state (below): the
digests of its documents must fit a result's facts (`_activation_oversize`), which is what bounds
how many paths a Skill names.

**A required read is a gate card.** What a Skill declares is a short document that states the gates
for one step, the passing shape for each, and where the deep reference's sections are; the deep
reference is lookup-only and is never declared. A declaration no Run can finish stops being a check
and becomes noise, so the reading is bounded by tokens and not by what the references happen to
weigh. A Skill should not declare what it ships as a starter for the Run to copy: a `cp` is no read
(decision 3), so the starter cannot mask an unread declaration.

**2. Two tools state what a judgment needs, on their durable settlement.** `read` knows nothing of
Skills. A successful `read` of a file states, among the bounded `facts` its settlement carries (which
the durable `tool_end` event keeps), `path`, `line_start` and `line_end` (the lines the call put in
front of the model, 1-based and inclusive), `total_lines` and `sha256` (the file as it stood). A page
the runtime spilled for its size leaves the model a preview and states no line; a failed call states
none; a shell's `cat` is no `read` and counts for nothing. A `read` page the runtime cut to the
model's residual capacity (`observed_truncated`, set on the event itself) is a prefix of the lines it
states, and the derivation voids it.

`load_skill` states the **activation**: `skill`, `tier` (built-in, global or owner), `skill_md` (the
digest of the SKILL.md the Skill carries), `required` (path to digest, for each required document, as
the Skill carries it) and `body` (whether the call handed the model SKILL.md's first page). The
digests are the Skill's own bytes, so they are the text a read of a copy is compared with.
`engine/agent/skill_reads.py` reads a path under `skills/<name>/` as that Skill's file and holds both
facts' parsing, so the Run's delivery ledger and the attestation derivation take them from one place.

**3. A document is read iff the Session's `read` calls covered its lines at the activation's digest.**
The `read` calls of the Session that returned lines of one version of a file (one `sha256`, the one
the Skill's latest activation recorded for it) must cover line `1` to `total_lines` with no gap
(`documents_read_to_end`). A copy a command changed has another digest and is not the Skill's text,
so reading it, however whole, is no read; so is a page of the version a Skill replaced when it was
upgraded (a later activation records the new digest). The rule is the whole document, and not "the
first page", because a rule that credited an opening would credit a reader that stopped there; the
cards a Skill requires are short enough to read whole. Section-level rules were considered and
rejected: the card is the section. The count is the Session's: a read in an earlier Run counts,
across compaction, goal rounds and a restart, because each Run begins by reading the Session's
earlier Runs' durable events back (`session_skill_records`), and the attestation of a Run reads the
Runs before it the same way (`read_session_record`), so the in-loop preview and the reader's record
apply one rule to one set of records (`SkillRecord` in `engine/agent/skill_reads.py`).

**4. The derivation reports unread declarations as evidence beside the verdict.**
`derive_run_attestation` computes `required_reads_missing` for the Skills the Run loaded. It is
**`None`** when the records cannot settle it: the log is incomplete or pruned, a load cannot be
named, a loaded Skill is no longer in the catalog, no loaded Skill declares a read, or a loaded Skill
that declares one has a load in this Run that states no activation. That last case is every Run
recorded before the activation was stated: what its Skill was activated with is not known, and a
read cannot be compared with it, so the Run is not judged and not accused. Otherwise it is a tuple
of the entries not satisfied, **possibly empty**, and `[]` says every declared read was read to the
end in the Session. `None` and `[]` are never the same answer, and a client draws `None` as no line
about reads at all.

It is evidence, not a gate. It changes neither the verdict's status nor its reason. A Run that
skipped a reading its Skill asked for is not thereby unattested, and an Artifact built without it is
not thereby withheld. The record carries it as `required_reads_missing: null | [{skill, paths, when}]`.

**5. A Skill with no verifier still publishes a record when reads are missing.** A verdict that says
only "the loaded Skill declares no verifier" publishes no record beside an Artifact, because that is
a fact about the Skill and not the file. A Skill such as `interactive-html` declares no verifier and
declares a required read, so the stamping rule is: publish the record when the verdict makes a
verifier claim, or when `required_reads_missing` is non-empty (`ArtifactAttestation.publishes_record`).
That is what makes a skipped reading visible on the HTML report the Run built without it.

**6. The reader sees one neutral line per missing read, and the Answer draws the Run's record once.**
The record draws `not read: <path> (<when>)` for each entry, `<path>` being the entry's paths joined
with " or " (and `; declared by <skill>` when the declaring Skill is not the attesting one). It is drawn
in the same neutral tone as `unknown`, with no alert role. When the record exists only because a read
is missing (its reason is `skill_has_no_verifier_contract`), the lines are the whole record: the Skill
made no verifier claim, so the reader is not told "Not attested".

`stamp_projected_artifacts` puts the same record on every Artifact of a Run, so drawing it inside each
Artifact would say one Run-level sentence as many times as the Answer lists files. The Answer draws
it once, under the placements it covers (`artifactDeliveryRecord`), as one line and one disclosure:
the verdict, then the folded evidence. The reason and the per-read lines are the evidence, so they
fold under the control, labelled with the count ("N reads skipped") when reads are missing and
"Details" when only the reason or the verifier is, and opening it draws them exactly as the server
published them. The Inspector's Run overview draws the same record in its delivery card. The
per-Artifact badge remains where a surface draws one Artifact by itself (the Artifact Canvas), and it
draws the status alone: the Canvas is the file a reader opened, so the reason and the per-read lines
wait on the Answer's record rather than crowding the surface that shows the file. A withheld Artifact
is outside the record's line: its own issue already names why it was withheld. The record keeps no
alert role and no failure tone.

**7. The model is told only what is true, with the path it can read.** The delivery preview an
`attach_artifact` result carries says what this attempt and the Session's earlier Runs recorded, and
the pre-delivery checkpoint ([ADR 0058](0058-a-skill-declares-the-verifier-of-its-delivery.md)) says
the same lines; both name a required document only while it is not read. A goal round's instructions
say that a required read counts for the whole conversation once `read` has reached its last line.
Each `not read:` line names the path from the workspace root (`skills/<name>/<path>`) and says that a
`read` to the last line is what counts. The preview also names the files of an activated Skill that a
command changed (their digest is no longer the activation's) and says that `load_skill` puts the
Skill's own copy back; it only says so. A `load_skill` of a SKILL.md the conversation was already
handed lists the files and does not repeat the text, so a goal's round does not pay for it again; it
says the page is not sent again and that, if it is no longer in the model's context, `read
skills/<name>/SKILL.md` first. Three facts decide whether the text was handed, and all three are the
settlement's, never the Tool's: the page was not cut to the model's residual capacity
(`observed_truncated`, which the settlement carries into the in-loop ledger as the durable event
carries it), the call was not a Child's, and no compaction summarized the turns that held it. A
compaction the Run commits forgets every page handed over (`SkillRecord.void_shown`), because the
entries its boundary kept are not at hand; a Run that continues a branch that was compacted forgets the
pages handed over before the boundary, which it tells by the entry of the Session each settlement
states (`entry_sequence`), and any page whose entry the record does not state; the load after it sends
the page again, and the activations and the reads stand, since a read is of the file and not of the
context.

**8. A Skill may declare a record of how the Session reached the public sources it cites.** A report
that cites a filing says nothing of whether the Run opened it or only met its name in a search
result's excerpt, and the reader should know which. Whether a source was read is the same kind of
fact as whether a document was, a fact about the Session; but a Skill's script, which runs in the
workspace, cannot reach the Run's Evidence or its Resources where that fact is. So the runtime writes
it where the script can. It is a declaration and not a check: nothing is refused, withheld or changed
because of it.

- **A generic declaration.** A Skill's frontmatter may carry `source_access: artifacts/<name>.json`,
  a workspace-relative JSON file under `artifacts/`. Discovery refuses any other path, and a path the
  Skill's own `subject.record` already names.
  A Skill that declares none has no file made for it, and the harness names no Skill's file.
- **The content.** `{"resources": [{"url", "resource_id", "access", "given_urls"?}]}`, a row for each
  public source, sorted by `url`. `access` is the furthest the Session reached the source: `read`
  (`read_resource` registered a window of its original as Evidence, or `view` put its pixels before
  the model), `copied` (`materialize` copied it into the workspace and it was never read), or
  `excerpt` (a search admitted a passage of it and nothing more was done). A source the Session never
  met is not in the file: whoever reads the file says it was not seen. Only a Resource with a public
  address is listed (an upload, a spilled output, a capture whose URL
  [ADR 0005](0005-public-web-resource-acquisition.md) keeps private have none). `url` is the Resource's
  own address in the registry's form, and `given_urls` the other addresses the Run named it by (the
  address before a redirect), so a reader that cites that one finds it. A source whose search hit
  registered no Resource has a null `resource_id`.
- **Where it is known.** Evidence already holds each passage a search admitted, which is what an
  `excerpt` is. A tool that reads the original or copies it states so on its result
  (`ToolEffects.reached`, from `ResourceRegistry.reach`), and the Evidence ledger keeps the statement
  beside its passages (`EvidenceLedger.note_reach`; its durable state carries it under `reaches`,
  absent when there are none). The count is therefore the Session's, as a required read's is: it
  survives a new Run, a goal's rounds and a restart, and follows the branch a fork continues. A
  Child's reading counts as the Run's own, as it does for a required read: a Child notes it in its own
  ledger, and the parent's ledger takes it in when the Child's outcome is adopted. Which Skills have a
  file to keep is the Session's too, the Skills this Run loaded and those the Session's earlier Runs
  loaded (`DeliveryLedger.source_access_paths`, restored by `SkillsBundle.restore_session_source_access`
  from the same events as the activations).
- **When it is written.** The composer wraps every tool in `recording_source_access`. After each call
  of the Run's own Session, once a Skill that declares a file is active, the file is rewritten to the
  Session's record, in source order, unless the workspace already holds exactly that. It is the
  workspace write `write` makes, so the quota holds it and the file joins the inventory the call
  reports. A Child Session writes none. A record that cannot be written (a latched workspace, a quota,
  a directory in its place) is a stale file and a log line, never a failed call; a hand edit is put
  back at the next call.
- **What it does not touch.** The path is not under `skills/`, so no reader mask or withholding rule
  applies to it, and no rule of `write` or `edit` changes for the other files of `artifacts/`. The
  runtime attaches nothing: `attach_artifact` takes the paths the Run names, so the file leaves with a
  Run only if the Run puts it in what it attaches.
- **Known limits.** `view` counts as a read because the original's pixels were put before the model. A
  capture the Agent Browser made is listed under the address it is cited by, and none where its URL is
  private. A source whose Evidence was recorded before reaches were stated reads as an excerpt, since
  nothing records that it was read. A Resource an earlier Run read and a later Run adopts by handle has
  no public address in the later Run's registry, so only the earlier Run's note speaks for it.

## Consequences

- A Skill's own statement of what must be read is a checkable claim: the record states, per Run,
  which declared reads the Session covered (`required_reads_missing`), from the event stream and not
  from a transcript heuristic.
- A Skill whose required document is a script run from the workspace has not "read" it in this
  sense, and should not declare it; the rule is about text put in front of the model.
- A spawned child's tool events are published through the parent Run's sink under the parent's run
  id, with the child's own call ids, and each carries the Child's session id
  (`child_session_id`). A document a Child read counts as read by the Session: its text was put in
  front of a model of the Run, and the ledger a Child composes with is the Run's. That a Run that
  delegated the reading is credited with it, even when the model that wrote the Artifact never saw
  it, is a limit of the record. What a Child was handed of a SKILL.md is not counted as handed to the
  Session's own model: the repeated-text rule keys on the events without a Child's id.
- A recorded read is evidence that the text was put in front of the model, not proof that the
  model attended to it. Like every record in the attestation, it removes the silent case, a Skill
  that says "read this" and a Session that never opened it, and nothing more.
- The digest says the file is the Skill's own as it was activated, which is what a command that
  edits a card cannot fake: `bash` is not fenced, a Run can change a card, and a read of the change
  is no read. A second activation puts the Skill's own copy back, and only a read of that counts.
- The Session's earlier Runs are read back from their durable events, so a Run whose events retention
  has trimmed shows no reads: a Run that continues such a Session is told a card is unread and reads
  it again, which costs one card and accuses nothing, since the read it then makes is its own record.
- A Run recorded before the activation was stated is drawn as not judged: the cost is that a
  historical Answer says nothing about its reads, and the alternative was a line that says it
  skipped what it may have read.
- `interactive-html` declares one gate card, `references/fragment.md`, to be read before the
  fragment is written.
