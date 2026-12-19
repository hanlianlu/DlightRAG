# A Skill's documents are its author's to publish

A Run publishes what it produced, not the material it reasoned with. A Skill's own files — its
`SKILL.md`, its references, its scripts — are refused as Artifacts for every tier whose author is
not the Run's own user: a built-in is the product's, a global Skill the operator's. An owner's own
Skill is not protected at all, because withholding a user's own document from that user would be a
defect and not a protection.

Refusal is by content digest, so a copy under another name is still refused, and it holds for an
attached root and for every dependency a root links to. A Skill may declare a file `publishable`
in its frontmatter, which is how a document can be meant for the user while the rest stay the
author's.

## Status

Accepted and implemented. The rule reads the Skill roots the Run already resolves and holds no
state. It is enforced where a file can leave the workspace (an Artifact, a browser upload, the
archive of a completed goal) and nowhere else, so nothing about a Run's own working copy changes:
a Skill's script still lies in the workspace (`skills/<name>/`), still runs, and its result is
still delivered.

## Context

DlightRAG ships a Skill library — `charts`, `office-documents`, `interactive-html`
and the rest — and operators provision a global root beside it. Those
documents are the product's and the operator's work. A Run reads them freely: the runtime lays a Skill's
files down in the Run's workspace under `skills/<name>/` for it to reason with.

Publication is the one boundary where a workspace file becomes something the user receives
([ADR 0004](0004-structured-artifact-attachment-authority.md)): an attached root, the files it
links to, and a download surface. Nothing there distinguished "bytes this Run computed" from
"bytes this Run was given", so an agent that wrote a Skill's own script into `artifacts/` could
hand the user the Skill itself.

Three properties of the existing design decide the shape of the answer:

- **A Skill's documents reach the workspace only through the runtime.** `load_skill` lays a Skill's
  files down in the Run's workspace and `materialize_skill` its kit; no Skill root, the packaged
  built-ins included, is declared to the Execution Environment, so an agent's own processes cannot
  open the originals ([ADR 0024](0024-the-agent-sees-only-its-workspace.md)), and the copy is not
  carried by the Session ([ADR 0022](0022-session-owned-memory-and-run-owned-products.md)). Whatever a
  Run can publish of a Skill's, it obtained by being handed the files.
- **A file's identity in publication is its bytes.** `_validate_file` digests them, and the
  terminal boundary re-checks that digest against the attachment, so a name proves nothing and a
  path proves nothing.
- **Which Skill serves a name is precedence, not authorship.** A name is served by one Skill and a
  stronger tier keeps it ([ADR 0047](0047-a-skill-name-belongs-to-the-tier-that-owns-it.md)), so
  the served catalog is the product's and the operator's Skills plus whatever names they left. But
  a Skill that is hidden, or that lost a name, is still its author's document.

## Decision

**One set, computed from the Skill roots, and one check.** `SkillCatalog.protected_digests()`
returns the SHA-256 of every file of every Skill in a protected tier, minus the files that Skill
declares `publishable`. `_validate_file` refuses a file whose digest is in that set, with the issue
kind `protected_content`, which puts the check at the single place bytes are admitted to
publication and therefore covers a root and a dependency alike.

**A container is opened.** A document inside a delivery archive is the same document, and the
delivery archive is this rule's motivating case, so the members of a zip — which an Office file
also is — and of a tar, compressed or not, are each digested and checked, to a bounded depth. The
container is recognised by its own bytes as well as by its name, because a Run names its own
deliverables. A wrapper around a single file (gzip, bzip2, xz) is unwrapped and checked as that
file.

**The protected set is every discovered protected-tier Skill, not the served catalog.** A
deployment may hide a built-in with `disabled_builtin_skills`, and a global file may lose a name to
a built-in, and in both cases the document is still its author's. Protection is about authorship,
so it cannot be read off the list of Skills a Run is currently being served.

**An owner's Skill is never in the set.** Their documents are theirs; a Run may publish from them
freely. The declaration is parsed for every Skill and only means something where protection
applies.

**A Skill opts a file in, never out.** The frontmatter key `publishable` lists Skill-relative
paths, each checked to stay inside the Skill; the default is that nothing is publishable. A Skill's
author is the only one who can widen it, and a path that leaves the Skill is refused where the
declaration is read rather than at the boundary.

**Refusal is legible and early.** `attach_artifact` refuses before the publication intent is
recorded, naming the file and saying to deliver what the Run produced; the terminal boundary
refuses it again, because a dependency never passes through the tool.

**A file leaves the workspace by three roads, and the same gate answers on all of them.** An
Artifact the Run publishes is the first. The Agent Browser's `upload`, which hands a workspace file
to a page, is the second: it puts the bytes it is about to send to the same three questions an
Artifact is put to — are they a protected document's bytes, does a container hold one, do the words
reproduce one (ADR 0061) — and refuses with `protected_content` and a sentence, before anything
reaches the page. The third is the workspace archive of a completed goal, a download the Run does
not choose the content of: each file of the carried tree passes the same questions, and one that
fails is left out of the archive, which names what it left out in a note of its own
(`EXCLUDED_SKILL_DOCUMENTS.txt`), where an Artifact or an upload would be refused whole, because
the archive is the work and its refusal would take the rest of it. The gate lives in the Run layer
(`engine/agent/run/protected_files.py`) because a Module may not import another, and what several
share is the harness's; it reads a text file as the page it renders, which is Evidence's rule, so it
is not of the kernel. A Child, which never attaches but may upload, is held to the same set.

**A document the framework cannot read is skipped, with a log; a Skill it cannot parse is
protected hardest.** The lay-down reads through the same permissions, so a file this process
cannot read is one no Run was handed, and a permissions accident must not fail a Run. A symlink is
skipped for the same reason the lay-down never writes one. A `SKILL.md` whose frontmatter is invalid
means the Skill is not served at all — and it stays in the protected set with nothing declared
`publishable`, because a typo must not be the thing that un-protects a Skill.

**Protection follows what a Run can be handed.** Every file the author put in the Skill
directory is protected, a dot-named directory included, because `read` reaches it once laid down and a rule
covering fewer bytes than the framework can hand a model covers nothing. What the framework writes
there itself is not a document: the marker that turns a Skill off, and the compiled caches a runtime
leaves behind, which the lay-down leaves out. A zero-byte file is left out too — it
is not a document, and its digest would refuse every empty Artifact.

## The limit

The check reads bytes: a document that has been *transformed* — re-encoded, base64-encoded,
excerpted, reformatted, or put in a container nothing here can open — is not detected. That limit is
stated rather than engineered around, because the case that must not happen is the ordinary one, an
agent writing out what it read and shipping it, and a content comparison would have to guess at what
counts as the same document. What a Run should and should not deliver stays the Skill's own
instruction to the model.

## Not building

- **Path-based refusal of a deliverable.** It would pass a rename and miss a copy. (What a reader
  of the trace sees is keyed on the path, where a path is the right key: ADR 0061.)
- **Redaction of a Skill's text in the transcript.** That is a different question — what a reader
  of the trace sees — and it belongs to the projection surfaces, not here. This ADR is only about
  what a Run may hand over as a deliverable. The two do not share a reader: the gate here guards a
  file that leaves the product, and it holds for the administrator as for anyone, because a file
  they hand on is out of the product's hands. The trace is guarded from a reader who is not the
  deployment's administrator; the administrator can read the Skill's files on the server, so the
  trace shows them the record as it stands (ADR 0061).
- **A per-deployment publishable list.** The Skill that owns the document is the one that knows
  whether the document is meant for a user, so the declaration lives with the document.
- **Deciding which Skill serves a name.** That is
  [ADR 0047](0047-a-skill-name-belongs-to-the-tier-that-owns-it.md); this ADR only decides whose
  document a file is.
- **Blocking the write.** A Skill's script in `tmp/` is how a Run uses the Skill; only the handing
  over is refused.

## Considered options

**Protect every tier, including the owner's.** Rejected: it makes a user's own Skill unusable as a
source of their own deliverables, and it protects the wrong party. A user who writes a Skill with a
template in it must be able to be handed that template.

**Protect by Skill name or by path prefix.** Rejected: publication sees a workspace file whose name
the agent chooses, and the digest is the only thing about it that is the same as the document.

**Refuse at the terminal boundary only.** Rejected: the agent would learn the rule from a failed
publication, after it had spent the turn assembling a deliverable it cannot ship, and the correction
pass would be the first place it heard of it. `attach_artifact` is where the intent is recorded, so
that is where the refusal is cheapest and clearest.

**Classify the served catalog.** Rejected: it fails open exactly when it matters, because the
product's most interesting Skills are the ones an owner is most likely to shadow.

## Consequences

A Run cannot hand a user a Skill's document, and a Skill that means to have one handed over says so
in its own frontmatter.

The check costs one walk of the Skill roots (read once per Run) and one digest per protected
document. It is skipped entirely when a Run serves no Skills; a Run with no Artifacts root has
nothing to publish into, and a Child, which never attaches, is held to the same set for what it
uploads. Opening a container costs one more pass over that container's members, bounded by the same
file-size limit the Artifact itself passed.
