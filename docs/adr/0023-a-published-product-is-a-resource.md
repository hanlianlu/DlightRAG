# A published product is a Resource, and memory is a path

Reading something again is one surface with two address forms. `read(path=…)` names a
file in the calling Run's working copy, which is where mutable memory lives;
`read_resource(resource_id=…)` names immutable bytes, which is what everything else is.
A Published Artifact is the second kind, so a conversation can keep working on one
deliverable without products becoming editable files.

## Status

Accepted and implemented. It extends [ADR 0013](0013-lineage-adoption-of-earlier-run-resources.md)'s
adoption to published products and records the model that keeps the extension from
becoming its own subsystem.

## Context

DlightRAG has a re-readable vocabulary: an Evidence citation handle, a committed Spill,
and a fetched Web body are all digest-addressed bytes a later turn can name, and the
Context Projection renders them into the summary's `durable_handles` so the handle
survives the prefix that taught it. Adoption ([ADR 0013](0013-lineage-adoption-of-earlier-run-resources.md))
lets a later Run of the same Agent Session read an earlier Run's bytes, gated by owner
and Session stamp.

A Published Artifact is durable too, and its bytes are content-addressed with an address
that already exists: publication mints `artifact-<sha256(path)[:20]>`, and both the
Answer's own references and the browser read surface use it. Without a Resource row
recording it, an entry in the adoptable declaration, and a handle the model is given, a
later turn of the same conversation has no name for *the version that was published*. The
path in the Tool receipt names whatever a working copy holds at that path now: a Session's
carried files include the Run's `artifacts/` tree, but a later turn may have edited the file
since, may have worked from a Fork Point that holds an earlier one, or may be a turn whose
working copy holds none. Nothing here needs a *new* address space: the missing pieces are a
registration, one declaration entry, and naming the handle.

The obvious alternative is to let the working-copy path stand for the product, as memory's
path does. That would make the product a mutable copy of itself, whose provenance is the copy
rather than the answer that produced it, and it would put deliverables under
last-settled-wins, the property memory is allowed to have and a user-facing product is not.

## Decision

**A Published Artifact is a Resource.** Where its bytes land (the fenced publication
transaction, beside the blob and the Run's Artifact row) it also records one Resource
row of kind `published_artifact`, stamped with its Agent Session, carrying its blob
digest, presentation, Artifact path and the sources it was built from
([ADR 0052](0052-a-deliverable-carries-what-it-was-built-from.md)). A publication with
no Session stamp registers no Resource: it is a Run-owned product that no later turn may
adopt, which is exactly what "no conversation owns it" means.

**Adoption is declared once.** The set of adoptable things is one engine-owned
declaration of (capability, resource kind) pairs, `ADOPTABLE_LINEAGE_KINDS` in
`engine/agent/run/execution/lineage.py`, and both the adapter's lineage read and the
loader's gate derive from it. Adding a re-readable kind is therefore one line where the
kind is written, not a matching pair of edits in two layers.

**A handle is whatever its minter declares it to be.** The handle families are declared
once, where handles are modeled (`RESOURCE_HANDLE_PREFIXES` in
`engine/agent/run/resources/models.py`): the registry mints `res-…` for prepared,
fetched, evidence-backed, and spilled bytes, publication mints `artifact-…` for a
product, and the alias binder that makes an adopted handle readable accepts every
declared family. Matching on one family's literal would leave a taught product handle
unreadable after adoption, because the alias would be bound to nothing, so the
declaration is the only place a family is named.

**The handle is the address publication already mints.** The deterministic Artifact
address (`artifact_resource_id`) is what the Tool returns in its receipt, what the answer
references, what the browser serves, and what a later turn names, so the model holds a
usable handle as soon as it attaches a deliverable, without asking whether the
publication row exists yet. The summary's handle list keeps one composer
(`compose_durable_handles`) with a reserved share per non-Evidence class (spills, then
products, then Evidence), because the omitted handle is the expensive failure and a
retrieval-heavy Run must not crowd either class out.

**Memory stays the other leg, and the axis is mutability.** `path=` addresses mutable
memory: Session-owned bytes materialized into a Run's working copy and promoted at Tool
settlement, where last-settled-wins is the right semantics
([ADR 0022](0022-session-owned-memory-and-run-owned-products.md)). `resource_id=`
addresses immutable bytes: adopted under the consuming Run's fence, where an adopted
version is the consuming Run's own copy and no writer can rewrite what a user already
downloaded. Ownership then needs no new rule (the Session decides reachability, the Run
decides authorship), and notes, Evidence, spills, fetched bodies, and products are all
reached through the two read tools, `read` for a workspace path and `read_resource` for
a handle.

## Consequences

A conversation can iterate on one deliverable: read the published version by handle,
restore it for editing, edit it in the working copy, attach again, and publish a new
version, each keeping its authoring Run, digest, Evidence, and place in the conversation.
An unchanged earlier version is published again in one call,
`attach_artifact(resource_id="artifact-…")`, which restores its bytes (and the files it
was built from) to the workspace and attaches them. An Answer never links an earlier
Run's Artifact in place: that link would die with the earlier Run, while the new row pins
the same content-addressed Blob and costs no bytes. A fork shares its Session, so it
inherits that reachability; another conversation, or another owner, cannot reach the
bytes at all.

Retention still bounds the original: the Resource row cascades with the authoring Run,
so the handle stops resolving once that Run is pruned, and what survives is the copy a
later Run adopted before then. That is the same best-effort shape as every other handle,
and it is the reason the handle is rendered into the summary rather than left in a
receipt that compaction will cover.

The taught call is `read_resource(resource_id=…)` for every product
(`artifact_read_call` in `engine/agent/run/published_artifacts.py`), and one function
renders it for the receipt and the summary. A product whose type has no conversion route
is read by decoding the adopted bytes. One whose type routes to a converter is read
through its conversion view, because an adopting Run refuses to convert retrospectively:
publication converts such a product itself (`publication_views`), with the converters
and limits a read uses, and records that view with the product, so the adopting Run reads
the publishing Run's own view and still converts nothing. A product publication could not
convert publishes without a view, and a later `read_resource` of it refuses, as for any
convertible document without one.

A read of an adopted resource demands the earlier Run's own conversion view only when
reading it here would convert it (a suffix or MIME with a conversion route). A published
Markdown report or a fetched text page has no route, so it is read by decoding the
adopted bytes; demanding a view for those would refuse the very call this decision
teaches.

Residual risks, recorded rather than solved: the receipt names a handle before the
publication exists, so a Run that attaches a deliverable and then fails or is cancelled
leaves a handle that resolves to nothing, which is honest but worth knowing; a product
published with no Session stamp (a caller that names no conversation) is registered as no
Resource and stays unadoptable; and adoption widens reach only for bytes, not for the
presentation, so a later turn can read a product's content and re-publish it but cannot
re-attach the earlier presentation without attaching again.

## Considered options

- **Let the working-copy path stand for the published version.** Rejected: it makes a
  product a mutable copy with copy provenance, and puts deliverables under last-settled-wins.
- **A separate Artifact read tool or endpoint for the agent.** Rejected: a second
  address space for something the existing read surface already addresses, and a second
  thing to keep in the summary's handle list.
- **A field on the Artifact row alone, read by a dedicated path.** Rejected: that is
  bespoke wiring; the product's bytes are already in the blob plane, so the only missing
  statement was that they are a Resource.
- **Widen adoption to every resource kind.** Deferred rather than rejected: Evidence
  handles already travel the citation path, and widening reach without a reader that
  needs it would make the adoptable set an accident of what happens to be registered.
