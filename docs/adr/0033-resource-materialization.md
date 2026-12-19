# Resource Materialization

A Run's Resources and its Agentspace are two planes, and nothing carries bytes
from the first to the second unless the Agent asks: `bash` cannot open a CSV the user
uploaded or the Agent downloaded. `materialize(resource_id | url, path, format)` copies a
Resource's admitted original bytes, or with `format="markdown"` the extracted text a
read sees, into the Agentspace as an ordinary file, accounted exactly like `write`. The
Resource stays immutable and citable; the copy is work. The tool exists only with
execution `sandbox`, and every Child inherits it.

## Status

Accepted and implemented. It does not reopen
[ADR 0023](0023-a-published-product-is-a-resource.md)'s refusal to carry a product
into the Agentspace by itself: a copy happens only when the Agent asks for one, and
that decision's axis holds, with `resource_id` addressing immutable bytes and
`path` addressing mutable work.
[ADR 0024](0024-the-agent-sees-only-its-workspace.md)'s process view and
[ADR 0025](0025-a-child-inherits-capability-not-authority.md)'s capability line
apply to the tool unchanged.

## Context

Two planes hold a Run's material. The Resource plane holds what the Run admitted
(uploads, fetched Web bodies, adopted Resources, and with [ADR 0032](0032-the-agent-browser.md)
captures and downloads) as owner-scoped, digest-addressed Blobs
([ADR 0010](0010-separate-run-blob-plane-from-operational-state.md)) behind one read
surface ([ADR 0016](0016-one-run-resource-read-surface.md)). Its bytes are
immutable, a Resource can be Evidence, and a later turn can adopt it
([ADR 0013](0013-lineage-adoption-of-earlier-run-resources.md)). The Agentspace
is the Run's mutable working copy: the only filesystem the Agent's processes can see
(ADR 0024), and the one publication reads
([ADR 0004](0004-structured-artifact-attachment-authority.md)).

Nothing else crosses from the first plane to the second:

- `read_resource` and `view` return bounded text windows and budgeted pixels to the
  model, never a file (`agent_modules/resources/tools.py`).
- `write` (`engine/agent/tools/files.py`) takes the whole file as UTF-8 `content`.
  The only way to move a Resource's bytes with it is for the model to re-type the
  Resource's text, one bounded window at a time, and a binary file cannot be moved
  at all.
- `bash` runs in a Run Sandbox that mounts only the Agentspace and the declared
  read-only layers, with no application credential in its environment (ADR 0024), so
  it cannot reach the Blob plane.
- The shell is told that knowledge-base documents are never files in the Agentspace and
  that a Resource becomes one only when `materialize` copies it
  (`WORKSPACE_FACT` and `MATERIALIZE_FACT`, `agent_modules/environment/module.py`).

So `bash` cannot process an uploaded or downloaded CSV. Re-typing its text would not
help: what `read_resource` returns for a CSV is MarkItDown's view of it, which collapses
line breaks inside a cell and pads short rows
([resource reading](../resource-reading.md#conversion-routes)), not the file. A CSV the
Agent downloads through the Agent Browser in order to compute with would be a Resource
the computing tool cannot open.

## Decision

**One tool copies a Resource into the Agentspace.** `materialize(resource_id | url,
path, format)` writes a Resource to an Agentspace path. `format="original"`, the
default, writes the bytes it admitted, byte for byte: an upload's bytes, a Web
snapshot's bytes, a browser download's bytes, a capture's HTML.
`format="markdown"` writes the extracted text a read of it sees, so a process can
`grep` all of it with a regular expression; the copy of a PDF or an Office file is that
text, not the file. Its lines are the lines `read_resource` counts (a line ends at a line
feed and nowhere else), so a line `grep` finds is read, and cited, with
`read_resource(offset=…)`. An `original` copy's lines are whatever its bytes hold. A Web
Resource's `original` copy is its direct-fetch snapshot; the Agent Browser's rendering is a
representation, not bytes the Resource admitted
([ADR 0032](0032-the-agent-browser.md)).

Acquisition is on demand and takes the same path as `read_resource`: a `url` registers a
Resource under the same public-host policy, a link nothing has read, such as a search hit,
is fetched, and a refusal reads as `read_resource`'s does. The product's restore of held
bytes (a bare handle and no format, `ResourceRegistry.admitted_bytes`) never fetches or
converts: a Web Resource it holds no snapshot of is refused.

**The planes stay separate.** The Resource remains the immutable, citable original;
the copy is mutable work with no provenance of its own and is not read evidence. A
citation names the Resource, never the file, and comes from a page `read_resource` returned.
What the Agent computes from the copy is the Agent's work over a cited source, as any
computation is. A file built from the copy and published is a new product with its own
provenance under ADR 0004 and ADR 0023, not a re-publication of the Resource.

**It is accounted exactly like `write`.** The destination resolves as a `write` path
does: rooted in the Agentspace, never through a symbolic link, and never under `skills/`,
the read-only copy of the activated Skills. The Agentspace integrity latch refuses it as
it refuses `write`, and it holds its path through the same access scheduler.
`ExecutionEnvironment.write_bytes` admits the bytes against the Agentspace quota and
refuses them with the quota error, and the settlement carries the Agentspace Inventory
fact `write` emits: path, size, mode, and digest. It replaces a file already at the path,
as `write` does, and under `notes/` it declares a Session Note by
[ADR 0022](0022-session-owned-memory-and-run-owned-products.md)'s path rule, inside that
plane's own budget. It is not read-only, so each call runs alone
([ADR 0029](0029-read-only-calls-run-at-once-and-settle-in-source-order.md)), and its
replay policy is `never`, as `write`'s is. The result is a receipt only:
`materialized <resource_id> to <path> (<media type>, <n> bytes)`, naming the Resource's
canonical handle. The bytes pass through the application process and never enter model
context.

**A handle resolves as it does for `read_resource` and `view`.** The same Resource Handles
and aliases resolve. A lazily held upload loads as it does on its first read and
spends what that read spends. An earlier turn's Resource is adopted first under
ADR 0013, which needs only its bytes, as `view` of a PDF does, except that a
`markdown` copy needs the conversion view the earlier Run stored, because converting
it here would record a parse the earlier Run never had. An unknown handle gets the one
refusal `read_resource` and `view` give.

**It exists only with execution `sandbox`, and only in a Run that holds Resources.**
With `disabled` there is no Agentspace, so the tool is not composed. The Environment
Module declares it beside `write` when the Run can read Resources.

**Every Child inherits it.** Copying bytes into the Run's shared working copy is
capability, not authority (ADR 0025): the tool is in no Module's child exclusions, so a
Child holds it by default. A Child copies into its own `tmp/children/<child session id>/`
scratch by the same convention as any other file it writes.

## Considered options

- **Expose the Resource plane as read-only files.** Rejected. ADR 0024's allow-list
  is code, the Blob plane is chunked PostgreSQL `BYTEA` rather than a filesystem
  (ADR 0010), and a standing view would make every Resource a file whether the Agent
  needs it or not.
- **Copy every upload into the Agentspace when the Run binds.** Rejected. It is the
  automatic carry ADR 0023 refused for products, it spends quota and time on bytes
  most Runs never compute with, and uploads load lazily by design.
- **Let `write` take bytes, base64-encoded.** Rejected. The bytes would pass through
  model context, which [security](../security.md#answer-resources-and-execution)
  excludes ("Full bytes never enter model context"), cost output tokens in
  proportion to their size, and fail on anything large.
- **Give `bash` a way to fetch Resource bytes.** Rejected. An application credential
  or a local endpoint in the shell's environment is the authenticated call back
  into the application that ADR 0024 keeps out of the Agent's reach.
- **Make `read_resource` write the file.** Rejected. `read_resource` is read-only and
  replayable (ADR 0029); a write would make it neither.
- **Download the source again with `curl`.** Rejected. It serves only public URLs,
  never an upload or a session-bound download, and it fetches content that may
  differ from the snapshot the answer cites.
- **Cite the Agentspace copy.** Rejected. A mutable file has no durable source
  identity; the Resource already has one.

## Consequences

The tool is composed beside `write`. Its description says to copy a Resource, or a url,
when a process needs its original bytes or all of its text to grep, that it fetches as
needed, that it returns a receipt only, and that the copy is not read evidence, so a
citation reads those lines with `read_resource(offset=…, limit=…)`. The current-state
documents describe it: [domain language](../domain-language.md) (Resource Materialization),
[resource reading](../resource-reading.md) (copying a Resource into the Agentspace),
and [security](../security.md) (the rooted file tools).

Residual risks, recorded rather than solved:

- A copy can be as large as the per-item admission bound (`max_attachment_bytes`,
  100 MiB by default). It counts against the Agentspace quota and, at publication,
  against the working-set limit (`publication.workspace_max_bytes`), so a Run that
  copies large inputs and then publishes can meet that limit at the terminal
  boundary.
- Nothing links a copy back to its Resource: a figure computed from an edited copy
  still cites the original.
- Parallel Children copying to one path are last-writer-wins, as ADR 0025 records
  for any write.
- An adoption made in order to copy an earlier turn's Resource spends this Run's
  attachment allowance, as one made to read it does.
- With `materialize`, an Agent steered by injected content can move an upload's whole
  bytes out in one step, through the sandbox's network access (under its egress profile)
  or the Agent Browser's `upload`, where without it only `read_resource`'s text windows
  were there to retype. This amplifies capabilities already accepted (a sandbox
  keeps network access under its egress profile,
  [security](../security.md#answer-resources-and-execution)), and the mitigations are
  the same.
- The word is overloaded. `ResourceRegistry.materialize` loads a Resource's bytes
  into the registry, and ADR 0013 calls adoption materialization; the glossary term
  Resource Materialization names only the copy into the Agentspace.
