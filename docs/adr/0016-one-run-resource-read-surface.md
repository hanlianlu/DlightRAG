# One read surface for a Run's stored bytes

Every byte one Answer Run stores is reachable through a single owner-scoped resource address: an accepted upload, a publication, and an image the run fetched, rendered, or adopted are all named by the `resource_id` their own registry recorded, and one reader serves them from the content-addressed blob plane. A conversation addresses the images its answers show through that surface, so a third-party URL expiring no longer breaks a stored answer. There is no positional attachment address.

## Status

Accepted and implemented. It is the read surface over the blob plane of [ADR 0010](0010-separate-run-blob-plane-from-operational-state.md) and over the Resources [ADR 0013](0013-lineage-adoption-of-earlier-run-resources.md) adopts.

## Context

A Run records bytes in two registries over one blob plane: `dlightrag_answer_run_artifacts` (the accepted input uploads and the publications) and `dlightrag_answer_resources` (what a worker fetched, rendered, or adopted). A browser that could reach only the first would show an uploaded image forever and a fetched one only for as long as its third-party URL lived.

That is the failure to avoid: an answer that renders figures from a third-party host writes the host's image URL into its own text. The run has stored the images (`dlightrag_answer_resources` rows with a blob digest and a recorded `source_locator` naming that exact URL), yet the browser would display the hotlink, which later returns 404. The screenshots in the conversation break while the bytes sit intact in Postgres, because the *address* in the answer text was never ours. URL expiry, not a service restart, is the cause.

Two facts shape the repair. First, the publication path already refuses a non-self-contained document ("Active HTML must be a self-contained single file"), so the artifact surface has no such leak; only the answer body has to follow the rule. Second, the id spaces do not collide: uploads are `attachment-<ordinal>`, carried-forward uploads `history-attachment-<ordinal>`, and resources `res-…`, `res-view-…`, or `attachment-occurrence:<entry>:<part>`, so one reader can resolve all of them without inventing new identity.

## Decision

**One reader, one address family.** `AnswerArtifacts.resource` (`application/answer/service/artifacts.py`) resolves an owned `(run_id, resource_id)` across both registries, accepted artifacts first, with a current upload taking precedence over a carried-forward one sharing its ordinal, then run resources. `open_resource`, `resource_size`, and `read_resource` stream, size, and read the digest it resolves. `open` and `size` for a Published Artifact delegate to the same primitive, so a published artifact is not read by a second implementation. An id another owner or another run registered resolves to nothing rather than leaking its existence.

**One browser address.** `GET /web/api/runs/{run_id}/resources/{resource_id}` and its `/thumbnail` variant serve the bytes (`WebConversationService.run_resource` and `thumbnail`), keep the download disposition for non-images, serve an SVG under an inert content-security policy, and derive thumbnails for image resources. The frontend never constructs these URLs itself; they are projected per turn (`run_resource_url`).

**Stored answer images are addressed on our origin.** For a run, `AnswerArtifacts.external_source_map` maps each recorded external URL (normalized the way admission normalized it, plus recorded aliases) to its resource id, and the browser projection (`rewrite_image_sources`) rewrites `<img src>` in an answer to the run-resource address. Only public HTTP(S) URLs that this run holds bytes for are rewritten: an unknown URL, a `data:` payload, a relative path, and a plain link the answer cites are all left exactly as the answer wrote them.

**No fetch on publication.** A URL the model wrote but never had fetched keeps pointing at the third party. The engine does not go and get it on the answer's behalf: a stored answer must stay a record of what the run actually read, and adding network work to the read path would put a third-party failure between a user and their own history.

**Rendered images are addressable too.** `view` output (`res-view-…`) is served by the same surface, which is what makes a conversation's images one system rather than two.

## Considered options

- **Widen the artifact route to serve resources.** Rejected: `/answer/{run_id}/artifacts/{resource_id}` names publications, and a canvas that lists artifacts would then advertise bytes the answer never published as its own.
- **Register fetched images as publications.** Rejected: it promotes run state into the answer's deliverables, changing what the artifact canvas lists and what a publication budget counts.
- **Keep a positional `attachments/{ordinal}` address and add a third family.** Rejected: two address families for one blob plane is the split that caused this defect, and the positional address stops meaning anything once a resource id exists. Old browser data paths get no compatibility alias.
- **Rewrite markdown at answer time so the stored answer is self-contained.** Rejected for now: it mutates durable answer text and the run's result contract, where a projection-time rewrite is reversible and leaves the record untouched. Revisit if exports or other viewers need self-contained answers.
- **Fetch missing images when the answer is published.** Rejected: it invents reads the run never performed, spends the deployment's reputation on third-party requests, and turns a missing image into a new failure mode on the write path.

## Consequences

A conversation's images survive on our own origin for as long as the Run's bytes are retained, which is the same promise its uploaded attachments always had; a third-party URL can no longer break a stored answer, and the browser stops leaking the reader's address to an image host. Rendered pages are reachable in the UI, and the artifact route and the resource route read through one implementation, so a future registry joins by resolving an id rather than by adding a route.

Retention is unchanged: a resource is pruned with its Run (the `run_retention_days` floor), and an answer whose bytes aged out shows a broken image. The rewrite is bounded work on read: only a succeeded answer that may name an external image costs a registry lookup, and only the rows of that one run are read.

Stop conditions, to revisit this decision rather than extend it silently: a stored answer rewritten to a resource that no longer resolves without the conversation saying so; the read path becoming a source of new third-party traffic; or a second registry appearing whose ids cannot be resolved by this reader.
