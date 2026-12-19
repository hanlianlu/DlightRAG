# ADR 0056 — an Answer places a held image by the Resource id its Tool named

Status: accepted and implemented.

## Context

The visual evidence an Answer could draw came from one place: the visual asset retrieval had
selected for a corpus chunk it cited (`evidence_images_from_sources`,
`src/dlightrag/engine/evidence/citations/media.py`). On a deployment whose corpus is empty that
list is always empty. The product is an agent product, though: a Run fetches pages with the
Agent Browser and views the pictures on them, and those pixels arrive in its context as
tool-result attachments.

Without a way to place them, an Answer could read a dozen photographs and show none of them: the
Agent described the pictures in prose, or copied the images into Artifacts it could attach.
`attach_artifact` hands the Model the placement syntax for what it attaches (`artifact_link()`,
`agent_modules/artifacts/publication.py`), and nothing gave a viewed image the equivalent, so a
picture the Run held had no address an Answer could name.

The plumbing for placement already existed. `answer_parts_from_markdown`
(`application/answer/results.py`) resolves `![label](evidence:<id>)` into an inline placement,
`build_answer_presentation` (`adapters/http/browser/presentation.py`) renders it, and the
run-resource route (`/web/api/runs/{run_id}/resources/{resource_id}`) serves any Resource a Run
holds. What had to be decided was **what makes a held image placeable**.

## Decision

**1. Placement is the selection rule, and it is the Model's.** A held image enters
`evidence_images` only where the Answer names it as `![label](evidence:<resource id>)`
(`held_evidence_images`). A Run holds every image on every page it read — logos, thumbnails,
furniture — so admitting them all would bury the Answer in furniture the reader never asked for.
Requiring the Model to name one keeps the judgement where it is: the Model knows which picture the
reader asked to see.

**2. Admission does not ask the Resource registry whether the id exists.** The registry
(`engine/agent/run/resources/registry.py`) is the in-process model of what a Run may **read and
view**; it is not the record of what a Run **holds**. Tool attachments are durable resources the
registry is never told about: a tool prepares pixels and returns them as `attached_resources`,
which settle as resource rows the run-resource route serves, while the registry is never asked to
admit them. Recovery skips `tool_attachment` rows when it rebuilds the registry
(`restore_registry_fetches`, `engine/agent/run/execution/restore.py`). So the ids a Run holds are
read from its stored rows (`held_image_ids`: resource kind `tool_attachment`, an `image/` media
type), which covers a viewed picture, a screenshot, a workspace image and a Child's attachment
alike. The invariant is one sentence: **a run-resource address
resolves iff the Run's own rows hold that resource, and that is the route's question, not
finalization's.** An id the Run holds no image for — mistyped, or invented — gets no record and one
logged warning naming it and the Run; the reader sees the marker's alt text rather than a broken
image.

**3. The id a Tool names is the id the Answer places, and it is the attachment's.** `view` of a
Resource (`resource_id` or `url`) ends each picture's text with the placement for the pixels it
hands over — `To show the reader this image: ![label](evidence:<attachment id>)`, built by
`_placement` in `agent_modules/resources/tools.py` — so the reader is shown what the Model saw, at
the size the Run decided, rather than the original the Run happened to fetch. Every branch of that
path (an image, a PDF page or overview page, an embedded image of a document) goes through one
`attach`, so no branch names an id it cannot serve. `view(path=…)` of a workspace image attaches
pixels too but names no placement.

The Agent Browser's `screenshot` does not advertise a placement either: its text says the pixels are
an observation of the page, that a claim quotes the page's own text, and that a fetched or viewed
Resource is what an Answer can place. Its pixels are a durable resource the run-resource route would
serve, so the capability is one line away; what stops it is that a screenshot's job in this product is
to put a page in front of the *model*, immediately, and the pages a reader should be shown are the
ones the Run fetched and viewed. A rule that named it too would make every screenshot taken while
working a candidate for the reading column. That is a judgement about prompting, not a limit of the
mechanism, and it is stated here so the next reader knows which it is.

**4. A transport composes the address, never the Model.** `project_answer_result` takes
`run_resource_prefix`, the run-resource counterpart of `artifact_url_prefix`; the Web passes it. A
transport that publishes no such route (REST and MCP keep their calls cookie-free) leaves the address
unset rather than inventing one. Nothing a Model writes becomes an address a browser follows, which
is the invariant `retrieval-answer.md` holds for both provenances, the corpus one and the Run-held one.

**5. Placing a picture does not make it evidence for a sentence.** A held image's pixels are an
observation of what the Agent looked at. A claim still cites the page's own text, and the `evidence:`
scheme keeps its name because the placement grammar is shared with corpus visual evidence, not
because a screenshot became citable. `domain-language.md` carries the distinction as a **Held
Image**. The `evidence:` namespace is shared by both provenances, so an id retrieval has already
claimed belongs to the corpus and is not claimed again as a held image: two records for one id would
collide in the projection.

## Considered options

- **Admit every image the Run holds.** Rejected for the reason in decision 1: the Answer would carry
  every logo and thumbnail on every page the Run read.
- **Gate placement on the registry's manifest.** Rejected for the reason in decision 2: it denies the
  Answer exactly the images the Agent went and looked at, and it denies screenshots permanently,
  because recovery never restores attachment rows into the registry.
- **A thumbnail address for a held image, borrowing the corpus convention (`?size=thumb`).**
  Rejected: the run-resource route declares no `size` parameter, so it would serve the full original
  while claiming to be a thumbnail; and the route's own `/thumbnail` sibling would re-derive a copy
  from pixels the Run already prepared to display size.

## Consequences

- A Run on an empty corpus can show what it found. Copying photographs into Artifacts is no
  longer the only route to get them in front of the reader.
- Nothing changes for the corpus path: a chunk image still carries workspace and chunk and is still
  gated by the visual-workspace ACL, and it still asks its own route for a size.
- A held image names no thumbnail. The record carries the full address and no second one
  (`_public_evidence_image`: `thumbnail_url` is empty), and a client falls back to it.
- An id the Model invents resolves to nothing the Run holds, so it is dropped at finalization; and
  if the route is asked for one anyway it answers not-found. That is the same honest degradation as
  an Artifact link that does not resolve, and it is preferred to finalization guessing about bytes it
  cannot see.
