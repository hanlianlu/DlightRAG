# Lineage adoption of earlier Runs' Resources

A later Answer Run on the same Agent Session may re-materialize a Resource an earlier Run registered, but only through the lineage rule and only under the consuming Run's own fence: bytes are copied forward, the stored conversion snapshot is reused, the handle is minted per Run, and the earlier handle survives as an alias. A Resource Handle is never an authority by itself, and a cursor never crosses a Run.

## Status

Accepted and implemented for the handle-triggered adoption path. The run-scoped meaning of a Resource Handle, the lineage authorization of attachment replay, and the `replay` and never-reparse semantics all stand beside it. [ADR 0023](0023-a-published-product-is-a-resource.md) extends what is adoptable: a Published Artifact registers a Resource of its Agent Session, so a later turn reads the version the conversation published.

## Context

An earlier turn's tool text carries `[resource: res-…]`, and nothing at that surface says the handle belonged to a Run that has ended. A follow-up turn therefore reuses it, for example `view(resource_id=res-…, locator="3")` or a `cursor` printed earlier, on a conversation whose durable history is intact. A Resource Handle is run-scoped: [the Resource reading contract](../resource-reading.md) registers no historical source handle or cursor as a capability in the new Run, reparses no old source, and adds no legacy schema compatibility.

That refusal is correct but incomplete in one direction: the Run already declares what it may carry. `SubmissionSeed`/`CarriedAttachment` carries each successful prior turn's attachment metadata to a new Run (`run_id`, `source_ordinal`, digest, filename, mime type, byte size), and session-entry attachment occurrences (`attachment-occurrence:<entry_id>:<part_index>`) adopt tool-produced pixels under the consuming Run's fence. Materialization is what those paths do not give: without it the model cannot read an earlier document or render a page it has not seen.

The alignment principle comes from Pi's durable runtime: identifiers embedded in message text are not references ("the harness never tracks those references and they may go stale. Copy content, don't reference it"), a settled tool outcome never re-executes, and compaction is the one deliberate cache invalidation. DlightRAG's equivalent durable identity is the Entry position, and its blob plane plus the `dlightrag_answer_resources` rows already carry `session_id`, `intent_id`, `result_ordinal`, digests, and `capabilities.resource_aliases`.

## Decision

A Run adopts its lineage Resources **lazily on first use**, through one rule of the harness's Run layer (`RetainedResourceLoader`, `adopt_lineage_resource`):

- **Selection.** The trigger is a handle the model names, and admission is the durable row's own authorization: same owner, same Agent Session, an adoptable kind (a fetched Web body, a tool attachment, a Published Artifact, or a Resource an earlier turn adopted; `ADOPTABLE_LINEAGE_KINDS`), and bytes still retained and matching their digest. A row another owner or another Session registered is never returned, so naming a foreign handle reaches nothing. Selection never parses message text and never trusts the handle itself. Deciding this by Session stamp rather than by re-deriving the declared carries and the retained entry suffix keeps one rule for both the already-declared attachments and the documents a tool produced.
- **Materialization.** Under the consuming Run's fence: stream and verify the origin blob, reuse the stored `conversion_snapshot` (never reparse), register the content as **this Run's** Resource, and record the earlier handle in `capabilities.resource_aliases`. The adoption is written as the consuming Run's own Resource rows, which hold the blob references, so origin-Run cleanup cannot invalidate it.
- **Resolution.** `read_resource`, `view`, and `materialize` accept this Run's handles and aliases of Resources this Run materialized; anything else keeps failing as the typed refusal that names the rule and the remedies. A cursor remains this Run's projection state and a stale one is refused and re-derived by reading again.
- **Publication.** This Run's Resource manifest lists this Run's own Resources, including anything already adopted. It does not list a not-yet-adopted lineage-available set: the model reaches the adoptable handles through its own context, which also keeps the manifest bounded, and surfacing more would need its own bound and its own measurement before it earns a place in a prompt.
- **Accounting.** Adopted bytes charge the consuming Run's aggregate text and image budgets on use and count against its caller attachment allowance; no new budget is opened, and an adoption past the allowance refuses as a tool error.

The behavior is owned by configuration (`answer.generation.lineage_adoption`, on by default; ADR 0006). The Resource manifest tells the model that a resource id printed by an earlier turn may still resolve, that only a refusal means attaching the document again, and that for a cursor printed by an earlier turn it should call `read_resource` or `view` on the resource again. A handle the consuming Run neither holds nor can adopt is refused as exactly that, not as a historical handle.

### What an adoption does

- **Pixels and text differ on purpose.** `view` adopts a document the earlier Run never converted, and `materialize` adopts it for its bytes, while a text `read_resource` refuses it with the remedy. A convertible adopted document reads text only through a stored view, and converting it here would record a view that Run never had; a view the consuming Run already holds for the same bytes through another handle is such a stored view. Only a PDF's refusal offers its pages as pixels, and formats that need no conversion are decoded from the adopted bytes. The refusal holds also after `view` adopted the document and after recovery.
- **The stored view is checked first.** It must decode, name the same handle, and match the input digest of the bytes. A view that fails refuses the adoption, because nothing is registered, so asking again refuses again rather than repairing by re-parsing. A Session stamp that refuses the row, a view that names another Resource, and bytes that are no longer retained refuse the same way on every retry instead of failing the tool internally.
- **Same bytes are one Resource.** Bytes that match a Resource the consuming Run already holds by file name, declared MIME type, and SHA-256 keep that Resource's state: bytes the Run can convert itself keep their own conversion and never take an earlier view, and a Resource adopted without a view takes the first stored view adopted for the same bytes. Two earlier handles for the same file are one Resource with one row, merged aliases, and one view; the store refuses a second view for one Resource.
- **The view is adopted verbatim.** The earlier Run's text, images, and conversion facts are adopted as the view of the adopting Run's Resource, named by that Run's canonical handle rather than by the identity the earlier Run wrote.
- **One write, then the handle resolves.** The adoption row, the view, and its images are written in one transaction under the consuming Run's lease before the earlier handle resolves, and one Run adopts one Resource at a time. So an adoption holds whatever its call does next, a write that fails leaves the running Run as it was, and a lost lease writes nothing.
- **Recovery reads no lineage.** The Run's own rows restore the adoption under the handle it was recorded with, as durable state that is charged but never refused (a write whose outcome was unknown may have landed after the running Run gave its slot to another adoption). This Run's handle and the earlier handle both stay resolvable after a resume, and a later turn adopts the Resource by the handle this turn printed.
- **It is observable.** Each adopted Resource is a `lineage_adoption` row of the consuming Run, so counts and bytes per Run need no new metric, and the adoption log names the origin Run, file, and source URL.

## Considered options

- **Session-stable Resource handles.** Rejected: it promotes an identifier embedded in message text into an authority, which is the opposite of "copy content, don't reference it", and it widens retention and cleanup ownership without a new authorization story.
- **Rewriting replayed history to mark historical handles.** Rejected: it breaks the append-only provider context and duplicates the authority that compaction already owns as the single invalidation point; the manifest and the typed refusal carry that information instead.
- **Eager adoption of every lineage Resource at Run start.** Rejected as the default: it spends blob reads and budget on documents the turn never uses and inflates the manifest. It stays a possible alternative if measurement shows lazy adoption is too late.
- **Nothing beyond the typed refusal.** Rejected: it leaves the model unable to work with a document it can still see in its own context.

## Consequences

A follow-up turn can read an earlier document and render pages that were never rendered, while no earlier Run's capability is silently extended: every resolution re-checks the lineage rule and re-pins bytes under the consuming Run. Compaction shrinks the adoptable set, and `history_attachments` stays bounded by the existing attachment allowance.

Stop conditions, to revisit this decision rather than extend it silently: adoption sets routinely exceeding a small bound; adopted content consuming the budgets of current work; compaction-pruned documents still being requested; material change in multi-host blob retention cost; or a future decision to share Resources across Sessions.
