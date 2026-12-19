# Light composition and Shadow primitives

The Web application layer composes in Light DOM so MathJax, Mermaid, and sanitized HTML stay in the document. Reusable design-system primitives that carry no domain state use open Shadow DOM, following `dl-split-layout`. Rich HTML is never typeset inside a shadow root; a primitive may only slot Light content. Features receive stores through an explicit `AppHandles` bag from the Shell.

## Status

Accepted and implemented. `AppHandles` and the Light composition are in use, and `dl-split-layout`, `dl-icon-button` and `dl-menu` are the Shadow primitives.

## Context

Lit does not require the whole product to live in Shadow DOM. DlightRAG already mixed the two: Features use `LightElement` (render root is the host) so token cascade and typesetting see real layout, while `dl-split-layout` attaches an open shadow tree for chrome that has a public attribute/event API. Leaving that split unnamed produced two failure modes: global CSS files next to CSS Modules, and the temptation to wrap Feature-shaped UI (lists, cards, source chunks) in capsules.

All-Shadow would force `::part` holes through the rich-content pipeline. All-Light leaves primitive chrome in the same document contract as Chat. `@lit/context` would hide store dependencies behind ancestors, against Feature ownership and against the existing constructor-injection seams (`ConversationStore`, `RunController`).

## Decision

- **Composition (Light DOM):** Shell, Web Features, lists, and any host of `mountRichHtml` / `typesetRichContent`. A Feature's styles are its own CSS Modules in `@layer features`; the Shell's layout CSS (`styles/layout.css`) is the Shell's, not a Feature's.
- **Encapsulation (open Shadow DOM):** design-system primitives with no domain stores. `dl-split-layout`, `dl-icon-button` and `dl-menu` are the Shadow primitives, and a further one needs its own decision. Tokens pierce via CSS variables, not per-control `::part`. Native `<dialog>` stays in Light DOM (focus and `::backdrop`).
- **Rich HTML host:** sanitized HTML, MathJax, and Mermaid run only in Light DOM. A future card that needs rich rendering is a Feature, or a primitive that *slots* Light children. Typesetting inside `shadowRoot` requires a new ADR.
- **Handles:** `productionHandles()` constructs the page's one `AppHandles` bag on first use, and `dl-app` passes it to the Features it composes. Primitives never receive it. A Feature takes its stores from its `handles` property, which is the page's bag until it is handed another, and follows whichever bag it holds; no store module holds an instance of its own.

## Considered Options

- All Light DOM — keeps typesetting, leaves primitive chrome unencapsulated.
- All Shadow DOM — breaks the rich-content pipeline.
- `@lit/context` for stores — implicit interface; tests must mount providers; Feature ownership becomes skippable.
