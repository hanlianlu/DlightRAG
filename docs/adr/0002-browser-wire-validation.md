# ADR 0002 — Web API Boundary, Design System Primitives, and Run Activity Surface

**Domain**: Models, Policies & Observability

## Status

Accepted and implemented. Valibot wire validation at the `api/` boundary, Light DOM composition with open
Shadow DOM design-system primitives and explicit `AppHandles` injection, and persisted Run activity
projection are live across the Web application.

## Context

The browser renders streamed answers with rich mathematical and diagram content and multi-conversation durable
Run state ([ADR 0007](0007-unified-durable-runs-and-execution-lanes.md)). Unchecked `as T` casts let wire
changes fail deep in views; full Shadow DOM breaks document-level MathJax, Mermaid and token cascades; and a
server-side completion-notification table would duplicate lifecycle state the Runs table owns.

## Decision

## Decision

### 1. Valibot Wire Validation and `api/` Layer Boundary

- `valibot` is the only browser schema library. Each REST module under `frontend/api/` keeps its schemas with
  its client functions: one schema infers the TypeScript type, validates server JSON and translates `snake_case`
  to `camelCase` once. Nothing under `stores/` or `ui/` reads wire fields or casts JSON with `as T`.
- The SSE envelope parser and cursor/resume bookkeeping are hand-written; domain objects inside SSE frames
  still validate through their schema.
- `api/wire.ts` turns `{detail, error_type, error_kind?}` refusals and parse failures into one `ApiError`
  with status, server reason, type and kind; views choose localized strings from those fields. Any `401` signs
  the page out there. Answer commands and Connections keep their typed envelopes and fall back to `ApiError`.

### 2. Light Composition, Shadow Primitives, and Explicit `AppHandles`

The frontend separates document composition from stateless UI primitives and keeps store wiring explicit:

| Frontend Layer | DOM Mode | Styling Boundary | Store Access |
|---|---|---|---|
| Shell (`dl-app`), Web Features (`LightElement`), lists, native `<dialog>` | Light DOM | CSS Modules in `@layer features`; Shell layout in `styles/layout.css` | Explicit `handles: AppHandles` property |
| Rich HTML hosts (`mountRichHtml`, `typesetRichContent`: HTML, MathJax, Mermaid) | Light DOM only | Document tokens & Feature CSS Modules | Via owning Feature |
| Design-system primitives (`dl-split-layout`, `dl-icon-button`, `dl-menu`) | Open Shadow DOM | CSS custom properties only (no per-control `::part`); may only slot Light content | None (stateless; never receives `AppHandles`) |

`productionHandles()` builds the page's one `AppHandles` bag, and `dl-app` passes it to Features. Stores have
no module-level singletons and `@lit/context` is not used; a new Shadow primitive, or typesetting inside a
shadow root, needs a new decision.

### 3. Persisted Run Activity Surface

- **Derived bounded read**: `GET /web/api/run-activity?limit=` (1–100, default 30) returns the owner's recent
  conversation-linked `answer` Runs, newest first, from durable Runs joined with `web_conversation_turns`. It
  adds no table or server-side read state and touches no lease or admission path.
- **Client-derived state**: a conversation shows as running while a nonterminal Run is listed; terminal Run IDs
  stay unread in bounded browser storage until the reader opens the conversation or clicks the notification.
- **Demand-driven polling**: one read at start, then polling (5s visible, 15s hidden) only while the last read
  held a nonterminal Run, one tail read after the last settles (to catch goal-round continuations), and no
  timers when idle. `wake()` resumes on submission or tab visibility.
- **One notification owner**: `DlRunNotifications` alone creates completion `Notification`s, while the page is
  away and permission is granted. Goal rounds are silent; after one settles it reads the goal and announces
  `complete` or `blocked` once, leaving `blocked` to Web Push when this browser has a subscription
  ([ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)).

## Consequences & Boundaries

- Wire changes fail at the `api/` boundary, typeset content stays in Light DOM, and Run activity needs no
  second server table and no idle polling.
- API schemas are hand-written. Hidden tabs are timer-throttled, so in-page notifications can be late (unread
  markers cover this), and unread state is per device.
- **Non-goals**: server-owned camelCase JSON, full-app Shadow DOM or context store trees, server-side read
  receipts, and fixing CSS panel widths in this record.
