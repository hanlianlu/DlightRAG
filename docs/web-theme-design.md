# Web Theme Design

The Web UI offers a `System / Light / Dark` appearance preference over a dark
theme and the warm-neutral **Mineral Light** palette, correct on the first
painted frame, with role-based Soft geometry and token-bridged split panels.
There are no custom palettes, account-level preferences, or server-side
preference storage.

## Product Decisions

- New users default to `System` and follow the operating-system preference.
- Explicit `Light` or `Dark` overrides the system preference; `System` follows
  operating-system changes while the page is open.
- Mineral Light is warm stone surfaces, graphite text, and a darker accessible
  gold accent.
- The control is an icon button right of `Files` in the topbar. It shows a Lucide
  `Moon` in the effective dark mode and `Sun` in the effective light mode, and its
  menu uses `Monitor`, `Sun`, and `Moon` for `System`, `Light`, and `Dark`.

## Architecture Constraints

- Keep theme state dependency-free: no theme framework, state-management layer,
  or icon runtime.
- Prefer semantic CSS tokens over component-specific light-mode overrides.
- The package-owned design system's runtime CSS is authoritative; see
  [its README](../frontend/design-system/README.md) for tokens, primitives,
  elements and their contracts.
- The design system's reset sets every page's body text (Body text on the page
  background, `--font-body`, antialiased). A page's own stylesheet adds only its
  chrome, and each page loads only the stylesheets its entry imports.
- Native Drawer/Dialog behaviour is product-owned; split behaviour belongs to the
  design system.

A change to the frontend also follows these rules; `npm test`, `npm run
test:browser` and stylelint (`.stylelintrc.json`) hold them:

- Use the `.dl-*` primitives and the role tokens. Where one is missing, add it to
  the design system (primitive, token, catalog, test) instead of styling around it.
- No raw values where a token exists: font sizes, padding, margin, gap, radius,
  line height and durations take tokens; `font-family` is `var(--font-*)` or
  `inherit`; `transition: all` is refused.
- A focus outline is `--focus-ring-color` and is never removed.
- No native `<select>` and no retired primary-button class; a choice is a chip row
  or the picker, a committing action is `.dl-btn.dl-btn-primary`.
- Every `ul`/`ol` in feature UI says `role="list"`; a bordered list is
  `.dl-list-card`; a passing line is `.dl-note`; a sentence the reader must act on
  is `.dl-callout`. A feature never paints its own callout or divider.

## State Model

The root element carries both the stored preference and the effective color mode:

```html
<html data-theme="system" data-color-mode="dark">
```

`data-theme` is the preference (`system | light | dark`); `data-color-mode` is
what is rendered (`light | dark`). The preference is stored in local storage
under `dlightrag-theme`; no endpoint, cookie, column or server state holds it.

Vite emits `frontend/theme-init.ts` as a dedicated hashed classic script that the
static `<head>` loads before any stylesheet or module. It validates the saved
preference, resolves `System` with
`matchMedia('(prefers-color-scheme: dark)')`, and sets both attributes. The HTML
defaults to `system` + `dark`, so a bootstrap failure keeps the dark appearance.
The effective mode also sets native `color-scheme`.

## Runtime Module

`frontend/ui/theme.ts` owns runtime behaviour: validating the stored preference,
resolving the mode, updating the root attributes, persisting a selection when
storage allows, updating trigger icons and ARIA state, listening for system
changes only while `System` is selected, and following other tabs through the
`storage` event. Without local storage the selection lives in memory. Preference
parsing and mode resolution are pure (`frontend/lib/theme.ts`).

## Theme Control

The trigger is a square borderless icon button of `--size-button`, named and
tooltipped `Appearance`, with `aria-haspopup="menu"` and a synchronized
`aria-expanded`. Both SVGs are in the shell and CSS picks one from
`data-color-mode`, so the first frame is never empty. The popover is a
`role="menu"` of three `role="menuitemradio"` rows (`Monitor System`,
`Sun Light`, `Moon Dark`) with `aria-checked` and a checkmark; a choice applies at
once, without reload or request.

The keys are the product-wide menu contract (the design system's `dl-menu`):
click, ArrowDown, Enter or Space opens on the first choice and ArrowUp on the
last; arrows wrap; Home and End jump; a typed letter moves to the next matching
label; Escape closes and restores focus; a click or focus outside closes and
leaves focus where it went.

Every popover that opens from a trigger closes by one contract, the design
system's `Dismissal`: a click outside, focus moving outside, and Escape, which is
taken in the capture phase before the page sees it, so inside a dialog the popover
closes first and the dialog on the next Escape. The product's `TriggerPopover`
(search scope, memory notice, theme menu) and `dl-picker` both use it
(`ui/popover-dismissal.browser.test.ts`). The Files panel's workspace picker is a
`dl-picker`; the search scope toggles several workspaces and stays open, so it is
a dialog on `TriggerPopover` whose rows are `aria-pressed`.

Icons are generated from the pinned, generation-only `lucide-static` package into
the checked-in registry and drawn with `currentColor`; controls own accessible
names, and the NOTICE file records the Lucide license. Strokes are `1.5` in the
glyph's 24-unit viewBox, `2` at the 12px step. A state-bearing icon keeps one glyph
per state, and no glyph ever carries meaning alone. A glyph Lucide does not ship
is a derived `dlightrag` entry in the same registry.

## Color System

Theme values live only in the token layer; components consume semantic aliases.
Surfaces, borders, tints and the gold accent are Tailwind stone and gold mirrored
by step. Text is an ink ladder measured in APCA: each step's name is the `|Lc|` it
reaches on that theme's page.

| Semantic role | Dark | Mineral Light |
|---|---|---|
| Page background | `#0c0a09` stone-950 | `#fafaf9` stone-50 |
| Primary surface | `#1c1917` stone-900 | `#f5f5f4` stone-100 |
| Elevated surface | `#292524` stone-800 | `#e7e5e4` stone-200 |
| Primary text | `#e5e3e1` ink-90 | `#1c1917` ink-100 |
| Secondary text | `#d8d6d4` ink-82 | `#363330` ink-92 |
| Body text (`--color-text-tertiary`) | `#ccc9c6` ink-75 | `#44403c` ink-87 |
| Muted text | `#b3aea9` ink-60 | `#57534e` ink-80 |
| Subtle marks | `#78716c` stone-500 | `#78716c` stone-500 |
| Dim, disabled only | `#57534e` stone-600 | `#a8a29e` stone-400 |
| Primary accent | `#d2b661` gold-200 | `#7e6c37` gold-400 |
| Accent text | `#d2b661` gold-200 | `#574a24` gold-500 |
| Focus ring | gold-200 at 64% | gold-500 at 80% |
| Danger | `#f87171` | `#b91c1c` |
| Data colours 1 to 8 | `#d2b661` `#5081d6` `#09b4a9` `#c899f0` `#e87864` `#737b83` `#7dcae6` `#e08098` | `#7e6c37` `#003c7f` `#186964` `#8951ac` `#972312` `#2e3540` `#2e85a8` `#903964` |

The data colours (`--color-chart-1` to `-8`) restate the categorical set of
`chart-render/palette.json`, the source charts and reports draw from, for what the
page draws itself; the first is the Primary accent, and
`frontend/tokens/chart-colors.test.ts` keeps the two equal. `--size-hairline`
(1px) strokes a diagram's outlines and connectors.

### Why the reading ladder is measured

WCAG 2's contrast ratio is symmetric, so it cannot tell that a dark theme glares
or that a caption is too faint. APCA is polarity-aware: the dark ladder stays at or
below `|Lc|` 90, reading text is at least 60 (75 for a column of body text), and
light surfaces sit two stone steps apart so a colour loses little between page and
card. `frontend/tokens/ramp.test.ts` recomputes APCA and fails on a step that
drifts more than two levels, a ladder out of rank order, a dark top above 90, or a
light quiet end below 60 on an elevated surface.

- **Muted** is the faintest role for text: it clears 4.5:1 on every surface in both
  modes.
- **Subtle** (`--color-text-subtle`) reaches only about 3.2:1 on an elevated
  surface. It colours non-text marks held to 3:1 (ghost icon buttons at rest,
  unselected radio rings, idle status lights, disclosure chevrons, unchecked
  switch thumbs), never text. A label that would be Subtle takes Muted and ranks
  by size, weight or case.
- **Dim** (`--color-text-dim`) clears no floor and colours only a disabled control
  that is exempt from contrast, such as the empty Send glyph. `.dl-btn`,
  `.dl-switch`, `.dl-icon-button` and `<dl-icon-button>` instead fade a disabled
  control to half opacity
  (`frontend/ui/primitives.layout.browser.test.ts`). Placeholder and ghost text
  take Muted.

**Accent text** (`--color-accent-text`) is the gold for words (Fork under an
answer, reference ids, the Mine badge, and similar). It clears 4.5:1 on every
surface and under every tint in both modes, and 7:1 on plain surfaces
(`frontend/ui/geometry.browser.test.ts`). The **Primary accent**
(`--color-accent-action`) reads below 4.5:1 on Mineral Light surfaces, so it
colours no text, only marks held to 3:1 (link underlines, status dots, checked
radios, the menu check).

The **focus ring** (`--color-control-ring`, aliased `--focus-ring-color`) is a
2px outline 2px outside its control, held to 3:1 on every surface and row tint in
both modes. The composer shows focus by its border in the ring colour plus a soft
accent halo instead; that change of border is held to the same 3:1.

Borders and row tints use low-alpha stone. `ramp.test.ts` enforces ramp
membership, elevation direction, both contrast floors, both ladders and that only
a disabled control takes Dim. Docked panels use tone and a hairline, not shadows;
only popovers, menus, dialogs and toasts cast shadows.

**Type and spacing.** Type steps (caption, detail, body, subhead) are fluid: body
text is 15px at 390px and 15.5px at 1440px wide. Spacing steps (`--space-3xs` to
`--space-l`) are fixed at 0.25, 0.5, 0.75, 1, 1.5 and 2rem. Every `font-size`
outside rendered Markdown takes a type token; Markdown headings and inline code
stay in `em` so they scale with their text. There are two typefaces,
`--font-body` and `--font-mono`; the monospace stack is `ui-monospace`,
`'SF Mono'`, `SFMono-Regular`, Menlo, `'Cascadia Mono'`, Consolas,
`'Liberation Mono'`, `monospace`, and the reset sets it on `code`, `kbd`, `samp`
and `pre`.

Under a touch pointer every text-entry control is at least 16px
(`--font-size-touch-entry`) so iOS Safari does not zoom on focus. One rule in the
design system's utilities layer does it, the viewport stays zoomable, and
`--composer-text-size` takes the same floor.

## Geometry And Panels

Geometry follows surface role, not component size: controls 10px, cards and rich
content 16px, popovers 18px, dialogs 22px, the composer 24px, pills `999px`,
circles 50%. Full-viewport shells, docked panels, structural sections and internal
seams stay square at every viewport.

A chip row (`.dl-chips` of `.dl-chip`) is the choice among a handful of short
options: radios for one, checkboxes for several. A choice among many is the
anchored single-choice picker (`dl-picker`). The small controls are primitives, so
no page draws its own: `.dl-tabs`/`.dl-tab` (the tablist, with
`rovingFocusKeydown` horizontal), `.dl-btn-primary` with `.dl-btn`, `.dl-tag`
(status pill), and `.dl-field` with `.dl-field-label` and `.dl-field-error`. All
take the same 2px focus ring; a text field draws it inside its box, over its
border, because it stands in scrolling bodies that would clip an outer ring.

Inspector and Artifact Canvas use nested `dl-split-layout` elements on wide
screens. The element owns layout, pointer and keyboard input and separator ARIA;
the app adapter owns open state, breakpoints, clamping and persistence. Each
persists its own preferred width, which clamping for the sidebar and minimum chat
width never overwrites. A single token-backed hairline has a 12px hit area.

Opening an Artifact citation is Shell-mediated: on desktop Side and Wide keep
their width and Fullscreen reduces to Wide while Sources opens; on compact screens
the Canvas closes and Sources opens in the Inspector drawer.

The Inspector shows one of Files, Sources, or one Run's Agent traces. A click in
the chat closes Files, Sources or a Canvas but leaves Agent traces open; below
1200px, where the Inspector is a drawer, the scrim click closes it too, and Escape
and its close button always do. It measures its own pane: below 40rem it shows the
agent list or one agent, from 40rem both, opening on the main agent.

Agent traces is one roster per Run: the main agent, then its children indented
under it (a Run with no child has no list). Every agent page has its objective,
state and token count, Result with an Evidence fold, and Activity. The main
agent's page has no commands (the Run is steered from chat); its objective is the
question, its Result the answer or the failure, its Evidence the cited sources.
Evidence lines open in Sources when the answer cites them. Evidence, a long
Result and Activity scroll in their own panes. Activity is one newest-first-paged
timeline with earlier steps on request (the main agent's spans the whole
conversation); the fold is open while the agent works and follows the newest step
for a reader at the bottom.

Below 1200px resizing is off and the panel is an overlay: the app stays full
width under the scrim, and modal focus, inert state, Escape and focus restoration
are native behaviour. At phone widths the panel is full bleed. External Drawer and
Dialog components remain rejected.

## Motion

Every transition and animation names its duration with a `--duration-*` token
(`foundations/motion.css`); stylelint rejects a numeric duration and
`transition: all`. The change durations, instant (100ms), control (150ms),
overlay (200ms) and shell (180ms), are zeroed under `prefers-reduced-motion`. The
loop periods, spin (0.7s), pulse (1.2s) and slow pulse (1.6s), are not, because a
loop with no period freezes or flashes; each loop states what it does for a reader
who asked for no motion (breathing marks stand still, the file spinner breathes).

Breathing marks share the `dl-pulse` keyframes, each stating its own depth with
`--pulse-start-opacity`, `--pulse-mid-opacity` and `--pulse-mid-scale`
(unstated: the status dot's). A CSS Module writes `global(dl-pulse)`.
`frontend/tokens/motion.test.ts` holds the durations, the single definition and
each looping file's reduced-motion rule.

## Answer Feedback

The reader judges an answer with two thumbs in the action row under it (Agent
traces, Fork, the thumbs, then the Run's spend), set off by the shared
`.dl-action-row` hairline. The thumbs' element is no box of its own and declares
itself a row part (`data-action-part`), so no feature draws a divider. Thumbs
appear only on a succeeded answer the server has named (not on failed or cancelled
Runs, and a just-finished turn waits for history), and only for a reader the
`answer_feedback` Runtime Policy offers them. A child's answer is judged in the
Child agents dock, at the end of its page's status row once it has succeeded; the
main agent's page has no thumbs.

A thumb is an Accent-text mark, tinted on hover and filled when pressed, so colour
never carries state alone. In the action row the mark is 12px with a 24px press
area reaching invisibly around it (`.dl-icon-button--dense`); in the dock it is
drawn at `--size-button`.

A thumb down opens five reason pills, wrapping on their own line, and a note field.
A resting pill is Muted words in a strong hairline; a chosen one is accent text on
the accent fill with a check. No reason is required: choosing one keeps the rating
and leaves the reasons open; choosing it again removes it, and removing the last
takes the whole rating back only if no words were given. A note typed before the
first reason is kept with it; an unsaved note is sent by a round Send at the
field's corner (Enter sends, Shift+Enter breaks the line), which appears only when
there is something to send and never moves the layout. Nothing shows as kept until
the server says so; a control waits dimmed and focusable while a request is out.

The reasons close after three seconds without an act on a thumb, pill, note or
Send (restarted by each act; a reader who has only opened them is not timed out),
and only when nothing would be lost: a request in flight is waited for and unsent
words keep it open. Escape, a thumb up, and pressing the lit thumb down (which
takes the rating back) close it at once.

Every control is at least 24px each way and 44px where a finger is the pointer (at
640px and below, on a coarse pointer, and in the dock below 1200px). A receipt is
a toast; a refusal is an error toast (see Toasts). A refusal that is a 403 in the
error envelope with error type `auth` and no error kind means the operator turned
feedback off after the page loaded: focus moves to what stays beside the thumbs
and the Shell stops offering them for the life of the page. Any other 403 (a
proxy's, or one naming a kind such as the origin guard's) is an ordinary error.

## Memory Notice

What a Run left in Profile Memory is said under its answer, as the last part of
the action row: a bookmark and "Remembered 2" (「记住了 2 条」) in caption-size
Accent ink (`data-action-part`, so the row draws its divider). The Agent writes
memory while it answers and the Session Memory Pass a few seconds after
([ADR 0045](adr/0045-profile-memory-is-maintained-per-session-and-owned-across-them.md));
neither asked, so the answer says what both kept. It is part of the answer and
not a toast, so it is there when the reader comes back. A Run that left nothing,
an owner with Profile Memory off, and a failed read draw nothing.

The count is the changes still standing (not undone or superseded). The part is a
button with `aria-haspopup="dialog"` and `aria-expanded` that opens a
`TriggerPopover` titled "Remembered from this conversation": one row per change
(kind pill, words, Undo) and "Manage memory in Settings". Opening focuses the
first Undo; Escape returns focus to the part. It stays inside the chat's box
(never over the conversation list or a panel), opens below when it fits, else
above, and repositions on resize. At 640px and below or on a coarse pointer it is
a bottom sheet with 44px targets.

Undo works as in Settings: an addition is forgotten, a correction or merge is
undone as a change. The receipt is a toast: "Forgot: …" with its own Undo for an
addition, "Restored: …" for a correction and "Profile Memory restored." for a
merge (no Undo, since an undo cannot be undone). A refusal is an error toast and
leaves the change. An undone row stays with "Undone"; when all are undone the part
reads "Undone". Restoring a forgotten record from a receipt drops that row, because
the record is then the reader's own. Focus on a button that went moves to the next
Undo or the footer.

The notice arrives late. After a Run settles on the page it reads the list at 3, 8
and 20 seconds while the page is visible (a due try waits until shown), stopping
once a pass-written record is present; a Run whose own Agent wrote (the live
memory event says so) is also read at settle. An answer already on the page is read
once when its turn is first drawn. No realtime channel carries it. A part that
arrives while the reader is there fades in without moving text and is announced
once, politely, through a status region that already existed. Tests:
`ui/memory-notice.browser.test.ts`, `ui/memory-notice.layout.browser.test.ts`,
`ui/chat-feature-memory-notice.browser.test.ts`.

## Toasts

A toast has one of two tones, each in its own region:

| Tone | Where | Duration | Extras |
|---|---|---|---|
| receipt (default) | bottom, one line | 1.5 s | may offer Undo; `role="status"`, polite |
| error (`tone: 'error'` on `dl-toast-request`) | top, so it never covers the composer; wraps | 8 s or the close button | `--color-danger` border; `role="alert"` |

A command that fails or is refused asks for the error tone. A new toast replaces
only the toast of its own tone. Hover or focus stops the clock; so does a Shell
modal that hides the toast, for errors and for receipts with Undo. A failed Undo
removes its receipt and raises an error. A modal does not make the error toast
inert (the Image Lightbox does, and the error waits until it closes). An error
dismissed by keyboard returns focus to where it was, else to the Chat's box. The
Shell and the Settings dialog each hold both regions (the dialog's in its top
layer); while Settings is open every notice shows there, and what still awaits the
reader when it closes moves to the Shell's. Tests: `ui/toast.browser.test.ts`,
`ui/toast.layout.browser.test.ts`.

## Scheduled

Schedules ([ADR 0007](adr/0007-unified-durable-runs-and-execution-lanes.md)) are not
in Settings or the conversation list: the sidebar has one Scheduled row and they
open in a dialog, which holds better than a column a list that the Agent also
changes under its reader.

- **Sidebar column.** A `<nav>` of primitives: New chat, Notices, Scheduled and
  Settings are `.dl-nav-item` rows (Scheduled's count is
  `.dl-nav-item-status`), "Recents" is `.dl-nav-group-label`, and the collapse,
  open and row-action buttons are `.dl-icon-button`s sized with
  `--control-hit-target: var(--size-button)`. All start on one content column
  (`--space-component` in; a conversation row has no inline padding of its own),
  so icons and titles share one x (`ui/schedule.layout.browser.test.ts`).
- **Scheduled row.** Clock, "Scheduled", and the number of Schedules (absent when
  there are none or the list was not read). No open state, "+", rows or actions;
  closing the dialog returns focus to it.
- **Schedules dialog.** A 35rem dialog with title, scrolling body and fixed footer
  (Close; New schedule as `.dl-btn.dl-btn-primary` once the list is read). It reads
  the list each time it opens and follows the store while open. Loading, a failed
  read (with Retry) and the empty state are one `.dl-note`. A visually hidden
  `role="status"` line says the count; if the focused row goes, focus moves to the
  first row left, or to New schedule.
- **Rows.** One `.dl-list-card` of `.dl-nav-item.dl-nav-item--list` buttons: the
  name (wraps) and a muted detail line with the cadence plus "· Next: …",
  "· Paused" or "· Done". Both lines name the button. A row carries no action;
  pressing it opens the detail.
- **Detail and form.** The same dialog face, outside the sidebar `<nav>` so the
  drawer's focus trap never sees them, stacked as native modals over the list:
  Escape closes the top one and focus returns to what opened it. Opening a run's
  conversation from the detail closes the list. The form asks name, prompt and
  when (frequency chips with the chosen one's controls, day chips for Weekly),
  reads the choice back with its zone and the server's next slot or refusal, and
  keeps Workspaces, where each run goes (a radio choice), goal and ceiling under
  Advanced. The detail shows cadence and zone, next run or why paused, "Last
  changed by the Agent." when the Agent last changed it, the prompt folded to four
  lines, Run now / Pause or Resume / Edit / Delete, and recent runs with their state
  and an Open to that conversation.
- **Conversations.** A conversation a Schedule wrote has a small clock before its
  title, with the Schedule's name as tooltip and accessible name.

## Settings

Settings is one native `<dialog id="settings-dialog">` owned by
`dl-settings-dialog`: a navigation column beside one page. The dialog owns
opening, closing, focus, which page shows and the title, description and notices;
each page element owns its data and reports a summary for its nav row.

- **Geometry.** `min(55rem, 100vw - 2 * --space-layout)` wide and
  `min(40rem, 100dvh - 2 * --space-layout)` high (fixed, so no page resizes it),
  `--radius-dialog`, `--color-border-subtle` hairline, `--shadow-overlay`,
  `--color-bg-surface`, the shared scrim. The navigation column is 15rem. Docked
  surfaces inside cast no shadow; only the toast floats over the dialog.
- **Navigation.** `<nav aria-label="Settings">` holds Agent (Connections, Agent
  Accounts, Profile Memory, Skills), Data (Conversation Sessions, Privacy),
  General (Language, Notifications) and Deployment (Models and Runtime policies,
  shown to readers who may manage them; see [Models](#models)).
  Items are `.dl-nav-item`s with icon, label and short status (none for Language,
  Privacy, or Memory when off; a page without a figure still says its state on a
  phone list and to assistive technology). The shown page has
  `aria-current="page"` and `--color-selected-row`; arrows, Home and End move
  through `rovingFocusKeydown`. A page not showing is `hidden`, not unmounted.
- **Pages.** A column of cards (`--radius-card`, 1px `--color-border-subtle`, rows
  split by hairlines). A switch card is its switch's label; an owner's switch is
  drawn only once its setting has been read. A failed first read shows a note with
  Retry (Agent Accounts, Skills, Privacy) or a one-line status (Profile Memory).
  Privacy holds one switch and a note with three statements: what a contribution
  may include, what it never includes, how it works. A destructive action is a
  `.dl-btn.dl-btn-danger-text` in its own card. A toast sits outside the page
  pane, so a Memory change shows wherever the reader is. Agent Accounts is a table
  from 36rem of page width and three-line rows below it. Profile Memory puts each
  memory's words first (kind label at the tail, under them on a phone), keeps the
  switch card on top and Clear at the foot, and scrolls only the memory list
  between them (a named, focusable region).
- **Text.** Small text is `--color-text-muted` or stronger;
  `--color-text-subtle` is below 4.5:1 on the surface. A browser check measures
  every word of every page in both themes.
- **Controls.** Icon buttons are `dl-icon-button`, compact beside a pointer and
  44px below 1200px (`--control-hit-target: var(--size-button)`); switches are
  `dl-switch--dense` (the regular 40×24 track on a phone).
- **Phone.** At `(width <= 720px), (height <= 480px)` the dialog fills the screen
  and becomes two levels: a section list (icon, name, status line, disclosure),
  then one page with Back, title and Close. Back returns focus to the row it left.
  Every touch control is at least 44px.
- **Focus.** Opening focuses the current nav item (first list row on a phone);
  closing returns focus to the opener; Escape closes.

### Models

Shown only where the bootstrap says the reader holds `models.manage`
(`can_manage_models`), whatever page a request names. Its Connections, Roles and
History panes are a `.dl-tabs` tablist (arrows wrap; focus selects; panes stay
mounted).

- **Connections.** Each account with host, key tag, last test and the places in
  the published document that call it; Test, Rotate, Rename, Retire, Revoke. A key
  or header value is a `type="password"` field that is never filled, read once on
  submit and never returned; Revoke asks first. Results of a test and refusals stay
  at the card or form; other commands toast.
- **Roles.** A draft of the published document: a card for the chat models
  (default and each role), embedding, rerank and each Web chain, with a model field
  that offers what the catalogue knows on the endpoint and takes any name. A choice
  among five or fewer is chips, a longer one (and an assignment's Connection) the
  anchored picker. Readers see names ("OpenAI-compatible", "Extra high"), not the
  stored values. A Web chain is ordered and trimmed with icon buttons, focus
  following the provider that moved.
- **Publish** shows what would change, names the revision the draft was read from,
  lists refused places, and on a concurrent publication keeps the draft and offers
  theirs.
- **History** lists every revision (who, when, `Published` on the head); View
  shows its difference from what is published, and Restore publishes it over the
  head the reader saw, judged and refused as any publication.

## Rich Content

### Pygments

`/static/pygments.css` is built at runtime from the installed Pygments with two
root-scoped palettes, `xcode` for light and `github-dark` for dark. Selectors are
scoped to the effective mode, Pygments' container backgrounds are removed so code
blocks keep surface tokens, and two low-contrast upstream foregrounds are replaced.
Building it from the renderer's Pygments keeps class names and rules on one
version; it revalidates by ETag.

### MathJax

MathJax output inherits `currentColor`; a theme change neither re-typesets nor
disturbs frozen streaming blocks.

### Mermaid

A Mermaid diagram is an isolated `<img>` of SVG, so page CSS and `currentColor`
do not reach it. `ui/mermaid.ts` draws it in the effective mode and
`ui/mermaid-theme.ts` hands Mermaid 13's `base` theme the design-system tokens
resolved in that mode; neither file spells a colour, font, radius or width.

| Mermaid | Token |
|---|---|
| `background` | `--color-bg-base` (edge labels are filled with it) |
| `primaryColor` (a node) | `--color-bg-elevated` |
| `secondaryColor`, `tertiaryColor` (a group) | `--color-bg-surface` |
| `primaryTextColor` | `--color-text-primary` |
| `lineColor`, `nodeBorder` | `--color-text-subtle` (the 3:1 non-text role) |
| `fontFamily`, `fontSize` | `--font-body`, `--font-size-body` |
| `radius` | `--radius-control` |
| `strokeWidth`, `clusterStrokeWidth` | `--size-hairline`; `dropShadow` is `none` |
| notes, Gantt work in progress | `--color-accent-surface`, `--color-accent-border`, `--color-accent-action` |
| Gantt critical path, today line | `--color-danger` |
| slices, sections, branches, series | `--color-chart-1` to `-8`; a twelve-slot scale repeats the first three and ends on `--color-bg-elevated` (a timeline's axis ink) |
| C4 | person `--color-chart-2`, system `-1`, container `-3`, component `-5`, external `-4`; outlines, relations and boundaries `--color-text-subtle`, one readable text ink |
| architecture edges and group borders | `--color-text-subtle`, `--size-hairline` wide |

Translucent tokens are composited over the page first. A label on a data colour
takes whichever of the page's text and page colour reads better (at least 4:1 for
all eight in both modes); a pie's shared text reads on every slice. A token the
page does not declare fails the look, and the diagram stays as source.

Each call carries its whole config: `securityLevel: 'stricter'` and
`output.cssVariables: false`, so every colour is a literal. The chunk is imported
on the first diagram, and the SVG passes `sanitizeSvg` before becoming a Blob:
`<script>`, `<foreignObject>`, `<style>`, `<image>`, event handlers and any
non-fragment `href` are refused. Plugin layouts and looks (ELK, hand-drawn, HTML
labels) are not installed; Mermaid's result warns what it left out.

Two kinds keep Mermaid's own colours, which no theme variable reaches: the icon
squares of an architecture diagram and the node and link colours of a sankey.
Their text, lines and background are the design system's.

**Size.** `ui/mermaid.ts` sets the image to the `width` and `height` `render()`
returns, so a narrow diagram shows as drawn and a wide one is fitted by
`max-width: 100%; height: auto` (`ui/mermaid.layout.browser.test.ts`).

**Colours an author chose** (`style`, `classDef`, a sequence `rect`) are kept, but
a model writes them for one page and the product has two, so
`ui/mermaid-readable.ts` holds every text on such a colour to 4.5:1 after drawing,
setting a short one in whichever page ink reads better. It does not judge a colour
against the page or elsewhere than under a node or message.

A diagram follows the mode: `ui/mermaid.ts` watches the attribute and redraws the
diagrams on the page from their kept sources, caching by mode and source. The text
for a reader who cannot see a diagram (its `accTitle`, else its kind) follows the
page language. A failed chunk load leaves the source and is retried on the next
diagram or redraw.

### Images and Overlays

Lightbox scrims stay dark in both modes because they isolate the image. Captions,
borders, shadows and panels use semantic tokens; uploaded and source images are
not recoloured.

### Links

An answer's links (chat and Markdown Artifact) keep the colour of their text with
a 1px underline in the Primary accent, 2px on hover. No colour reads 4.5:1 on the
page and 3:1 from the surrounding text at once, so colour alone cannot mark a link
and a hover-only underline would fail WCAG 1.4.1. The underline holds 3:1 on every
surface.

## Failure Handling

- A missing or invalid storage value resolves to `System` (an invalid one is
  removed when possible).
- Storage failures do not prevent switching in the page.
- A missing `matchMedia` or a bootstrap failure keeps the dark fallback.
- System listeners are detached once an explicit preference is selected; system
  changes update the effective mode, never the stored preference.
- Lit rerenders cannot reset the theme because it lives on `<html>`, outside
  `<dl-app>`.
