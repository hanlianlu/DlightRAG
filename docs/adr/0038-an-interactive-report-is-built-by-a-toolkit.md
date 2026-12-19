# An interactive report is built by a toolkit

An agent asked for an interactive HTML report writes the report's content and structure as an
HTML fragment, and a toolkit in the image turns it into the document: one ECharts runtime, the
Mineral look, charts laid out at the reader's width, slicers, pages, and the checks. The agent
does not draw charts, axes, tooltips or filters itself.

## Status

Accepted and implemented. The toolkit is `html-report` beside `echarts-render` in the image
(`chart-render/`), the built-in Skill `interactive-html` tells an agent when and how to use it, and
the chart palette of both tools comes from one Mineral source, `chart-render/palette.json`.

## Context

An HTML Artifact runs, only after the reader activates it, in an iframe sandboxed to
`allow-scripts` under a CSP that allows inline script and style, and `data:` and `blob:` images,
media and fonts, and nothing else: no network, no frames, no workers, no storage, no dialogs
(`frontend/ui/active-artifact-frame.ts`). A report the model writes by hand has to carry its own
chart code, and in practice it did: a small chart library per report (ticks, axes, tooltips) drawn
as SVG, which cannot be filtered, is not themed, and fails on a phone.

The chart tool already in the image did not help. `echarts-render` draws one chart at 800 x 500; its
`--html` page carries its own copy of ECharts and cannot be composed into a report. Embedding such
pages as scaled iframes gave fixed-size charts shrunk by CSS, so side-by-side charts were squashed
on a phone, titles and legends were large against the chart body, and nothing could be filtered.
Nothing in the system gave a report responsive layout, slicers, pages or a sandbox-safe runtime.

## Decision

- **A fragment in, a document out.** `html-report build SRC OUT` reads an HTML fragment (prose,
  tables, KPI strip, slicers, optional `data-page` sections, one JSON block per chart) and writes
  one self-contained document with the full ECharts build inlined once, the stylesheet and the
  runtime. It fails with one line per problem when the fragment cannot run in the sandbox and warns
  about advice (a chart without a title and source, too many series, boilerplate). `--preview`
  draws every chart to PNG through the same code the browser runs. The document is deterministic:
  the same fragment, `--title` and `--lang` always produce the same bytes.
- **Charts are re-laid-out, never scaled.** The runtime measures each figure and applies a profile
  (narrow, medium, wide) to fonts, legend, grid, labels and aspect through ECharts itself. The
  caption is HTML, made from the option's `title`; the plot never shrinks for the title. Columns of
  charts appear only where each gets its own width.
- **One column: the page's width is the measure.** A paragraph, a list and a timeline end where a
  table, a card and a figure end, so text never stops short of the data beneath it and leaves the
  rest of the row empty. The page's own `max-width` keeps the line readable; it, not a prose cap of
  its own, is what bounds the measure, and a fragment that wants a narrower one writes it.
- **One option language.** A chart is the same ECharts option JSON `echarts-render` takes, with
  data as tidy rows, `seriesBy` and `aggregate` to turn rows into series, slicer ids as tokens, and
  a `palette` choice. `core.js` is shared by the browser runtime and the node preview, so they cannot
  diverge.
- **Mineral is the default look, in the reader's own mode.** The stylesheet uses the product's role
  names and values for both colour schemes, hairlines instead of shadows, and the contrast floors of
  the Web theme. The document wears the mode on its root (`data-color-mode`): the product's Artifact
  frame hands over the reader's choice and keeps it current, so an embedded report follows the
  product rather than the operating system; opened on its own the report follows the system scheme
  and follows it as it changes. It is a default, not a lock: a fragment may override the CSS
  variables.
- **One palette, narrow spectrum respected.** Stone plus gold cannot tell eight series apart, so the
  chart palette is designed rather than derived: gold leads a categorical set chosen by measured
  distance under colour-vision deficiency (six series are distinguishable for every reader; the build
  warns above six), a `highlight` mode (one gold series over graded stone), a gold `sequential` ramp
  and a stone-centred `diverging` ramp. `chart-render/palette.json` is the only source; `theme.json`
  refers to its roles, and PNG charts from `echarts-render` use it too.
- **No boilerplate.** The toolkit adds nothing to the page (no footer, credit, timestamp or
  watermark), and the build warns on AI-generation lines, disclaimers, privacy or copyright notices
  and "generated on" footers.
- **A starter, not an example to read.** The Skill has the agent copy the nearest example into
  `report/src.html` (`cp skills/interactive-html/references/example-….html`; `load_skill` laid the
  Skill's files there), which copies a document's exact bytes within the Agentspace. The agent edits
  content freely — sections, prose, numbers, charts — and keeps the machine contract: the fragment is
  built by `html-report`, carries at least one paired chart, and declares its slicers. Reading an
  example is an instruction a model can skip and then hand-draw the page; starting from the example
  is a file it edits. A copy is not a read ([ADR 0057](0057-a-skill-names-what-a-run-must-read.md)):
  the Skill's required reading, `references/fragment.md` (every attribute), is a separate gate. An
  unmodified copy cannot be published as the deliverable, because a Skill document is refused by
  digest ([ADR 0046](0046-a-skills-documents-are-its-authors-to-publish.md)).
- **The Skill's gate is `check`, not `build`.** `html-report build` stays permissive about chart
  count — it is a generic fragment builder, and a chartless fragment is legitimate — and warns at
  zero. `html-report check REPORT` inspects a finished document: its `report-source` block is
  present and rebuilds to the same bytes ([ADR 0051](0051-a-report-carries-the-fragment-it-was-built-from.md)),
  and the fragment carries at least one paired chart. Every failure is an error naming the rebuild,
  because the Agent can still correct it; the Skill runs `check` before `attach_artifact`, and the
  platform never blocks ([ADR 0058](0058-a-skill-declares-the-verifier-of-its-delivery.md)). A hand-built
  page fails `check` with a message that names the build; a page built from the starter passes.
- **Examples are fixtures.** The four example fragments live in the Skill's `references/`, and the
  report tests (unit and browser) build them from the same files, so what a model is shown is what
  is tested. The workspace-wheel check fails if one is missing from the artifacts.

## Considered options

- **Make `echarts-render --html` emit fragments.** Rejected: it would still give one chart with no
  layout, filters or pages, and every report would need its own wiring.
- **Generate the whole report from a JSON spec.** Rejected: a report's narrative and structure are
  its content, and a spec language narrows them; the toolkit owns only what is deterministic.
- **Load ECharts or fonts from a CDN.** Rejected: the sandbox forbids the network.
- **Keep the old categorical palette for PNG charts.** Rejected: one palette keeps a PNG in an answer
  and an interactive chart in a report the same family.
- **Make `build` error at zero charts.** Rejected: it would put a Skill's delivery rule into a
  generic tool and refuse legitimate chartless reports; the check is the Skill's gate, and the build
  keeps its job.

## Consequences

- The image ships `html-report`, its runtime files and the shared palette. A built report is about a
  megabyte, nearly all of it the inlined ECharts build; the Artifact limit is 20 MiB, which
  `html-report` enforces itself. The Dockerfile builds a one-chart report with previews as the app
  user, so a toolkit that cannot run fails the image build, not a Run.
- The chart and report tests need node, ECharts, `resvg` and the font set: `make chart-render-install`
  installs the Node dependency, and `scripts/install-chart-tools.sh` installs `resvg` and the fonts
  at the Dockerfile's pins on a machine that is not the image.
- A report is built in the Agentspace by ordinary tools, then attached like any file; the built
  document carries the fragment it was built from, so a later turn can rebuild it
  ([ADR 0051](0051-a-report-carries-the-fragment-it-was-built-from.md)).
