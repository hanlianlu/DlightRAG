# ADR 0038 — Toolkit-Built Interactive Reports and Deliverable Provenance

**Domain**: Agent Harness, Context & Tools

## Status

Accepted and implemented. Interactive HTML reports are deterministically compiled from author-written fragments by `html-report` with mandatory filter wiring checks and embedded source recovery, and `attach_artifact(sources=[…])` carries generator and input provenance alongside any published deliverable.

## Context

Active HTML Artifacts run only after the reader activates them, in an `allow-scripts` sandboxed iframe whose CSP
permits only inline scripts and styles and `data:`/`blob:` media and fonts: no network, frames, workers, storage
or dialogs. Hand-written charts come out unthemed, break on narrow screens and silently ignore slicers, and a
deliverable whose generator lives only in the Agentspace cannot be iterated on once that changes or resets.

## Decision

### 1. Deterministic Fragment Compilation (`html-report`)

`html-report` (`chart-render/html_report.py`, in the application and sandbox image) separates authored content
from presentation and wiring:

- `html-report build SRC OUT` compiles an HTML fragment (prose, tables, KPI strips, slicers, optional
  `data-page` tabs, and ECharts option blocks over tidy rows) deterministically into one self-contained document
  (at most 20 MiB) with ECharts inlined once, the Mineral stylesheet and a responsive runtime.
- A `[data-explore]` block lets a reader set numbers: inputs on a grid the build supplies, a result that may be a
  weighted mix, its figures and bar, charts whose named series follow (by year, solved for a target, a contour, a
  curve, a point) and named settings. The runtime interpolates between the stops and solves along one input, so
  every value shown comes from the build.
- The runtime re-applies `narrow`, `medium` or `wide` chart layouts instead of scaling graphics, and follows
  the host theme (or the OS scheme standalone). `chart-render/palette.json` defines the categorical (warns
  above 6 series), highlight, sequential and diverging palettes for both `html-report` and `echarts-render`.
- The toolkit adds no boilerplate and warns on AI disclaimers, copyright notices and timestamp footers.
- The built-in `interactive-html` Skill ships four tested example fragments as starters; copying one satisfies
  no required read ([ADR 0057](0057-a-skill-names-what-a-run-must-read.md)) and unmodified Skill documents are
  not publishable ([ADR 0046](0046-a-skills-documents-are-its-authors-to-publish.md)). `build` accepts any chart
  count (warning at zero); `html-report check REPORT` is the Skill's verifier and needs a valid embedded source
  that rebuilds byte for byte and at least one paired chart.

### 2. Explicit Filter Wiring and Preview Verification

- **Mandatory declaration**: when a reachable slicer's `data-field` appears in a chart's row fields, the chart
  lists the slicer in `filters` or in `unfiltered` (IDs, or `{id: reason}`), or the build fails naming both
  remedies. Silent auto-wiring is rejected because it corrupts cross-dimension comparisons.
- **Visible exemptions and checks**: `core.prepare`, shared by the browser runtime and the Node preview,
  annotates `unfiltered` chart captions; the build warns when a listed slicer changes nothing in the plan.
- **Previews**: `--preview` renders PNGs across widths and slicer states for inspection before publication.

### 3. Self-Describing Embedded Report Source (`report-source`)

- `build` stores the input fragment in `<head>` as an inert `<script type="application/json" id="report-source">`
  block (version, `zlib+base64`, byte count, SHA-256, optional `--title`).
- `html-report source report.html src.html` verifies the digest and writes the fragment back byte for byte;
  `check` rebuilds it and refuses a document edited after compilation.
- A later Run can reopen a report by its `artifact-…` handle ([ADR 0016](0016-one-run-resource-read-surface.md)),
  extract the source, edit and rebuild.

### 4. General Deliverable Source Provenance (`attach_artifact(sources=[…])`)

For generated deliverables whose output format cannot embed its own generator (such as Python scripts building `.docx`, `.xlsx`, or `.pptx` files), `attach_artifact(path=…, sources=[…])` explicitly attaches source provenance:

- **Validation**: `sources` takes Artifact-root-relative paths (not with `resource_id`), checked at attach like
  roots (present, within budgets, not the root, and neither a protected Skill document nor protected text,
  [ADR 0046](0046-a-skills-documents-are-its-authors-to-publish.md)). Declared sources join the root's
  dependency closure, so they are stored and budgeted like linked files without showing as reader cards.
- **Restoration**: declared paths persist with the attachment and in the published Artifact's Resource
  capabilities. `attach_artifact(resource_id=…)` restores each retained, non-protected source into `artifacts/`,
  keeping any file the current Run already has there, and carries the kit into re-publication.
- **What was checked is what is published**: attach binds every file of the closure (the root, what it links to and
  its sources, at any depth) to the bytes it read, and records each digest on the Run's `tool_progress` events (the
  root's on its attachment row too), so whichever attempt settles holds the same files to them. Settlement refuses a
  file that has changed, or that attach did not see, as `stale_attachment`, and the correction pass names it. A source
  that cannot publish is no Artifact of the Answer: the Answer's Artifacts and outcome stand, and the Run's log and
  trace record it. Where a refused file is one a sealed gate attested, the attestation is withdrawn and the answer
  opens with the Skill's unsealed label ([ADR 0057 §4](0057-a-skill-names-what-a-run-must-read.md)).

## Consequences & Boundaries

- Compiled reports and script-generated deliverables carry their source durably, independent of the Agentspace.
- The `Dockerfile` builds a one-chart report with previews as `USER app`, so broken Node, ECharts, `resvg` or font
  dependencies fail the image build.
- A report is about 1 MiB because ECharts is inlined.
- An edit after `attach_artifact` returns reaches a reader only once the root is attached again.
