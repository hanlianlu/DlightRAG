# Fragment reference

Which example shows what (each is a complete fragment that builds; its comments mark the mechanism where it appears):

| file | shows |
|---|---|
| `example-brief.html` | one page: lede, KPI strip, one chart, a callout; no tabs, no slicers |
| `example-dashboard.html` | one page: a filter and a metric switch driving three charts that share one dataset |
| `example-multipage.html` | three `data-page` sections (tabs), a shared slicer, a tagged timeline, side-by-side charts, a table |
| `example-scenario.html` | scenario chips and two sliders, a script that recomputes the rows, a band drawn with stacked areas |

The fragment is the body of the page. `html-report` adds the document, the Mineral stylesheet, ECharts and the runtime around it, and adds nothing else: no footer, no credit, no date.

## Layout

- `header.report-head`: `h1`, `p.lede` (the conclusion), `p.meta` (period and source).
- `section.kpis` holding `.kpi`: `<b>` the value, `<span>` the label, `<small>` the comparison, with `<span class="delta up|down|flat">` carrying the sign and the number. `data-size="wide"` on the strip gives each card more room (three to a row on a desktop, one under another on a phone).
- `main` holds free content, or `section[data-page="id"][data-title="Title"]` blocks: two or more become tabs (short ASCII ids). A page holds one focus: a few charts, the prose that reads them, maybe a table.
- `.grid` puts charts side by side only where each gets about 360px of its own width; `figure.chart.wide` takes the whole row. A plain `<table>` is wrapped to scroll; `.num` right-aligns a numeric cell.
- Prose parts: `.callout[data-kind="insight|caution|risk|note"]` (the label is added for you), `p.note`, `ol.timeline > li[data-tone] > time, b, p, span.tag`, `span.tag[data-tone="1".."6"]` (a plain `.tag` is neutral and the first choice; a tone is for a real category, always with its text).

## Long reports: the measure, the index and wide tables

Three behaviours for a report that is read, not glanced at. Each is opted into by an attribute on a container, so a short dashboard keeps its look; the page of a long report puts them on `<main>`.

- `data-measure`: a line of prose (`p`, `ul`, `ol`, `dl`, `.callout`) in the container runs no wider than `--measure`, about forty Chinese characters (a line of the column's whole width holds about sixty-five). Tables, figures, cards and the KPI strip keep the whole column, and prose inside one of them (a cell, a caption, a timeline entry) is held by that piece's own width.
- `data-index` (on `<main>` or on one `[data-page]`): each page with three or more `h2` outside a disclosure gets a pinned index of them, `nav.page-index`, named for a screen reader ("本页小节" / "On this page"). The heading in view is marked `aria-current="location"`; a link scrolls to its heading, moves focus there and leaves it clear of the sticky bars. It is a rail down the left of the page where the screen is wide enough to leave the column as wide as it is without one (68rem), and a strip of links under the tabs, scrolling sideways and fading at the edge with more behind it, where it is not. It is not printed.
- A table of three columns or more is a wide table: on a screen narrower than 720px each of its rows is a card and every cell sits under the name of its column, numbers still tabular; the header row stays in the page for a screen reader. A table of two columns stays a table (its labels wrap), and so does one with a merged cell. Printing restores every table. No markup is needed: write a plain `<table>` with a `<thead>`.

## A figure that opens its source

Mark a figure `<span class="src" data-src="s1">79,600</span>` and name the entries in one JSON block, `<script type="application/json" id="sources">{"s1": {"text": "...", "documents": [{"url": "...", "published": "2026-02-13", "retrieved": "2026-10-23"}], "quote": "..."}}</script>`. The runtime makes the figure a button; it opens one popover, a sheet along the bottom on a phone, with the source's words, each document's address and days, and the passage. Every word is set as text, never as markup. The address is text to read and copy (the sandbox follows no link); a report that runs on its own, not in a frame, also makes an `http(s)` address a link that opens a new page and tells it nothing of this one (`rel="noopener noreferrer"`). The popover opens and closes by Enter, Space, Escape and a click elsewhere, and focus goes back to the figure. The Escape that closes it is handled by the page (`preventDefault`), so a frame around the report that leaves on Escape can tell that this press was taken. A mark that names no entry stays the plain figure. A table's numeric cells can each carry a mark.

## A slider over values worked out beforehand

`<table data-whatif data-label="Revenue level" data-base="4" data-base-label="base">`: its first column names a position of one input, its other columns what the input being there comes to, one row a position. The runtime puts a slider before the table (or before the `<details>` that holds it) that moves from row to row and reads that row out in the words of the table; nothing is computed, so the values must be there already. The slider is a range input with a tick for each row, the base's named, the ends named, and the readings below it in `.kpis`; the arrow keys move a row and Home and End go to the ends. `data-base` is the row it starts at and `data-base-label` marks it; the row the slider is at is marked in the table (`data-current`), and the table stays for a reader who cannot slide.

For several discrete inputs that act together without interpolation, use `<div data-scenario><script type="application/json">{...}</script></div>` with `inputs` (each `{label, stops, base}`, at least two stops), `base_label`, `names` (readout labels), `readout` (one array of readings per combination, first input slowest), and optional `charts` (each `{chart, series, inputs, rows}`, where `inputs` lists input indices and `rows` gives the series data for each combination of those inputs). The runtime builds one stepped slider per input, one readout strip, and updates the named chart series from the precomputed table.

## The reader's own numbers (`data-explore`)

For a conclusion that rests on a few numbers the reader may set, which act together: sliders over a grid worked out beforehand, what they come to, and charts that follow. `<div data-explore>` holds one `<script type="application/json">`; the runtime builds a head with named settings, a slider an input, up to three figures, one bar and a note. Put it in a `.card` under the chart it moves. It is read between the levels (multilinear), so nothing else is computed; without script it shows nothing.

```html
<figure class="chart" data-chart="value"></figure>
<script type="application/json" id="chart-value">{"option": {"title": {"text": "Value by margin", "subtext": "USD a share"},
  "xAxis": {"type": "value", "min": 10, "max": 30}, "yAxis": {"type": "value", "min": 50, "max": 150},
  "series": [{"name": "forecast", "type": "line", "data": [[10, 80], [20, 100], [30, 125]]},
             {"name": "you", "type": "scatter", "data": [[20, 100]]}]}}</script>
<div data-explore><script type="application/json">{
  "title": "Your own assumptions", "hint": "right is better",
  "inputs": [{"id": "margin", "label": "Margin", "levels": [10, 20, 30], "start": 1, "format": {"suffix": "%"},
              "ends": ["80 a share", "125 a share"], "say": ["A price war.", "As forecast.", "The mix improves."]}],
  "results": [{"weight": 1, "mean": 100, "start": 100, "rows": [80, 100, 125]}],
  "figures": ["Value a share", "Against the price", "Call"], "compare": 110,
  "calls": [{"below": 100, "text": "Avoid"}, {"below": 130, "text": "Hold"}, {"text": "Buy"}],
  "bar": {"end": 150, "ticks": [0, 50, 100, 150],
          "marks": [{"at": 100, "label": "Our value", "tone": "own"}, {"at": 110, "label": "Price", "tone": "price"}]},
  "charts": [{"chart": "value", "series": "you", "point": {"x": "margin", "y": "result"}, "drag": true}],
  "settings": [{"label": "What the price implies", "solve": "margin"}, {"label": "Our forecast", "to": "start"}]
}</script></div>
```

- `inputs`: `levels` run from the worse end to the better, rising or falling; `start` is the place of the report's own level. `format` is `{scale, digits, percent, sign, suffix}` (shown = level × scale). `ends` is a line under each end; `say` a line for left of the start, at it and right of it.
- `results`: each a `weight`, `rows` (one value for every combination of the inputs' levels, the first input slowest), and optionally `mean` and `start`. The result is (Σ w·mean)(Σ w·row) / (Σ w·start), or Σ w·row where a result has no `mean`. `chance: {id, label, of, from, to, ends, say}` adds a slider for the weight of result `of`; the others keep their proportions.
- `format` is the result's own (`{"digits": 2}` unless set); `figures` names the result, its difference from `compare` (`same` names no difference) and the `calls` (`below` thresholds, the last without one). `note` is a line under the bar.
- `solve` (an input's or the chance's `id`) is what a `solved` chart entry moves until the result is `compare`. `settings`: `{label, to: {id: level, ...}}` (an input it does not name goes to its start), `{label, solve: id}` (moves that one from where the reader is; off while nothing reaches `compare`) or `{label, to: "start"}`.
- `charts`: each `{chart, series}` of the page, the series holding its own starting `data` (not `encode`), and one of:
  - `rows` with `inputs` (ids): the series' data for every combination of those inputs' levels, the first slowest; `of: <result>` or `of: "mix"` when `rows` is a list of such tables, one a result (`mix` averages them by the weights); `lead`: items kept before the row.
  - `solved: <index of another entry>`: that entry's series with `solve` at its solution, empty while there is none; `lead` replaces its own.
  - `contour: {x, y, target}`: the (x level, y level) pairs where the result is `target` (a number or `"compare"`).
  - `curve: {x}`, optionally with `chance` to hold the chance: (x level, result).
  - `point: {x, y}` (`y` an input or `"result"`), with `drag: true` for the reader to move it, by pointer or arrow keys.
- `contour`, `curve` and `point` need value axes (give both `min` and `max` where a point is dragged). The build draws every chart without running the block, so a followed series needs its starting data there.

## Bars against two lines (`table.bars`)

Static markup the runtime leaves alone, so it prints and reads without script: a value a row, with the report's own value and the price as lines behind; `data-kind="range"` is a tornado. Each element says where it is in percent of the plot.

```html
<table class="bars">
  <caption><strong>Value when an assumption changes</strong> <small>USD a share</small>
    <p class="legend"><span><i data-key="own"></i>Our forecast</span><span><i data-key="changed"></i>Changed</span><span><i data-key="price"></i>Price</span></p></caption>
  <thead><tr><th></th><th class="plot"><span class="mark" data-line="price" data-side="start" style="--at:90%">Price<b>110.00</b></span></th><th>vs price</th></tr></thead>
  <tbody><tr class="own"><th scope="row"><b>Our forecast</b><em>base</em><small>what was changed</small></th>
    <td class="plot"><i class="tick" style="--at:50%"></i><i class="line" data-line="price" style="--at:90%"></i><i class="bar" style="--to:82%"></i><span class="value" style="--at:82%">100.00</span></td><td>−9%</td></tr></tbody>
  <tfoot><tr><td></td><td class="plot ticks"><span style="--at:0%">0</span><span style="--at:100%">122</span></td><td></td></tr></tfoot>
</table>
```

`tr.group` names a group (`th`, then a `td.plot` with the ticks and lines, then an empty `td`). A tornado has two cells a row: `i.bar[data-side="low"]` and `[data-side="high"]` with `--from`/`--to` either side of the own line, and `span.end[data-end="low"|"high"]` at `--at`, holding the value in `<b>` and the level after it.

## A chart

```html
<figure class="chart" data-chart="trend"></figure>          <!-- add .wide for a full row -->
<script type="application/json" id="chart-trend">
{ "filters": ["region"], "aspect": "16:9", "minHeight": 240, "orient": "auto",
  "option": { ...an ECharts option as JSON, the same you would give echarts-render... } }
</script>
```

- Ids (`data-chart` and `data-slicer`) must match `[A-Za-z0-9][A-Za-z0-9_-]*` (starting with an ASCII letter or digit).
- Data: tidy rows (one object per row), once, in `<script type="application/json" id="data-sales">[...]</script>`, used by any chart with `"dataset": {"from": "sales"}`; or inline as `"dataset": {"source": [...]}`.
- `series[].encode` names row fields (`{"x": "quarter", "y": "revenue"}`; a pie takes `itemName` and `value`). `seriesBy: "field"` makes one series per distinct value of that field; `seriesOrder: [...]` fixes their order; `aggregate` (`sum` default, `avg`, `min`, `max`, `count`, `first`, `last`) combines rows that share an x. It draws bar, line, scatter, pie and funnel from rows; for heatmap, radar, boxplot, candlestick, sankey and the like write `series.data` yourself and the theme and layout still apply.
- `title.text` and `title.subtext` become the caption above the chart, so do not repeat them in HTML. The legend, axes, fonts, sizes and colours come from the runtime: do not set `fontSize`, `grid`, `legend` placement, or `color`.
- `"palette"`: unset (categorical, up to six series), `"highlight"` (one gold series, the rest stone), `"sequential"`, `"diverging"`.
- `"context": true` on a series draws it as what the others are read against (a range behind a line, last year behind this one): in the muted ink of the words, with no colour of the palette.
- `orient`: `auto` lays vertical bars down on a narrow figure where their labels are long or many, and at any width where a label would not fit under its bar on two lines; `narrow` lays them down on every narrow figure, `keep` never.
- `"narrow": {...}` in the option or in a series holds for a narrow figure alone, merged over the rest (a label left out, a shorter name).
- `"digits": 1` says every value of the tooltip at that many decimals (an integer from 0 to 20). `"tips"` writes the tooltip itself, one entry a place of the category axis in its order, `null` for none: a head, then a name and a figure a line (`["2027", ["Revenue", "71,862"], ["Growth", "+2.0%"]]`), all of it text.
- `"allPoints": true` (boolean) tells downstream text extractors to keep every data point instead of downsampling long series (for example, a distribution histogram).
- A formatter is a template string (`"{b}: {c}"`), never a function.

## Slicers

`<div class="slicer" data-slicer="region" data-field="region" data-label="地区"></div>` filters rows by a field. `data-mode="multi"` for several choices (single mode has an All choice; `data-all="false"` removes it), `data-values='["华东","华北"]'` to fix the choices and their order, `data-ui="chips|select"` (chips up to six values, a select above). A metric switch: `data-type="metric" data-options='[{"label":"销售额","y":"revenue"},{"label":"利润","y":"profit"}]'`, used by writing `"{metric}"` in an `encode` value or a title.

A filter slicer reaches every chart whose rows carry its field, and each of them says what it does about it: list the id in `"filters"`, or name it in `"unfiltered"` when the chart compares across that dimension and keeps every value — `"unfiltered": ["region"]`, or `{"region": "始终显示全部地区，用作对比基准"}` to put the reason in the source. The build refuses a chart that does neither and warns when a listed slicer moves no row the chart draws; an unfiltered chart wears `不受「地区」筛选影响` under its title, so the reader knows why it stands still. A slicer inside a page reaches only that page; one above the tabs reaches every page, and hides on a page where none of its charts shows.

## Controls for what-if pages

`data-type="slider"` with `data-min`, `data-max`, `data-step`, `data-value`, `data-unit`: a range input whose value you read in your own script. Every slicer id is also a `{id}` token in chart titles and strings. Read `references/example-scenario.html` before building one.

## Your own script

Only for arithmetic and wiring, after the runtime is ready:

```js
Report.ready(() => {
  const draw = () => Report.chart("fx").setRows(rowsFrom(Report.slicer("spread").value()));
  document.addEventListener("report:slicer", draw); draw();
});
```

`Report.chart(id)` gives `{instance, rows(), setRows(rows), refresh()}`; `Report.slicer(id)` gives `{value(), set(v)}`. No storage, dialogs, network, `eval`, or drawing of your own.

## What the build says

`html-report build` fails, naming the chart or line, on: bad JSON, a figure without its block (or the reverse), duplicate ids, a series type that cannot be drawn, an option ECharts cannot draw, no data, a `filters` entry that names no slicer, a field missing from the rows, a chart that neither lists nor exempts a filter slicer whose field its rows carry, an `unfiltered` id that no slicer declares or that could never have reached the chart, and anything the sandbox refuses (external URLs, `<link>`, `<iframe>`, `<form>`, storage, dialogs, `fetch`, `eval`). It warns about a chart without `title.text` and `subtext`, more than six series, two value axes, long vertical-bar labels, a listed slicer that moves no row the chart draws, pages that hold no chart or table, drawing code in your script, and boilerplate (AI-generated lines, disclaimers, privacy or copyright notices, "generated on" footers). Warnings are advice: take them unless the user asked for the thing.
