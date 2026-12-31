#!/usr/bin/env python3
# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Render an Apache ECharts option as a PNG, with an SVG or a self-contained HTML page on request.

The image installs this file as ``echarts-render`` for the built-in ``charts`` Skill. Node draws
the chart with ECharts' server-side SVG renderer (``ssr.cjs``) and the resvg CLI rasterizes it.
The chart's look is the Mineral light theme: ``theme.json`` is its structure and ``palette.json``
its colours, which ``html-report`` shares; an option can ask for another palette by name.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, NoReturn, TypedDict, cast


class _SsrRequest(TypedDict):
    option: dict[str, Any]
    width: int
    height: int


_HERE = Path(__file__).resolve().parent
# The theme's structure: its colours are "@role" references that palette.json fills in node.
_THEME: dict[str, Any] = cast(
    dict[str, Any], json.loads((_HERE / "theme.json").read_text(encoding="utf-8"))
)
_PALETTE: dict[str, Any] = cast(
    dict[str, Any], json.loads((_HERE / "palette.json").read_text(encoding="utf-8"))["light"]
)
# The palette names an option can ask for with "palette": categorical is the default.
PALETTES: tuple[str, ...] = ("categorical", *cast(dict[str, Any], _THEME["palettes"]))
_FONT = "Noto Sans SC"
# The image puts the font set here; a checkout can point the variable at its own copy.
_FONT_DIR = os.environ.get("FONTS_DIR", "/usr/local/share/fonts/dlightrag")
# Every generic family is the one font the image ships: when none of an element's families exists,
# resvg falls back to its serif family, and with no font there it drops the text and still exits 0.
_FAMILY_FLAGS = (
    "--font-family",
    "--serif-family",
    "--sans-serif-family",
    "--monospace-family",
    "--cursive-family",
    "--fantasy-family",
)
# The series an option can describe in JSON alone: custom needs renderItem and map needs map data.
SERIES = frozenset(
    "line bar pie scatter effectScatter radar tree treemap sunburst boxplot candlestick heatmap "
    "parallel lines graph sankey chord funnel gauge pictorialBar themeRiver".split()
)
# zrender's own text-width table for ASCII (platform.js), which it falls back to on a server
# without a canvas; every other character counts as one em.
_ASCII_WIDTHS = "007LLmW'55;N0500LLLLLLLLLL00NNNLzWW\\\\WQb\\0FWLg\\bWb\\WQ\\WrWWQ000CL5LLFLL0LL**F*gLLLL5F0LF\\FFF5.5N"
# Vertical space the legend takes above the plot: its first row, and each row it wraps onto.
_LEGEND_ROW = 44
_LEGEND_WRAPPED_ROW = 34
_SUBPROCESS_TIMEOUT_SECONDS = 120


def _fail(message: str) -> NoReturn:
    sys.exit(f"echarts-render: {message}")


def _as_dict(value: object) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return cast(dict[str, Any], value)
    return None


def _as_list(value: object) -> list[Any]:
    """Return what ECharts takes as one object or a list of them, as a list."""
    if isinstance(value, list):
        return cast(list[Any], value)
    return [] if value is None else [value]


def _text_width(text: str, size: float) -> float:
    """Estimate a label's width the way zrender does without a canvas."""
    width = 0.0
    for char in text:
        if " " <= char <= "~":
            width += (ord(_ASCII_WIDTHS[ord(char) - 32]) - 20) / 100 * size
        else:
            width += size
    return width


def _read_option(source: str) -> tuple[str, dict[str, Any]]:
    """Read the option from a file or, for ``-``, from stdin; return its text and its value."""
    try:
        text = sys.stdin.read() if source == "-" else Path(source).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        _fail(f"cannot read {source}: {error}")
    try:
        raw: object = json.loads(
            text, parse_constant=lambda name: _fail(f"{name} is not a JSON value; write null")
        )
    except ValueError as error:
        _fail(f"{source} is not valid JSON: {error}")
    option = _as_dict(raw)
    if option is None:
        _fail("the option must be a JSON object")
    return text, option


def _drawable_series(option: dict[str, Any], text: str) -> list[dict[str, Any]]:
    """Refuse an option ECharts would draw as a blank picture, and return its series."""
    series = [
        entry for item in _as_list(option.get("series")) if (entry := _as_dict(item)) is not None
    ]
    for s in series:
        if s.get("type") not in SERIES:
            _fail(f"series type {json.dumps(s.get('type'))} cannot be drawn from JSON")
    if not option.get("dataset") and not any(s.get("data") or s.get("nodes") for s in series):
        _fail("no series has any data")
    if re.search(r'"formatter"\s*:\s*"\s*(function\b|\(?[\w\s,]*\)?\s*=>)', text):
        _fail('a formatter must be a template string such as "{b}: {c}", not JavaScript')
    if option.get("palette", "categorical") not in PALETTES:
        _fail(
            f'"palette" must be one of {", ".join(PALETTES)}, not {json.dumps(option["palette"])}'
        )
    return series


def _legend_rows(legend: object, series: list[dict[str, Any]], width: int) -> int:
    """Count the rows a legend wraps onto, from the theme's item sizes and its entry names."""
    style = cast(dict[str, Any], _THEME["legend"])
    legend_map = _as_dict(legend)
    explicit_data = legend_map.get("data") if legend_map is not None else None
    names: list[Any]
    if isinstance(explicit_data, list):
        names = cast(list[Any], explicit_data)
    else:
        names = []
        for s in series:
            entries = _as_list(s.get("data")) if s.get("type") == "pie" else [s]
            for entry in entries:
                entry_map = _as_dict(entry)
                names.append(entry_map.get("name", "") if entry_map is not None else "")
    font_size = float(cast(dict[str, Any], style["textStyle"])["fontSize"])
    item_width = float(style["itemWidth"])
    item_gap = float(style["itemGap"])
    limit = width - float(style["left"]) - float(cast(dict[str, Any], _THEME["grid"])["right"])
    rows, x = 1, 0.0
    for name in names:
        name_map = _as_dict(name)
        label = str(name_map.get("name", "") if name_map is not None else name)
        # A legend entry is its symbol, a gap of 5 pixels, and the label.
        item = item_width + 5 + _text_width(label, font_size)
        if x > 0 and x + item > limit:
            rows, x = rows + 1, 0.0
        x += item + item_gap
    return rows


def _lay_out(option: dict[str, Any], series: list[dict[str, Any]], width: int) -> None:
    """Give the chart the layout defaults ECharts leaves to the caller."""
    if "legend" not in option and sum(s.get("type") != "pie" for s in series) > 1:
        option["legend"] = {}  # several series need a legend, and ECharts draws none unless asked
    legend: object = option.get("legend")
    grid: object = option.get("grid")
    grid_map = _as_dict(grid)
    if not (isinstance(grid, list) or (grid_map is not None and grid_map.get("top") is not None)):
        top = int(cast(dict[str, Any], _THEME["grid"])["top"])
        legend_map = _as_dict(legend)
        if legend in (None, False) or (legend_map is not None and legend_map.get("show") is False):
            option["grid"] = {**(grid_map or {}), "top": top - _LEGEND_ROW}
        elif (rows := _legend_rows(legend, series, width)) > 1:
            # A legend that wraps would cover the axis name, so each extra row gets its space.
            option["grid"] = {**(grid_map or {}), "top": top + (rows - 1) * _LEGEND_WRAPPED_ROW}
    if any(
        (axis_map := _as_dict(axis)) is not None and axis_map.get("type") == "category"
        for axis in _as_list(option.get("yAxis"))
    ):
        for s in series:  # horizontal bars round the value end, not the top
            if s.get("type") == "bar":
                item_style = _as_dict(s.get("itemStyle")) or {}
                s["itemStyle"] = {"borderRadius": [0, 4, 4, 0], **item_style}


def _draw(option: dict[str, Any], width: int, height: int) -> str:
    """Draw the option as an SVG on node."""
    # A toolbox's buttons do nothing in a picture.
    picture = {key: value for key, value in option.items() if key != "toolbox"}
    request: _SsrRequest = {
        "option": {**picture, "animation": False},
        "width": width,
        "height": height,
    }
    try:
        drawn = subprocess.run(  # noqa: S603 - argv list, no shell, a fixed executable
            ["node", str(_HERE / "ssr.cjs")],  # noqa: S607 - node is on the image's PATH
            input=json.dumps(request),
            capture_output=True,
            text=True,
            timeout=_SUBPROCESS_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        _fail("ECharts took more than two minutes to draw this option; it is too large")
    if drawn.returncode or not drawn.stdout.startswith("<svg"):
        _fail(f"ECharts could not draw this option: {drawn.stderr.strip()[:300] or 'no output'}")
    return drawn.stdout


class RenderError(Exception):
    """A step of the pipeline failed; the message says what to fix."""


def echarts_library() -> Path:
    """Return the ECharts build: beside this file in the image, in node_modules in a checkout."""
    for path in (_HERE / "echarts.min.js", _HERE / "node_modules/echarts/dist/echarts.min.js"):
        if path.is_file():
            return path
    raise RenderError("echarts.min.js is missing: run `npm ci` in chart-render")


def rasterize(svg: str, out: Path, scale: float) -> str:
    """Write the SVG as a PNG and return the characters the font lacks, if any.

    The SVG goes to resvg on stdin and the PNG comes back on stdout; ``html-report`` previews its
    charts through the same step.
    """
    flags = ["--skip-system-fonts", "--use-fonts-dir", _FONT_DIR]
    for family in _FAMILY_FLAGS:
        flags += [family, _FONT]
    out.parent.mkdir(parents=True, exist_ok=True)
    # Resources resolve beside the PNG, which is what stops resvg warning that stdin has no directory.
    command = ["resvg", *flags, "--zoom", str(scale), "--resources-dir", str(out.parent), "-", "-c"]
    try:
        png = subprocess.run(  # noqa: S603 - argv list, no shell, resvg is on the image's PATH
            command,
            input=svg.encode(),
            capture_output=True,
            timeout=_SUBPROCESS_TIMEOUT_SECONDS,
        )
    except FileNotFoundError as error:
        # The rasteriser is absent rather than broken, and a caller that only wanted the SVG or the
        # HTML should not lose it: say what is missing and how it is provided.
        raise RenderError(
            "resvg is not on PATH; scripts/install-chart-tools.sh installs it "
            f"({error.filename or 'resvg'})"
        ) from error
    except subprocess.TimeoutExpired as error:
        raise RenderError(
            "resvg took more than two minutes to rasterize the chart; it is too large"
        ) from error
    warnings = png.stderr.decode(errors="replace")
    # With the font in place resvg warns of nothing, and "No match for" means text was dropped.
    if png.returncode or not png.stdout.startswith(b"\x89PNG") or "No match for" in warnings:
        raise RenderError(
            f"resvg could not rasterize the chart: {warnings.strip()[:300] or 'empty output'}"
        )
    out.write_bytes(png.stdout)
    missing_chars: list[str] = re.findall(r"No fonts with a (.)/U\+", warnings)
    return "".join(dict.fromkeys(missing_chars))


def _presentation_attributes(svg: str) -> str:
    """Turn every ``style="..."`` into presentation attributes.

    An SVG Artifact opened on its own is served with a policy that blocks inline CSS, and
    presentation attributes are not CSS. ECharts puts only font-family, font-size and font-weight
    in a style.
    """

    def attributes(match: re.Match[str]) -> str:
        # Decode the attribute text before splitting at ";", which an entity ends in, and escape
        # each value again for the attribute it moves to.
        declarations = (d.split(":", 1) for d in html.unescape(match[1]).split(";") if ":" in d)
        return " ".join(
            f'{name.strip()}="{html.escape(value.strip())}"' for name, value in declarations
        )

    return re.sub(r'style="([^"]*)"', attributes, svg)


def embed_json(value: Any) -> str:
    """Return JSON that cannot end a script element: every ``<`` is escaped."""
    return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")


def _html_page(option: dict[str, Any], svg: str, width: int, height: int) -> str:
    """Return a page with ECharts inlined, so it needs no network.

    The SVG shows until the reader activates the page and ECharts replaces it. The page paints its
    own background, since a transparent one turns black in a dark frame. It builds the same theme
    ``ssr.cjs`` does, from the same ``theme.js``, so the page and the PNG cannot differ.
    """
    toolbox = _as_dict(option.get("toolbox"))
    if toolbox is not None:
        feature = _as_dict(toolbox.get("feature"))
        if feature is not None:
            feature.pop("saveAsImage", None)  # the artifact frame cannot download

    def inline(path: Path) -> str:
        # Library text must not end its own script element.
        return path.read_text(encoding="utf-8").replace("</script", "<\\/script")

    try:
        library = inline(echarts_library())
    except RenderError as error:
        _fail(str(error))
    theme = inline(_HERE / "theme.js")
    background = str(cast(dict[str, Any], _PALETTE["roles"])["background"])
    return (
        '<!doctype html><meta charset="utf-8">'
        f"<style>html,body{{margin:0;background:{background}}}"
        f"#chart{{width:{width}px;max-width:100%;height:{height}px}}</style>"
        f'<div id="chart">{svg}</div>'
        f"<script>{library}</script>"
        f"<script>(()=>{{const module={{exports:{{}}}};{theme}\nconst Theme=module.exports;"
        f"const picked=Theme.pick({embed_json(option)});"
        f"const themes=Theme.build({embed_json(_THEME)},{embed_json(_PALETTE)});"
        "echarts.registerTheme('dlight',themes[picked.name]);"
        "const el=document.getElementById('chart');el.textContent='';"
        "const chart=echarts.init(el,'dlight',{renderer:'svg'});"
        "chart.setOption(Theme.decorate(picked.option,picked.name));"
        "addEventListener('resize',()=>chart.resize());})();</script>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="echarts-render", description=__doc__)
    parser.add_argument("option", help="the option as a JSON file, or - to read it from stdin")
    parser.add_argument("png", help="the PNG to write")
    parser.add_argument("--svg", help="also write the SVG here")
    parser.add_argument("--html", help="also write a self-contained interactive HTML page here")
    parser.add_argument("--width", type=int, default=800, help="chart width in SVG pixels")
    parser.add_argument("--height", type=int, default=500, help="chart height in SVG pixels")
    parser.add_argument("--scale", type=float, default=2, help="PNG pixels per SVG pixel")
    args = parser.parse_args()
    option_source = cast(str, args.option)
    png_path = cast(str, args.png)
    svg_path = cast(str | None, args.svg)
    html_path = cast(str | None, args.html)
    width = cast(int, args.width)
    height = cast(int, args.height)
    scale = cast(float, args.scale)

    if width <= 0:
        _fail(f"--width must be a positive integer, not {width}")
    if height <= 0:
        _fail(f"--height must be a positive integer, not {height}")
    if not math.isfinite(scale) or scale <= 0:
        _fail(f"--scale must be a finite positive number, not {scale}")

    text, option = _read_option(option_source)
    series = _drawable_series(option, text)
    _lay_out(option, series, width)
    svg = _draw(option, width, height)
    try:
        missing = rasterize(svg, Path(png_path).resolve(), scale)
    except RenderError as error:
        _fail(str(error))
    if missing:
        print(
            f"echarts-render: no font has {missing}; those characters show as boxes",
            file=sys.stderr,
        )
    if svg_path:
        Path(svg_path).write_text(_presentation_attributes(svg), encoding="utf-8")
    if html_path:
        Path(html_path).write_text(_html_page(option, svg, width, height), encoding="utf-8")


if __name__ == "__main__":
    main()
