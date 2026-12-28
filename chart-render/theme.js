/**
 * The chart theme layer shared by `echarts-render` (the PNG) and the `html-report` runtime.
 *
 * `theme.json` is the structure of the house theme, with every colour written as an "@role"
 * reference; `palette.json` holds one mode's colours for those roles and its four palettes. Pure
 * functions with no DOM and no node built-ins, so node and the browser load this same file.
 */
'use strict';

/** The palette names an option can ask for with `"palette": "..."`; categorical is the default. */
const PALETTES = ['categorical', 'highlight', 'sequential', 'diverging'];

// How a line series tells itself apart from its neighbours without colour, from four series up.
const DASHES = ['solid', [7, 4], [2, 3.5]];
const SYMBOLS = ['circle', 'rect', 'triangle', 'diamond', 'roundRect'];

const isObject = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);

/** Return `value` as a list: one object or a list of them, as ECharts takes them. */
const asList = (value) => (Array.isArray(value) ? value : value == null ? [] : [value]);

/** Merge `overlay` over `base`: objects merge key by key, everything else is replaced. */
function merge(base, overlay) {
  if (!isObject(base) || !isObject(overlay)) return overlay;
  const out = {...base};
  for (const [key, value] of Object.entries(overlay)) out[key] = merge(base[key], value);
  return out;
}

/** Replace every "@role" string under `node` by the colour, or list of colours, `colors` gives it. */
function resolve(node, colors) {
  if (typeof node === 'string' && node.startsWith('@')) {
    const name = node.slice(1);
    const value = name in (colors.roles ?? {}) ? colors.roles[name] : colors[name];
    if (value === undefined) throw new Error(`theme.json uses @${name}, which palette.json lacks`);
    return Array.isArray(value) ? [...value] : value;
  }
  if (Array.isArray(node)) return node.map((item) => resolve(item, colors));
  if (isObject(node)) {
    return Object.fromEntries(Object.entries(node).map(([k, v]) => [k, resolve(v, colors)]));
  }
  return node;
}

/**
 * Build one ECharts theme per palette name from the theme structure and one mode's colours.
 * `structure.palettes` holds what each non-default palette changes; it is not a theme key itself.
 */
function build(structure, colors) {
  const {palettes = {}, ...theme} = structure;
  const base = resolve(theme, colors);
  const themes = {categorical: base};
  for (const [name, overlay] of Object.entries(palettes)) {
    themes[name] = merge(base, resolve(overlay, colors));
  }
  return themes;
}

/**
 * Split the palette an option asks for from the option: `{name, option}`, where `option` is a copy
 * without the `palette` key, which is not an ECharts key. An unknown name throws.
 */
function pick(option) {
  const {palette = 'categorical', ...rest} = option;
  if (!PALETTES.includes(palette)) {
    throw new Error(`palette ${JSON.stringify(palette)} is not one of ${PALETTES.join(', ')}`);
  }
  return {name: palette, option: rest};
}

/** Whether a place of a bar series, by its order along the axis, has a bar: `null`, `''` and `'-'` are ECharts' gaps. */
const standsAt = (series, place) => {
  const item = series.data[place];
  return !['', '-', null, undefined].includes(isObject(item) ? item.value : item);
};

/**
 * The bars that take turns along one axis: two series or more of which no two have a bar in the same place, as the
 * years so far and the years ahead do. None where the author has laid the bars out, or where an item names its place.
 */
function barsInTurn(series) {
  const bars = series.filter((s) => isObject(s) && s.type === 'bar');
  const laidOut = (s) => s.stack || s.barGap !== undefined || s.xAxisIndex || s.yAxisIndex;
  const inOrder = (s) => Array.isArray(s.data) && !s.data.some((item) => Array.isArray(isObject(item) ? item.value : item));
  if (bars.length < 2 || bars.some((s) => laidOut(s) || !inOrder(s))) return [];
  const places = Math.max(...bars.map((s) => s.data.length));
  const meet = Array.from({length: places}, (_, place) => bars.filter((s) => standsAt(s, place)).length > 1);
  return meet.includes(true) ? [] : bars;
}

/**
 * Apply the series rules the theme layer owns, on a copy of the option: bars that take turns stand in one place, over
 * their label, not each beside a gap; from four line series up, each line gets its own dash and marker, so no pair of
 * lines is told apart by colour alone; the highlight palette draws its first line heavier than the rest. What the
 * author wrote wins.
 */
function decorate(option, name = 'categorical') {
  const series = asList(option.series);
  const written = series.filter((s) => isObject(s) && s.type === 'line' && !s.context);
  const lines = written.length < (name === 'highlight' ? 2 : 4) ? [] : written;
  const inTurn = barsInTurn(series);
  if (!lines.length && !inTurn.length) return option;
  const decorated = series.map((s) => {
    if (inTurn.includes(s)) return {...s, barGap: '-100%'};
    if (!lines.includes(s)) return s;
    const at = lines.indexOf(s);
    const out = {...s, lineStyle: {...s.lineStyle}};
    if (lines.length >= 4) {
      out.lineStyle.type ??= DASHES[at % DASHES.length];
      out.symbol ??= SYMBOLS[at % SYMBOLS.length];
      out.showSymbol ??= true;
      out.symbolSize ??= 6;
    }
    if (name === 'highlight' && lines.length > 1) out.lineStyle.width ??= at === 0 ? 3.5 : 1.75;
    return out;
  });
  return {...option, series: Array.isArray(option.series) ? decorated : decorated[0]};
}

module.exports = {PALETTES, asList, build, decorate, isObject, merge, pick, resolve};
