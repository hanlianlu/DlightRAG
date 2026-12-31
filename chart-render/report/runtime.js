/**
 * The `html-report` browser runtime. `html_report.py` inlines it as the body of one function, after
 * theme.js, core.js and explore.js, with `require` serving those three and `DATA` carrying theme.json and
 * palette.json; the only global it adds is `window.Report`. It hydrates the author's fragment
 * (slicers, pages, charts, tables) once the document is parsed and keeps every chart laid out for
 * the width its own figure has.
 *
 * It runs inside the product's sandbox: no storage, no dialogs, no network, no popups.
 */
const Core = require('core.js');
const Explore = require('explore.js');

const doc = document;
const root = doc.documentElement;
const win = window;

// ---- language ---------------------------------------------------------------------------------

// The build sets `lang` from the fragment's own text, so the controls speak the report's language.
const isChinese = () => (root.getAttribute('lang') || '').toLowerCase().startsWith('zh');
const STRINGS = {
  zh: {all: '全部', reset: '重置', filters: '筛选', empty: '没有符合当前筛选的数据', insight: '洞察', caution: '注意', risk: '风险', note: '说明', onPage: '本页小节', source: '出处', address: '地址', published: '发布', retrieved: '取得', passage: '原文片段', close: '关闭', same: '持平', drag: '拖动或用方向键调整', broken: '这一块无法显示'},
  en: {all: 'All', reset: 'Reset', filters: 'Filters', empty: 'No data matches the current filters', insight: 'Insight', caution: 'Caution', risk: 'Risk', note: 'Note', onPage: 'On this page', source: 'Source', address: 'Address', published: 'Published', retrieved: 'Retrieved', passage: 'Passage', close: 'Close', same: 'Flat', drag: 'Drag, or use the arrow keys', broken: 'This block could not be drawn'},
};
let text = STRINGS.en;

// ---- state ------------------------------------------------------------------------------------

// The section index is a rail down the side of a page where the screen leaves a column of 52rem beside it (with the rail,
// the gap and the gutters, in rem), which a table of six columns fits, and a strip under the tabs where it does not.
const RAIL_QUERY = '(min-width: 68rem)';
// A page holds an index from this many second-level headings; two are not worth a list.
const INDEX_MIN = 3;
// A table is a wide table, and a row of it a card on a phone, from this many columns.
const WIDE_COLUMNS = 3;
// Below this width a source opens as a sheet along the bottom of the screen, not beside its figure.
const NARROW_QUERY = '(max-width: 719px)';

const state = {}; // slicer id -> value
const slicers = new Map(); // id -> {def, el, sync()}
const charts = new Map(); // id -> record
const pages = []; // {id, title, el, tab, index}
const waiting = [];
let hydrated = false;
let themes = null;
let mode = 'light';

const colorQuery = win.matchMedia ? win.matchMedia('(prefers-color-scheme: dark)') : null;
const motionQuery = win.matchMedia ? win.matchMedia('(prefers-reduced-motion: reduce)') : null;
const printQuery = win.matchMedia ? win.matchMedia('print') : null;
const railQuery = win.matchMedia ? win.matchMedia(RAIL_QUERY) : null;
const narrowQuery = win.matchMedia ? win.matchMedia(NARROW_QUERY) : null;

const systemMode = () => (colorQuery && colorQuery.matches ? 'dark' : 'light');

/** The mode this document wears: the frame's attribute when the product set one, the system otherwise. */
const chosenMode = () => {
  const declared = root.getAttribute('data-color-mode');
  return declared === 'dark' || declared === 'light' ? declared : systemMode();
};

function buildThemes() {
  mode = chosenMode();
  themes = Core.themes(DATA.structure, DATA.palette[mode], win.getComputedStyle(doc.body).fontFamily);
  for (const [name, theme] of Object.entries(themes)) echarts.registerTheme(`report-${mode}-${name}`, theme);
}

/** Rebuild the themes and redraw every chart already on the page after the colour mode changed. */
function repaint() {
  if (chosenMode() === mode) return;
  buildThemes();
  for (const record of charts.values()) {
    record.themeKey = null;
    scheduleRender(record);
  }
}

const el = (tag, attrs = {}, children = []) => {
  const node = doc.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === 'text') node.textContent = value;
    else if (value !== undefined && value !== null) node.setAttribute(key, value);
  }
  for (const child of children) node.append(child);
  return node;
};

// ---- slicers ----------------------------------------------------------------------------------

function parseJson(raw, fallback) {
  try {
    return JSON.parse(raw);
  } catch (error) {
    return fallback;
  }
}

const attributeNumber = (node, name) => {
  const raw = node.getAttribute(name);
  return raw === null || raw.trim() === '' ? NaN : Number(raw);
};

function readSlicerDef(node) {
  const id = node.getAttribute('data-slicer');
  if (!id) return null;
  const kind = node.getAttribute('data-type');
  const type = kind === 'metric' || kind === 'slider' ? kind : 'filter';
  const def = {id, type, label: node.getAttribute('data-label') || id, ui: node.getAttribute('data-ui') || 'auto'};
  if (type === 'slider') {
    const [min, max, step] = ['data-min', 'data-max', 'data-step'].map((name) => attributeNumber(node, name));
    if (![min, max, step].every(Number.isFinite) || !(max > min) || !(step > 0)) return null;
    const first = attributeNumber(node, 'data-value');
    return {...def, mode: 'single', min, max, step, unit: node.getAttribute('data-unit') || '', value: Number.isFinite(first) ? first : min};
  }
  if (type === 'metric') {
    def.options = parseJson(node.getAttribute('data-options'), []).filter((o) => o && o.label && o.y);
    if (!def.options.length) return null;
    def.mode = 'single';
    return def;
  }
  def.field = node.getAttribute('data-field');
  def.mode = node.getAttribute('data-mode') === 'multi' ? 'multi' : 'single';
  def.all = node.getAttribute('data-all') !== 'false';
  const values = node.getAttribute('data-values');
  if (values) def.values = parseJson(values, []).map(String);
  return def.field || def.values ? def : null;
}

const copy = (value) => (Array.isArray(value) ? [...value] : value);

function emitSlicer(id) {
  doc.dispatchEvent(new CustomEvent('report:slicer', {detail: {id, value: copy(state[id])}}));
}

// A slider moves many times a frame; its event goes out once a frame, with the latest value.
const pendingEvents = new Set();
function emitLater(id) {
  if (!pendingEvents.size) {
    win.requestAnimationFrame(() => {
      const ids = [...pendingEvents];
      pendingEvents.clear();
      for (const pending of ids) emitSlicer(pending);
    });
  }
  pendingEvents.add(id);
}

/** The charts a slicer decides: the ones that list it in "filters" and the ones whose text holds its {id}. */
const watchers = (id) => [...charts.values()].filter((record) => record.watching.has(id));

function setSlicer(id, value) {
  const entry = slicers.get(id);
  if (!entry) return;
  const {def} = entry;
  let next;
  if (def.type === 'metric') {
    const match = def.options.find((o) => o.label === value || o.y === value);
    if (!match) return;
    next = match.label;
  } else if (def.type === 'slider') {
    next = Core.snapSlider(def, value);
    if (next === null) return;
  } else if (def.mode === 'multi') {
    next = (Array.isArray(value) ? value : value === null || value === '' ? [] : [value]).map(String);
    if (def.values) next = next.filter((v) => def.values.includes(v));
  } else {
    next = value === undefined || value === null || value === '' ? null : String(value);
    if (next !== null && def.values && !def.values.includes(next)) return;
    if (next === null && def.all === false) next = Core.slicerDefault(def);
  }
  const changed = JSON.stringify(state[id]) !== JSON.stringify(next);
  state[id] = next;
  entry.sync();
  if (!changed) return;
  const live = def.type === 'slider';
  for (const record of watchers(id)) {
    // A slider is dragged: each frame replaces the last at once, with nothing animating in between.
    record.instant ||= live;
    scheduleRender(record);
  }
  if (live) emitLater(id);
  else emitSlicer(id);
}

function differsFromDefault(def, value) {
  const dflt = Core.slicerDefault(def);
  return Array.isArray(value) ? value.length > 0 : value !== dflt;
}

/** Mark which edges of a scrolling row have more behind them, so the stylesheet can fade them. */
function watchOverflow(row) {
  const mark = () => {
    const room = row.scrollWidth - row.clientWidth;
    const flags = [];
    if (room > 1 && row.scrollLeft > 1) flags.push('start');
    if (room > 1 && row.scrollLeft < room - 1) flags.push('end');
    row.setAttribute('data-overflow', flags.join(' '));
  };
  row.addEventListener('scroll', mark, {passive: true});
  if (win.ResizeObserver) new win.ResizeObserver(mark).observe(row);
  win.requestAnimationFrame(mark);
}

/** A real range input with its label, its current value and its two ends; the fill follows the thumb. */
function buildSlider(node, def) {
  const labelId = `slicer-${def.id}-label`;
  node.textContent = '';
  node.classList.add('slicer-ready');
  const label = el('span', {class: 'slicer-label', id: labelId, text: def.label});
  const reset = el('button', {type: 'button', class: 'slicer-reset', text: text.reset});
  const shown = el('span', {class: 'slicer-value', 'aria-hidden': 'true'});
  const input = el('input', {
    type: 'range',
    class: 'slicer-range',
    'aria-labelledby': labelId,
    min: String(def.min),
    max: String(def.max),
    step: String(def.step),
  });
  const ends = el('span', {class: 'slicer-ends', 'aria-hidden': 'true'}, [
    el('span', {text: Core.formatSlider(def, def.min)}),
    el('span', {text: Core.formatSlider(def, Core.snapSlider(def, def.max))}),
  ]);
  input.addEventListener('input', () => setSlicer(def.id, input.valueAsNumber));
  reset.addEventListener('click', () => setSlicer(def.id, Core.slicerDefault(def)));
  node.append(el('div', {class: 'slicer-head'}, [label, reset, shown]), input, ends);
  const entry = {
    def,
    el: node,
    sync() {
      const value = state[def.id];
      const words = Core.formatSlider(def, value);
      input.value = String(value);
      input.setAttribute('aria-valuetext', words);
      input.style.setProperty('--ratio', String((value - def.min) / (def.max - def.min)));
      shown.textContent = words;
      reset.classList.toggle('on', differsFromDefault(def, value));
    },
  };
  slicers.set(def.id, entry);
  entry.sync();
}

function buildSlicer(node, def) {
  if (def.type === 'slider') return buildSlider(node, def);
  const choices = def.type === 'metric' ? def.options.map((o) => o.label) : Core.filterValues(def, [...charts.values()].map((c) => c.spec));
  const useSelect = def.ui === 'select' ? def.mode !== 'multi' : def.ui === 'chips' ? false : def.mode === 'single' && choices.length > 6;
  const labelId = `slicer-${def.id}-label`;
  node.textContent = '';
  node.classList.add('slicer-ready');
  const label = el('span', {class: 'slicer-label', id: labelId, text: def.label});
  const reset = el('button', {type: 'button', class: 'slicer-reset', text: text.reset});
  reset.addEventListener('click', () => setSlicer(def.id, Core.slicerDefault(def)));
  let control;
  let sync;
  if (useSelect) {
    const select = el('select', {class: 'slicer-select', 'aria-labelledby': labelId});
    const options = [];
    if (def.type === 'filter' && def.all) options.push({value: '', label: text.all});
    for (const choice of choices) options.push({value: choice, label: choice});
    for (const option of options) select.append(el('option', {value: option.value, text: option.label}));
    select.addEventListener('change', () => setSlicer(def.id, select.value === '' ? null : select.value));
    control = el('div', {class: 'slicer-control'}, [select]);
    sync = () => {
      const value = state[def.id];
      select.value = value === null || value === undefined ? '' : String(value);
    };
  } else {
    const group = el('div', {class: 'chips', role: 'group', 'aria-labelledby': labelId});
    const chips = [];
    const add = (value, labelText, isAll = false) => {
      const chip = el('button', {type: 'button', class: 'chip', text: labelText, 'data-label': labelText, 'aria-pressed': 'false'});
      chip.dataset.value = isAll ? '' : String(value);
      chip.addEventListener('click', () => {
        if (isAll) return setSlicer(def.id, def.mode === 'multi' ? [] : null);
        if (def.mode === 'multi') {
          const current = state[def.id] || [];
          const next = current.includes(String(value)) ? current.filter((v) => v !== String(value)) : [...current, String(value)];
          return setSlicer(def.id, next);
        }
        return setSlicer(def.id, value);
      });
      group.append(chip);
      chips.push({chip, value, isAll});
    };
    if (def.type === 'filter' && def.all) add(null, text.all, true);
    for (const choice of choices) add(choice, choice);
    control = el('div', {class: 'slicer-control'}, [group]);
    watchOverflow(group);
    sync = () => {
      const value = state[def.id];
      for (const {chip, value: v, isAll} of chips) {
        const pressed = isAll
          ? Array.isArray(value) ? value.length === 0 : value === null
          : Array.isArray(value) ? value.includes(String(v)) : String(value) === String(v);
        chip.setAttribute('aria-pressed', pressed ? 'true' : 'false');
      }
    };
  }
  node.append(label, control, reset);
  const entry = {
    def,
    el: node,
    sync() {
      sync();
      reset.classList.toggle('on', differsFromDefault(def, state[def.id]));
    },
  };
  slicers.set(def.id, entry);
  entry.sync();
}

function readSlicers() {
  const specs = [...charts.values()].map((c) => c.spec);
  for (const node of doc.querySelectorAll('.slicer[data-slicer]')) {
    const def = readSlicerDef(node);
    if (!def) continue;
    state[def.id] = Core.slicerDefault(def);
    node.dataset.reportSlicer = def.id;
    // The chart specs name slicers by id; give each its definition.
    for (const spec of specs) if (spec.filters.includes(def.id)) spec.slicers[def.id] = def;
    // Choices are read from the charts' rows, so build the controls after the specs know the defs.
    slicers.set(def.id, {def, el: node, sync() {}});
  }
  for (const {el: node, def} of [...slicers.values()]) buildSlicer(node, def);
  // A chart redraws for the slicers it lists and for the ones its text names with {id}.
  const known = [...slicers.keys()];
  for (const record of charts.values()) {
    record.watching = new Set([...record.spec.filters, ...Core.tokenIds(record.spec.option, known)]);
  }
  // A page-level slicer stays in view: wrap runs of them in a sticky bar. A slider is too tall for
  // that and stays where the author put it.
  const pageLevel = [...doc.querySelectorAll('.slicer.slicer-ready')].filter(
    (n) => n.getAttribute('data-type') !== 'slider' && !n.closest('.card, figure, .callout, .kpis, .timeline, table'),
  );
  for (const node of pageLevel) {
    if (node.parentElement && node.parentElement.classList.contains('slicer-bar')) continue;
    const bar = el('div', {class: 'slicer-bar', role: 'group', 'aria-label': text.filters});
    node.before(bar);
    bar.append(node);
    let next = bar.nextElementSibling;
    while (
      next &&
      next.classList.contains('slicer') &&
      next.classList.contains('slicer-ready') &&
      next.getAttribute('data-type') !== 'slider'
    ) {
      const following = next.nextElementSibling;
      bar.append(next);
      next = following;
    }
  }
}

// ---- charts -----------------------------------------------------------------------------------

/** Replace each `dataset.from` of an option by the rows of the shared `data-*` block it names. */
function resolveDatasets(option, datasets) {
  const entries = Array.isArray(option.dataset) ? option.dataset : option.dataset ? [option.dataset] : [];
  for (const entry of entries) {
    if (!entry || typeof entry !== 'object' || !('from' in entry)) continue;
    const rows = datasets[entry.from];
    if (!Array.isArray(rows)) {
      throw new Error(`the data block data-${entry.from} is missing or is not a list of rows`);
    }
    delete entry.from;
    entry.source = rows;
  }
}

function readCharts() {
  const datasets = {};
  for (const node of doc.querySelectorAll('script[type="application/json"][id^="data-"]')) {
    datasets[node.id.slice(5)] = parseJson(node.textContent, null);
  }
  for (const figure of doc.querySelectorAll('figure[data-chart]')) {
    const id = figure.getAttribute('data-chart');
    const script = doc.getElementById(`chart-${id}`);
    const block = script ? parseJson(script.textContent, null) : null;
    const record = {
      id,
      figure,
      body: null,
      caption: null,
      emptyNode: null,
      errorNode: null,
      instance: null,
      themeKey: null,
      width: 0,
      dirty: true,
      fatal: false,
      instant: false,
      watching: new Set(),
      after: [], // what to do once the chart has been drawn: a handle over one of its points is put where the point is
      frame: 0,
      spec: {
        id,
        filters: block && Array.isArray(block.filters) ? block.filters : [],
        unfiltered: block && block.unfiltered,
        aspect: block && block.aspect,
        minHeight: block && block.minHeight,
        orient: block && block.orient,
        tips: block && block.tips,
        digits: block && block.digits,
        option: block && block.option ? block.option : {},
        slicers: {},
      },
    };
    record.body = el('div', {class: 'chart-body', role: 'img'});
    record.emptyNode = el('div', {class: 'chart-empty', hidden: ''}, [el('span', {text: text.empty})]);
    record.errorNode = el('div', {class: 'chart-error', hidden: '', role: 'alert'});
    record.body.append(record.emptyNode);
    figure.prepend(record.body);
    figure.append(record.errorNode);
    charts.set(id, record);
    if (!block) {
      record.fatal = true;
      showError(record, new Error(`the JSON block chart-${id} is missing or is not valid JSON`));
    } else {
      try {
        resolveDatasets(record.spec.option, datasets);
      } catch (error) {
        record.fatal = true;
        showError(record, error);
      }
    }
  }
}

function showError(record, error) {
  record.errorNode.textContent = `This chart could not be drawn: ${error && error.message ? error.message : error}`;
  record.errorNode.hidden = false;
  record.body.classList.add('failed');
}

/** A chart is drawn where it can be seen: not on a page that is not shown, nor in a closed disclosure, which draws it
 * when it opens. */
const isVisible = (record) => record.figure.offsetParent !== null && record.figure.checkVisibility?.() !== false && record.body.clientWidth > 0;

function scheduleRender(record) {
  record.dirty = true;
  if (record.frame) return;
  record.frame = win.requestAnimationFrame(() => {
    record.frame = 0;
    renderChart(record);
  });
}

function setCaption(record, caption) {
  let node = record.caption;
  if (!caption) {
    if (node) node.remove();
    record.caption = null;
    return;
  }
  if (!node) {
    node = el('figcaption', {class: 'chart-caption'}, [el('span', {class: 'chart-title'}), el('span', {class: 'chart-subtitle'})]);
    record.figure.prepend(node);
    record.caption = node;
  }
  node.firstChild.textContent = caption.title;
  node.lastChild.textContent = caption.subtitle;
  node.lastChild.hidden = !caption.subtitle;
  node.firstChild.hidden = !caption.title;
  record.body.setAttribute('aria-label', [caption.title, caption.subtitle].filter(Boolean).join(' · '));
}

function ensureInstance(record, paletteName) {
  const key = `report-${mode}-${paletteName}`;
  if (record.instance && record.themeKey === key) return;
  if (record.instance) record.instance.dispose();
  record.instance = echarts.init(record.body, key, {renderer: 'svg'});
  record.themeKey = key;
  // The empty-state node lives in the body; ECharts only appends its own layers.
  if (!record.emptyNode.isConnected) record.body.append(record.emptyNode);
}

function renderChart(record) {
  if (record.fatal || !record.dirty || !isVisible(record)) return;
  const width = Math.floor(record.body.clientWidth);
  try {
    const slicerDefs = Object.fromEntries([...slicers].map(([slicerId, entry]) => [slicerId, entry.def]));
    const plan = Core.prepare(record.spec, state, width, {themes, slicers: slicerDefs, lang: isChinese() ? 'zh' : 'en'});
    record.dirty = false;
    record.width = width;
    record.errorNode.hidden = true;
    record.body.classList.remove('failed');
    record.figure.dataset.profile = plan.profile;
    setCaption(record, plan.caption);
    record.body.style.height = `${plan.height}px`;
    ensureInstance(record, plan.theme);
    record.emptyNode.hidden = !plan.empty;
    record.body.classList.toggle('empty', plan.empty);
    if (plan.empty) {
      record.instance.clear();
    } else {
      const reduced = motionQuery && motionQuery.matches;
      record.instance.setOption(
        {...plan.option, animation: !reduced && !record.instant, animationDuration: 320, animationDurationUpdate: 240},
        {notMerge: true},
      );
      record.instant = false;
    }
    record.instance.resize({width, height: plan.height});
    readByKeys(record, plan);
    for (const fn of record.after) fn();
  } catch (error) {
    record.dirty = false;
    showError(record, error);
  }
}

/**
 * A chart is read by the keyboard as by a pointer: it takes the focus, the arrows (and Home, End) move its tooltip from
 * point to point, each said in words to a screen reader, and Escape puts it away.
 */
function readByKeys(record, plan) {
  record.plan = plan;
  if (record.spoken || plan.empty) return;
  record.spoken = el('span', {class: 'sr-only', 'aria-live': 'polite'});
  record.figure.append(record.spoken);
  record.body.tabIndex = 0;
  record.body.setAttribute('role', 'group');
  const has = (item) => {
    const value = item && typeof item === 'object' && !Array.isArray(item) ? item.value : item;
    return Array.isArray(value) ? value.every((v) => v !== null && v !== undefined) : value !== null && value !== undefined;
  };
  // Each place along the axis that says something, and the series a tooltip stands at there.
  const places = () => {
    const series = record.instance.getOption().series;
    const found = [];
    const length = Math.max(0, ...series.map((s) => (s.data ? s.data.length : 0)));
    for (let at = 0; at < length; at += 1) {
      const index = series.findIndex((s) => s.tooltip?.show !== false && !s.silent && has(s.data?.[at]));
      const told = record.plan.tips ? record.plan.tips[at] : true;
      if (index >= 0 && told) found.push({seriesIndex: index, dataIndex: at});
    }
    return found;
  };
  // What the tooltip at a place says, in one line: the chart's own tip, or the category and each series' value there.
  const told = (index) => {
    if (record.plan.tips) return Core.tipWords(record.plan.tips[index]);
    const {series, xAxis} = record.instance.getOption();
    const values = series.filter((s) => s.name && has(s.data?.[index])).map((s) => `${s.name} ${s.data[index]?.value ?? s.data[index]}`);
    return [xAxis?.[0]?.data?.[index], ...values].filter((word) => word !== undefined).join(', ');
  };
  let at = -1;
  record.body.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') {
      record.instance.dispatchAction({type: 'hideTip'});
      return;
    }
    const step = {ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1, Home: -Infinity, End: Infinity}[event.key];
    if (step === undefined) return;
    const all = places();
    if (!all.length) return;
    event.preventDefault();
    at = at < 0 && step === -1 ? all.length - 1 : Math.min(all.length - 1, Math.max(0, at + step));
    record.instance.dispatchAction({type: 'showTip', ...all[at]});
    record.spoken.textContent = told(all[at].dataIndex);
  });
  record.body.addEventListener('blur', () => record.instance.dispatchAction({type: 'hideTip'}));
}

function renderAll() {
  for (const record of charts.values()) scheduleRender(record);
}

/** A print is laid out and taken with no frame in between, so every chart is drawn at once, at the width it has on the
 * paper, and again for the screen when the printing is done. */
function renderNow() {
  for (const record of charts.values()) {
    record.dirty = true;
    record.instant = true;
    renderChart(record);
    record.instance?.getZr().flush();
  }
}

function observeSizes() {
  if (!win.ResizeObserver) return;
  const observer = new win.ResizeObserver((entries) => {
    for (const entry of entries) {
      const record = [...charts.values()].find((r) => r.figure === entry.target);
      if (!record) continue;
      const width = Math.floor(record.body.clientWidth);
      if (width > 0 && Math.abs(width - record.width) >= 1) scheduleRender(record);
    }
  });
  for (const record of charts.values()) observer.observe(record.figure);
}

// ---- pages ------------------------------------------------------------------------------------

/** How far down the document a page is read from its start: its first line stands under the tabs, not behind them. */
function startOf(page) {
  const bar = page.tab.parentElement;
  const under = (parseFloat(bar.style.getPropertyValue('--bar-top')) || 0) + bar.offsetHeight;
  return page.el.getBoundingClientRect().top + win.scrollY - under;
}

/**
 * Show one page. A reader leaves a page halfway to look something up in another and comes back: with `scroll`, a page
 * opens where it was left, one not read yet at its start, and the tab of the page in view goes back to its start. A reader
 * who stands past the start of the pages is never put back above it: a page then opens at the later of its start and where
 * it was left.
 */
function showPage(id, options = {}) {
  const page = pages.find((p) => p.id === id) || pages[0];
  if (!page) return;
  const from = pages.find((p) => !p.el.hidden);
  const again = from === page;
  const at = win.scrollY; // read before the pages change: a shorter page pulls the scroll up with it
  if (from && !again) from.left = at;
  for (const p of pages) {
    const active = p === page;
    p.el.hidden = !active;
    p.tab.setAttribute('aria-selected', active ? 'true' : 'false');
    p.tab.tabIndex = active ? 0 : -1;
  }
  if (options.focus) page.tab.focus({preventScroll: true});
  if (options.hash !== false) {
    const kept = win.history.state;
    try {
      win.history.replaceState(kept, '', `#${page.id}`);
    } catch (error) {
      try {
        // A sandboxed `srcdoc` refuses a URL through its history. Replacing its own fragment writes no entry either; it
        // drops what the entry kept, which is written back.
        win.location.replace(`${win.location.href.split('#')[0]}#${page.id}`);
        win.history.replaceState(kept, '');
      } catch (inner) {
        // A frame that refuses to change its URL still shows the page.
      }
    }
  }
  updateRelevance();
  for (const record of charts.values()) if (page.el.contains(record.figure)) scheduleRender(record);
  if (options.scroll) {
    const start = startOf(page);
    let top;
    if (again) top = Math.min(at, start);
    else if (at >= start - 1) top = Math.max(start, page.left ?? start); // a pixel for a scroll position that was rounded
    else top = page.left ?? at;
    win.scrollTo({top});
  }
  trackIndex();
}

function setupPages() {
  const sections = [...doc.querySelectorAll('[data-page]')];
  if (sections.length < 2) return;
  const list = el('div', {class: 'tabs', role: 'tablist'});
  sections.forEach((section, index) => {
    const id = section.getAttribute('data-page') || `page-${index + 1}`;
    const title = section.getAttribute('data-title') || id;
    if (!section.id) section.id = `page-${id}`;
    const tab = el('button', {type: 'button', role: 'tab', id: `tab-${id}`, class: 'tab', 'aria-selected': 'false', 'aria-controls': section.id, tabindex: '-1', text: title, 'data-label': title});
    tab.dataset.tab = id;
    section.setAttribute('role', 'tabpanel');
    section.setAttribute('aria-labelledby', tab.id);
    section.classList.add('page');
    tab.addEventListener('click', () => showPage(id, {scroll: true}));
    list.append(tab);
    pages.push({id, title, el: section, tab});
  });
  list.addEventListener('keydown', (event) => {
    const at = pages.findIndex((p) => p.tab === doc.activeElement);
    if (at < 0) return;
    const last = pages.length - 1;
    const target = {ArrowRight: at === last ? 0 : at + 1, ArrowLeft: at === 0 ? last : at - 1, Home: 0, End: last}[event.key];
    if (target === undefined) return;
    event.preventDefault();
    showPage(pages[target].id, {focus: true, scroll: true});
  });
  sections[0].before(list);
  for (const page of pages) buildIndex(page);
  const wanted = (win.location.hash || '').slice(1);
  showPage(pages.some((p) => p.id === wanted) ? wanted : pages[0].id, {hash: false});
  if (wanted) reveal(wanted);
  win.addEventListener('hashchange', () => {
    // An entry that keeps a place is `popstate`'s to restore, whatever its address names.
    if (keptPlace(win.history.state)) return;
    const next = (win.location.hash || '').slice(1);
    if (pages.some((p) => p.id === next)) showPage(next, {hash: false});
    else reveal(next);
  });
}

// ---- links within the report ------------------------------------------------------------------

/** Bring the element `id` into sight: its page shown, every disclosure around it and itself open, scrolled to; then `then`. */
function reveal(id, then) {
  const target = id ? doc.getElementById(id) : null;
  if (!target) return;
  const page = pages.find((p) => p.el.contains(target));
  if (page) showPage(page.id, {hash: false});
  for (let node = target; node; node = node.parentElement) {
    if (node instanceof win.HTMLDetailsElement) node.open = true;
  }
  // the charts the page and the disclosures now show are drawn first: they move what stands below them
  afterFrames(() => {
    target.scrollIntoView({block: 'start'});
    then?.();
  });
}

/** Whether an entry of the history holds a place `keepPlace` wrote. */
const keptPlace = (entry) => typeof entry?.y === 'number';

/**
 * Write where the reader stands (the page in view and how far down it) into the history: `replaceState` for the entry he
 * is on, `pushState` for a new one. No URL goes with it: a sandboxed frame refuses one and takes the entry.
 */
function keepPlace(method) {
  try {
    win.history.scrollRestoration = 'manual';
    win.history[method]({page: pages.find((p) => !p.el.hidden)?.id ?? null, y: win.scrollY}, '');
  } catch (error) {
    // A frame that refuses its history still follows the link.
  }
}

/** Follow a link within the report, leaving an entry where it stood and one where it leads: the browser's Back returns
 * the reader and Forward takes him there again. A link names an element, or a page by its id. */
function follow(id) {
  keepPlace('replaceState');
  if (pages.some((p) => p.id === id)) {
    showPage(id, {hash: false, scroll: true});
    keepPlace('pushState');
  } else {
    reveal(id, () => keepPlace('pushState'));
  }
}

/**
 * Every link within the report is the runtime's: in a sandboxed `srcdoc` the browser would read `#id` against the address
 * of whatever frames the report and load that in its place. A link a listener of its own has taken (a section index's,
 * which scrolls its page and writes no entry) is left to it.
 */
function setupLinks() {
  doc.addEventListener('click', (event) => {
    const link = event.target instanceof win.Element ? event.target.closest('a[href^="#"]') : null;
    if (!link || event.defaultPrevented) return;
    event.preventDefault();
    follow(link.getAttribute('href').slice(1));
  });
  win.addEventListener('popstate', (event) => {
    const place = event.state;
    if (!keptPlace(place)) return;
    if (place.page) showPage(place.page, {hash: false});
    afterFrames(() => win.scrollTo({top: place.y}));
  });
}

/** A slicer shows while a chart it filters is on screen; a shared slicer leaves the pages it does not touch. */
function updateRelevance() {
  for (const {def, el: node} of slicers.values()) {
    const used = [...charts.values()].filter((c) => c.spec.filters.includes(def.id));
    node.hidden = used.length > 0 && !used.some((c) => c.figure.offsetParent !== null);
  }
  for (const bar of doc.querySelectorAll('.slicer-bar')) bar.hidden = [...bar.children].every((n) => n.hidden);
}

// ---- the section index ------------------------------------------------------------------------

const reducedMotion = () => !!(motionQuery && motionQuery.matches);

/** The index of the page in view: the heading under the sticky bars, or the last heading when the page ends. */
function currentEntry(page) {
  const {entries} = page.index;
  const line = stackHeight + 24;
  const atEnd = win.innerHeight + win.scrollY >= root.scrollHeight - 2;
  if (atEnd) return entries[entries.length - 1];
  let current = entries[0];
  for (const entry of entries) {
    if (entry.heading.getBoundingClientRect().top <= line) current = entry;
    else break;
  }
  return current;
}

function markCurrent(page, entry) {
  const {index} = page;
  if (index.current === entry) return;
  index.current = entry;
  for (const item of index.entries) {
    if (item === entry) item.link.setAttribute('aria-current', 'location');
    else item.link.removeAttribute('aria-current');
  }
  // A strip scrolls to keep the heading in view in sight; a rail shows every one.
  const list = index.list;
  if (index.nav.getAttribute('data-form') === 'strip' && list.scrollWidth > list.clientWidth) {
    const link = entry.link;
    list.scrollTo({left: link.offsetLeft - (list.clientWidth - link.offsetWidth) / 2, behavior: reducedMotion() ? 'auto' : 'smooth'});
  }
}

let indexFrame = 0;
/** Mark the heading in view in the index of the page that shows; at most once a frame. */
function trackIndex() {
  if (indexFrame) return;
  indexFrame = win.requestAnimationFrame(() => {
    indexFrame = 0;
    for (const page of pages) if (page.index && !page.el.hidden) markCurrent(page, currentEntry(page));
  });
}

/** The index of a page that asks for one (`[data-index]` on it or on what holds it): a link to each of its sections. */
function buildIndex(page) {
  if (!page.el.closest('[data-index]')) return;
  const headings = [...page.el.querySelectorAll('h2')].filter((h) => !h.closest('details') && h.textContent.trim());
  if (headings.length < INDEX_MIN) return;
  const body = el('div', {class: 'page-body'});
  body.append(...page.el.childNodes);
  const list = el('ol');
  const entries = headings.map((heading, at) => {
    if (!heading.id) heading.id = `section-${page.id}-${at + 1}`;
    const title = heading.getAttribute('data-short') || heading.textContent.trim();
    const link = el('a', {href: `#${heading.id}`, 'data-label': title, text: title});
    link.addEventListener('click', (event) => {
      event.preventDefault();
      heading.setAttribute('tabindex', '-1');
      heading.scrollIntoView({block: 'start', behavior: reducedMotion() ? 'auto' : 'smooth'});
      heading.focus({preventScroll: true});
      markCurrent(page, entries[at]);
    });
    list.append(el('li', {}, [link]));
    return {heading, link};
  });
  const nav = el('nav', {class: 'page-index', 'aria-label': text.onPage}, [list]);
  page.el.append(nav, body);
  page.el.classList.add('has-index');
  watchOverflow(list);
  page.index = {nav, list, entries, current: null};
}

/** The index is a rail on a wide screen and a strip under the tabs on a narrower one; the report says which. */
function setIndexForm() {
  const rail = !!(railQuery && railQuery.matches);
  const report = doc.querySelector('.report');
  const indexed = pages.some((page) => page.index);
  if (report) {
    if (indexed) report.setAttribute('data-indexed', rail ? 'rail' : 'strip');
    else report.removeAttribute('data-indexed');
  }
  for (const page of pages) if (page.index) page.index.nav.setAttribute('data-form', rail ? 'rail' : 'strip');
}

// ---- sticky bars ------------------------------------------------------------------------------

let stackHeight = 0;

/** Sticky bars stack: each sits under the ones before it, and `--stack` is how tall they are together. */
function placeBars() {
  let offset = 0;
  const bars = [...doc.querySelectorAll('.slicer-bar, .tabs, .page-index[data-form="strip"]')];
  bars.forEach((bar, index) => {
    bar.style.setProperty('--bar-top', `${offset}px`);
    bar.style.zIndex = String(30 - index);
    offset += bar.offsetHeight;
  });
  stackHeight = offset;
  root.style.setProperty('--stack', `${offset}px`);
  trackIndex();
}

function stackStickyBars() {
  if (win.ResizeObserver) {
    // A bar that shows or hides (a page's strip, a slicer bar a page does not need) changes the size of what it holds.
    const observer = new win.ResizeObserver(placeBars);
    for (const bar of doc.querySelectorAll('.slicer-bar, .tabs, .page-index')) observer.observe(bar);
  } else {
    win.addEventListener('resize', placeBars);
  }
  placeBars();
  win.addEventListener('scroll', trackIndex, {passive: true});
  if (railQuery && railQuery.addEventListener) {
    railQuery.addEventListener('change', () => {
      setIndexForm();
      placeBars();
    });
  }
}

// ---- sources ----------------------------------------------------------------------------------

/**
 * A figure that carries its source opens it. The fragment marks the figure `<span class="src" data-src="s1">` and holds
 * the entries in one JSON block, a script of type application/json whose id is `sources`: `{s1: {text, documents: [{url,
 * published, retrieved}], quote}}`. The runtime makes the figure a button and opens the entry in one popover: the
 * source's words, each document's address and days, and the passage. Every word of an entry is set as text, never
 * as markup. An address is text, since the sandbox a report runs in follows no link; where the report runs on its own
 * (not framed) an http(s) address is also a link that opens in a new page and tells it nothing of this one.
 */
let sourceEntries = {};
let popover = null;
let popoverOwner = null;
let popoverClosed = null; // {owner, at}: the figure the popover closed on, and when

const isEntry = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);
const framed = () => {
  try {
    return win.parent !== win;
  } catch (error) {
    return true;
  }
};

/** An address as the reader gets it: a link where one can be followed, the text of it everywhere. */
function addressNode(url) {
  let target = null;
  try {
    const parsed = new URL(url);
    if (parsed.protocol === 'http:' || parsed.protocol === 'https:') target = parsed.href;
  } catch (error) {
    target = null;
  }
  if (target === null || framed()) return el('code', {class: 'source-url', text: url});
  return el('a', {class: 'source-url', href: target, target: '_blank', rel: 'noopener noreferrer', text: url});
}

function sourceBody(entry) {
  const nodes = [];
  if (typeof entry.text === 'string' && entry.text) nodes.push(el('p', {class: 'source-text', text: entry.text}));
  for (const document of Array.isArray(entry.documents) ? entry.documents : []) {
    if (!isEntry(document) || typeof document.url !== 'string') continue;
    const days = [
      document.published ? `${text.published} ${document.published}` : '',
      document.retrieved ? `${text.retrieved} ${document.retrieved}` : '',
    ].filter(Boolean);
    nodes.push(
      el('p', {class: 'source-document'}, [
        el('span', {class: 'source-label', text: text.address}),
        addressNode(document.url),
        ...(days.length ? [el('span', {class: 'source-days', text: days.join(' · ')})] : []),
      ]),
    );
  }
  if (typeof entry.quote === 'string' && entry.quote) {
    nodes.push(
      el('p', {class: 'source-label', text: text.passage}),
      el('blockquote', {class: 'source-quote', text: entry.quote}),
    );
  }
  return nodes;
}

function placePopover(owner) {
  const sheet = !!(narrowQuery && narrowQuery.matches);
  popover.setAttribute('data-sheet', sheet ? 'true' : 'false');
  popover.style.top = '';
  popover.style.left = '';
  if (sheet) return;
  const box = owner.getBoundingClientRect();
  const room = {width: root.clientWidth, height: root.clientHeight};
  const width = popover.offsetWidth;
  const height = popover.offsetHeight;
  const below = box.bottom + 6;
  const top = below + height <= room.height || box.top - height - 6 < 0 ? below : box.top - height - 6;
  const left = Math.max(8, Math.min(box.left, room.width - width - 8));
  popover.style.top = `${Math.max(8, Math.round(top))}px`;
  popover.style.left = `${Math.round(left)}px`;
}

function ensurePopover() {
  if (popover) return popover;
  popover = el('div', {class: 'source-pop', role: 'dialog', tabindex: '-1', popover: 'auto', 'aria-label': text.source});
  // `beforetoggle` runs as the popover closes, whichever way it closes (its button, Escape, a click elsewhere), so the
  // figure's state is settled there; `toggle` runs after, when focus has nowhere to be and goes back to the figure.
  popover.addEventListener('beforetoggle', (event) => {
    if (event.newState !== 'closed' || !popoverOwner) return;
    popoverOwner.setAttribute('aria-expanded', 'false');
    popoverClosed = {owner: popoverOwner, at: win.performance.now()};
    popoverOwner = null;
  });
  popover.addEventListener('toggle', (event) => {
    if (event.newState !== 'closed' || popover.matches(':popover-open') || !popoverClosed) return;
    if (doc.activeElement === doc.body) popoverClosed.owner.focus({preventScroll: true});
  });
  return popover;
}

function openSource(button, entry) {
  const shown = ensurePopover();
  // The figure that opened it, pressed again, closes it.
  if (popoverOwner === button) return shown.hidePopover();
  // A click on the figure that a click elsewhere has just closed is the reader closing it: its light dismiss came first.
  if (popoverClosed && popoverClosed.owner === button && win.performance.now() - popoverClosed.at < 250) return undefined;
  if (shown.matches(':popover-open')) shown.hidePopover();
  const close = el('button', {type: 'button', class: 'source-close', 'aria-label': text.close, text: '×'});
  close.addEventListener('click', () => shown.hidePopover());
  shown.replaceChildren(
    el('div', {class: 'source-head'}, [el('b', {class: 'source-title', text: text.source}), close]),
    ...sourceBody(entry),
  );
  popoverOwner = button;
  button.setAttribute('aria-expanded', 'true');
  // Next to its figure in the order of the page, so the Tab key goes on from where the reader was.
  button.closest('.src').append(shown);
  shown.showPopover();
  placePopover(button);
  shown.focus({preventScroll: true});
  return undefined;
}

/**
 * The Escape that closes the popover is the popover's. It is handled here, so `preventDefault` tells whatever frames the
 * report that this press was taken (the product's frame does not read it as the reader leaving), and it is closed here
 * rather than left to the browser, which would close it on the press a handler has cancelled.
 */
function closeSourceOnEscape(event) {
  if (event.key !== 'Escape' || !popover || !popover.matches(':popover-open')) return;
  event.preventDefault();
  popover.hidePopover();
}

function hydrateSources() {
  const block = doc.getElementById('sources');
  sourceEntries = block ? parseJson(block.textContent, {}) : {};
  if (!isEntry(sourceEntries) || !HTMLElement.prototype.showPopover) return;
  for (const mark of doc.querySelectorAll('.src[data-src]')) {
    const entry = sourceEntries[mark.getAttribute('data-src')];
    // A mark that names no entry stays the plain figure it is.
    if (!isEntry(entry)) continue;
    const button = el('button', {type: 'button', class: 'src-open', 'aria-haspopup': 'dialog', 'aria-expanded': 'false'});
    button.dataset.src = mark.getAttribute('data-src');
    button.append(...mark.childNodes);
    button.setAttribute('aria-label', `${button.textContent}, ${text.source}`);
    button.addEventListener('click', () => openSource(button, entry));
    mark.append(button);
  }
  doc.addEventListener('keydown', closeSourceOnEscape);
  win.addEventListener('resize', () => {
    if (popover && popover.matches(':popover-open') && popoverOwner) placePopover(popoverOwner);
  });
}

// ---- what if: sliders over values the author sealed --------------------------------------------

let whatIfs = 0;

/**
 * A slider that moves over `stops`, one word a stop, and starts at `base`, which `baseLabel` names under the track:
 * `moved` is called after the reader has moved or reset it. `at` is the stop it stands at, and `say` what a screen reader
 * is told it has come to, after the stop's own word.
 */
function steppedSlider(labelText, stops, base, baseLabel, moved) {
  if (!Array.isArray(stops) || stops.length < 2) {
    throw new Error('a stepped slider needs at least two stops');
  }
  const last = stops.length - 1;
  const start = Math.min(last, Math.max(0, Number.isInteger(base) ? base : 0));
  whatIfs += 1;
  const labelId = `whatif-${whatIfs}-label`;
  const node = el('div', {class: 'slicer slicer-ready whatif', 'data-type': 'slider'});
  const label = el('span', {class: 'slicer-label', id: labelId, text: labelText});
  const reset = el('button', {type: 'button', class: 'slicer-reset', text: text.reset});
  const shown = el('span', {class: 'slicer-value', 'aria-hidden': 'true'});
  const input = el('input', {type: 'range', class: 'slicer-range', 'aria-labelledby': labelId, min: '0', max: String(last), step: '1'});
  const baseMark = el('span', {class: 'whatif-base', text: baseLabel});
  baseMark.style.setProperty('--at', String(start / last));
  // A tick under the track for each stop the grid has, so the slider reads as the steps it moves in; the base's is longer.
  const ticks = stops.map((stop, index) => {
    const tick = el('i', {class: index === start ? 'whatif-tick whatif-tick-base' : 'whatif-tick'});
    tick.style.setProperty('--at', String(index / last));
    return tick;
  });
  const ends = el('span', {class: 'slicer-ends', 'aria-hidden': 'true'}, [
    ...ticks,
    el('span', {text: stops[0]}),
    baseMark,
    el('span', {text: stops[last]}),
  ]);
  const show = () => {
    const at = Number(input.value);
    input.style.setProperty('--ratio', String(at / last));
    shown.textContent = stops[at];
    reset.classList.toggle('on', at !== start);
  };
  const changed = () => {
    show();
    moved();
  };
  input.value = String(start);
  input.addEventListener('input', changed);
  reset.addEventListener('click', () => {
    input.value = String(start);
    changed();
  });
  node.append(el('div', {class: 'slicer-head'}, [label, reset, shown]), input, ends);
  show();
  return {
    node,
    at: () => Number(input.value),
    say(words) {
      input.setAttribute('aria-valuetext', [stops[Number(input.value)], ...words].join(', '));
    },
  };
}

/** The figures at a stop, set as the report's other readings are: the figure large, its name above it. `show` fills them
 * and returns them as a screen reader is told them. */
function whatIfReadout(names) {
  const node = el('div', {class: 'kpis whatif-readout', 'data-size': 'wide'});
  const values = names.map((name) => {
    const value = el('b');
    node.append(el('div', {class: 'kpi'}, [value, el('span', {text: name})]));
    return value;
  });
  return {
    node,
    show: (figures) => values.map((value, index) => {
      value.textContent = figures[index] ?? '';
      return `${names[index]} ${value.textContent}`;
    }),
  };
}

/**
 * A table marked `data-whatif` is a grid of values someone worked out beforehand, one row for each position of one input:
 * its first column names the position and the others what the input being there comes to. The runtime puts a slider before
 * it that moves from row to row and reads that row out, in the words of the table; nothing is computed here. `data-label`
 * names the input, `data-base` is the row it stands in before anyone moves it, `data-base-label` marks that row. The table
 * stays, for a reader who cannot slide, and the row the slider is at is marked in it (`data-current`).
 */
function buildWhatIf(table) {
  const body = table.tBodies[0];
  const head = table.tHead && table.tHead.rows[0];
  const rows = body ? [...body.rows] : [];
  if (!head || rows.length < 2 || head.cells.length < 2) return;
  const names = [...head.cells].map((cell) => cell.textContent.trim());
  const stops = rows.map((row) => [...row.cells].map((cell) => cell.textContent.trim()));
  const base = Math.min(stops.length - 1, Math.max(0, Number.parseInt(table.getAttribute('data-base') || '0', 10) || 0));
  const readout = whatIfReadout(names.slice(1));
  const read = () => {
    const at = slider.at();
    slider.say(readout.show(stops[at].slice(1)));
    rows.forEach((row, index) => {
      if (index === at) row.setAttribute('data-current', 'true');
      else row.removeAttribute('data-current');
    });
  };
  const slider = steppedSlider(
    table.getAttribute('data-label') || '',
    stops.map((stop) => stop[0]),
    base,
    table.getAttribute('data-base-label') || '',
    read,
  );
  slider.node.append(readout.node);
  (table.closest('details') || table.closest('.table-wrap') || table).before(slider.node);
  read();
}

/** Set the data of one named series of a chart through the chart's own record, so that every later drawing of it (a change
 * of theme, a resize, printing) has it; drawn at once, with nothing animating while a slider or a point is dragged. */
function setSeriesData(id, name, data) {
  const record = charts.get(id);
  const series = record && [record.spec.option.series].flat().find((s) => s && s.name === name);
  if (!series || JSON.stringify(series.data) === JSON.stringify(data)) return;
  series.data = data;
  record.instant = true;
  scheduleRender(record);
}

/**
 * A block marked `data-scenario` holds, in one JSON script, several inputs that act together and what every combination of
 * their stops comes to, worked out beforehand: `inputs` (each `label`, `stops` in words and the `base` stop), `base_label`,
 * `names` of the readings, `readout` (their words for each combination, the first input the slowest) and, where charts follow
 * them, `charts`, each the `chart` whose `series` of that name follows the `inputs` it names by their place, with `rows`, the
 * series' data for each of their combinations. The runtime puts a slider an input and one readout there; a stop gives an index and the index the
 * words and the rows, so nothing is computed here.
 */
function buildScenario(block) {
  try {
    const data = parseJson(block.querySelector('script[type="application/json"]')?.textContent, null);
    if (!isEntry(data)) throw new Error('the JSON block is missing or is not valid');
    if (!Array.isArray(data.names) || !data.names.length) throw new Error('`names` must list at least one readout');
    if (!Array.isArray(data.inputs) || !data.inputs.length) throw new Error('`inputs` must list at least one input');
    for (const input of data.inputs) {
      if (!isEntry(input) || !Array.isArray(input.stops) || input.stops.length < 2) {
        throw new Error('each scenario input needs at least two `stops`');
      }
    }
    const total = data.inputs.reduce((product, input) => product * input.stops.length, 1);
    if (!Array.isArray(data.readout) || data.readout.length < total) {
      throw new Error(`\`readout\` needs ${total} entries, one per combination of stops`);
    }
    const chartLines = data.charts ?? [];
    if (!Array.isArray(chartLines)) throw new Error('`charts` must be a list');
    for (const line of chartLines) {
      if (
        !isEntry(line) ||
        !Array.isArray(line.inputs) ||
        !line.inputs.every((at) => Number.isInteger(at) && at >= 0 && at < data.inputs.length)
      ) {
        throw new Error('each scenario chart entry must name valid input indices');
      }
      const lineTotal = line.inputs.reduce((product, at) => product * data.inputs[at].stops.length, 1);
      if (!Array.isArray(line.rows) || line.rows.length < lineTotal) {
        throw new Error(`scenario chart "${line.chart ?? '?'}" needs ${lineTotal} rows`);
      }
    }
    const readout = whatIfReadout(data.names);
    const sliders = data.inputs.map((input) =>
      steppedSlider(input.label ?? '', input.stops, input.base, data.base_label ?? '', () => read()),
    );
    const combination = (places) => places.reduce((index, at) => index * data.inputs[at].stops.length + sliders[at].at(), 0);
    function read() {
      const figures = data.readout[combination([...sliders.keys()])];
      const words = readout.show(Array.isArray(figures) ? figures : []);
      for (const slider of sliders) slider.say(words);
      for (const line of chartLines) setSeriesData(line.chart, line.series, line.rows[combination(line.inputs)]);
    }
    block.append(...sliders.map((slider) => slider.node), readout.node);
    read();
  } catch (error) {
    block.append(el('div', {class: 'chart-error', role: 'alert', text: `${text.broken}: ${error?.message ?? error}`}));
  }
}

// ---- explore: the reader's numbers, and what they come to -------------------------------------

let explores = 0;

/** A slider starts at its report's level; a thumb dragged this close to it, as a share of the track, rests on it. */
const DETENT = 0.006;

/** The bar the result is read against: the lines named above it, the plot and the ticks below, in the plot's percent. */
function exploreBar(model) {
  const {end, ticks = [], marks = []} = model.bar;
  const at = (value) => `${Math.min(100, Math.max(0, (value / end) * 100))}%`;
  const placed = (tag, attrs, value) => {
    const node = el(tag, attrs);
    node.style.setProperty('--at', at(value));
    return node;
  };
  const sides = Explore.sides(marks.map((mark) => (mark.at / end) * 100));
  const names = el('div', {class: 'plot head'}, marks.map((mark, index) => {
    const node = placed('span', {class: 'mark', 'data-line': mark.tone, 'data-side': sides[index]}, mark.at);
    node.append(el('span', {text: mark.label ?? ''}), el('b', {text: Explore.formatNumber(mark.at, model.format)}));
    return node;
  }));
  const fill = el('i', {class: 'bar', 'data-line': 'own'});
  const plot = el('div', {class: 'plot'}, [
    ...ticks.map((tick) => placed('i', {class: 'tick'}, tick)),
    ...marks.map((mark) => placed('i', {class: 'line', 'data-line': mark.tone}, mark.at)),
    fill,
  ]);
  const places = Explore.placesOf(ticks);
  const scale = el('div', {class: 'plot ticks'}, ticks.map((tick) => {
    const node = placed('span', {}, tick);
    node.textContent = Explore.formatNumber(tick, {digits: places});
    return node;
  }));
  const node = el('div', {class: 'explore-bar', role: 'img'}, [names, plot, scale]);
  // A name that would leave the plot goes to the other side of its line, and two that would lie over each other stand on
  // two lines; asked again when the width changes.
  const seat = () => {
    const found = [...names.children];
    const room = names.getBoundingClientRect();
    found.forEach((mark, index) => {
      mark.removeAttribute('data-raised');
      mark.setAttribute('data-side', sides[index]);
      const box = mark.getBoundingClientRect();
      if (box.left < room.left - 0.5) mark.setAttribute('data-side', 'end');
      else if (box.right > room.right + 0.5) mark.setAttribute('data-side', 'start');
    });
    found.forEach((mark, index) => {
      const box = mark.getBoundingClientRect();
      const over = found.slice(0, index).some((other) => {
        const its = other.getBoundingClientRect();
        return box.left < its.right && its.left < box.right && box.top < its.bottom && its.top < box.bottom;
      });
      if (over) mark.setAttribute('data-raised', '');
    });
    names.toggleAttribute('data-stacked', found.some((mark) => mark.hasAttribute('data-raised')));
  };
  if (win.ResizeObserver) new win.ResizeObserver(seat).observe(names);
  return {
    node,
    show(value, words) {
      fill.style.setProperty('--to', at(value));
      node.setAttribute('aria-label', [words, ...marks.map((mark) => `${mark.label ?? ''} ${Explore.formatNumber(mark.at, model.format)}`)].join(', '));
    },
  };
}

/** One control of the block: its name, where it stands, its slider, its two ends and one line on where it is. */
function exploreInput(control, uid, moved) {
  const id = `${uid}-${control.id}`;
  const input = el('input', {type: 'range', class: 'slicer-range', id, min: String(control.min), max: String(control.max), step: 'any'});
  const shown = el('output', {class: 'explore-level', for: id});
  const said = el('p', {class: 'explore-say'});
  const levels = control.kind === 'chance' ? [control.min, control.max] : [control.levels[0], control.levels.at(-1)];
  const ends = el('div', {class: 'explore-ends', 'aria-hidden': 'true'}, levels.map((level, index) =>
    el('span', {}, [el('b', {text: Explore.formatNumber(level, control.format)}), el('small', {text: control.ends?.[index] ?? ''})])));
  const node = el('div', {class: 'explore-input'}, [el('label', {class: 'explore-label', for: id, text: control.label ?? control.id}), shown, input, ends, said]);
  input.addEventListener('input', () => {
    const at = input.valueAsNumber;
    const near = Math.abs(at - control.start) <= (control.max - control.min) * DETENT;
    moved(control.id, near ? control.start : at);
  });
  return {
    node,
    control,
    show(position, figures) {
      const words = Explore.formatNumber(Explore.levelAt(control, position), control.format);
      if (input.valueAsNumber !== position) input.value = String(position);
      input.style.setProperty('--ratio', String((position - control.min) / (control.max - control.min)));
      input.setAttribute('aria-valuetext', [words, ...figures].join(', '));
      shown.textContent = words;
      const off = position - control.start;
      said.textContent = control.say?.[Math.abs(off) < 1e-9 ? 1 : off < 0 ? 0 : 2] ?? '';
    },
  };
}

/**
 * A point of a chart the reader moves, by pointer or, when focused, by the arrow keys: a handle of the page's own over
 * the series' point, so it has a focus ring, takes a finger without stopping the page scrolling anywhere else, and is
 * placed again after every drawing. Both sliders follow it, since it moves the same numbers they do.
 */
function exploreHandle(record, entry, model, read, moveTo) {
  const {x, y} = entry.point;
  const handle = el('button', {type: 'button', class: 'explore-handle', hidden: ''});
  record.figure.classList.add('explore-handled');
  record.figure.append(handle);
  const found = () => {
    const instance = record.instance;
    const series = instance ? instance.getOption().series : [];
    const index = series.findIndex((s) => s.name === entry.series);
    return index < 0 || !series[index].data?.length ? null : {instance, index, datum: series[index].data[0]};
  };
  const place = () => {
    const here = found();
    const pixel = here && here.instance.convertToPixel({seriesIndex: here.index}, here.datum);
    const valid = Array.isArray(pixel);
    handle.hidden = !valid;
    if (!valid) return;
    handle.style.left = `${record.body.offsetLeft + pixel[0]}px`;
    handle.style.top = `${record.body.offsetTop + pixel[1]}px`;
  };
  record.after.push(place);

  const drag = (event) => {
    const here = found();
    if (!here) return;
    const box = record.body.getBoundingClientRect();
    const point = here.instance.convertFromPixel({seriesIndex: here.index}, [event.clientX - box.left, event.clientY - box.top]);
    if (!Array.isArray(point)) return;
    const next = {...read()};
    next[x] = Explore.positionOf(model.byId[x], point[0]);
    if (y !== 'result') next[y] = Explore.positionOf(model.byId[y], point[1]);
    moveTo(next);
  };
  handle.addEventListener('pointerdown', (event) => {
    event.preventDefault();
    handle.focus({preventScroll: true});
    handle.setPointerCapture(event.pointerId);
  });
  handle.addEventListener('pointermove', (event) => {
    if (handle.hasPointerCapture(event.pointerId)) drag(event);
  });
  handle.addEventListener('keydown', (event) => {
    const arrow = {ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [1, -1], ArrowDown: [1, 1]}[event.key];
    const here = found();
    if (!arrow || !here) return;
    event.preventDefault();
    const [axis, direction] = arrow; // direction on the screen: right and down are positive
    const id = axis === 0 ? x : y;
    if (id === 'result') return;
    const control = model.byId[id];
    const state = read();
    // Which way along the control moves the point that way on the screen, asked of the chart, since an axis may run either way.
    const pixelAt = (position) => {
      const level = Explore.levelAt(control, position);
      const datum = axis === 0 ? [level, here.datum[1]] : [here.datum[0], level];
      const pixel = here.instance.convertToPixel({seriesIndex: here.index}, datum);
      return Array.isArray(pixel) ? pixel[axis] : null;
    };
    const pMax = pixelAt(control.max);
    const pMin = pixelAt(control.min);
    if (pMax === null || pMin === null) return;
    const toward = Math.sign(pMax - pMin) || 1;
    const step = ((control.max - control.min) / 100) * direction * toward;
    moveTo({...state, [id]: Math.min(control.max, Math.max(control.min, state[id] + step))});
  });
  return {
    say(words) {
      handle.setAttribute('aria-label', words);
    },
  };
}

/**
 * A block marked `data-explore` holds one JSON script: inputs on a grid of levels and what every combination of them
 * comes to for each of one or more weighted results, worked out beforehand, and what follows from them (explore.js). The
 * runtime builds, in order, a head with the named settings, a slider an input and one for the chance, the figures, one
 * bar and a note, and keeps the series of the page's charts the block names in step, through each chart's own record, so
 * that theme, resize and print keep them. Without script the block shows nothing.
 */
function buildExplore(block) {
  let model;
  try {
    model = Explore.read(parseJson(block.querySelector('script[type="application/json"]')?.textContent, null));
  } catch (error) {
    block.append(el('div', {class: 'chart-error', role: 'alert', text: `${text.broken}: ${error.message}`}));
    return;
  }
  explores += 1;
  const uid = `explore-${explores}`;
  block.classList.add('explore');
  let state = Explore.startState(model);
  const status = el('p', {class: 'explore-status', 'aria-live': 'polite'});
  const inputs = model.controls.map((control) => exploreInput(control, uid, (id, position) => update({...state, [id]: position})));
  const settings = model.settings.map((setting) => {
    const button = el('button', {type: 'button', class: 'explore-setting', text: setting.label});
    button.addEventListener('click', () => {
      const next = Explore.applySetting(model, state, setting);
      if (next) update(next, true);
    });
    return {setting, button};
  });
  const readings = []; // one box a figure, made as the first state is read
  const figures = el('div', {class: 'explore-figures'});
  const bar = model.bar ? exploreBar(model) : null;
  const handles = [];

  const head = el('div', {class: 'explore-head'}, [
    el('h3', {}, [el('span', {text: model.title ?? ''}), el('small', {text: model.hint ?? ''})]),
    el('div', {class: 'explore-actions'}, settings.map(({button}) => button)),
  ]);
  const sliders = el('div', {class: 'explore-inputs'}, inputs.map((entry) => entry.node));
  block.append(head, sliders, figures);
  // On a phone the figures stand above the sliders, where the stylesheet holds them in sight while a slider is moved.
  const seatFigures = () => (narrowQuery?.matches ? sliders.before(figures) : sliders.after(figures));
  seatFigures();
  narrowQuery?.addEventListener?.('change', seatFigures);
  if (bar) block.append(bar.node);
  if (model.note) block.append(el('p', {class: 'explore-note', text: model.note}));
  block.append(status);

  // A chart whose line or point follows the reader has its own levels as axes: it is not pinched open on a phone.
  for (const entry of model.charts) {
    const record = charts.get(entry.chart);
    if (record && (entry.contour || entry.curve || entry.point)) record.spec.option.dataZoom ??= [];
  }
  for (const entry of model.charts) {
    const record = charts.get(entry.chart);
    if (record && entry.point && entry.drag) {
      handles.push({entry, ...exploreHandle(record, entry, model, () => state, (next) => update(next, true))});
    }
  }

  const words = () => Explore.figures(model, state, text.same);
  function paint() {
    const shown = words();
    const said = shown.map(({name, text: figure}) => `${name} ${figure}`);
    shown.forEach(({name, text: figure}, index) => {
      if (!readings[index]) {
        readings[index] = el('b');
        figures.append(el('div', {class: 'explore-figure'}, [el('span', {text: name}), readings[index]]));
      }
      readings[index].textContent = figure;
    });
    for (const entry of inputs) entry.show(state[entry.control.id], said);
    if (bar) bar.show(Explore.valueAt(model, state), said[0]);
    for (const {setting, button} of settings) {
      if (setting.solve !== undefined) button.disabled = Explore.applySetting(model, state, setting) === null;
    }
    for (const entry of model.charts) setSeriesData(entry.chart, entry.series, Explore.seriesData(model, state, entry));
    for (const {entry, say} of handles) {
      const at = [entry.point.x, entry.point.y].filter((id) => id !== 'result')
        .map((id) => `${model.byId[id].label ?? id} ${Explore.formatNumber(Explore.levelAt(model.byId[id], state[id]), model.byId[id].format)}`);
      say([text.drag, ...at, ...said].join(', '));
    }
    return said;
  }
  function update(next, announce = false) {
    state = next;
    const said = paint();
    if (announce) status.textContent = said.join(', ');
  }
  paint();
}

// ---- the rest of the document ------------------------------------------------------------------

/** The head of a column of figures stands over them, at the right: a column is one where every cell that says something is `.num`. */
function alignHeads(table) {
  const head = table.tHead && table.tHead.rows[0];
  if (!head || table.querySelector('[colspan], [rowspan]')) return;
  const rows = [...table.tBodies].flatMap((body) => [...body.rows]);
  [...head.cells].forEach((name, at) => {
    const said = rows.map((row) => row.cells[at]).filter((cell) => cell && cell.textContent.trim());
    if (said.length && said.every((cell) => cell.classList.contains('num'))) name.classList.add('num');
  });
}

/**
 * A wide table (WIDE_COLUMNS columns or more) names its columns in each cell, so the stylesheet can set each row out as
 * a card on a phone with every cell under the name of its column. A cell that holds a mark of its own (a bold, a tag, a
 * link) keeps its text and marks together in one box, so the card lays them out as one value. The roles say what the
 * table is, since a table whose rows are laid out as cards is no longer one to a screen reader that goes by the layout.
 * A table with a merged cell has no one column to name it, and stays a table.
 */
function markWide(table, wrap) {
  const head = table.tHead && table.tHead.rows[0];
  if (!head || head.cells.length < WIDE_COLUMNS || table.querySelector('[colspan], [rowspan]')) return;
  const names = [...head.cells].map((cell) => cell.textContent.trim());
  wrap.setAttribute('data-rows', '');
  table.setAttribute('role', 'table');
  for (const group of [table.tHead, ...table.tBodies]) group.setAttribute('role', 'rowgroup');
  for (const cell of head.cells) cell.setAttribute('role', 'columnheader');
  for (const body of table.tBodies) {
    for (const row of body.rows) {
      row.setAttribute('role', 'row');
      [...row.cells].forEach((cell, at) => {
        cell.setAttribute('role', 'cell');
        cell.setAttribute('data-label', names[at] ?? '');
        if (cell.firstElementChild) cell.replaceChildren(el('div', {class: 'cell-value'}, [...cell.childNodes]));
      });
    }
  }
}

/** A year in the head of a column; one that is the whole head, which is a reported one; and a forecast one (`2027E`). */
const YEAR = /(?<!\d)(19|20)\d{2}(?!\d)/;
const REPORTED = /^\s*(19|20)\d{2}\s*$/;
const FORECAST = /(?<!\d)(19|20)\d{2}E\b/;

/** A table of years that scrolls sideways is shown, the first time it is seen so, at its latest ones where it is a record,
 * and from its last reported year on where it holds a forecast; its first column is held, and the fade at the edge
 * follows the scroll. A table shown whole (`data-whole`, of a report read from top to bottom) opens at its left end, as
 * it is read. */
function openAtLatest(wrap, table) {
  const heads = [...(table.tHead?.rows[0]?.cells ?? [])];
  if (!win.ResizeObserver || !heads.length || !YEAR.test(heads.at(-1).textContent)) return;
  const ahead = heads.findIndex((head) => FORECAST.test(head.textContent));
  const reported = heads.slice(0, Math.max(ahead, 0)).findLastIndex((head) => REPORTED.test(head.textContent));
  const observer = new win.ResizeObserver(() => {
    if (wrap.scrollWidth - wrap.clientWidth <= 1) return;
    if (ahead < 0) wrap.scrollLeft = wrap.scrollWidth;
    else if (reported > 0) wrap.scrollLeft = heads[reported].offsetLeft - heads[1].offsetLeft;
    observer.disconnect();
  });
  observer.observe(wrap);
}

function wrapTables() {
  for (const table of doc.querySelectorAll('table')) {
    // A bar chart written as a table (`table.bars`) lays itself out: it is not scrolled, carded or aligned.
    if (table.classList.contains('bars') || table.parentElement?.classList.contains('table-wrap')) continue;
    const wrap = el('div', {class: 'table-wrap'});
    table.before(wrap);
    wrap.append(table);
    alignHeads(table);
    // An exhibit's table of figures keeps its columns on a phone too and scrolls in its card, the first column held.
    const exhibit = table.closest('figure.exhibit');
    if (!exhibit || table.matches('.words, .listed')) markWide(table, wrap);
    else watchOverflow(wrap);
    if (exhibit && !table.hasAttribute('data-whole')) openAtLatest(wrap, table);
  }
}

function labelCallouts() {
  for (const callout of doc.querySelectorAll('.callout[data-kind]')) {
    const kind = callout.getAttribute('data-kind');
    if (!text[kind] || callout.querySelector('.callout-label')) continue;
    // The glyph is a shape the stylesheet draws, so it holds no text a reader or a checker could meet.
    callout.prepend(el('span', {class: 'callout-label'}, [el('i', {'aria-hidden': 'true'}), doc.createTextNode(text[kind])]));
  }
}

// ---- public API -------------------------------------------------------------------------------

/** Run `fn` after the first charts have drawn: two frames, or a timer where frames are paused. */
function afterFrames(fn) {
  let done = false;
  const once = () => {
    if (done) return;
    done = true;
    fn();
  };
  win.requestAnimationFrame(() => win.requestAnimationFrame(once));
  win.setTimeout(once, 400);
}

function flushReady() {
  hydrated = true;
  root.setAttribute('data-report-ready', 'true');
  for (const fn of waiting.splice(0)) fn();
}

const Report = Object.freeze({
  /** Run `fn` once the report is hydrated; an author script that touches charts or slicers waits here. */
  ready(fn) {
    if (hydrated) fn();
    else waiting.push(fn);
  },
  /** One chart: its ECharts instance, its rows, and ways to change them. */
  chart(id) {
    const record = charts.get(id);
    if (!record) return null;
    return {
      get instance() {
        return record.instance;
      },
      rows: () => Core.sourceRows(record.spec.option).slice(),
      setRows(rows) {
        const dataset = Array.isArray(record.spec.option.dataset) ? record.spec.option.dataset[0] : record.spec.option.dataset;
        if (dataset) dataset.source = rows;
        else record.spec.option.dataset = {source: rows};
        for (const entry of slicers.values()) if (entry.def.type === 'filter' && record.spec.filters.includes(entry.def.id)) buildSlicer(entry.el, entry.def);
        record.instant = true;
        scheduleRender(record);
      },
      refresh() {
        scheduleRender(record);
      },
    };
  },
  /** One slicer: its value, and a way to set it. */
  slicer(id) {
    if (!slicers.has(id)) return null;
    return {
      value: () => copy(state[id]),
      set: (value) => setSlicer(id, value),
    };
  },
});
win.Report = Report;

// ---- start ------------------------------------------------------------------------------------

function hydrate() {
  text = STRINGS[isChinese() ? 'zh' : 'en'];
  // The product's Artifact frame hands over the reader's colour mode as the root attribute, and keeps
  // it current; a report opened on its own has no frame, so it follows the system instead. The
  // stylesheet keys off the same attribute, so the page and its charts can never disagree.
  const framed = root.hasAttribute('data-color-mode');
  if (!framed) root.setAttribute('data-color-mode', chosenMode());
  buildThemes();
  wrapTables();
  hydrateSources();
  readCharts();
  readSlicers();
  labelCallouts();
  for (const table of doc.querySelectorAll('table[data-whatif]')) buildWhatIf(table);
  for (const block of doc.querySelectorAll('[data-scenario]')) buildScenario(block);
  for (const block of doc.querySelectorAll('[data-explore]')) buildExplore(block);
  setupPages();
  setupLinks();
  setIndexForm();
  updateRelevance();
  stackStickyBars();
  observeSizes();
  renderAll();
  if (colorQuery && colorQuery.addEventListener && !framed) {
    // The system changed and nothing embeds us: move the attribute, and the observer repaints.
    colorQuery.addEventListener('change', () => root.setAttribute('data-color-mode', systemMode()));
  }
  if (win.MutationObserver) {
    // The frame changed the mode, or the system did: rebuild the chart themes and redraw.
    new win.MutationObserver(repaint).observe(root, {
      attributes: true,
      attributeFilter: ['data-color-mode'],
    });
  }
  if (motionQuery && motionQuery.addEventListener) motionQuery.addEventListener('change', renderAll);
  if (printQuery && printQuery.addEventListener) printQuery.addEventListener('change', renderNow);
  // A chart folded in a disclosure is drawn when it opens (`toggle` does not bubble, so it is caught on the way down).
  doc.addEventListener('toggle', (event) => {
    if (!(event.target instanceof win.HTMLDetailsElement) || !event.target.open) return;
    for (const record of charts.values()) if (event.target.contains(record.figure)) scheduleRender(record);
  }, true);
  afterFrames(flushReady);
}

if (doc.readyState === 'loading') doc.addEventListener('DOMContentLoaded', hydrate);
else hydrate();
