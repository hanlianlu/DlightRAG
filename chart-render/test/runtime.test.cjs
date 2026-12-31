// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Browser runtime checks in a minimal DOM harness: sticky slicer bar, scenario guards, explore handle. */

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {test} = require('node:test');

const Core = require('../report/core.js');
const Explore = require('../report/explore.js');
const palette = require('../palette.json');
const structure = require('../theme.json');

const RUNTIME_SOURCE = fs.readFileSync(path.join(__dirname, '../report/runtime.js'), 'utf8');

class FakeStyle {
  constructor() {
    this._map = new Map();
  }
  setProperty(key, value) {
    this._map.set(key, String(value));
  }
  getPropertyValue(key) {
    return this._map.get(key) ?? '';
  }
}

class FakeClassList {
  constructor(owner) {
    this._owner = owner;
  }
  _set() {
    return new Set((this._owner.attrs.get('class') || '').split(/\s+/).filter(Boolean));
  }
  _save(set) {
    this._owner.attrs.set('class', [...set].join(' '));
  }
  add(...names) {
    const set = this._set();
    for (const name of names) if (name) set.add(name);
    this._save(set);
  }
  remove(...names) {
    const set = this._set();
    for (const name of names) set.delete(name);
    this._save(set);
  }
  contains(name) {
    return this._set().has(name);
  }
  toggle(name, force) {
    const set = this._set();
    const on = force === undefined ? !set.has(name) : Boolean(force);
    if (on) set.add(name);
    else set.delete(name);
    this._save(set);
    return on;
  }
}

function matchesPart(el, part) {
  if (!(el instanceof FakeElement)) return false;
  let rest = part.trim();
  const tagMatch = rest.match(/^[a-zA-Z][a-zA-Z0-9-]*/);
  if (tagMatch) {
    if (el.tagName !== tagMatch[0].toLowerCase()) return false;
    rest = rest.slice(tagMatch[0].length);
  }
  while (rest.length) {
    if (rest.startsWith('.')) {
      const m = rest.match(/^\.([a-zA-Z0-9_-]+)/);
      if (!m || !el.classList.contains(m[1])) return false;
      rest = rest.slice(m[0].length);
    } else if (rest.startsWith('#')) {
      const m = rest.match(/^#([a-zA-Z0-9_-]+)/);
      if (!m || el.id !== m[1]) return false;
      rest = rest.slice(m[0].length);
    } else if (rest.startsWith('[')) {
      const m = rest.match(/^\[([a-zA-Z0-9_-]+)(?:(\^)?=["']?([^"'\]]*)["']?)?\]/);
      if (!m) return false;
      const [, attr, op, expected] = m;
      if (!el.hasAttribute(attr)) return false;
      const actual = el.getAttribute(attr);
      if (op === '^') {
        if (!actual.startsWith(expected)) return false;
      } else if (expected !== undefined) {
        if (actual !== expected) return false;
      }
      rest = rest.slice(m[0].length);
    } else {
      return false;
    }
  }
  return true;
}

function matchesSelector(el, selector) {
  return selector.split(',').some((group) => {
    const parts = group.trim().split(/\s+/);
    let current = el;
    if (!matchesPart(current, parts[parts.length - 1])) return false;
    for (let i = parts.length - 2; i >= 0; i -= 1) {
      current = current.parentElement;
      while (current && !matchesPart(current, parts[i])) current = current.parentElement;
      if (!current) return false;
    }
    return true;
  });
}

class FakeElement {
  constructor(tag, attrs = {}, text = '') {
    this.tagName = tag.toLowerCase();
    this.attrs = new Map();
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== undefined && v !== null) this.attrs.set(k, String(v));
    }
    this.children = [];
    this.parentElement = null;
    this.classList = new FakeClassList(this);
    this.style = new FakeStyle();
    this.listeners = new Map();
    this._text = text;
    this.hidden = this.attrs.has('hidden');
    this.clientWidth = 600;
    this.offsetLeft = 0;
    this.offsetTop = 0;
    this.offsetHeight = 32;
    this.offsetWidth = 600;
    this.scrollWidth = 600;
    this.scrollLeft = 0;
    this.tabIndex = 0;
    this.dataset = new Proxy(
      {},
      {
        get: (_, prop) => this.attrs.get(`data-${String(prop).replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`)}`),
        set: (_, prop, value) => {
          this.attrs.set(`data-${String(prop).replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`)}`, String(value));
          return true;
        },
      },
    );
  }
  get id() {
    return this.attrs.get('id') ?? '';
  }
  set id(v) {
    this.attrs.set('id', String(v));
  }
  get value() {
    return this.attrs.get('value') ?? '';
  }
  set value(v) {
    this.attrs.set('value', String(v));
  }
  get valueAsNumber() {
    return Number(this.value);
  }
  get textContent() {
    if (this.children.length === 0) return this._text;
    return this.children.map((c) => c.textContent).join('');
  }
  set textContent(v) {
    this.children = [];
    this._text = String(v ?? '');
  }
  get childNodes() {
    return this.children;
  }
  get firstChild() {
    return this.children[0] ?? null;
  }
  get lastChild() {
    return this.children.at(-1) ?? null;
  }
  get firstElementChild() {
    return this.children[0] ?? null;
  }
  get isConnected() {
    return this.parentElement !== null;
  }
  get offsetParent() {
    return this.hidden ? null : this.parentElement;
  }
  get nextElementSibling() {
    if (!this.parentElement) return null;
    const idx = this.parentElement.children.indexOf(this);
    return idx >= 0 ? (this.parentElement.children[idx + 1] ?? null) : null;
  }
  getAttribute(name) {
    return this.attrs.has(name) ? this.attrs.get(name) : null;
  }
  setAttribute(name, value) {
    if (name === 'hidden') this.hidden = true;
    this.attrs.set(name, String(value));
  }
  removeAttribute(name) {
    if (name === 'hidden') this.hidden = false;
    this.attrs.delete(name);
  }
  hasAttribute(name) {
    return this.attrs.has(name);
  }
  toggleAttribute(name, force) {
    const on = force === undefined ? !this.hasAttribute(name) : Boolean(force);
    if (on) this.setAttribute(name, '');
    else this.removeAttribute(name);
    return on;
  }
  _detach(node) {
    if (node.parentElement) {
      const idx = node.parentElement.children.indexOf(node);
      if (idx >= 0) node.parentElement.children.splice(idx, 1);
    }
    node.parentElement = this;
  }
  append(...nodes) {
    for (const node of nodes) {
      if (typeof node === 'string') {
        this._text += node;
      } else {
        this._detach(node);
        this.children.push(node);
      }
    }
  }
  prepend(...nodes) {
    for (const node of [...nodes].reverse()) {
      this._detach(node);
      this.children.unshift(node);
    }
  }
  before(...nodes) {
    if (!this.parentElement) return;
    const parent = this.parentElement;
    const idx = parent.children.indexOf(this);
    for (let i = 0; i < nodes.length; i += 1) {
      const node = nodes[i];
      if (node.parentElement) {
        const old = node.parentElement.children.indexOf(node);
        if (old >= 0) node.parentElement.children.splice(old, 1);
      }
      node.parentElement = parent;
      parent.children.splice(idx + i, 0, node);
    }
  }
  after(...nodes) {
    if (!this.parentElement) return;
    const parent = this.parentElement;
    let idx = parent.children.indexOf(this) + 1;
    for (const node of nodes) {
      if (node.parentElement) {
        const old = node.parentElement.children.indexOf(node);
        if (old >= 0) {
          node.parentElement.children.splice(old, 1);
          if (node.parentElement === parent && old < idx) idx -= 1;
        }
      }
      node.parentElement = parent;
      parent.children.splice(idx, 0, node);
      idx += 1;
    }
  }
  remove() {
    if (!this.parentElement) return;
    const idx = this.parentElement.children.indexOf(this);
    if (idx >= 0) this.parentElement.children.splice(idx, 1);
    this.parentElement = null;
  }
  matches(selector) {
    return matchesSelector(this, selector);
  }
  closest(selector) {
    let cur = this;
    while (cur) {
      if (matchesSelector(cur, selector)) return cur;
      cur = cur.parentElement;
    }
    return null;
  }
  querySelectorAll(selector) {
    const out = [];
    const walk = (node) => {
      for (const child of node.children) {
        if (matchesSelector(child, selector)) out.push(child);
        walk(child);
      }
    };
    walk(this);
    return out;
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] ?? null;
  }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  dispatchEvent(event) {
    for (const fn of this.listeners.get(event.type) ?? []) fn(event);
    return true;
  }
  getBoundingClientRect() {
    return {left: 0, top: 0, right: this.clientWidth, bottom: this.offsetHeight, width: this.clientWidth, height: this.offsetHeight};
  }
  focus() {}
  setPointerCapture() {}
  hasPointerCapture() {
    return false;
  }
}

function runRuntime(buildDom, {convertToPixel = () => [100, 50], convertFromPixel = () => [20, 100]} = {}) {
  const html = new FakeElement('html', {lang: 'en'});
  const body = new FakeElement('body');
  const report = new FakeElement('div', {class: 'report'});
  html.append(body);
  body.append(report);
  buildDom(report, (tag, attrs, text) => new FakeElement(tag, attrs, text));

  const instances = [];
  let nextFrame = 1;
  const rafQueue = [];
  const flushFrames = () => {
    while (rafQueue.length) {
      const batch = rafQueue.splice(0);
      for (const fn of batch) fn();
    }
  };
  const doc = {
    documentElement: html,
    body,
    readyState: 'complete',
    activeElement: body,
    createElement: (tag) => new FakeElement(tag),
    createTextNode: (text) => new FakeElement('#text', {}, text),
    querySelectorAll: (sel) => html.querySelectorAll(sel),
    querySelector: (sel) => html.querySelector(sel),
    getElementById: (id) => html.querySelector(`#${id}`),
    addEventListener: (type, fn) => html.addEventListener(type, fn),
    dispatchEvent: (event) => html.dispatchEvent(event),
  };
  const win = {
    document: doc,
    Element: FakeElement,
    HTMLDetailsElement: class HTMLDetailsElement {},
    matchMedia: () => ({matches: false, addEventListener() {}}),
    getComputedStyle: () => ({fontFamily: 'sans-serif'}),
    requestAnimationFrame: (fn) => {
      const id = nextFrame;
      nextFrame += 1;
      rafQueue.push(fn);
      return id;
    },
    setTimeout: (fn) => {
      rafQueue.push(fn);
      return 1;
    },
    addEventListener() {},
    scrollY: 0,
    innerHeight: 900,
    location: {hash: '', href: 'about:srcdoc', replace() {}},
    history: {state: null, replaceState() {}, pushState() {}},
    performance: {now: () => 0},
  };
  win.window = win;
  win.parent = win;

  const echarts = {
    registerTheme() {},
    init(el) {
      let currentOption = {series: []};
      const instance = {
        el,
        setOption(opt) {
          currentOption = opt;
        },
        getOption() {
          return currentOption;
        },
        resize() {},
        clear() {},
        dispose() {},
        dispatchAction() {},
        getZr() {
          return {flush() {}};
        },
        convertToPixel,
        convertFromPixel,
      };
      instances.push(instance);
      return instance;
    },
  };

  const sandbox = {
    window: win,
    document: doc,
    HTMLElement: FakeElement,
    CustomEvent: class CustomEvent {
      constructor(type, init = {}) {
        this.type = type;
        this.detail = init.detail;
      }
    },
    echarts,
    DATA: {structure, palette},
    require: (name) => {
      if (name === 'core.js') return Core;
      if (name === 'explore.js') return Explore;
      throw new Error(`unexpected require: ${name}`);
    },
    console,
    Math,
    Number,
    Object,
    Array,
    String,
    Boolean,
    Set,
    Map,
    JSON,
    Error,
    URL,
  };
  vm.runInNewContext(`(function(){'use strict';\n${RUNTIME_SOURCE}\n})();`, sandbox);
  flushFrames();
  return {html, body, report, win, doc, instances, flushFrames};
}

test('sticky slicer-bar groups adjacent filter slicers and excludes a trailing slider', () => {
  const rows = [
    {region: 'East', quarter: 'Q1', revenue: 10},
    {region: 'West', quarter: 'Q1', revenue: 20},
  ];
  const {report} = runRuntime((root, node) => {
    const main = node('main');
    const filter1 = node('div', {class: 'slicer', 'data-slicer': 'region', 'data-field': 'region', 'data-label': 'Region'});
    const filter2 = node('div', {class: 'slicer', 'data-slicer': 'tier', 'data-values': '["A","B"]', 'data-label': 'Tier'});
    const slider = node('div', {
      class: 'slicer',
      'data-slicer': 'spread',
      'data-type': 'slider',
      'data-label': 'Spread',
      'data-min': '-1',
      'data-max': '2',
      'data-step': '0.25',
      'data-value': '0.5',
    });
    const fig = node('figure', {class: 'chart', 'data-chart': 'sales'});
    const script = node(
      'script',
      {type: 'application/json', id: 'chart-sales'},
      JSON.stringify({
        filters: ['region'],
        option: {
          dataset: {source: rows},
          xAxis: {type: 'category'},
          yAxis: {type: 'value'},
          series: [{type: 'bar', encode: {x: 'quarter', y: 'revenue'}}],
        },
      }),
    );
    main.append(filter1, filter2, slider, fig, script);
    root.append(main);
  });

  const bars = report.querySelectorAll('.slicer-bar');
  assert.equal(bars.length, 1);
  const inBar = bars[0].children.map((child) => child.getAttribute('data-slicer'));
  assert.deepEqual(inBar, ['region', 'tier']);
  const sliderNode = report.querySelector('[data-slicer="spread"]');
  assert.ok(sliderNode);
  assert.notEqual(sliderNode.parentElement, bars[0], 'trailing slider must stay outside sticky .slicer-bar');
});

test('buildScenario handles valid data and guards stops.length < 2 and malformed JSON without crashing hydration', () => {
  const {html, report, instances, flushFrames} = runRuntime((root, node) => {
    const main = node('main');
    const fig = node('figure', {class: 'chart', 'data-chart': 'proj'});
    const chartScript = node(
      'script',
      {type: 'application/json', id: 'chart-proj'},
      JSON.stringify({
        option: {
          xAxis: {type: 'category', data: ['Y1', 'Y2']},
          yAxis: {type: 'value'},
          series: [{type: 'line', name: 'Value', data: [10, 20]}],
        },
      }),
    );
    const good = node('div', {'data-scenario': '', id: 'good-scenario'});
    good.append(
      node(
        'script',
        {type: 'application/json'},
        JSON.stringify({
          inputs: [{label: 'Growth', stops: ['Low', 'Base', 'High'], base: 1}],
          base_label: 'base',
          names: ['Fair value'],
          readout: [['80'], ['100'], ['130']],
          charts: [{chart: 'proj', series: 'Value', inputs: [0], rows: [[8, 16], [10, 20], [13, 26]]}],
        }),
      ),
    );
    const singleStop = node('div', {'data-scenario': '', id: 'one-stop'});
    singleStop.append(
      node(
        'script',
        {type: 'application/json'},
        JSON.stringify({
          inputs: [{label: 'Broken', stops: ['Only'], base: 0}],
          base_label: 'base',
          names: ['Fair value'],
          readout: [['100']],
        }),
      ),
    );
    const badJson = node('div', {'data-scenario': '', id: 'bad-json'});
    badJson.append(node('script', {type: 'application/json'}, '{not json'));
    main.append(fig, chartScript, good, singleStop, badJson);
    root.append(main);
  });

  assert.equal(html.getAttribute('data-report-ready'), 'true', 'hydration must complete despite broken scenario blocks');
  const goodRange = report.querySelector('#good-scenario input');
  assert.ok(goodRange);
  assert.equal(goodRange.value, '1');
  goodRange.value = '2';
  goodRange.dispatchEvent({type: 'input'});
  flushFrames();
  assert.deepEqual(instances[0].getOption().series[0].data, [13, 26]);

  const singleStopError = report.querySelector('#one-stop .chart-error');
  assert.ok(singleStopError);
  assert.match(singleStopError.textContent, /at least two `stops`/);

  const badJsonError = report.querySelector('#bad-json .chart-error');
  assert.ok(badJsonError);
  assert.match(badJsonError.textContent, /missing or is not valid/);
});

test('exploreHandle guards null/undefined convertToPixel on keydown and moves state when pixels are valid', () => {
  const explorePayload = {
    title: 'Your assumptions',
    inputs: [
      {id: 'margin', label: 'Margin', levels: [10, 20, 30], start: 1},
      {id: 'growth', label: 'Growth', levels: [1, 2, 3], start: 1},
    ],
    results: [{weight: 1, rows: [60, 80, 100, 80, 100, 120, 100, 120, 140]}],
    figures: ['Value'],
    charts: [{chart: 'plane', series: 'you', point: {x: 'margin', y: 'growth'}, drag: true}],
  };
  const mount = (convertToPixel) =>
    runRuntime(
      (root, node) => {
        const fig = node('figure', {class: 'chart', 'data-chart': 'plane'});
        const chartScript = node(
          'script',
          {type: 'application/json', id: 'chart-plane'},
          JSON.stringify({
            option: {
              xAxis: {type: 'value', min: 10, max: 30},
              yAxis: {type: 'value', min: 1, max: 3},
              series: [{type: 'scatter', name: 'you', data: [[20, 2]]}],
            },
          }),
        );
        const explore = node('div', {'data-explore': ''});
        explore.append(node('script', {type: 'application/json'}, JSON.stringify(explorePayload)));
        root.append(fig, chartScript, explore);
      },
      {convertToPixel},
    );

  // Null / undefined convertToPixel must not throw on placement or keyboard navigation.
  const nullEnv = mount(() => null);
  const nullHandle = nullEnv.report.querySelector('.explore-handle');
  assert.ok(nullHandle);
  assert.equal(nullHandle.hidden, true);
  assert.doesNotThrow(() => {
    nullHandle.dispatchEvent({type: 'keydown', key: 'ArrowRight', preventDefault() {}});
    nullHandle.dispatchEvent({type: 'keydown', key: 'ArrowUp', preventDefault() {}});
  });

  // Valid convertToPixel places the handle and ArrowRight nudges the x input.
  const validEnv = mount((_, datum) => [datum[0] * 10, 300 - datum[1] * 50]);
  const validHandle = validEnv.report.querySelector('.explore-handle');
  assert.ok(validHandle);
  assert.equal(validHandle.hidden, false);
  const before = validEnv.instances[0].getOption().series[0].data[0][0];
  validHandle.dispatchEvent({type: 'keydown', key: 'ArrowRight', preventDefault() {}});
  validEnv.flushFrames();
  const after = validEnv.instances[0].getOption().series[0].data[0][0];
  assert.ok(after > before, `expected x to increase from ${before}, got ${after}`);
});
