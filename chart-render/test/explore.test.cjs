// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The arithmetic of `[data-explore]`: interpolation, the mix of results, the solves and what the charts are handed. */

const assert = require('node:assert/strict');
const {test} = require('node:test');

const Explore = require('../report/explore.js');

const close = (actual, expected, message) => assert.ok(Math.abs(actual - expected) < 1e-9, message ?? `${actual} is not ${expected}`);
const points = (actual, expected) => {
  assert.equal(actual.length, expected.length, JSON.stringify(actual));
  actual.forEach(([x, y], at) => {
    close(x, expected[at][0]);
    close(y, expected[at][1]);
  });
};

// Two results over growth (1, 2, 3) and margin (10, 20, 30): base is 10·growth + 5·margin, bull twice that.
const grid = (factor) => [1, 2, 3].flatMap((growth) => [10, 20, 30].map((margin) => factor * (10 * growth + 5 * margin)));
const block = (extra = {}) => ({
  inputs: [
    {id: 'growth', label: '增长', levels: [1, 2, 3], start: 1, say: ['慢', '原样', '快']},
    {id: 'margin', label: '利润率', levels: [10, 20, 30], start: 1, format: {suffix: '%'}},
  ],
  chance: {id: 'chance', label: '乐观的概率', of: 1, from: 0.1, to: 0.5},
  results: [
    {weight: 0.7, mean: 121, start: 120, rows: grid(1)},
    {weight: 0.3, mean: 242, start: 240, rows: grid(2)},
  ],
  compare: 180,
  calls: [{below: 150, text: '回避'}, {below: 200, text: '持有'}, {text: '买入'}],
  figures: ['每股价值', '较现价', '评级'],
  solve: 'margin',
  ...extra,
});
const read = (extra) => Explore.read(block(extra));
const moved = (model, change) => ({...Explore.startState(model), ...change});
// Σw·mean / Σw·start at the block's own weights is 157.3 / 156, and Σw·row is 1.3 base rows.
const at = (growth, margin, chance = 0.3) => (121 * (1 + chance) * (10 * growth + 5 * margin)) / 120;

test('an entry is read exactly at its levels and straight between them', () => {
  const table = [0, 10, 100, 110];
  assert.equal(Explore.interpolate(table, [2, 2], [1, 0]), 100);
  assert.equal(Explore.interpolate(table, [2, 2], [0.5, 0]), 50);
  assert.equal(Explore.interpolate(table, [2, 2], [0.25, 0.5]), 30);
  assert.deepEqual(
    Explore.interpolate([[1, null, [0, 1]], [3, 4, [0, 3]]], [2], [0.5]),
    [2, null, [0, 2]],
    'rows mix place by place; where one side is empty there is nothing between',
  );
});

test('a grid of four inputs lists the first input slowest and is linear in each', () => {
  const f = (a, b, c, d) => 1 + 2 * a + 3 * b + 5 * c + 7 * d + 11 * a * d + b * c;
  const sizes = [2, 3, 2, 4];
  const table = [];
  for (let a = 0; a < 2; a += 1) for (let b = 0; b < 3; b += 1) for (let c = 0; c < 2; c += 1) for (let d = 0; d < 4; d += 1) table.push(f(a, b, c, d));
  for (const p of [[0, 0, 0, 0], [1, 2, 1, 3], [0.3, 1.5, 0.75, 2.2], [1, 0.1, 0, 2.9]]) close(Explore.interpolate(table, sizes, p), f(...p));
});

test('at the start the result is the weighted mean, and elsewhere the grid moves it in proportion', () => {
  const model = read();
  const start = Explore.startState(model);
  assert.deepEqual(start, {growth: 1, margin: 1, chance: 0.3});
  close(Explore.valueAt(model, start), 157.3);
  close(Explore.valueAt(model, moved(model, {growth: 2, margin: 0.5})), at(3, 15));
});

test('the chance sets its result and the others keep their proportions', () => {
  const model = read();
  close(Explore.valueAt(model, moved(model, {chance: 0.5})), at(2, 20, 0.5));
  assert.deepEqual(Explore.weightsAt(model, moved(model, {chance: 0.5})), [0.5, 0.5]);
  const three = Explore.read(block({
    chance: {of: 2, from: 0, to: 1},
    results: [{weight: 0.6, rows: grid(1)}, {weight: 0.2, rows: grid(1)}, {weight: 0.2, rows: grid(1)}],
  }));
  assert.deepEqual(Explore.weightsAt(three, moved(three, {chance: 0.6})).map((w) => Number(w.toFixed(12))), [0.3, 0.1, 0.6]);
});

test('where a result has no mean, or the starts weigh to nothing, the result is the weighted rows', () => {
  const bare = read({results: [{weight: 0.7, rows: grid(1)}, {weight: 0.3, mean: 1, rows: grid(2)}]});
  close(Explore.valueAt(bare, Explore.startState(bare)), 1.3 * 120);
  const zero = read({results: [{weight: 1, mean: 5, start: 0, rows: grid(1)}], chance: undefined});
  close(Explore.valueAt(zero, Explore.startState(zero)), 120);
});

test('a solve finds the position at which the result is the target, along an input or the chance', () => {
  const model = read();
  const start = Explore.startState(model);
  const margin = Explore.solve(model, start, 'margin', 180);
  close(Explore.valueAt(model, {...start, margin}), 180);
  const chance = Explore.solve(model, start, 'chance', 180);
  close(Explore.valueAt(model, {...start, chance}), 180);
  close(chance, (180 / at(2, 20, 0)) - 1);
  // At the start itself: the target is what the start comes to.
  close(Explore.solve(model, start, 'margin', Explore.valueAt(model, start)), 1);
  // Outside the levels there is none.
  assert.equal(Explore.solve(model, start, 'margin', 400), null);
  assert.equal(Explore.solve(model, moved(model, {growth: 0, margin: 0}), 'chance', 180), null);
});

test('of two solutions the one nearest to where the reader is comes back', () => {
  const model = Explore.read({
    inputs: [{id: 'x', levels: [0, 1, 2], start: 0}],
    results: [{weight: 1, rows: [0, 10, 0]}],
  });
  close(Explore.solve(model, {x: 0.1}, 'x', 5), 0.5);
  close(Explore.solve(model, {x: 1.9}, 'x', 5), 1.5);
});

test('a setting names levels, solves one input, or goes back to the start', () => {
  const model = read();
  const elsewhere = moved(model, {growth: 0, chance: 0.5});
  assert.deepEqual(Explore.applySetting(model, elsewhere, {to: {margin: 25}}), {growth: 1, margin: 1.5, chance: 0.3});
  assert.deepEqual(Explore.applySetting(model, elsewhere, {to: {chance: 0.2}}), {growth: 1, margin: 1, chance: 0.2});
  assert.deepEqual(Explore.applySetting(model, elsewhere, {to: 'start'}), Explore.startState(model));
  const solved = Explore.applySetting(model, moved(model, {growth: 0}), {solve: 'margin'});
  assert.equal(solved.growth, 0, 'the other controls stay where the reader has them');
  close(Explore.valueAt(model, solved), 180);
  assert.equal(Explore.applySetting(model, moved(model, {growth: 0, chance: 0.1}), {solve: 'margin'}), null);
});

test('levels that fall as the positions rise read and invert the same way', () => {
  const model = Explore.read({
    inputs: [{id: 'spend', levels: [1.5, 1, 0], start: 1}],
    results: [{weight: 1, rows: [1, 2, 3]}],
  });
  close(Explore.levelAt(model.byId.spend, 0.5), 1.25);
  close(Explore.positionOf(model.byId.spend, 0.5), 1.5);
  assert.equal(Explore.positionOf(model.byId.spend, 9), 0);
  assert.equal(Explore.positionOf(model.byId.spend, -9), 2);
});

const chartsBlock = () => {
  const years = (factor) => [10, 20, 30].map((margin) => [factor * margin, factor * margin + 1]);
  return block({
    charts: [
      {chart: 'years', series: 'plan', inputs: ['margin'], lead: [null, 5], rows: years(1)},
      {chart: 'years', series: 'mix', inputs: ['margin'], of: 'mix', rows: [years(1), years(2)]},
      {chart: 'years', series: 'bull', inputs: ['margin'], of: 1, rows: [years(1), years(2)]},
      {chart: 'years', series: 'implied', solved: 0, lead: [null, null]},
      {chart: 'plane', series: 'point', point: {x: 'growth', y: 'margin'}},
      {chart: 'curve', series: 'reader', point: {x: 'margin', y: 'result'}},
    ],
  });
};

test('a series of rows is the leading items and the row of its inputs, of one result or of their mix', () => {
  const model = Explore.read(chartsBlock());
  const state = moved(model, {margin: 0.5, chance: 0.5});
  const data = (index) => Explore.seriesData(model, state, model.charts[index]);
  assert.deepEqual(data(0), [null, 5, 15, 16]);
  assert.deepEqual(data(1), [22.5, 23.5]);
  assert.deepEqual(data(2), [30, 31]);
});

test('a solved series is another entry\'s where the solved input is at the solution, and empty while there is none', () => {
  const model = Explore.read(chartsBlock());
  const start = Explore.startState(model);
  const solved = Explore.solve(model, start, 'margin', 180);
  const data = Explore.seriesData(model, start, model.charts[3]);
  assert.deepEqual(data.slice(0, 2), [null, null]);
  close(data[2], Explore.levelAt(model.byId.margin, solved));
  // The reader's own place on the solved input plays no part in it.
  assert.deepEqual(Explore.seriesData(model, moved(model, {margin: 0}), model.charts[3]), data);
  // Exactly when the reader is at the solution the result is the target and the two series are the same.
  const there = moved(model, {margin: solved});
  close(Explore.valueAt(model, there), 180);
  assert.deepEqual(Explore.seriesData(model, there, model.charts[0]).slice(2), data.slice(2));
  assert.deepEqual(Explore.seriesData(model, moved(model, {growth: 0, chance: 0.1}), model.charts[3]), []);
});

test('a point is the levels of its two controls, or of one and the result', () => {
  const model = Explore.read(chartsBlock());
  const state = moved(model, {growth: 1.5, margin: 2});
  points(Explore.seriesData(model, state, model.charts[4]), [[2.5, 30]]);
  points(Explore.seriesData(model, state, model.charts[5]), [[30, at(2.5, 30)]]);
});

test('a curve is the result along one input, with the chance held where the entry names one', () => {
  const model = read();
  const state = Explore.startState(model);
  const line = (entry) => Explore.seriesData(model, state, entry);
  points(line({curve: {x: 'margin'}}), [10, 20, 30].map((margin) => [margin, at(2, margin)]));
  points(line({curve: {x: 'margin'}, chance: 1}), [10, 20, 30].map((margin) => [margin, at(2, margin, 1)]));
});

test('a contour is every pair of levels at which the result is the target, out to the edges of the two inputs', () => {
  const model = read();
  const state = Explore.startState(model);
  const contour = Explore.seriesData(model, state, {contour: {x: 'growth', y: 'margin', target: 'compare'}});
  assert.ok(contour.length > 20);
  for (const [growth, margin] of contour) close(Explore.valueAt(model, {...state, growth: growth - 1, margin: (margin - 10) / 10}), 180);
  assert.deepEqual([contour[0][0], contour.at(-1)[0]], [1, 3], 'it runs the whole range of x, both of whose ends it reaches');
  // A target the plot holds only in one corner: the line ends on the plot's edges, not short of them.
  const corner = Explore.seriesData(model, state, {contour: {x: 'growth', y: 'margin', target: 220}});
  close(corner[0][1], 30);
  close(corner.at(-1)[0], 3);
  assert.deepEqual(Explore.seriesData(model, state, {contour: {x: 'growth', y: 'margin', target: 1000}}), []);
});

test('a figure is scaled, grouped, signed and suffixed as its format says, and never a signed zero', () => {
  assert.equal(Explore.formatNumber(1, {scale: 67, suffix: ' 亿'}), '67 亿');
  assert.equal(Explore.formatNumber(-10864, {scale: 0.001, digits: 1, prefix: 'USD ', suffix: ' billion'}), '−USD 10.9 billion');
  assert.equal(Explore.formatNumber(42000, {}), '42,000');
  assert.equal(Explore.formatNumber(0.0965, {percent: true, digits: 2}), '9.65%');
  assert.equal(Explore.formatNumber(-0.34, {percent: true, sign: true}), '−34%');
  assert.equal(Explore.formatNumber(0.42, {percent: true, sign: true}), '+42%');
  assert.equal(Explore.formatNumber(-0.001, {percent: true, sign: true}), '0%');
  assert.equal(Explore.placesOf([3.55, 3.9, 4]), 2);
  assert.equal(Explore.placesOf([23.900000000000002]), 1);
});

test('the three figures: the result, how it stands against compare, and the call', () => {
  const model = read();
  const figures = (change) => Explore.figures(model, moved(model, change), '持平').map(({name, text}) => `${name} ${text}`);
  assert.deepEqual(figures({}), ['每股价值 157.30', '较现价 −13%', '评级 持有']);
  assert.deepEqual(figures({margin: Explore.solve(model, Explore.startState(model), 'margin', 180)}), ['每股价值 180.00', '较现价 持平', '评级 持有']);
  assert.deepEqual(figures({margin: 2, growth: 2}), ['每股价值 235.95', '较现价 +31%', '评级 买入']);
  assert.deepEqual(figures({margin: 0}), ['每股价值 91.76', '较现价 −49%', '评级 回避'], 'below the first call');
  const quiet = read({calls: undefined, compare: undefined, solve: undefined, format: {digits: 0}});
  assert.equal(Explore.figures(quiet, Explore.startState(quiet), '持平').length, 1);
});

test('each name of a pair of lines goes to the side with room', () => {
  assert.deepEqual(Explore.sides([42.5, 94.8]), ['start', 'start'], 'a line near the right edge is named to its left');
  assert.deepEqual(Explore.sides([52.9, 62.8]), ['start', 'end']);
  assert.deepEqual(Explore.sides([4, 40]), ['end', 'end']);
  assert.deepEqual(Explore.sides([50]), ['end']);
});

test('a block that cannot be read says what to change', () => {
  const refused = (extra, message) => assert.throws(() => Explore.read(block(extra)), message);
  assert.throws(() => Explore.read(null), /JSON block/);
  refused({inputs: []}, /at least one input/);
  refused({inputs: [{id: 'a', levels: [1, 1], start: 0}]}, /rise or fall/);
  refused({inputs: [{id: 'a', levels: [1, 2], start: 2}]}, /start/);
  refused({results: [{weight: 1, rows: [1, 2]}]}, /needs 9 numbers/);
  refused({results: [{weight: 0, rows: grid(1)}], chance: undefined}, /weight above zero/);
  refused({chance: {of: 1, from: 0.4, to: 0.5}}, /holding its result's own weight 0\.3/);
  refused({chance: {id: 'growth', of: 1, from: 0.1, to: 0.5}}, /share an `id`/);
  refused({solve: 'nothing'}, /`solve`/);
  refused({settings: [{label: 'x', to: {nothing: 1}}]}, /settings\[0\]\.to/);
  refused({charts: [{chart: 'a', series: 's'}]}, /one of rows/);
  refused({charts: [{chart: 'a', series: 's', inputs: ['margin'], rows: [[1]]}]}, /needs 3 rows/);
  refused({charts: [{chart: 'a', series: 's', solved: 3}]}, /another entry/);
  refused({charts: [{chart: 'a', series: 's', curve: {x: 'no'}}]}, /curve names an input/);
});

test('the return at the price is the rate that values it at the price, whatever rate the reader set', () => {
  // A value of 100 / rate (in per cent): the price 10 is what a rate of 10 values.
  const rates = [5, 10, 20];
  const model = Explore.read({
    inputs: [{id: 'rate', levels: rates, start: 1}],
    results: [{weight: 1, rows: [20, 10, 5]}],
    compare: 10,
    returns: {solve: 'rate', name: 'Return', scale: 1.5, offset: -0.01, format: {digits: 2}, below: 'below {level}', above: 'above {level}'},
  });
  const figure = (state, extra = {}) => Explore.figures({...model, ...extra}, state, 'same').at(-1);
  assert.deepEqual(figure(Explore.startState(model)), {name: 'Return', text: '14.99'});
  assert.equal(figure({rate: 2}).text, '14.99', 'the slider of the rate does not move it');
  // No level of the rate comes to these prices: the answer lies past one end of them.
  assert.equal(figure(Explore.startState(model), {compare: 2}).text, 'above 29.99');
  assert.equal(figure(Explore.startState(model), {compare: 50}).text, 'below 7.49');
});

test('a return needs an input, a price to reach and its words', () => {
  assert.throws(() => Explore.read(block({returns: {solve: 'nothing', name: 'r', below: 'b', above: 'a'}})), /returns\.solve/);
  assert.throws(() => Explore.read(block({returns: {solve: 'margin'}})), /`returns` needs/);
});

test('a vertical contour (x = const) keeps points across y instead of collapsing to a single dot', () => {
  // Result depends only on x (growth): value = 10 * growth, independent of margin.
  const verticalModel = Explore.read({
    inputs: [
      {id: 'growth', levels: [1, 2, 3], start: 1},
      {id: 'margin', levels: [10, 20, 30], start: 1},
    ],
    results: [{weight: 1, rows: [10, 10, 10, 20, 20, 20, 30, 30, 30]}],
    compare: 20,
  });
  const line = Explore.seriesData(verticalModel, Explore.startState(verticalModel), {
    contour: {x: 'growth', y: 'margin', target: 'compare'},
  });
  assert.ok(line.length >= 2, `expected vertical contour with >=2 points, got ${JSON.stringify(line)}`);
  close(line[0][0], 2);
  close(line[0][1], 10);
  close(line.at(-1)[0], 2);
  close(line.at(-1)[1], 30);
});

test('Explore.read reports clean diagnostics instead of raw TypeError for null or non-object fields', () => {
  const cases = [
    [{chance: null}, /`chance` must be an object/],
    [{returns: null}, /`returns` must be an object/],
    [{bar: null}, /`bar` must be an object/],
    [{bar: {end: 100, ticks: null}}, /`bar` needs/],
    [{charts: 'bad'}, /`charts` must be a list/],
    [{settings: 'bad'}, /`settings` must be a list/],
    [{format: null}, /`format` must be an object/],
    [{calls: 'bad'}, /`calls` must be a list/],
    [{charts: [{chart: 'a', series: 's', contour: null}]}, /contour names two inputs/],
    [{charts: [{chart: 'a', series: 's', curve: null}]}, /curve names an input/],
    [{charts: [{chart: 'a', series: 's', point: null}]}, /point names an input/],
    [{charts: [{chart: 'a', series: 's', inputs: 'margin', rows: []}]}, /inputs names inputs/],
    [{charts: [{chart: 'a', series: 's', inputs: ['margin'], of: 'mix', rows: null}]}, /needs a table/],
    [{charts: [null, {chart: 'a', series: 's', solved: 0}]}, /charts\[0\]/],
    [{charts: [{chart: 'a', series: 's', solved: 0}]}, /another entry/],
  ];
  for (const [override, pattern] of cases) {
    assert.throws(
      () => Explore.read(block(override)),
      (err) => err instanceof Error && !(err instanceof TypeError) && pattern.test(err.message),
      `override=${JSON.stringify(override)}`,
    );
  }
});
