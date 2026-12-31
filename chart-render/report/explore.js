/**
 * The arithmetic of `[data-explore]`: the reader's numbers on a grid someone worked out beforehand, and what they come
 * to. No DOM, so the browser runtime and node call the same functions.
 *
 * A *control* is what the reader moves: an input of the grid, or the chance of one result. Where it stands is its
 * position: for an input, the place among its levels (1.5 is half way from the second to the third), for the chance, the
 * chance itself. A *state* is `{id: position}` over every control. Levels are what a chart's axis and a named setting
 * speak, positions are what the sliders and the arithmetic hold.
 */
'use strict';

/** How finely the line of a contour is drawn: points between two levels of its x input. */
const CONTOUR_STEPS = 20;
/** The pieces the chance is cut into where a solve or a line runs along it (its result is not linear in it). */
const CHANCE_PIECES = 100;

const isNumber = (value) => typeof value === 'number' && Number.isFinite(value);
const isObject = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
/** A figure without the noise of floating arithmetic, for what a chart is handed and a label says. */
const tidy = (value) => (isNumber(value) ? Number(value.toPrecision(12)) : value);

function check(ok, message) {
  if (!ok) throw new Error(message);
}

// ---- interpolation ----------------------------------------------------------------------------

/** `share` of the way from `a` to `b`, place by place through arrays; where either is not a number, nothing. */
function mix(a, b, share) {
  if (Array.isArray(a) && Array.isArray(b)) return a.map((item, at) => mix(item, b[at], share));
  if (isNumber(a) && isNumber(b)) return a + (b - a) * share;
  return a === b ? a : null;
}

/**
 * The entry of `table` at `positions`, multilinear between the levels around each. The table lists one entry for every
 * combination of levels, the first input slowest; `sizes` is how many levels each input has. An entry at a level is
 * handed back as it is, so what was worked out there is read exactly.
 */
function interpolate(table, sizes, positions) {
  const strides = [];
  let stride = 1;
  for (let d = sizes.length - 1; d >= 0; d -= 1) {
    strides[d] = stride;
    stride *= sizes[d];
  }
  const walk = (d, offset) => {
    if (d === sizes.length) return table[offset];
    const low = clamp(Math.floor(positions[d]), 0, sizes[d] - 2);
    const share = positions[d] - low;
    if (share === 0) return walk(d + 1, offset + low * strides[d]);
    if (share === 1) return walk(d + 1, offset + (low + 1) * strides[d]);
    return mix(walk(d + 1, offset + low * strides[d]), walk(d + 1, offset + (low + 1) * strides[d]), share);
  };
  return walk(0, 0);
}

/** The average of `entries` by `weights`, place by place through arrays; an entry with no weight takes no part. */
function average(entries, weights) {
  const used = entries.map((entry, at) => [entry, weights[at]]).filter(([, weight]) => weight > 0);
  const [first] = used[0];
  if (Array.isArray(first)) return first.map((_, at) => average(used.map(([entry]) => entry[at]), used.map(([, weight]) => weight)));
  if (!used.every(([entry]) => isNumber(entry))) return null;
  return used.reduce((sum, [entry, weight]) => sum + entry * weight, 0);
}

// ---- controls ---------------------------------------------------------------------------------

/** The level a control stands at, at `position`. */
function levelAt(control, position) {
  if (control.kind === 'chance') return position;
  const low = clamp(Math.floor(position), 0, control.max - 1);
  return mix(control.levels[low], control.levels[low + 1], position - low);
}

/** The position of a level of a control; a level beyond its ends is the end. */
function positionOf(control, level) {
  if (control.kind === 'chance') return clamp(level, control.min, control.max);
  const {levels} = control;
  const rising = levels[1] > levels[0];
  for (let at = 0; at < levels.length - 1; at += 1) {
    const [a, b] = [levels[at], levels[at + 1]];
    if (rising ? level <= b : level >= b) return clamp(at + (level - a) / (b - a), 0, control.max);
  }
  return control.max;
}

/** The positions along a control at which what it comes to can bend: its levels, or the pieces of the chance. */
function breaksOf(control) {
  if (control.kind === 'input') return control.levels.map((_, at) => at);
  return Array.from({length: CHANCE_PIECES + 1}, (_, at) => control.min + ((control.max - control.min) * at) / CHANCE_PIECES);
}

/** How many decimals `values` need, four at the most. */
const placesOf = (values) =>
  Math.min(4, Math.max(0, ...values.map((value) => (String(tidy(value)).split('.')[1] ?? '').length)));

// ---- reading the block -------------------------------------------------------------------------

function readInput(input, at) {
  const where = `inputs[${at}]`;
  check(isObject(input) && typeof input.id === 'string' && input.id, `${where} needs an \`id\``);
  const {levels, start, format} = input;
  check(Array.isArray(levels) && levels.length >= 2 && levels.every(isNumber), `${where}.levels needs two numbers or more`);
  const rising = levels[1] > levels[0];
  check(
    levels.every((level, i) => i === 0 || (rising ? level > levels[i - 1] : level < levels[i - 1])),
    `${where}.levels must rise or fall all the way`,
  );
  check(Number.isInteger(start) && start >= 0 && start < levels.length, `${where}.start must be the place of one of its levels`);
  check(format === undefined || isObject(format), `${where}.format must be an object`);
  const scale = (format?.scale ?? 1) * (format?.percent ? 100 : 1);
  return {
    ...input,
    kind: 'input',
    min: 0,
    max: levels.length - 1,
    format: {digits: placesOf(levels.map((level) => level * scale)), ...format},
  };
}

function readResults(results, inputs) {
  const sizes = inputs.map((input) => input.levels.length);
  const size = sizes.reduce((product, n) => product * n, 1);
  return results.map((result, at) => {
    const where = `results[${at}]`;
    check(isObject(result) && isNumber(result.weight) && result.weight >= 0, `${where}.weight must be a number, not below zero`);
    check(
      Array.isArray(result.rows) && result.rows.length === size && result.rows.every(isNumber),
      `${where}.rows needs ${size} numbers, one for each combination of the inputs' levels`,
    );
    return {
      rows: result.rows,
      weight: result.weight,
      mean: isNumber(result.mean) ? result.mean : null,
      start: isNumber(result.start) ? result.start : interpolate(result.rows, sizes, inputs.map((input) => input.start)),
    };
  });
}

function readChance(chance, weights) {
  check(isObject(chance), '`chance` must be an object');
  const {of, from, to, format} = chance;
  check(format === undefined || isObject(format), '`chance.format` must be an object');
  check(Number.isInteger(of) && of >= 0 && of < weights.length, 'chance.of must be the place of a result');
  check(weights.some((weight, at) => at !== of && weight > 0), 'chance.of holds all the weight: there is nothing to share the rest of it');
  const start = weights[of];
  check(
    isNumber(from) && isNumber(to) && from >= 0 && to <= 1 && from < to && start >= from - 1e-9 && start <= to + 1e-9,
    `chance must run from \`from\` to \`to\` inside 0 and 1, holding its result's own weight ${tidy(start)}`,
  );
  return {
    ...chance,
    id: chance.id ?? 'chance',
    kind: 'chance',
    min: from,
    max: to,
    start: clamp(start, from, to),
    format: {percent: true, digits: 0, ...format},
  };
}

/** What one entry of `charts` must name: a chart and a series of it, and one way of following. */
function checkEntry(entry, at, model) {
  const where = `charts[${at}]`;
  check(isObject(entry) && typeof entry.chart === 'string' && typeof entry.series === 'string', `${where} names a \`chart\` and a \`series\``);
  const forms = ['rows', 'solved', 'contour', 'curve', 'point'].filter((form) => entry[form] !== undefined);
  check(forms.length === 1, `${where} takes one of rows, solved, contour, curve or point`);
  const known = (id) => Object.hasOwn(model.byId, id);
  const [form] = forms;
  if (form === 'rows') {
    const inputs = entry.inputs ?? [];
    check(Array.isArray(inputs) && inputs.every((id) => model.byId[id]?.kind === 'input'), `${where}.inputs names inputs`);
    const size = inputs.reduce((product, id) => product * model.byId[id].levels.length, 1);
    const table = (rows) => Array.isArray(rows) && rows.length === size && rows.every(Array.isArray);
    if (entry.of === undefined) {
      check(table(entry.rows), `${where}.rows needs ${size} rows, one for each combination of its inputs' levels`);
    } else {
      check(entry.of === 'mix' || model.results[entry.of] !== undefined, `${where}.of is "mix" or the place of a result`);
      check(
        Array.isArray(entry.rows) && entry.rows.length === model.results.length && entry.rows.every(table),
        `${where}.rows needs a table of ${size} rows for each result`,
      );
    }
  } else if (form === 'solved') {
    check(model.solve !== undefined, `${where}.solved needs the block's \`solve\``);
    check(
      Number.isInteger(entry.solved) &&
        isObject(model.charts[entry.solved]) &&
        model.charts[entry.solved].solved === undefined,
      `${where}.solved is the place of another entry`,
    );
  } else if (form === 'contour') {
    check(isObject(entry.contour), `${where}.contour names two inputs, \`x\` and \`y\``);
    const {x, y, target = 'compare'} = entry.contour;
    check(known(x) && known(y) && x !== y, `${where}.contour names two inputs, \`x\` and \`y\``);
    check(target === 'compare' ? isNumber(model.compare) : isNumber(target), `${where}.contour.target is a number or "compare"`);
  } else if (form === 'curve') {
    check(isObject(entry.curve), `${where}.curve names an input as \`x\``);
    const {chance} = entry;
    check(known(entry.curve.x), `${where}.curve names an input as \`x\``);
    check(chance === undefined || (model.chance !== null && isNumber(chance)), `${where}.chance is a number, and needs the block's \`chance\``);
  } else {
    check(isObject(entry.point), `${where}.point names an input as \`x\`, and an input or "result" as \`y\``);
    const {x, y} = entry.point;
    check(known(x) && (y === 'result' || known(y)), `${where}.point names an input as \`x\`, and an input or "result" as \`y\``);
  }
}

function checkSetting(setting, at, model) {
  const where = `settings[${at}]`;
  check(isObject(setting) && typeof setting.label === 'string', `${where} needs a \`label\``);
  if (setting.solve !== undefined) {
    check(Object.hasOwn(model.byId, setting.solve) && isNumber(model.compare), `${where}.solve names an input, and the block needs a \`compare\``);
  } else if (setting.to !== 'start') {
    check(
      isObject(setting.to) && Object.entries(setting.to).every(([id, level]) => Object.hasOwn(model.byId, id) && isNumber(level)),
      `${where}.to is "start" or a level for some inputs`,
    );
  }
}

/** The block, checked and completed. It throws, saying what to change, rather than drawing nothing or a wrong figure. */
function read(config) {
  check(isObject(config), 'the JSON block is missing or is not valid');
  check(Array.isArray(config.inputs) && config.inputs.length, '`inputs` must list at least one input');
  check(Array.isArray(config.results) && config.results.length, '`results` must list at least one result');
  const inputs = config.inputs.map(readInput);
  const results = readResults(config.results, inputs);
  const total = results.reduce((sum, result) => sum + result.weight, 0);
  check(total > 0, '`results` needs a weight above zero');
  const weights = results.map((result) => result.weight / total);
  const chance = config.chance === undefined ? null : readChance(config.chance, weights);
  const controls = chance ? [...inputs, chance] : inputs;
  const byId = Object.fromEntries(controls.map((control) => [control.id, control]));
  check(Object.keys(byId).length === controls.length, 'two controls share an `id`');
  check(config.charts === undefined || Array.isArray(config.charts), '`charts` must be a list');
  check(config.settings === undefined || Array.isArray(config.settings), '`settings` must be a list');
  check(config.format === undefined || isObject(config.format), '`format` must be an object');
  check(
    config.calls === undefined ||
      (Array.isArray(config.calls) &&
        config.calls.every((entry) => isObject(entry) && typeof entry.text === 'string' && (entry.below === undefined || isNumber(entry.below)))),
    '`calls` must be a list of call thresholds',
  );
  const model = {
    ...config,
    inputs,
    results,
    weights,
    chance,
    controls,
    byId,
    charts: config.charts ?? [],
    settings: config.settings ?? [],
    format: {digits: 2, ...config.format},
  };
  if (model.solve !== undefined) {
    check(Object.hasOwn(byId, model.solve) && isNumber(model.compare), '`solve` names an input, and needs `compare`');
  }
  if (model.returns !== undefined) {
    check(isObject(model.returns), '`returns` must be an object');
    const {solve: id, name, below, above} = model.returns;
    check(byId[id]?.kind === 'input' && isNumber(model.compare), '`returns.solve` names an input, and the block needs a `compare`');
    check([name, below, above].every((word) => typeof word === 'string'), '`returns` needs a `name` and the words `below` and `above`');
  }
  model.charts.forEach((entry, at) => checkEntry(entry, at, model));
  model.settings.forEach((setting, at) => checkSetting(setting, at, model));
  if (model.bar !== undefined) {
    check(isObject(model.bar), '`bar` must be an object');
    const {end, ticks = [], marks = []} = model.bar;
    check(
      isNumber(end) &&
        end > 0 &&
        Array.isArray(ticks) &&
        ticks.every(isNumber) &&
        Array.isArray(marks) &&
        marks.every((mark) => isObject(mark) && isNumber(mark.at)),
      '`bar` needs an `end` above zero, and numbers for its ticks and marks',
    );
  }
  return model;
}

// ---- what the reader's numbers come to ---------------------------------------------------------

/** Where every control stands before anyone moves it. */
const startState = (model) => Object.fromEntries(model.controls.map((control) => [control.id, control.start]));

/** The weight of each result: the chance sets its own result's, and the others keep their proportions. */
function weightsAt(model, state) {
  const {weights, chance} = model;
  if (!chance) return weights;
  const own = state[chance.id];
  const rest = 1 - weights[chance.of];
  return weights.map((weight, at) => (at === chance.of ? own : (weight * (1 - own)) / rest));
}

const positionsOf = (model, state, ids) => ids.map((id) => state[id]);
const sizesOf = (model, ids) => ids.map((id) => model.byId[id].levels.length);

/**
 * The result: (Σ w·mean)(Σ w·row(p)) / (Σ w·start), so that the grid moves the mean in proportion; where the denominator
 * is zero or a result names no `mean`, Σ w·row(p).
 */
function valueAt(model, state) {
  const weights = weightsAt(model, state);
  const ids = model.inputs.map((input) => input.id);
  const sizes = sizesOf(model, ids);
  const positions = positionsOf(model, state, ids);
  let row = 0;
  let mean = 0;
  let start = 0;
  let meant = true;
  model.results.forEach((result, at) => {
    row += weights[at] * interpolate(result.rows, sizes, positions);
    start += weights[at] * result.start;
    if (result.mean === null) meant = false;
    else mean += weights[at] * result.mean;
  });
  return meant && start !== 0 ? (mean * row) / start : row;
}

/** Every position of `id` at which the result is `target`, the other controls where `state` has them. */
function rootsOf(model, state, id, target, near) {
  const control = model.byId[id];
  const tolerance = 1e-9 * Math.max(1, Math.abs(target));
  const off = (position) => {
    const by = valueAt(model, {...state, [id]: position}) - target;
    return Math.abs(by) <= tolerance ? 0 : by;
  };
  const bisect = (a, b, fa) => {
    let [low, high, below] = [a, b, fa];
    for (let step = 0; step < 60; step += 1) {
      const middle = (low + high) / 2;
      const by = valueAt(model, {...state, [id]: middle}) - target;
      if (by === 0) return middle;
      if (by < 0 === below < 0) [low, below] = [middle, by];
      else high = middle;
    }
    return (low + high) / 2;
  };
  const roots = [];
  const breaks = breaksOf(control);
  let a = breaks[0];
  let fa = off(a);
  for (let at = 1; at < breaks.length; at += 1) {
    const b = breaks[at];
    const fb = off(b);
    if (fa === 0 && fb === 0) roots.push(clamp(near, a, b)); // the result holds at the target all along this stretch
    else if (fa === 0) roots.push(a);
    else if (fb === 0) roots.push(b);
    // Between two levels of an input the result is a straight line; along the chance it is not.
    else if (fa * fb < 0) roots.push(control.kind === 'input' ? a + ((b - a) * fa) / (fa - fb) : bisect(a, b, fa));
    a = b;
    fa = fb;
  }
  return roots;
}

/** The position of `id` nearest to `near` at which the result is `target`, or null where its levels reach none. */
function solve(model, state, id, target, near = state[id]) {
  const roots = rootsOf(model, state, id, target, near);
  if (!roots.length) return null;
  return roots.reduce((best, root) => (Math.abs(root - near) < Math.abs(best - near) ? root : best));
}

/**
 * Where a named setting leaves the reader: its levels (what it does not name goes to the start), its input solved for
 * `compare` from where the reader stands, or the start. Null where a solve finds nothing inside the levels.
 */
function applySetting(model, state, setting) {
  if (setting.solve !== undefined) {
    const position = solve(model, state, setting.solve, model.compare);
    return position === null ? null : {...state, [setting.solve]: position};
  }
  const next = startState(model);
  if (setting.to !== 'start') {
    for (const [id, level] of Object.entries(setting.to)) next[id] = positionOf(model.byId[id], level);
  }
  return next;
}

// ---- what the charts are handed ----------------------------------------------------------------

/** (level of x, level of y) where the result is `target`, across the whole range of x; the other inputs where they stand. */
function contour(model, state, {x, y, target = 'compare'}) {
  const goal = target === 'compare' ? model.compare : target;
  const along = model.byId[x];
  const up = model.byId[y];
  const points = [];
  const steps = along.kind === 'input' ? CONTOUR_STEPS : 1;
  const breaks = breaksOf(along);
  for (let at = 0; at <= (breaks.length - 1) * steps; at += 1) {
    const segment = Math.min(Math.floor(at / steps), breaks.length - 2);
    const px = mix(breaks[segment], breaks[segment + 1], (at - segment * steps) / steps);
    const py = solve(model, {...state, [x]: px}, y, goal, up.start);
    if (py !== null) points.push([px, py]);
  }
  // Where the line leaves the plot by its bottom or its top, so that it reaches the edge and does not stop short of it.
  for (const py of [up.min, up.max]) {
    for (const px of rootsOf(model, {...state, [y]: py}, x, goal, along.start)) points.push([px, py]);
  }
  points.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const unique = [];
  for (const pt of points) {
    const prev = unique.at(-1);
    if (!prev || Math.abs(pt[0] - prev[0]) > 1e-9 || Math.abs(pt[1] - prev[1]) > 1e-9) {
      unique.push(pt);
    }
  }
  return unique.map(([px, py]) => [tidy(levelAt(along, px)), tidy(levelAt(up, py))]);
}

/** (level of x, result) along x, with the chance held at the entry's `chance` where it names one. */
function curve(model, state, {curve: {x}, chance}) {
  const held = chance === undefined ? state : {...state, [model.chance.id]: chance};
  const along = model.byId[x];
  return breaksOf(along).map((position) => [tidy(levelAt(along, position)), tidy(valueAt(model, {...held, [x]: position}))]);
}

/** One point: (level of x, level of y or the result). */
function point(model, state, {x, y}) {
  const height = y === 'result' ? valueAt(model, state) : levelAt(model.byId[y], state[y]);
  return [tidy(levelAt(model.byId[x], state[x])), tidy(height)];
}

/** The `data` of the series one entry of `charts` names, at `state`. */
function seriesData(model, state, entry) {
  if (entry.contour !== undefined) return contour(model, state, entry.contour);
  if (entry.curve !== undefined) return curve(model, state, entry);
  if (entry.point !== undefined) return [point(model, state, entry.point)];
  if (entry.solved !== undefined) {
    const at = solve(model, state, model.solve, model.compare, model.byId[model.solve].start);
    const source = model.charts[entry.solved];
    // The other entry's series where the solved input is at the solution; empty while there is none.
    return at === null ? [] : seriesData(model, {...state, [model.solve]: at}, {...source, lead: entry.lead ?? source.lead});
  }
  const ids = entry.inputs ?? [];
  const sizes = sizesOf(model, ids);
  const positions = positionsOf(model, state, ids);
  const read = (table) => interpolate(table, sizes, positions);
  let row;
  if (entry.of === undefined) row = read(entry.rows);
  else if (entry.of === 'mix') row = average(entry.rows.map(read), weightsAt(model, state));
  else row = read(entry.rows[entry.of]);
  const items = (value) => (Array.isArray(value) ? value.map(items) : tidy(value));
  return [...(entry.lead ?? []), ...items(row)];
}

// ---- words ------------------------------------------------------------------------------------

/** A figure as its format says it: `scale`, `percent`, `digits`, `sign`, `prefix` and `suffix`, its thousands grouped. */
function formatNumber(value, format = {}) {
  const shown = value * (format.scale ?? 1) * (format.percent ? 100 : 1);
  const places = format.digits ?? 0;
  const body = Math.abs(shown).toLocaleString('en-US', {minimumFractionDigits: places, maximumFractionDigits: places});
  // A figure that rounds to nothing carries no sign.
  const sign = !/[1-9]/.test(body) ? '' : shown < 0 ? '−' : format.sign ? '+' : '';
  return `${sign}${format.prefix ?? ''}${body}${format.percent ? '%' : ''}${format.suffix ?? ''}`;
}

/**
 * What the price returns a year: the level of the input `returns.solve` at which the result is `compare`, whatever the
 * reader set it to (`scale` times it plus `offset`, in `format`). Where no level of it comes to the price, `below` or
 * `above` says past which end the answer lies (`{level}` is that end).
 */
function returnAt(model, state) {
  const {solve: id, scale = 1, offset = 0, format, below, above} = model.returns;
  const control = model.byId[id];
  const shown = (position) => formatNumber(offset + scale * levelAt(control, position), format);
  const position = solve(model, state, id, model.compare, control.start);
  if (position !== null) return shown(position);
  const near = (at) => Math.abs(valueAt(model, {...state, [id]: at}) - model.compare);
  const end = near(control.min) <= near(control.max) ? control.min : control.max;
  const lowest = levelAt(control, end) <= levelAt(control, end === control.min ? control.max : control.min);
  return (lowest ? below : above).replace('{level}', shown(end));
}

/**
 * The figures of a state, each with its name: the result, how it stands against `compare` (`same` where it rounds to no
 * difference), and the call, where the block gives calls.
 */
function figures(model, state, same) {
  const value = valueAt(model, state);
  const names = model.figures ?? [];
  const out = [{name: names[0] ?? '', text: formatNumber(value, model.format)}];
  if (model.compare > 0) {
    const by = value / model.compare - 1;
    const gap = Math.abs(by) < 0.005 ? (model.same ?? same) : `${by > 0 ? '+' : '−'}${Math.round(Math.abs(by) * 100)}%`;
    out.push({name: names[1] ?? '', text: gap});
  }
  if (model.returns) out.push({name: model.returns.name, text: returnAt(model, state)});
  const call = model.calls?.find((entry) => entry.below === undefined || value < entry.below);
  if (call) out.push({name: names[2] ?? '', text: call.text});
  return out;
}

/**
 * Which side of its line each name of a pair of lines goes, so that both have room: `start` ends at the line, `end`
 * starts at it. `ats` are percentages of the plot.
 */
function sides(ats) {
  const low = Math.min(...ats);
  return ats.map((at) => {
    if (at > 84) return 'start';
    if (at < 16) return 'end';
    return ats.length > 1 && at === low ? 'start' : 'end';
  });
}

module.exports = {
  applySetting,
  figures,
  formatNumber,
  interpolate,
  levelAt,
  placesOf,
  positionOf,
  read,
  seriesData,
  sides,
  solve,
  startState,
  valueAt,
  weightsAt,
};
