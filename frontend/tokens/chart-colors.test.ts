// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {test} from 'node:test';

const css = readFileSync(
  fileURLToPath(new URL('../design-system/foundations/color.css', import.meta.url)),
  'utf8',
);
const palette = JSON.parse(readFileSync(
  fileURLToPath(new URL('../../chart-render/palette.json', import.meta.url)),
  'utf8',
)) as Record<'dark' | 'light', {categorical: string[]}>;

const lightAt = css.indexOf(":root[data-color-mode='light']");
assert.ok(lightAt > 0, 'the light block is in color.css');

function declarations(block: string): Map<string, string> {
  return new Map([...block.matchAll(/(--[\w-]+):\s*([^;]+);/g)].map((match) => [match[1], match[2].trim()]));
}

const dark = declarations(css.slice(0, lightAt));
const light = new Map([...dark, ...declarations(css.slice(lightAt))]);
const modes = {dark, light};

/** What a token comes to in a mode, its `var()` chain followed to the end. */
function resolved(mode: 'dark' | 'light', name: string): string {
  let value = modes[mode].get(name);
  for (let step = 0; step < 8 && value !== undefined && value.startsWith('var('); step += 1) {
    value = modes[mode].get(value.slice(4, -1).trim());
  }
  assert.ok(value, `${name} resolves in the ${mode} mode`);
  return value.toLowerCase();
}

function chartTokens(mode: 'dark' | 'light'): string[] {
  const numbers = [...modes[mode].keys()]
    .map((name) => /^--color-chart-(\d+)$/.exec(name)?.[1])
    .filter((number): number is string => number !== undefined)
    .map(Number)
    .sort((first, second) => first - second);
  assert.deepEqual(numbers, [1, 2, 3, 4, 5, 6, 7, 8], 'the chart tokens are numbered from 1 without a gap');
  return numbers.map((number) => resolved(mode, `--color-chart-${number}`));
}

// The charts and the reports draw from chart-render/palette.json, and the page draws Mermaid diagrams from these
// tokens: one set of data colors, said twice, and this is what keeps it one. The palette's own contrast and
// colour-vision floors are held by tests/unit/test_chart_palette.py, and carry over through this equality.
for (const mode of ['dark', 'light'] as const) {
  test(`the ${mode} chart tokens are the categorical palette of chart-render, in order`, () => {
    assert.deepEqual(chartTokens(mode), palette[mode].categorical.map((color) => color.toLowerCase()));
  });
}

test('the lead data color is the primary accent of the mode', () => {
  for (const mode of ['dark', 'light'] as const) {
    assert.equal(resolved(mode, '--color-chart-1'), resolved(mode, '--color-accent-action'));
  }
});
