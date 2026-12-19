// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import {readdirSync, readFileSync} from 'node:fs';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {test} from 'node:test';

const FRONTEND = fileURLToPath(new URL('..', import.meta.url));
const FOUNDATIONS = join(FRONTEND, 'design-system/foundations');

function withoutComments(source: string): string {
  return source.replace(/\/\*[\s\S]*?\*\//g, '').replace(/^\s*\/\/.*$/gm, '');
}

function declaredTokens(): Set<string> {
  const declared = new Set<string>();
  for (const file of readdirSync(FOUNDATIONS).filter((name) => name.endsWith('.css'))) {
    const source = withoutComments(readFileSync(join(FOUNDATIONS, file), 'utf8'));
    for (const match of source.matchAll(/(?<![\w-])(--[\w-]+)\s*:/g)) declared.add(match[1]);
  }
  return declared;
}

const SOURCES = ['ui/mermaid-theme.ts', 'ui/mermaid.ts', 'ui/mermaid-readable.ts'];

test('every design token the diagram look names is declared by the design system', () => {
  const declared = declaredTokens();
  const source = withoutComments(readFileSync(join(FRONTEND, 'ui/mermaid-theme.ts'), 'utf8'));
  const named = [...source.matchAll(/'(--[\w-]+)'/g)].map((match) => match[1]);
  // The numbered data colors are built from their prefix: `--color-chart-${slot + 1}`.
  const numbered = [...source.matchAll(/`(--[\w-]+?-)\$\{/g)].map((match) => match[1]);

  assert.ok(named.length >= 10, 'the look names tokens');
  assert.deepEqual(named.filter((token) => !declared.has(token)), []);
  assert.deepEqual(numbered, ['--color-chart-']);
  for (let slot = 1; slot <= 8; slot += 1) {
    assert.ok(declared.has(`--color-chart-${slot}`), `--color-chart-${slot}`);
  }
});

test('the diagram look writes no color of its own: a color comes from a token', () => {
  for (const file of SOURCES) {
    const source = withoutComments(readFileSync(join(FRONTEND, file), 'utf8'));
    const literals = source.match(/#[0-9a-fA-F]{3,8}\b|\b(?:rgb|hsl|oklch|oklab|lab|lch)a?\(/g) ?? [];

    assert.deepEqual(literals, [], `${file} spells a color`);
  }
});

test('the diagram look does not name a font, a radius or a line width', () => {
  for (const file of SOURCES) {
    const source = withoutComments(readFileSync(join(FRONTEND, file), 'utf8'));

    assert.doesNotMatch(source, /fontFamily:\s*['"]/, `${file} spells a font`);
    assert.doesNotMatch(source, /\b(?:radius|strokeWidth|clusterStrokeWidth|fontSize):\s*\d/, `${file} spells a length`);
  }
});

test('Mermaid is drawn at its strictest security level, with the config on every call', () => {
  const source = withoutComments(readFileSync(join(FRONTEND, 'ui/mermaid.ts'), 'utf8'));

  assert.match(source, /securityLevel:\s*'stricter'/);
  assert.doesNotMatch(source, /\.initialize\(/, 'a global initialize would make one diagram depend on another');
  assert.doesNotMatch(source, /htmlLabels|foreignObject/);
});
