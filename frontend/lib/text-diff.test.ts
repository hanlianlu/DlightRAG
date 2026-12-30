// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import test from 'node:test';
import {collapseDiffHunks, diffTextLines, parseCsvPreview} from './text-diff.ts';

test('diffTextLines computes minimal additions, deletions, and line numbers', () => {
  const result = diffTextLines('a\nb\nc\nd\n', 'a\nb2\nc\nd\ne\n');
  assert.equal(result.tooLarge, false);
  assert.equal(result.added, 2);
  assert.equal(result.removed, 1);
  assert.deepEqual(
    result.lines.map((line) => `${line.kind}:${line.oldLine ?? ''}:${line.newLine ?? ''}:${line.text}`),
    [
      'context:1:1:a',
      'del:2::b',
      'add::2:b2',
      'context:3:3:c',
      'context:4:4:d',
      'add::5:e',
    ],
  );
});

test('collapseDiffHunks folds long stretches of unchanged context', () => {
  const before = Array.from({length: 20}, (_, idx) => `line ${idx + 1}`).join('\n');
  const after = before.replace('line 10', 'line 10 changed');
  const diff = diffTextLines(before, after);
  const blocks = collapseDiffHunks(diff.lines, 2);
  assert.equal(blocks[0]?.kind, 'skip');
  assert.equal(blocks.at(-1)?.kind, 'skip');
  assert.ok(blocks.some((block) => block.kind === 'line' && block.line.kind === 'add'));
});

test('parseCsvPreview handles quoted commas, escaped quotes, and row caps', () => {
  const csv = 'name,note,value\n"Alpha, Inc.","said ""hi""",10\nBeta,plain,20\nGamma,extra,30\n';
  const parsed = parseCsvPreview(csv, {maxRows: 2});
  assert.deepEqual(parsed.headers, ['name', 'note', 'value']);
  assert.deepEqual(parsed.rows, [
    ['Alpha, Inc.', 'said "hi"', '10'],
    ['Beta', 'plain', '20'],
  ]);
  assert.equal(parsed.truncated, true);
});

test('diffTextLines handles multi-thousand-line files with sparse edits via Myers without failing', () => {
  const before = Array.from({length: 5_000}, (_, idx) => `row-${idx}`).join('\n');
  const after = before
    .replace('row-100', 'row-100-updated')
    .replace('row-4900', 'row-4900-updated');
  const result = diffTextLines(before, after);
  assert.equal(result.tooLarge, false);
  assert.equal(result.added, 2);
  assert.equal(result.removed, 2);
  assert.equal(result.lines.length, 5_002);
});

test('diffTextLines degrades cleanly to tooLarge when edit distance or timeout exceeds safety ceiling', () => {
  const before = Array.from({length: 9_000}, (_, idx) => `old-${idx}`).join('\n');
  const after = Array.from({length: 9_000}, (_, idx) => `new-${idx}`).join('\n');
  const result = diffTextLines(before, after);
  assert.equal(result.tooLarge, true);
  assert.equal(result.lines.length, 0);
  assert.equal(result.added, 9_000);
  assert.equal(result.removed, 9_000);

  // Adversarial shared-token reversed lines must bail out via timeout without freezing the main thread.
  const reversedBefore = Array.from({length: 10_000}, (_, idx) => `line-${idx}`).join('\n');
  const reversedAfter = Array.from({length: 10_000}, (_, idx) => `line-${9_999 - idx}`).join('\n');
  const started = performance.now();
  const reversed = diffTextLines(reversedBefore, reversedAfter);
  const elapsedMs = performance.now() - started;
  assert.equal(reversed.tooLarge, true);
  assert.ok(elapsedMs < 350, `expected bounded diff runtime, got ${elapsedMs.toFixed(1)}ms`);
});

test('diffTextLines handles pure large insertions/deletions in O(N) and clamps negative hunk context', () => {
  const added = Array.from({length: 9_000}, (_, idx) => `row-${idx}`).join('\n');
  const insertOnly = diffTextLines('', added);
  assert.equal(insertOnly.tooLarge, false);
  assert.equal(insertOnly.added, 9_000);
  assert.equal(insertOnly.removed, 0);

  const small = diffTextLines('a\rb\rc', 'a\rb2\rc');
  assert.equal(small.added, 1);
  assert.equal(small.removed, 1);
  const blocks = collapseDiffHunks(small.lines, -5);
  assert.ok(blocks.some((block) => block.kind === 'line' && block.line.kind === 'add'));
});
