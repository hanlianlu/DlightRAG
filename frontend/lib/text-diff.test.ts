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
