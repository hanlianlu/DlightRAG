// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import test from 'node:test';
import type {AgentspaceFile} from '../api/conversations.ts';
import {
  agentspacePreviewKind,
  buildAgentspaceTree,
  defaultExpandedDirs,
  formatJsonPreview,
} from './agentspace-tree.ts';

function file(relativePath: string, change: AgentspaceFile['change'] = 'unchanged'): AgentspaceFile {
  return {relativePath, contentDigest: 'a'.repeat(64), sizeBytes: 120, change};
}

test('buildAgentspaceTree groups folders before files and tracks change badges', () => {
  const tree = buildAgentspaceTree([
    file('README.md', 'unchanged'),
    file('scripts/model.py', 'unchanged'),
    file('artifacts/charts/val.png', 'added'),
  ]);
  assert.equal(tree.length, 3);
  assert.equal(tree[0]?.kind, 'dir');
  assert.equal(tree[0]?.name, 'artifacts');
  assert.equal(tree[0]?.hasChanges, true);
  assert.equal(tree[1]?.kind, 'dir');
  assert.equal(tree[1]?.name, 'scripts');
  assert.equal(tree[1]?.hasChanges, false);
  assert.equal(tree[2]?.kind, 'file');
  assert.equal(tree[2]?.name, 'README.md');

  const expanded = defaultExpandedDirs(tree, 30);
  assert.equal(expanded.has('artifacts'), true);
  assert.equal(expanded.has('artifacts/charts'), true);
  assert.equal(expanded.has('scripts'), false);
});

test('agentspacePreviewKind classifies text, structured, image, and binary files', () => {
  assert.equal(agentspacePreviewKind('report.md', 'text/markdown', true), 'markdown');
  assert.equal(agentspacePreviewKind('case.json', 'application/json', true), 'json');
  assert.equal(agentspacePreviewKind('data.csv', 'text/csv', true), 'csv');
  assert.equal(agentspacePreviewKind('report.html', 'text/html', true), 'html');
  assert.equal(agentspacePreviewKind('chart.png', 'image/png', false), 'image');
  assert.equal(agentspacePreviewKind('chart.svg', 'image/svg+xml', true), 'image');
  assert.equal(agentspacePreviewKind('model.py', 'text/x-python', true), 'code');
  assert.equal(agentspacePreviewKind('deck.pdf', 'application/pdf', false), 'binary');
});

test('formatJsonPreview pretty-prints valid JSON and keeps malformed input intact', () => {
  assert.equal(formatJsonPreview('{"a":1}'), '{\n  "a": 1\n}');
  assert.equal(formatJsonPreview('{broken'), '{broken');
});
