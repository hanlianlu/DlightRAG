// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import test from 'node:test';
import {childDisplayTitle} from './agent-name.ts';

test('prefers explicit spawn title verbatim over raw objective', () => {
  assert.equal(
    childDisplayTitle(
      'Storage & Replication Audit',
      'You are a research sub-session for Acme Storage. Investigate quorum failover.',
    ),
    'Storage & Replication Audit',
  );
});

test('passes concise non-boilerplate objectives through untouched', () => {
  assert.equal(childDisplayTitle(undefined, 'Read the RFC'), 'Read the RFC');
  assert.equal(childDisplayTitle(null, 'objective a'), 'objective a');
  assert.equal(childDisplayTitle('', '读架构文档'), '读架构文档');
});

test('extracts labeled topic or focus clause after role-framing preambles', () => {
  assert.equal(
    childDisplayTitle(
      undefined,
      'You are a research sub-session for a technical architecture review of Acme Storage. Focus: consensus failover, snapshot compaction, and WAL durability. Write tmp/evidence_storage.json.',
    ),
    'consensus failover, snapshot compaction, and WAL durability',
  );
  assert.equal(
    childDisplayTitle(
      undefined,
      '你是系统架构研究子代理。重点：梳理分布式存储故障切换与日志压缩策略。请输出 JSON。',
    ),
    '梳理分布式存储故障切换与日志压缩策略',
  );
});

test('extracts inline focus or second task sentence when role preamble has no explicit label', () => {
  assert.equal(
    childDisplayTitle(
      undefined,
      'You are a research sub-session for a technical architecture review covering consensus failover benchmarks. Save outputs.',
    ),
    'consensus failover benchmarks',
  );
  assert.equal(
    childDisplayTitle(
      undefined,
      'You are a research sub-session for a technical architecture review of Acme Storage. Please audit TLS cipher policy and rotation intervals.',
    ),
    'audit TLS cipher policy and rotation intervals',
  );
  assert.equal(
    childDisplayTitle(
      undefined,
      'You are a research sub-session for Acme Storage — Snapshot & Compaction. Check release notes.',
    ),
    'Snapshot & Compaction',
  );
});

test('returns null when both title and objective are blank', () => {
  assert.equal(childDisplayTitle(null, ''), null);
  assert.equal(childDisplayTitle('   ', '   '), null);
});
