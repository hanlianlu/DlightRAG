// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  clearAllConversationDrafts,
  DRAFTS_STORAGE_KEY,
  LEGACY_DRAFT_STORAGE_KEY,
  MAX_STORED_DRAFTS,
  readConversationDraft,
  writeConversationDraft,
} from './draft-store.ts';

function memoryStorage(): Storage {
  const data = new Map<string, string>();
  return {
    get length() { return data.size; },
    clear() { data.clear(); },
    getItem(key: string) { return data.get(key) ?? null; },
    key(index: number) { return [...data.keys()][index] ?? null; },
    removeItem(key: string) { data.delete(key); },
    setItem(key: string, value: string) { data.set(key, value); },
  };
}

const originalStorage = globalThis.localStorage;

test.beforeEach(() => {
  Object.defineProperty(globalThis, 'localStorage', {
    configurable: true,
    value: memoryStorage(),
  });
});

test.afterEach(() => {
  Object.defineProperty(globalThis, 'localStorage', {
    configurable: true,
    value: originalStorage,
  });
});

test('stores and restores drafts independently per conversation and for new chat', () => {
  writeConversationDraft(null, 'new chat draft');
  writeConversationDraft('conv-a', 'draft for A');
  writeConversationDraft('conv-b', 'draft for B');

  assert.equal(readConversationDraft(null), 'new chat draft');
  assert.equal(readConversationDraft('conv-a'), 'draft for A');
  assert.equal(readConversationDraft('conv-b'), 'draft for B');
  assert.equal(readConversationDraft('conv-c'), '');

  writeConversationDraft('conv-a', '');
  assert.equal(readConversationDraft('conv-a'), '');
  assert.equal(readConversationDraft('conv-b'), 'draft for B');
});

test('evicts the oldest drafts beyond the bounded LRU limit and promotes updated ones', () => {
  for (let i = 0; i < MAX_STORED_DRAFTS; i += 1) {
    writeConversationDraft(`conv-${i}`, `draft ${i}`);
  }
  // Touch conv-0 so it becomes most recently used and survives eviction.
  writeConversationDraft('conv-0', 'draft 0 updated');
  writeConversationDraft('conv-extra', 'newest');

  assert.equal(readConversationDraft('conv-0'), 'draft 0 updated');
  assert.equal(readConversationDraft('conv-1'), '', 'oldest untouched draft is evicted');
  assert.equal(readConversationDraft('conv-extra'), 'newest');

  const raw = JSON.parse(globalThis.localStorage.getItem(DRAFTS_STORAGE_KEY) ?? '[]') as unknown[];
  assert.equal(raw.length, MAX_STORED_DRAFTS);
});

test('migrates a legacy single draft for new chat and clears everything on sign-out', () => {
  globalThis.localStorage.setItem(LEGACY_DRAFT_STORAGE_KEY, 'legacy unsent');
  assert.equal(readConversationDraft(null), 'legacy unsent');

  writeConversationDraft(null, 'migrated');
  assert.equal(globalThis.localStorage.getItem(LEGACY_DRAFT_STORAGE_KEY), null);
  assert.equal(readConversationDraft(null), 'migrated');

  clearAllConversationDrafts();
  assert.equal(globalThis.localStorage.getItem(DRAFTS_STORAGE_KEY), null);
  assert.equal(readConversationDraft(null), '');
});
