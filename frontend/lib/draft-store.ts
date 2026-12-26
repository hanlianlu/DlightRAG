// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Per-conversation composer draft persistence with a bounded LRU cache in localStorage.
 *
 *  Each conversation (plus `'new'` for an unsent new chat) keeps its own unsent text so
 *  switching chats never discards work or interrupts the reader with a confirmation modal.
 */

import {readStored, writeStored} from './storage.ts';

export const DRAFTS_STORAGE_KEY = 'dlightrag.composerDrafts';
export const LEGACY_DRAFT_STORAGE_KEY = 'dlightrag.composerDraft';
export const MAX_STORED_DRAFTS = 50;

type DraftEntry = readonly [key: string, text: string];

export function draftKeyFor(conversationId: string | null): string {
  return conversationId === null || conversationId === '' ? 'new' : conversationId;
}

function readEntries(): DraftEntry[] {
  const raw = readStored(DRAFTS_STORAGE_KEY);
  if (!raw) return [];
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const entries: DraftEntry[] = [];
    for (const item of parsed) {
      if (
        Array.isArray(item)
        && item.length === 2
        && typeof item[0] === 'string'
        && typeof item[1] === 'string'
        && item[0] !== ''
        && item[1] !== ''
      ) {
        entries.push([item[0], item[1]]);
      }
    }
    return entries;
  } catch {
    return [];
  }
}

function writeEntries(entries: readonly DraftEntry[]): void {
  if (entries.length === 0) {
    writeStored(DRAFTS_STORAGE_KEY, null);
    return;
  }
  const bounded = entries.length > MAX_STORED_DRAFTS
    ? entries.slice(entries.length - MAX_STORED_DRAFTS)
    : entries;
  writeStored(DRAFTS_STORAGE_KEY, JSON.stringify(bounded));
}

/** Read the stored draft for one conversation (or `'new'`), falling back to a legacy single draft. */
export function readConversationDraft(conversationId: string | null): string {
  const key = draftKeyFor(conversationId);
  const entries = readEntries();
  const hit = entries.find(([entryKey]) => entryKey === key);
  if (hit !== undefined) return hit[1];
  if (key === 'new') {
    const legacy = readStored(LEGACY_DRAFT_STORAGE_KEY);
    if (legacy) return legacy;
  }
  return '';
}

/** Save or clear one conversation's draft, promoting updated drafts to most-recent in the LRU. */
export function writeConversationDraft(conversationId: string | null, text: string): void {
  const key = draftKeyFor(conversationId);
  const remaining = readEntries().filter(([entryKey]) => entryKey !== key);
  if (text !== '') remaining.push([key, text]);
  writeEntries(remaining);
  if (key === 'new') writeStored(LEGACY_DRAFT_STORAGE_KEY, null);
}

/** Forget every stored composer draft (e.g. on sign-out). */
export function clearAllConversationDrafts(): void {
  writeStored(DRAFTS_STORAGE_KEY, null);
  writeStored(LEGACY_DRAFT_STORAGE_KEY, null);
}
