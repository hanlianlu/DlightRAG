// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import {afterEach, beforeEach, test} from 'node:test';
import {
  listNotices,
  markAllNoticesRead,
  markNoticeDone,
  markNoticeRead,
  readNoticesSummary,
} from './notices.ts';
import {ApiError} from './wire.ts';

const originalFetch = globalThis.fetch;
const originalDocument = globalThis.document;

beforeEach(() => {
  Object.defineProperty(globalThis, 'document', {
    configurable: true,
    value: {cookie: 'dlightrag_web_csrf=csrf-token'},
  });
});

afterEach(() => {
  globalThis.fetch = originalFetch;
  Object.defineProperty(globalThis, 'document', {configurable: true, value: originalDocument});
});

test('listNotices parses the wire shape and forwards query parameters', async () => {
  let seenUrl = '';
  globalThis.fetch = (async (input: string | URL | Request) => {
    seenUrl = String(input);
    return new Response(
      JSON.stringify({
        notices: [
          {
            notice_id: 'n-1',
            type: 'schedule.paused',
            audience: 'owner',
            severity: 'action',
            title: 'Schedule “Brief” was paused',
            body: 'Open it to see why.',
            target: {kind: 'schedule', ref: 's-1'},
            resolution: 'producer',
            opened_seq: 12,
            opened_at: '2026-12-06T10:00:00Z',
            last_raised_at: '2026-12-06T10:05:00Z',
            occurrences: 2,
            resolved_at: null,
            read: false,
          },
        ],
        next_cursor: '12',
      }),
      {status: 200, headers: {'Content-Type': 'application/json'}},
    );
  }) as typeof fetch;

  const page = await listNotices({state: 'open', locale: 'zh', cursor: '20', limit: 10});
  assert.equal(seenUrl, '/web/api/notices?state=open&locale=zh&cursor=20&limit=10');
  assert.equal(page.nextCursor, '12');
  assert.equal(page.notices.length, 1);
  assert.equal(page.notices[0]!.noticeId, 'n-1');
  assert.equal(page.notices[0]!.openedSeq, 12);
  assert.deepEqual(page.notices[0]!.target, {kind: 'schedule', ref: 's-1'});
  assert.equal(page.notices[0]!.read, false);
});

test('readNoticesSummary parses unread counts', async () => {
  globalThis.fetch = (async () =>
    new Response(JSON.stringify({unread: {action: 2, alert: 1, info: 3}}), {
      status: 200,
      headers: {'Content-Type': 'application/json'},
    })) as typeof fetch;

  const unread = await readNoticesSummary();
  assert.deepEqual(unread, {action: 2, alert: 1, info: 3});
});

test('markNoticeRead, markAllNoticesRead, and markNoticeDone send POST requests and surface ApiError', async () => {
  const calls: Array<{url: string; method?: string; body?: string}> = [];
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    calls.push({url: String(input), method: init?.method, body: typeof init?.body === 'string' ? init.body : undefined});
    if (String(input).endsWith('/n-prod/done')) {
      return new Response(JSON.stringify({detail: 'Cannot mark producer notice done'}), {
        status: 409,
        headers: {'Content-Type': 'application/json'},
      });
    }
    return new Response(null, {status: 204});
  }) as typeof fetch;

  await markNoticeRead('n-1');
  await markAllNoticesRead(42);
  await markNoticeDone('n-2');
  await assert.rejects(
    () => markNoticeDone('n-prod'),
    (error: unknown) => error instanceof ApiError && error.status === 409,
  );

  assert.equal(calls[0]!.url, '/web/api/notices/n-1/read');
  assert.equal(calls[0]!.method, 'POST');
  assert.equal(calls[1]!.url, '/web/api/notices/read');
  assert.equal(calls[1]!.body, JSON.stringify({up_to_opened_seq: 42}));
  assert.equal(calls[2]!.url, '/web/api/notices/n-2/done');
});
