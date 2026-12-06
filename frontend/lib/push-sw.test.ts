// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
import assert from 'node:assert/strict';
import {test} from 'node:test';
import {
  DEFAULT_NOTICE_URL,
  handleNotificationClick,
  handlePushEvent,
  NOTIFICATION_ICON_URL,
  PUSH_ARRIVED_MESSAGE,
  PUSH_NAVIGATE_MESSAGE,
  parsePushPayload,
  sanitizeNotificationUrl,
  type SwWindowClient,
} from './push-sw.ts';

test('parsePushPayload validates v1 payloads and rejects malformed or foreign URLs', () => {
  const valid = parsePushPayload({
    v: 1,
    notice_id: 'n-1',
    title: 'Goal blocked',
    body: 'Open the conversation to resume.',
    severity: 'alert',
    url: '/web/notices/n-1',
    tag: 'notice:goal.blocked:g-1',
  });
  assert.deepEqual(valid, {
    v: 1,
    notice_id: 'n-1',
    title: 'Goal blocked',
    body: 'Open the conversation to resume.',
    severity: 'alert',
    url: '/web/notices/n-1',
    tag: 'notice:goal.blocked:g-1',
  });

  const external = parsePushPayload({
    v: 1,
    count: 3,
    title: '3 notices need you',
    body: 'Open Notices.',
    severity: 'action',
    url: 'https://evil.example.com/phish',
    tag: 'notices',
  });
  assert.equal(external?.url, DEFAULT_NOTICE_URL);
  assert.equal(external?.count, 3);

  assert.equal(parsePushPayload({v: 2, title: 'x', body: '', severity: 'alert', url: '/web/notices', tag: 't'}), null);
  assert.equal(parsePushPayload({v: 1, title: '', body: '', severity: 'alert', url: '/web/notices', tag: 't'}), null);
  assert.equal(parsePushPayload({v: 1, title: 'x', body: '', severity: 'critical', url: '/web/notices', tag: 't'}), null);
  assert.equal(sanitizeNotificationUrl('//evil.example.com/web/notices'), DEFAULT_NOTICE_URL);
  assert.equal(sanitizeNotificationUrl('/web/../other'), DEFAULT_NOTICE_URL);
  assert.equal(sanitizeNotificationUrl('/web/../../etc/passwd'), DEFAULT_NOTICE_URL);
  assert.equal(sanitizeNotificationUrl('/web/notices/abc'), '/web/notices/abc');
});

test('handlePushEvent shows notification and notifies open window clients', async () => {
  const shown: Array<{title: string; options: unknown}> = [];
  const posted: unknown[] = [];
  const client: SwWindowClient = {
    url: 'https://app.example.com/web/',
    postMessage: (msg) => { posted.push(msg); },
    focus: async () => undefined,
  };

  const ok = await handlePushEvent(
    {
      v: 1,
      notice_id: 'n-42',
      title: 'Schedule paused',
      body: 'Open the Schedule to inspect.',
      severity: 'action',
      url: '/web/notices/n-42',
      tag: 'notice:schedule.paused:s-1',
    },
    {
      showNotification: async (title, options) => { shown.push({title, options}); },
      listClients: async () => [client],
    },
  );

  assert.equal(ok, true);
  assert.equal(shown.length, 1);
  assert.equal(shown[0]!.title, 'Schedule paused');
  assert.deepEqual(shown[0]!.options, {
    body: 'Open the Schedule to inspect.',
    tag: 'notice:schedule.paused:s-1',
    icon: NOTIFICATION_ICON_URL,
    data: {url: '/web/notices/n-42', noticeId: 'n-42'},
  });
  assert.deepEqual(posted, [{type: PUSH_ARRIVED_MESSAGE, noticeId: 'n-42'}]);
});

test('handleNotificationClick focuses and navigates an existing /web client', async () => {
  let focused = false;
  let navigated: string | null = null;
  const posted: unknown[] = [];
  const opened: string[] = [];

  const client: SwWindowClient = {
    url: 'https://app.example.com/web/conversations/c-1',
    postMessage: (msg) => { posted.push(msg); },
    focus: async () => { focused = true; },
    navigate: async (url) => { navigated = url; },
  };

  const resolved = await handleNotificationClick(
    {url: '/web/notices/n-99'},
    {
      origin: 'https://app.example.com',
      listClients: async () => [client],
      openWindow: async (url) => { opened.push(url); },
    },
  );

  assert.equal(resolved, '/web/notices/n-99');
  assert.equal(focused, true);
  assert.equal(navigated, '/web/notices/n-99');
  assert.deepEqual(posted, [{type: PUSH_NAVIGATE_MESSAGE, url: '/web/notices/n-99'}]);
  assert.deepEqual(opened, []);
});

test('handleNotificationClick opens a new window when no /web client is open', async () => {
  const opened: string[] = [];
  const resolved = await handleNotificationClick(
    {url: '/web/notices'},
    {
      origin: 'https://app.example.com',
      listClients: async () => [],
      openWindow: async (url) => { opened.push(url); },
    },
  );
  assert.equal(resolved, '/web/notices');
  assert.deepEqual(opened, ['/web/notices']);
});
