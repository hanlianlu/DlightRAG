// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import {test} from 'node:test';
import type {Notice, NoticeUnread} from '../api/notices.ts';
import {ApiError} from '../api/wire.ts';
import {type NoticeApi, NoticeStore} from './notice-store.ts';

function notice(overrides: Partial<Notice> = {}): Notice {
  return {
    noticeId: 'n-1',
    type: 'schedule.paused',
    audience: 'owner',
    severity: 'action',
    title: 'Schedule “Daily” was paused',
    body: 'Open it to see why.',
    target: {kind: 'schedule', ref: 's-1'},
    resolution: 'producer',
    openedSeq: 10,
    openedAt: new Date('2026-12-06T10:00:00Z'),
    lastRaisedAt: new Date('2026-12-06T10:00:00Z'),
    occurrences: 1,
    resolvedAt: null,
    read: false,
    ...overrides,
  };
}

function fakeApi(overrides: Partial<NoticeApi> = {}): NoticeApi {
  return {
    list: async () => ({notices: [], nextCursor: null}),
    summary: async () => ({action: 0, alert: 0, info: 0}),
    markRead: async () => {},
    markAllRead: async () => {},
    markTargetRead: async () => ({action: 0, alert: 0, info: 0}),
    done: async () => {},
    putPushSubscription: async () => ({subscriptionId: 'sub-0'}),
    deletePushSubscription: async () => {},
    ...overrides,
  };
}

test('waitingCount counts action and alert only, never info, and syncs app badge', async () => {
  const badges: number[] = [];
  let unread: NoticeUnread = {action: 2, alert: 1, info: 5};
  const store = new NoticeStore({
    api: fakeApi({summary: async () => unread}),
    applyBadge: (count) => { badges.push(count); },
  });

  await store.refreshSummary();
  assert.equal(store.waitingCount, 3);
  assert.equal(store.hasAlert, true);
  assert.deepEqual(badges, [3]);

  unread = {action: 0, alert: 0, info: 4};
  await store.refreshSummary();
  assert.equal(store.waitingCount, 0);
  assert.equal(store.hasAlert, false);
  assert.deepEqual(badges, [3, 0]);
});

test('markAllRead sends the newest openedSeq from openNotices and updates read state', async () => {
  let sentSeq: number | null = null;
  const items = [
    notice({noticeId: 'n-2', openedSeq: 25, read: false}),
    notice({noticeId: 'n-1', openedSeq: 10, read: false}),
  ];
  const store = new NoticeStore({
    api: fakeApi({
      list: async () => ({notices: items, nextCursor: null}),
      markAllRead: async (seq) => { sentSeq = seq; },
      summary: async () => ({action: 0, alert: 0, info: 0}),
    }),
    applyBadge: () => {},
  });

  await store.load('open', 'en');
  const outcome = await store.markAllRead();
  assert.equal(outcome.kind, 'ok');
  assert.equal(sentSeq, 25);
  assert.ok(store.notices('open').every((n) => n.read));
});

test('done removes reader notice and reports conflict for producer notice', async () => {
  const readerNotice = notice({noticeId: 'n-reader', resolution: 'reader', severity: 'action'});
  const producerNotice = notice({noticeId: 'n-prod', resolution: 'producer', severity: 'action'});
  const store = new NoticeStore({
    api: fakeApi({
      list: async () => ({notices: [readerNotice, producerNotice], nextCursor: null}),
      done: async (id) => {
        if (id === 'n-prod') throw new ApiError(409, {detail: 'Producer resolves this notice'});
      },
      summary: async () => ({action: 1, alert: 0, info: 0}),
    }),
    applyBadge: () => {},
  });

  await store.load('open', 'en');
  const conflict = await store.done('n-prod', 'en');
  assert.equal(conflict.kind, 'conflict');
  assert.equal(store.notices('open').length, 2);

  const ok = await store.done('n-reader', 'en');
  assert.equal(ok.kind, 'ok');
  assert.deepEqual(store.notices('open').map((n) => n.noticeId), ['n-prod']);
});

test('followRuns refreshes summary when a Run settles while polling is active', async () => {
  let summaryCalls = 0;
  const listeners = new Set<() => void>();
  const store = new NoticeStore({
    api: fakeApi({
      summary: async () => {
        summaryCalls += 1;
        return {action: summaryCalls, alert: 0, info: 0};
      },
    }),
    pollIntervalMs: 60_000,
    applyBadge: () => {},
  });

  const unsub = store.followRuns({
    subscribeSettled: (handler) => {
      listeners.add(handler);
      return () => { listeners.delete(handler); };
    },
  });

  // Before polling starts, settled runs do not trigger reads.
  for (const fn of listeners) fn();
  await Promise.resolve();
  assert.equal(summaryCalls, 0);

  store.startPolling();
  await Promise.resolve();
  assert.equal(summaryCalls, 1);

  for (const fn of listeners) fn();
  await Promise.resolve();
  assert.equal(summaryCalls, 2);

  store.stopPolling();
  unsub();
});

test('configurePush renews granted subscription on load and refreshes summary on push message', async () => {
  let putCalls = 0;
  let deleteCalls = 0;
  let summaryCalls = 0;
  const pushArrivedHandlers: Array<() => void> = [];
  let permission: NotificationPermission = 'granted';
  let subscribed = false;

  const store = new NoticeStore({
    api: {
      ...fakeApi({
        summary: async () => {
          summaryCalls += 1;
          return {action: 1, alert: 0, info: 0};
        },
      }),
      putPushSubscription: async () => {
        putCalls += 1;
        return {subscriptionId: 'sub-1'};
      },
      deletePushSubscription: async () => {
        deleteCalls += 1;
      },
    },
    applyBadge: () => {},
    pushDriver: {
      isSupported: () => true,
      permission: () => permission,
      requestPermission: async () => permission,
      getSubscription: async () =>
        subscribed
          ? {endpoint: 'https://fcm.googleapis.com/fcm/send/1', p256dh: 'p', auth: 'a'}
          : null,
      subscribe: async () => {
        subscribed = true;
        return {endpoint: 'https://fcm.googleapis.com/fcm/send/1', p256dh: 'p', auth: 'a'};
      },
      unsubscribe: async () => {
        const was = subscribed;
        subscribed = false;
        return was ? 'https://fcm.googleapis.com/fcm/send/1' : null;
      },
      onPushArrived: (handler) => {
        pushArrivedHandlers.push(handler);
        return () => { pushArrivedHandlers.length = 0; };
      },
    },
  });

  await store.configurePush(true, 'vapid-pub-key', 'en');
  assert.equal(store.pushOffered, true);
  assert.equal(store.pushSubscribed, true);
  assert.equal(putCalls, 1);

  for (const handler of pushArrivedHandlers) handler();
  await Promise.resolve();
  assert.equal(summaryCalls, 1);

  const off = await store.setPushEnabled(false, 'en');
  assert.equal(off.kind, 'ok');
  assert.equal(store.pushSubscribed, false);
  assert.equal(deleteCalls, 1);

  permission = 'denied';
  const denied = await store.setPushEnabled(true, 'en');
  assert.equal(denied.kind, 'denied');
  assert.equal(store.pushSubscribed, false);
});

test('configurePush re-subscribes with new VAPID key even when an existing subscription exists', async () => {
  const subscribedKeys: string[] = [];
  const putEndpoints: string[] = [];
  const store = new NoticeStore({
    api: {
      ...fakeApi(),
      putPushSubscription: async (payload) => {
        putEndpoints.push(payload.endpoint);
        return {subscriptionId: 'sub-2'};
      },
    },
    applyBadge: () => {},
    pushDriver: {
      isSupported: () => true,
      permission: () => 'granted',
      requestPermission: async () => 'granted',
      getSubscription: async () => ({
        endpoint: 'https://fcm.googleapis.com/fcm/send/old-sub',
        p256dh: 'old-p',
        auth: 'old-a',
      }),
      subscribe: async (vapidKey) => {
        subscribedKeys.push(vapidKey);
        return {
          endpoint: 'https://fcm.googleapis.com/fcm/send/new-sub',
          p256dh: 'new-p',
          auth: 'new-a',
        };
      },
      unsubscribe: async () => null,
      onPushArrived: () => () => {},
    },
  });

  await store.configurePush(true, 'rotated-vapid-key', 'en');
  assert.deepEqual(subscribedKeys, ['rotated-vapid-key']);
  assert.deepEqual(putEndpoints, ['https://fcm.googleapis.com/fcm/send/new-sub']);
  assert.equal(store.pushSubscribed, true);
});

test('setActiveConversation auto-reads conversation notices without spamming when empty or unchanged', async () => {
  const calls: Array<{kind: string; ref: string}> = [];
  let serverUnread: NoticeUnread = {action: 0, alert: 0, info: 0};
  const store = new NoticeStore({
    api: fakeApi({
      summary: async () => serverUnread,
      markTargetRead: async (kind, ref) => {
        calls.push({kind, ref});
        if (ref === 'conv-a') {
          serverUnread = {action: 1, alert: 0, info: 0};
        } else if (ref === 'conv-b') {
          serverUnread = {action: 0, alert: 0, info: 0};
        }
        return serverUnread;
      },
    }),
    applyBadge: () => {},
  });

  // Zero unread: switching conversations sends no markTargetRead requests.
  store.setActiveConversation('conv-x');
  store.setActiveConversation('conv-y');
  await Promise.resolve();
  assert.deepEqual(calls, []);

  // Unread notice arrives while viewing conv-y: auto-checked once, and switching to conv-a checks
  // conv-a once without repeating on idle polls.
  serverUnread = {action: 1, alert: 0, info: 0};
  await store.refreshSummary();
  await Promise.resolve();
  assert.deepEqual(calls, [{kind: 'conversation', ref: 'conv-y'}]);

  store.setActiveConversation('conv-a');
  await Promise.resolve();
  assert.deepEqual(calls, [
    {kind: 'conversation', ref: 'conv-y'},
    {kind: 'conversation', ref: 'conv-a'},
  ]);
  assert.equal(store.waitingCount, 1);

  await store.refreshSummary();
  await Promise.resolve();
  assert.equal(calls.length, 2);

  // Switching to conv-b clears its unread notice immediately and updates the badge count.
  store.setActiveConversation('conv-b');
  await Promise.resolve();
  assert.deepEqual(calls, [
    {kind: 'conversation', ref: 'conv-y'},
    {kind: 'conversation', ref: 'conv-a'},
    {kind: 'conversation', ref: 'conv-b'},
  ]);
  assert.equal(store.waitingCount, 0);
});

test('followRuns marks the active visible conversation read directly when a Run settles', async () => {
  const targetCalls: string[] = [];
  let summaryCalls = 0;
  const listeners = new Set<() => void>();
  const store = new NoticeStore({
    api: fakeApi({
      summary: async () => {
        summaryCalls += 1;
        return {action: 0, alert: 0, info: 0};
      },
      markTargetRead: async (_kind, ref) => {
        targetCalls.push(ref);
        return {action: 0, alert: 0, info: 0};
      },
    }),
    pollIntervalMs: 60_000,
    applyBadge: () => {},
  });

  const unsub = store.followRuns({
    subscribeSettled: (handler) => {
      listeners.add(handler);
      return () => { listeners.delete(handler); };
    },
  });

  store.startPolling();
  await Promise.resolve();
  assert.equal(summaryCalls, 1);

  store.setActiveConversation('conv-live');
  for (const fn of listeners) fn();
  await Promise.resolve();
  assert.deepEqual(targetCalls, ['conv-live']);
  assert.equal(summaryCalls, 1);

  store.stopPolling();
  unsub();
});

test('onTargetDeleted prunes cached open notices, clears dead resolved targets, and refreshes summary', async () => {
  let summaryCalls = 0;
  const openItems = [
    notice({noticeId: 'n-gone', target: {kind: 'conversation', ref: 'c-1'}}),
    notice({noticeId: 'n-keep', target: {kind: 'conversation', ref: 'c-2'}}),
    notice({noticeId: 'n-sched', target: {kind: 'schedule', ref: 's-1'}}),
  ];
  const resolvedItems = [
    notice({
      noticeId: 'n-res-gone',
      target: {kind: 'conversation', ref: 'c-1'},
      resolvedAt: new Date('2026-12-06T11:00:00Z'),
      read: true,
    }),
  ];
  const store = new NoticeStore({
    api: fakeApi({
      list: async (opts) => ({
        notices: opts?.state === 'resolved' ? resolvedItems : openItems,
        nextCursor: null,
      }),
      summary: async () => {
        summaryCalls += 1;
        return {action: 1, alert: 0, info: 0};
      },
    }),
    applyBadge: () => {},
  });

  await store.load('open', 'en');
  await store.load('resolved', 'en');

  store.onTargetDeleted('conversation', ['c-1']);
  await Promise.resolve();
  assert.deepEqual(store.notices('open').map((n) => n.noticeId), ['n-keep', 'n-sched']);
  assert.equal(store.notices('resolved')[0].target, null);
  assert.equal(summaryCalls, 1);

  store.onTargetDeleted('conversation');
  await Promise.resolve();
  assert.deepEqual(store.notices('open').map((n) => n.noticeId), ['n-sched']);
  assert.equal(summaryCalls, 2);
});

test('in-flight summary and read-target responses respect monotonic order and survive navigating away', async () => {
  let resolveSlowSummary!: (value: NoticeUnread) => void;
  let resolveTargetRead!: (value: NoticeUnread) => void;
  let targetCalls = 0;

  const store = new NoticeStore({
    api: fakeApi({
      summary: () => new Promise<NoticeUnread>((resolve) => { resolveSlowSummary = resolve; }),
      markTargetRead: () => {
        targetCalls += 1;
        return new Promise<NoticeUnread>((resolve) => { resolveTargetRead = resolve; });
      },
    }),
    applyBadge: () => {},
  });

  // Seed unread=1, then start a slow summary poll alongside switching to conv-a and immediately navigating away.
  const firstPoll = store.refreshSummary();
  resolveSlowSummary({action: 1, alert: 0, info: 0});
  await firstPoll;
  assert.equal(store.waitingCount, 1);

  const stalePoll = store.refreshSummary();
  store.setActiveConversation('conv-a');
  store.setActiveConversation(null);
  assert.equal(targetCalls, 1);

  // Target read finishes (clears badge), even though user navigated to New Chat; older poll arriving later cannot clobber it.
  resolveTargetRead({action: 0, alert: 0, info: 0});
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(store.waitingCount, 0);

  resolveSlowSummary({action: 1, alert: 0, info: 0});
  await stalePoll;
  assert.equal(store.waitingCount, 0);
});

test('followRuns refreshes summary rather than posting read-target when an unrelated conversation settles', async () => {
  const targetCalls: string[] = [];
  let summaryCalls = 0;
  const listeners = new Set<(run?: {conversationId?: string | null}) => void>();
  const store = new NoticeStore({
    api: fakeApi({
      summary: async () => {
        summaryCalls += 1;
        return {action: 0, alert: 0, info: 0};
      },
      markTargetRead: async (_kind, ref) => {
        targetCalls.push(ref);
        return {action: 0, alert: 0, info: 0};
      },
    }),
    pollIntervalMs: 60_000,
    applyBadge: () => {},
  });

  const unsub = store.followRuns({
    subscribeSettled: (handler) => {
      listeners.add(handler);
      return () => { listeners.delete(handler); };
    },
  });
  store.startPolling();
  await Promise.resolve();
  assert.equal(summaryCalls, 1);

  store.setActiveConversation('conv-active');
  for (const fn of listeners) fn({conversationId: 'conv-other'});
  await Promise.resolve();
  assert.deepEqual(targetCalls, []);
  assert.equal(summaryCalls, 2);

  for (const fn of listeners) fn({conversationId: 'conv-active'});
  await Promise.resolve();
  assert.deepEqual(targetCalls, ['conv-active']);

  store.stopPolling();
  unsub();
});
