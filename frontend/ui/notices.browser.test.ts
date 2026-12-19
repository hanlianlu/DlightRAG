// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {expect} from '@esm-bundle/chai';
import {defineDesignSystemElements} from '../design-system/index.ts';
import {createAppHandles} from '../stores/app-handles.ts';
import {seriousViolations} from '../testing/axe.ts';
import {linkStyles, waitFor} from '../testing/dom.ts';
import './conversation-sidebar.ts';
import type {DlConversationSidebar} from './conversation-sidebar.ts';
import './notices-dialog.ts';
import './notices-section.ts';
import type {ScheduleIntentDetail} from './schedule-section.ts';
import type {SettingsRequestDetail} from './settings-summary.ts';

defineDesignSystemElements();

const originalFetch = window.fetch;

before(async () => {
  await linkStyles([new URL('../design-system/index.css', import.meta.url).href]);
});

afterEach(() => {
  window.fetch = originalFetch;
  document.body.replaceChildren();
  document.body.className = '';
  delete document.documentElement.dataset.colorMode;
});

interface WireNotice {
  notice_id: string;
  type: string;
  audience: 'owner' | 'deployment';
  severity: 'info' | 'action' | 'alert';
  title: string;
  body: string;
  target: {kind: 'conversation' | 'schedule' | 'settings'; ref: string} | null;
  resolution: 'producer' | 'reader';
  opened_seq: number;
  opened_at: string;
  last_raised_at: string;
  occurrences: number;
  resolved_at: string | null;
  read: boolean;
}

function wireNotice(overrides: Partial<WireNotice> = {}): WireNotice {
  return {
    notice_id: 'n-1',
    type: 'schedule.paused',
    audience: 'owner',
    severity: 'action',
    title: 'Schedule “Daily” was paused',
    body: 'It stopped after runs failed.',
    target: {kind: 'schedule', ref: 's-1'},
    resolution: 'producer',
    opened_seq: 10,
    opened_at: '2026-12-06T10:00:00Z',
    last_raised_at: '2026-12-06T10:00:00Z',
    occurrences: 1,
    resolved_at: null,
    read: false,
    ...overrides,
  };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {'Content-Type': 'application/json'},
  });
}

interface MockServer {
  open: WireNotice[];
  resolved: WireNotice[];
  calls: Array<{method: string; url: string; body: unknown}>;
}

function installMock(initialOpen: WireNotice[], initialResolved: WireNotice[] = []): MockServer {
  const state: MockServer = {
    open: initialOpen.map((n) => ({...n})),
    resolved: initialResolved.map((n) => ({...n})),
    calls: [],
  };
  const unreadSummary = () => {
    const counts = {action: 0, alert: 0, info: 0};
    for (const n of state.open) {
      if (!n.read) counts[n.severity] += 1;
    }
    return {unread: counts};
  };

  window.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    const method = (init?.method ?? 'GET').toUpperCase();
    const body = typeof init?.body === 'string' ? JSON.parse(init.body) : null;
    state.calls.push({method, url, body});

    if (url.startsWith('/web/api/notices/summary')) {
      return jsonResponse(unreadSummary());
    }
    if (url.startsWith('/web/api/notices/read') && method === 'POST') {
      const seq = Number((body as {up_to_opened_seq?: number} | null)?.up_to_opened_seq ?? 0);
      for (const n of state.open) {
        if (n.opened_seq <= seq) n.read = true;
      }
      return new Response(null, {status: 204});
    }
    const readMatch = url.match(/^\/web\/api\/notices\/([^/]+)\/read$/);
    if (readMatch && method === 'POST') {
      const id = decodeURIComponent(readMatch[1]!);
      for (const list of [state.open, state.resolved]) {
        const found = list.find((n) => n.notice_id === id);
        if (found) found.read = true;
      }
      return new Response(null, {status: 204});
    }
    const doneMatch = url.match(/^\/web\/api\/notices\/([^/]+)\/done$/);
    if (doneMatch && method === 'POST') {
      const id = decodeURIComponent(doneMatch[1]!);
      const idx = state.open.findIndex((n) => n.notice_id === id);
      if (idx === -1) return jsonResponse({detail: 'Not found'}, 404);
      const [item] = state.open.splice(idx, 1);
      state.resolved.unshift({...item!, resolved_at: '2026-12-06T12:00:00Z'});
      return new Response(null, {status: 204});
    }
    if (url.startsWith('/web/api/notices')) {
      const parsed = new URL(url, window.location.origin);
      const kind = parsed.searchParams.get('state') === 'resolved' ? 'resolved' : 'open';
      return jsonResponse({notices: kind === 'resolved' ? state.resolved : state.open, next_cursor: null});
    }
    if (url.startsWith('/web/api/schedules')) {
      return jsonResponse({schedules: [], default_max_tokens_per_day: 1_000_000});
    }
    if (url.startsWith('/web/api/conversations')) {
      return jsonResponse({conversations: [], next_cursor: null});
    }
    return jsonResponse({}, 200);
  }) as typeof fetch;

  return state;
}

async function mountSidebar(): Promise<{sidebar: DlConversationSidebar; handles: ReturnType<typeof createAppHandles>}> {
  const handles = createAppHandles();
  const sidebar = document.createElement('dl-conversation-sidebar') as DlConversationSidebar;
  sidebar.handles = handles;
  sidebar.enabled = true;
  document.body.append(sidebar);
  await sidebar.updateComplete;
  return {sidebar, handles};
}

it('shows the Notices row above Scheduled with the waiting count pill and accessible name', async () => {
  installMock([
    wireNotice({notice_id: 'n-1', severity: 'action', opened_seq: 1}),
    wireNotice({notice_id: 'n-2', severity: 'alert', opened_seq: 2}),
    wireNotice({notice_id: 'n-3', severity: 'action', opened_seq: 3}),
    wireNotice({notice_id: 'n-info', severity: 'info', opened_seq: 4}),
  ]);
  const {sidebar} = await mountSidebar();
  const btn = sidebar.querySelector<HTMLButtonElement>('dl-notices-section #notices-btn')!;
  await waitFor(() => btn.querySelector('[data-count]')?.textContent === '3');

  // Notices sits directly above Scheduled.
  const sections = [...sidebar.querySelectorAll('dl-notices-section, dl-schedule-section')];
  expect(sections.map((el) => el.tagName.toLowerCase())).to.deep.equal([
    'dl-notices-section',
    'dl-schedule-section',
  ]);

  expect(btn.getAttribute('aria-label')).to.equal('Notices, 3 waiting');
  const pill = btn.querySelector<HTMLElement>('[data-count]')!;
  expect(pill.classList.contains('dl-nav-item-status--count')).to.equal(true);
  expect(pill.dataset.tone).to.equal('alert');
  expect(pill.getAttribute('aria-hidden')).to.equal('true');
});

it('switches between Open and Resolved tabs, marks Done on reader notices, and marks all read', async () => {
  const server = installMock(
    [
      wireNotice({
        notice_id: 'n-reader',
        type: 'schedule.fire_failed',
        severity: 'action',
        resolution: 'reader',
        title: 'Run failed once',
        opened_seq: 20,
      }),
      wireNotice({
        notice_id: 'n-prod',
        type: 'schedule.paused',
        severity: 'alert',
        resolution: 'producer',
        title: 'Schedule paused',
        opened_seq: 15,
      }),
    ],
    [
      wireNotice({
        notice_id: 'n-old',
        title: 'Previously resolved',
        resolved_at: '2026-12-05T10:00:00Z',
        read: true,
        opened_seq: 5,
      }),
    ],
  );
  const {sidebar} = await mountSidebar();
  const btn = sidebar.querySelector<HTMLButtonElement>('dl-notices-section #notices-btn')!;
  await waitFor(() => btn.querySelector('[data-count]')?.textContent === '2');

  btn.click();
  await waitFor(() => sidebar.querySelector<HTMLDialogElement>('#notices-dialog')?.open === true);
  const dialog = sidebar.querySelector<HTMLDialogElement>('#notices-dialog')!;
  await waitFor(() => dialog.querySelectorAll('[data-notice-id]').length === 2);

  // Only the reader-resolved row has a Done button.
  expect(dialog.querySelector('[data-notice-id="n-reader"] [data-done]') !== null).to.equal(true);
  expect(dialog.querySelector('[data-notice-id="n-prod"] [data-done]') === null).to.equal(true);

  // Mark all read sends up_to_opened_seq = 20 and clears unread state.
  dialog.querySelector<HTMLButtonElement>('[data-mark-all-read]')!.click();
  await waitFor(() =>
    server.calls.some((c) => c.method === 'POST' && c.url === '/web/api/notices/read'),
  );
  const readCall = server.calls.find((c) => c.method === 'POST' && c.url === '/web/api/notices/read')!;
  expect(readCall.body).to.deep.equal({up_to_opened_seq: 20});
  await waitFor(() => dialog.querySelector('[data-notice-id="n-prod"]')?.getAttribute('data-unread') === 'false');

  // Done removes the reader notice from Open.
  dialog.querySelector<HTMLButtonElement>('[data-notice-id="n-reader"] [data-done]')!.click();
  await waitFor(() => dialog.querySelectorAll('[data-notice-id]').length === 1);

  // Switch to Resolved tab and verify both resolved notices appear.
  dialog.querySelector<HTMLButtonElement>('#notices-tab-resolved')!.click();
  await waitFor(() => dialog.querySelectorAll('[data-notice-id]').length === 2);
  expect(dialog.querySelector('[data-notice-id="n-reader"]') !== null).to.equal(true);
  expect(dialog.querySelector('[data-notice-id="n-old"]') !== null).to.equal(true);
});

it('hands off conversation, schedule, and settings targets and marks the notice read', async () => {
  const server = installMock([
    wireNotice({
      notice_id: 'n-conv',
      title: 'Goal blocked',
      target: {kind: 'conversation', ref: 'conv-42'},
      opened_seq: 30,
    }),
    wireNotice({
      notice_id: 'n-sched',
      title: 'Schedule paused',
      target: {kind: 'schedule', ref: 'sched-7'},
      opened_seq: 20,
    }),
    wireNotice({
      notice_id: 'n-settings',
      title: 'Models unavailable',
      severity: 'alert',
      target: {kind: 'settings', ref: 'models'},
      opened_seq: 10,
    }),
  ]);
  const {sidebar} = await mountSidebar();
  const dialogHost = sidebar.querySelector('dl-notices-dialog')!;

  const convEvents: string[] = [];
  const schedEvents: ScheduleIntentDetail[] = [];
  const settingsEvents: Array<SettingsRequestDetail | undefined> = [];
  dialogHost.addEventListener('dl-conversation-select', (e) => {
    convEvents.push((e as CustomEvent<{conversationId: string}>).detail.conversationId);
  });
  dialogHost.addEventListener('dl-schedule-intent', (e) => {
    schedEvents.push((e as CustomEvent<ScheduleIntentDetail>).detail);
  });
  sidebar.addEventListener('dl-settings-request', (e) => {
    settingsEvents.push((e as CustomEvent<SettingsRequestDetail | undefined>).detail);
  });

  // 1. Conversation target
  void sidebar.openNotices();
  await waitFor(() => sidebar.querySelector<HTMLDialogElement>('#notices-dialog')?.open === true);
  await waitFor(() => sidebar.querySelector('[data-notice-id="n-conv"] [data-target-kind="conversation"]') !== null);
  sidebar.querySelector<HTMLButtonElement>('[data-notice-id="n-conv"] [data-target-kind="conversation"]')!.click();
  await waitFor(() => convEvents.length === 1);
  expect(convEvents).to.deep.equal(['conv-42']);
  expect(server.calls.some((c) => c.url === '/web/api/notices/n-conv/read')).to.equal(true);
  await waitFor(() => sidebar.querySelector('#notices-dialog') === null);

  // 2. Schedule target
  void sidebar.openNotices();
  await waitFor(() => sidebar.querySelector<HTMLDialogElement>('#notices-dialog')?.open === true);
  sidebar.querySelector<HTMLButtonElement>('[data-notice-id="n-sched"] [data-target-kind="schedule"]')!.click();
  await waitFor(() => schedEvents.length === 1);
  expect(schedEvents[0]!.intent).to.equal('open');
  expect(schedEvents[0]!.scheduleId).to.equal('sched-7');
  await waitFor(() => sidebar.querySelector('#notices-dialog') === null);

  // 3. Settings target
  void sidebar.openNotices();
  await waitFor(() => sidebar.querySelector<HTMLDialogElement>('#notices-dialog')?.open === true);
  sidebar.querySelector<HTMLButtonElement>('[data-notice-id="n-settings"] [data-target-kind="settings"]')!.click();
  await waitFor(() => settingsEvents.length === 1);
  expect(settingsEvents[0]).to.deep.equal({page: 'models'});
});

it('deep-links to a specific Notice by focusing it and marking it read', async () => {
  const server = installMock([
    wireNotice({notice_id: 'n-1', title: 'First', opened_seq: 10}),
    wireNotice({notice_id: 'n-2', title: 'Target notice', opened_seq: 20}),
  ]);
  const {sidebar} = await mountSidebar();
  void sidebar.openNotices('n-2');

  await waitFor(() => sidebar.querySelector<HTMLDialogElement>('#notices-dialog')?.open === true);
  await waitFor(() =>
    sidebar.querySelector('[data-notice-id="n-2"]')?.getAttribute('data-focused') === 'true',
  );
  expect(document.activeElement === sidebar.querySelector('[data-notice-id="n-2"]')).to.equal(true);
  await waitFor(() => server.calls.some((c) => c.url === '/web/api/notices/n-2/read'));
});

for (const theme of ['dark', 'light'] as const) {
  it(`passes axe in ${theme} theme for the Notices row count pill and open Notices dialog`, async () => {
    if (theme === 'light') document.documentElement.dataset.colorMode = 'light';
    else delete document.documentElement.dataset.colorMode;

    installMock([
      wireNotice({
        notice_id: 'n-alert',
        severity: 'alert',
        resolution: 'producer',
        title: 'Models unavailable',
        body: 'Model bindings cannot serve.',
        target: {kind: 'settings', ref: 'models'},
        opened_seq: 2,
      }),
      wireNotice({
        notice_id: 'n-action',
        severity: 'action',
        resolution: 'reader',
        title: 'One-shot schedule failed',
        body: 'The scheduled run timed out.',
        target: {kind: 'schedule', ref: 's-1'},
        opened_seq: 1,
      }),
    ]);

    const {sidebar} = await mountSidebar();
    const btn = sidebar.querySelector<HTMLButtonElement>('dl-notices-section #notices-btn')!;
    await waitFor(() => btn.querySelector('[data-count]')?.textContent === '2');
    expect(await seriousViolations(sidebar)).to.deep.equal([]);

    btn.click();
    await waitFor(() => sidebar.querySelector<HTMLDialogElement>('#notices-dialog')?.open === true);
    const dialog = sidebar.querySelector<HTMLDialogElement>('#notices-dialog')!;
    await waitFor(() => dialog.querySelectorAll('[data-notice-id]').length === 2);
    expect(await seriousViolations(dialog)).to.deep.equal([]);
  });
}

it('shows the Push to this device switch when push is offered and toggles subscription', async () => {
  installMock([wireNotice({notice_id: 'n-1', title: 'Action', opened_seq: 1})]);
  let putCalls = 0;
  let deleteCalls = 0;
  let subscribed = false;

  const {NoticeStore} = await import('../stores/notice-store.ts');
  const notices = new NoticeStore({
    api: {
      putPushSubscription: async () => {
        putCalls += 1;
        return {subscriptionId: 'sub-1'};
      },
      deletePushSubscription: async () => {
        deleteCalls += 1;
      },
    },
    pushDriver: {
      isSupported: () => true,
      permission: () => 'granted',
      requestPermission: async () => 'granted',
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
      onPushArrived: () => () => {},
    },
  });
  await notices.configurePush(true, 'vapid-pub-key', 'en');
  expect(putCalls).to.equal(1);

  const handles = {...createAppHandles(), notices};
  const dialogEl = document.createElement('dl-notices-dialog');
  dialogEl.handles = handles;
  document.body.append(dialogEl);

  void dialogEl.open(null);
  await waitFor(() => dialogEl.querySelector<HTMLDialogElement>('#notices-dialog')?.open === true);
  const sw = dialogEl.querySelector<HTMLButtonElement>('[data-push-switch]')!;
  expect(sw !== null).to.equal(true);
  expect(sw.getAttribute('aria-checked')).to.equal('true');

  sw.click();
  await waitFor(() => sw.getAttribute('aria-checked') === 'false');
  expect(deleteCalls).to.equal(1);

  sw.click();
  await waitFor(() => sw.getAttribute('aria-checked') === 'true');
  expect(putCalls).to.equal(2);
  dialogEl.close();
  dialogEl.remove();
});

it('shows semantic tags, unread dots, per-row Mark read, and a severity filter when multiple severities are open', async () => {
  const server = installMock([
    wireNotice({notice_id: 'n-alert', severity: 'alert', title: 'Models unavailable', opened_seq: 30}),
    wireNotice({notice_id: 'n-action', severity: 'action', title: 'Schedule paused', opened_seq: 20}),
    wireNotice({notice_id: 'n-info', severity: 'info', title: 'Background sync done', opened_seq: 10}),
  ]);
  const {sidebar} = await mountSidebar();
  void sidebar.openNotices();
  await waitFor(() => sidebar.querySelector<HTMLDialogElement>('#notices-dialog')?.open === true);
  const dialog = sidebar.querySelector<HTMLDialogElement>('#notices-dialog')!;
  await waitFor(() => dialog.querySelectorAll('[data-notice-id]').length === 3);

  // Semantic tones on .dl-tag and .dl-unread-dot without misusing .dl-nav-item--list.
  const alertRow = dialog.querySelector<HTMLElement>('[data-notice-id="n-alert"]')!;
  const actionRow = dialog.querySelector<HTMLElement>('[data-notice-id="n-action"]')!;
  const infoRow = dialog.querySelector<HTMLElement>('[data-notice-id="n-info"]')!;
  expect(alertRow.classList.contains('dl-nav-item--list')).to.equal(false);
  expect(alertRow.querySelector('.dl-tag')?.getAttribute('data-tone')).to.equal('alert');
  expect(actionRow.querySelector('.dl-tag')?.getAttribute('data-tone')).to.equal('action');
  expect(infoRow.querySelector('.dl-tag')?.hasAttribute('data-tone')).to.equal(false);
  expect(alertRow.querySelector('.dl-unread-dot')?.getAttribute('data-tone')).to.equal('alert');
  expect(actionRow.querySelector('.dl-unread-dot')?.hasAttribute('data-tone')).to.equal(false);

  // Quick severity filter narrows to Alerts and back to All.
  const filter = dialog.querySelector<HTMLElement>('[data-severity-filter]')!;
  expect(filter !== null).to.equal(true);
  filter.querySelector<HTMLInputElement>('input[value="alert"]')!.click();
  await waitFor(() => dialog.querySelectorAll('[data-notice-id]').length === 1);
  expect(dialog.querySelector('[data-notice-id="n-alert"]') !== null).to.equal(true);

  filter.querySelector<HTMLInputElement>('input[value="all"]')!.click();
  await waitFor(() => dialog.querySelectorAll('[data-notice-id]').length === 3);

  // Explicit per-row Mark read clears unread state and removes the unread dot + Mark read button.
  actionRow.querySelector<HTMLButtonElement>('[data-mark-read]')!.click();
  await waitFor(() => server.calls.some((c) => c.url === '/web/api/notices/n-action/read'));
  await waitFor(() => dialog.querySelector('[data-notice-id="n-action"]')?.getAttribute('data-unread') === 'false');
  expect(dialog.querySelector('[data-notice-id="n-action"] .dl-unread-dot') === null).to.equal(true);
  expect(dialog.querySelector('[data-notice-id="n-action"] [data-mark-read]') === null).to.equal(true);
});
