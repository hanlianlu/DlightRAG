// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {expect} from '@esm-bundle/chai';
import {defineDesignSystemElements} from '../design-system/index.ts';
import {createAppHandles} from '../stores/app-handles.ts';
import {waitFor} from '../testing/dom.ts';
import type {DlNoticesDialog} from './notices-dialog.ts';
import './notices-dialog.ts';

defineDesignSystemElements();

const originalFetch = window.fetch;

afterEach(() => {
  window.fetch = originalFetch;
  document.body.replaceChildren();
  document.body.className = '';
});

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {'Content-Type': 'application/json'},
  });
}

function openNotice(id: string, openedSeq: number, read: boolean, severity: 'info' | 'action' | 'alert' = 'action') {
  return {
    notice_id: id,
    type: 'schedule.paused',
    audience: 'owner',
    severity,
    title: `Notice ${id}`,
    body: 'Details.',
    target: null,
    resolution: 'producer',
    opened_seq: openedSeq,
    opened_at: '2026-12-06T10:00:00Z',
    last_raised_at: '2026-12-06T10:00:00Z',
    occurrences: 1,
    resolved_at: null,
    read,
  };
}

for (const unreadCounts of [
  {label: 'waiting action/alert', unread: {action: 1, alert: 0, info: 0}},
  {label: 'unread info', unread: {action: 0, alert: 0, info: 2}},
]) {
  it(`shows Mark all read when unread open notices (${unreadCounts.label}) exist beyond the first loaded page`, async () => {
    let summary = {...unreadCounts.unread};
    const readCalls: unknown[] = [];

    window.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
      const method = (init?.method ?? 'GET').toUpperCase();
      if (url.startsWith('/web/api/notices/summary')) {
        return jsonResponse({unread: summary});
      }
      if (url.startsWith('/web/api/notices/read') && method === 'POST') {
        readCalls.push(JSON.parse(String(init?.body)));
        summary = {action: 0, alert: 0, info: 0};
        return new Response(null, {status: 204});
      }
      if (url.startsWith('/web/api/notices')) {
        // First page contains only already-read notices; older unread notices live on page 2.
        return jsonResponse({
          notices: [openNotice('n-page1', 42, true)],
          next_cursor: 'page-2',
        });
      }
      return jsonResponse({}, 200);
    }) as typeof fetch;

    const dialogEl = document.createElement('dl-notices-dialog') as DlNoticesDialog;
    dialogEl.handles = createAppHandles();
    document.body.append(dialogEl);

    void dialogEl.open(null);
    await waitFor(() => dialogEl.querySelector<HTMLDialogElement>('#notices-dialog')?.open === true);
    await waitFor(() => dialogEl.querySelector('[data-notice-id="n-page1"]') !== null);
    await waitFor(() => dialogEl.querySelector('[data-mark-all-read]') !== null);

    dialogEl.querySelector<HTMLButtonElement>('[data-mark-all-read]')!.click();
    await waitFor(() => readCalls.length === 1);
    expect(readCalls[0]).to.deep.equal({up_to_opened_seq: 42});
    await waitFor(() => dialogEl.querySelector('[data-mark-all-read]') === null);

    dialogEl.close();
  });
}

it('hides Mark all read when all loaded open notices are read and summary reports zero unread', async () => {
  window.fetch = (async (input: RequestInfo | URL) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    if (url.startsWith('/web/api/notices/summary')) {
      return jsonResponse({unread: {action: 0, alert: 0, info: 0}});
    }
    if (url.startsWith('/web/api/notices')) {
      return jsonResponse({
        notices: [openNotice('n-read', 10, true)],
        next_cursor: null,
      });
    }
    return jsonResponse({}, 200);
  }) as typeof fetch;

  const dialogEl = document.createElement('dl-notices-dialog') as DlNoticesDialog;
  dialogEl.handles = createAppHandles();
  document.body.append(dialogEl);

  void dialogEl.open(null);
  await waitFor(() => dialogEl.querySelector<HTMLDialogElement>('#notices-dialog')?.open === true);
  await waitFor(() => dialogEl.querySelector('[data-notice-id="n-read"]') !== null);
  expect(dialogEl.querySelector('[data-mark-all-read]') === null).to.equal(true);

  dialogEl.close();
});

it('shows the line a run wrote as the characters it is: no Markdown, no markup, no link', async () => {
  const line = 'See [this](https://evil.example/login) or https://evil.example/x **now** <b>bold</b> <img src=x onerror=alert(1)>';
  window.fetch = (async (input: RequestInfo | URL) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    if (url.startsWith('/web/api/notices/summary')) {
      return jsonResponse({unread: {action: 1, alert: 0, info: 0}});
    }
    if (url.startsWith('/web/api/notices')) {
      return jsonResponse({
        notices: [{
          ...openNotice('n-run', 7, false),
          type: 'schedule.flagged',
          title: '“Watch” has something for you',
          body: `The run says: “${line}”`,
          target: {kind: 'conversation', ref: 'conversation-1'},
          resolution: 'reader',
        }],
        next_cursor: null,
      });
    }
    return jsonResponse({}, 200);
  }) as typeof fetch;

  const dialogEl = document.createElement('dl-notices-dialog') as DlNoticesDialog;
  dialogEl.handles = createAppHandles();
  document.body.append(dialogEl);
  void dialogEl.open(null);
  await waitFor(() => dialogEl.querySelector('[data-notice-id="n-run"]') !== null);

  const row = dialogEl.querySelector<HTMLElement>('[data-notice-id="n-run"]')!;
  const body = row.querySelector<HTMLElement>('[data-body]')!;
  // The text is exactly what the run wrote, between the type's words.
  expect(body.textContent).to.equal(`The run says: “${line}”`);
  // Nothing in it became an element: no link, no image, no bold, no tag.
  expect(body.children.length).to.equal(0);
  expect(row.querySelector('[data-body] a, [data-body] img, [data-body] b, [data-body] strong') === null).to.equal(true);
  // The only way out of the row is its own place to act, which is inside the application.
  const actions = [...row.querySelectorAll<HTMLElement>('button, a')];
  expect(actions.every((action) => action.tagName === 'BUTTON')).to.equal(true);

  dialogEl.close();
});

it('closes when clicking the backdrop scrim outside the frame, but not when clicking inside', async () => {
  window.fetch = (async (input: RequestInfo | URL) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    if (url.startsWith('/web/api/notices/summary')) {
      return jsonResponse({unread: {action: 0, alert: 0, info: 0}});
    }
    return jsonResponse({notices: [], next_cursor: null});
  }) as typeof fetch;

  const dialogEl = document.createElement('dl-notices-dialog') as DlNoticesDialog;
  dialogEl.handles = createAppHandles();
  document.body.append(dialogEl);

  const opened = dialogEl.open(null);
  await waitFor(() => dialogEl.querySelector<HTMLDialogElement>('#notices-dialog')?.open === true);
  const dialog = dialogEl.querySelector<HTMLDialogElement>('#notices-dialog')!;
  const title = dialog.querySelector<HTMLElement>('#notices-dialog-title')!;

  title.click();
  expect(dialog.open).to.equal(true);

  dialog.click();
  await opened;
  expect(dialog.open).to.equal(false);
});

it('shows error toasts inside the open dialog top layer and carries them over to the shell on close', async () => {
  window.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    const method = (init?.method ?? 'GET').toUpperCase();
    if (url.startsWith('/web/api/notices/summary')) {
      return jsonResponse({unread: {action: 1, alert: 0, info: 0}});
    }
    if (url.startsWith('/web/api/notices/read') && method === 'POST') {
      return jsonResponse({detail: 'Notice service temporarily unavailable'}, 503);
    }
    return jsonResponse({
      notices: [openNotice('n-err', 9, false)],
      next_cursor: null,
    });
  }) as typeof fetch;

  const shellToasts: Array<{tone?: string; message: string}> = [];
  const host = document.createElement('div');
  host.addEventListener('dl-toast-request', (event) => {
    shellToasts.push((event as CustomEvent<{tone?: string; message: string}>).detail);
  });
  const dialogEl = document.createElement('dl-notices-dialog') as DlNoticesDialog;
  dialogEl.handles = createAppHandles();
  host.append(dialogEl);
  document.body.append(host);

  const opened = dialogEl.open(null);
  await waitFor(() => dialogEl.querySelector('[data-mark-all-read]') !== null);
  const dialog = dialogEl.querySelector<HTMLDialogElement>('#notices-dialog')!;

  dialogEl.querySelector<HTMLButtonElement>('[data-mark-all-read]')!.click();
  const errorRegion = dialog.querySelector<HTMLElement>('dl-toast-region[tone="error"]')!;
  await waitFor(() => errorRegion.classList.contains('visible'));
  expect(errorRegion.textContent).to.contain('Notice service temporarily unavailable');
  expect(shellToasts.length, 'toast stays inside the open modal top layer').to.equal(0);

  dialogEl.close();
  await opened;
  expect(shellToasts.length, 'unread error toast carries over to the shell when closed').to.equal(1);
  expect(shellToasts[0]?.tone).to.equal('error');
  expect(shellToasts[0]?.message).to.contain('Notice service temporarily unavailable');
});
