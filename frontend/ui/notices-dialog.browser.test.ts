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
  expect(dialogEl.querySelector('[data-mark-all-read]')).to.equal(null);

  dialogEl.close();
});
