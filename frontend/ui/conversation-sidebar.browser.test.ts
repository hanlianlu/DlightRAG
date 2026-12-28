// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {expect} from '@esm-bundle/chai';
import type {ConversationSummary} from '../api/conversations.ts';
import {defineDesignSystemElements} from '../design-system/index.ts';
import {conversationRoute, newChatRoute} from '../lib/router.ts';
import {createAppHandles, productionHandles} from '../stores/app-handles.ts';
import {followConversationView, type FollowedChat, stopFollowingConversationViews} from '../testing/conversation-view.ts';
import {waitFor} from '../testing/dom.ts';
import type {ChatView} from './chat-message-list.ts';
import type {DlConversationSidebar} from './conversation-sidebar.ts';
import './conversation-sidebar.ts';
import {webRouter} from './router.ts';
import type {ToastRequestDetail} from './toast.ts';

defineDesignSystemElements();

const originalFetch = window.fetch;
const originalMatchMedia = window.matchMedia;

function desktopMedia(): (query: string) => MediaQueryList {
  return (query) => ({
    matches: query === '(min-width: 1200px)',
    media: query,
    onchange: null,
    addListener() {},
    removeListener() {},
    addEventListener() {},
    removeEventListener() {},
    dispatchEvent: () => true,
  });
}

function makeSummary(id: string, title: string, updatedAt: string): ConversationSummary {
  return {
    conversationId: id,
    title,
    createdAt: '2026-01-01T00:00:00Z',
    updatedAt,
    forkedFromConversationId: null,
    forkedFromTitle: null,
    schedule: null,
    goalPhase: null,
    goalObjective: null,
  };
}

function conversationPage(items: ConversationSummary[], nextCursor: string | null = null): Response {
  return Response.json({
    items: items.map((item) => ({
      conversation_id: item.conversationId,
      title: item.title,
      created_at: item.createdAt,
      updated_at: item.updatedAt,
      forked_from_conversation_id: item.forkedFromConversationId,
      forked_from_title: item.forkedFromTitle,
    })),
    next_cursor: nextCursor,
  });
}

type StubChat = {-readonly [K in keyof FollowedChat]: FollowedChat[K]} & {detached: number; cleared: number};

function chatStub(init: Partial<StubChat> = {}): StubChat {
  const chat: StubChat = {
    view: {kind: 'new'} as ChatView,
    hasDraft: false,
    hasStagedAttachments: false,
    hasUnresolvedSubmission: false,
    submissionPending: false,
    detached: 0,
    cleared: 0,
    detachRun: () => { chat.detached += 1; },
    clearDraft: () => { chat.cleared += 1; },
    ...init,
  };
  return chat;
}

function quietSidebarFallback(url: URL): Response {
  if (url.pathname === '/web/api/notices/summary') {
    return Response.json({alert: 0, action: 0, info: 0});
  }
  if (url.pathname === '/web/api/schedules') {
    return Response.json({schedules: [], default_max_tokens_per_day: 1_000_000});
  }
  return Response.json({detail: 'not found'}, {status: 404});
}

function resetStores(): void {
  const handles = productionHandles();
  handles.conversations.dispose();
  handles.conversations.openNew();
  handles.schedules.forget();
  handles.notices.forget();
}

beforeEach(() => {
  window.matchMedia = desktopMedia();
  document.body.replaceChildren();
  window.localStorage.removeItem('dlightrag.conversation_sidebar_collapsed');
  resetStores();
  window.fetch = async (input) => quietSidebarFallback(new URL(String(input), window.location.origin));
});

afterEach(async () => {
  stopFollowingConversationViews();
  document.body.replaceChildren();
  resetStores();
  window.fetch = originalFetch;
  window.matchMedia = originalMatchMedia;
  window.localStorage.removeItem('dlightrag.conversation_sidebar_collapsed');
  await webRouter.navigate(newChatRoute(), {replace: true, notify: false, bypassGuard: true});
});

it('shows Select only when more than one conversation exists and exits select mode on Cancel or Escape', async () => {
  const handles = createAppHandles();
  handles.conversations.upsertSummary(makeSummary('c-1', 'Only chat', '2026-01-02T00:00:00Z'));

  const sidebar = document.createElement('dl-conversation-sidebar') as DlConversationSidebar;
  sidebar.handles = handles;
  sidebar.enabled = true;
  document.body.appendChild(sidebar);
  await sidebar.updateComplete;

  expect(sidebar.querySelector('[data-select-conversations]') === null).to.equal(true);

  handles.conversations.upsertSummary(makeSummary('c-2', 'Second chat', '2026-01-01T00:00:00Z'));
  await sidebar.updateComplete;

  const selectButton = sidebar.querySelector<HTMLButtonElement>('[data-select-conversations]')!;
  expect(selectButton.textContent?.trim()).to.equal('Select');
  selectButton.click();
  await sidebar.updateComplete;

  expect(sidebar.querySelector('.dl-bulk-bar') !== null).to.equal(true);
  expect(sidebar.querySelector('[data-select-conversations]') === null).to.equal(true);
  expect(sidebar.querySelector<HTMLButtonElement>('[data-delete-selected-conversations]')?.disabled).to.equal(true);
  expect(sidebar.querySelector('[data-selected-conversation-count]')?.textContent?.trim()).to.equal('0 selected');

  sidebar.querySelector<HTMLButtonElement>('[data-cancel-select-conversations]')!.click();
  await sidebar.updateComplete;
  expect(sidebar.querySelector('.dl-bulk-bar') === null).to.equal(true);
  expect(sidebar.querySelector('[data-select-conversations]') !== null).to.equal(true);

  sidebar.querySelector<HTMLButtonElement>('[data-select-conversations]')!.click();
  await sidebar.updateComplete;
  document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}));
  await sidebar.updateComplete;
  expect(sidebar.querySelector('.dl-bulk-bar') === null).to.equal(true);
});

it('confirms once with draft notice, deletes selected conversations including active, navigates to fallback, and toasts', async () => {
  const c1 = makeSummary('c-1', 'First chat', '2026-01-03T00:00:00Z');
  const c2 = makeSummary('c-2', 'Second chat', '2026-01-02T00:00:00Z');
  const c3 = makeSummary('c-3', 'Survivor chat', '2026-01-01T00:00:00Z');
  const deletedIds: string[] = [];
  let batchRequestCount = 0;
  const toasts: ToastRequestDetail[] = [];

  window.fetch = async (input, init) => {
    const url = new URL(String(input), window.location.origin);
    if (url.pathname === '/web/api/conversations') {
      return conversationPage([c1, c2, c3]);
    }
    const historyMatch = /^\/web\/api\/conversations\/([^/]+)\/history$/.exec(url.pathname);
    if (historyMatch) {
      const target = [c1, c2, c3].find((item) => item.conversationId === historyMatch[1])!;
      return Response.json({
        conversation: {
          conversation_id: target.conversationId,
          title: target.title,
          created_at: target.createdAt,
          updated_at: target.updatedAt,
        },
        turns: [],
        commands: [],
        messages: [],
        independent: false,
        next_cursor: null,
      });
    }
    if (url.pathname === '/web/api/conversations/batch-delete' && init?.method === 'POST') {
      batchRequestCount += 1;
      const body = JSON.parse(String(init.body)) as {conversation_ids: string[]};
      deletedIds.push(...body.conversation_ids);
      return Response.json({deleted_count: body.conversation_ids.length});
    }
    return quietSidebarFallback(url);
  };

  const chat = chatStub({hasDraft: true});
  const sidebar = document.createElement('dl-conversation-sidebar') as DlConversationSidebar;
  const routes = followConversationView(chat);
  sidebar.routes = routes;
  sidebar.enabled = true;
  sidebar.addEventListener('dl-toast-request', (event) => {
    toasts.push((event as CustomEvent<ToastRequestDetail>).detail);
  });
  document.body.appendChild(sidebar);
  routes.start();
  await waitFor(() => sidebar.querySelectorAll('[role="listitem"]').length === 3);

  // Open c-1 so it is the active conversation with an unsaved draft.
  await webRouter.navigate(conversationRoute('c-1'), {bypassGuard: true});
  await waitFor(() => chat.view.kind === 'ready' && chat.view.conversationId === 'c-1');

  sidebar.querySelector<HTMLButtonElement>('[data-select-conversations]')!.click();
  await sidebar.updateComplete;

  const boxes = [...sidebar.querySelectorAll<HTMLInputElement>('input[type="checkbox"].dl-checkbox')];
  expect(boxes.length).to.equal(3);
  boxes[0]!.click(); // c-1 (active)
  boxes[1]!.click(); // c-2
  await sidebar.updateComplete;
  expect(sidebar.querySelector('[data-selected-conversation-count]')?.textContent?.trim()).to.equal('2 selected');

  sidebar.querySelector<HTMLButtonElement>('[data-delete-selected-conversations]')!.click();
  await waitFor(() => Boolean(sidebar.querySelector<HTMLDialogElement>('#delete-selected-conversations-dialog')?.open));
  const dialog = sidebar.querySelector<HTMLDialogElement>('#delete-selected-conversations-dialog')!;
  expect(dialog.querySelector('#delete-selected-conversations-title')?.textContent?.trim()).to.equal(
    'Delete 2 conversations?',
  );
  expect(dialog.querySelector<HTMLElement>('#delete-selected-conversations-draft-warning')?.hidden).to.equal(false);

  dialog.close('delete');
  await waitFor(() => deletedIds.length === 2 && webRouter.current.kind === 'conversation' && webRouter.current.conversationId === 'c-3');
  // The flow ends with leaving selection and the toast, a step after the navigation that the router reports.
  await waitFor(() => toasts.at(-1)?.message === 'Deleted 2 conversations.');
  await sidebar.updateComplete;

  expect(batchRequestCount).to.equal(1);
  expect(deletedIds).to.deep.equal(['c-1', 'c-2']);
  expect(chat.cleared).to.equal(1);
  expect(sidebar.querySelector('.dl-bulk-bar') === null).to.equal(true);
  expect(toasts.at(-1)?.message).to.equal('Deleted 2 conversations.');
});

it('selects all, deletes all selected conversations, and navigates to new chat when none survive', async () => {
  const c1 = makeSummary('c-1', 'Alpha', '2026-01-02T00:00:00Z');
  const c2 = makeSummary('c-2', 'Beta', '2026-01-01T00:00:00Z');
  const deletedIds: string[] = [];

  window.fetch = async (input, init) => {
    const url = new URL(String(input), window.location.origin);
    if (url.pathname === '/web/api/conversations') return conversationPage([c1, c2]);
    const historyMatch = /^\/web\/api\/conversations\/([^/]+)\/history$/.exec(url.pathname);
    if (historyMatch) {
      const target = [c1, c2].find((item) => item.conversationId === historyMatch[1])!;
      return Response.json({
        conversation: {
          conversation_id: target.conversationId,
          title: target.title,
          created_at: target.createdAt,
          updated_at: target.updatedAt,
        },
        turns: [],
        commands: [],
        messages: [],
        independent: false,
        next_cursor: null,
      });
    }
    if (url.pathname === '/web/api/conversations/batch-delete' && init?.method === 'POST') {
      const body = JSON.parse(String(init.body)) as {conversation_ids: string[]};
      deletedIds.push(...body.conversation_ids);
      return Response.json({deleted_count: body.conversation_ids.length});
    }
    return quietSidebarFallback(url);
  };

  const chat = chatStub();
  const sidebar = document.createElement('dl-conversation-sidebar') as DlConversationSidebar;
  const routes = followConversationView(chat);
  sidebar.routes = routes;
  sidebar.enabled = true;
  document.body.appendChild(sidebar);
  routes.start();
  await waitFor(() => sidebar.querySelectorAll('[role="listitem"]').length === 2);

  await webRouter.navigate(conversationRoute('c-1'), {bypassGuard: true});
  await waitFor(() => chat.view.kind === 'ready');

  sidebar.querySelector<HTMLButtonElement>('[data-select-conversations]')!.click();
  await sidebar.updateComplete;
  const selectAll = sidebar.querySelector<HTMLButtonElement>('[data-select-all-conversations]')!;
  selectAll.click();
  await sidebar.updateComplete;
  expect(selectAll.textContent?.trim()).to.equal('Deselect all');
  expect(sidebar.querySelector('[data-selected-conversation-count]')?.textContent?.trim()).to.equal('2 selected');

  sidebar.querySelector<HTMLButtonElement>('[data-delete-selected-conversations]')!.click();
  await waitFor(() => Boolean(sidebar.querySelector<HTMLDialogElement>('#delete-selected-conversations-dialog')?.open));
  const dialog = sidebar.querySelector<HTMLDialogElement>('#delete-selected-conversations-dialog')!;
  expect(dialog.querySelector<HTMLElement>('#delete-selected-conversations-draft-warning')?.hidden).to.equal(true);
  dialog.close('delete');

  await waitFor(() => deletedIds.length === 2 && webRouter.current.kind === 'new');
  await sidebar.updateComplete;
  expect(sidebar.querySelector('.dl-bulk-bar') === null).to.equal(true);
  expect(sidebar.querySelectorAll('[role="listitem"]').length).to.equal(0);
});

it('filters conversations by title in real time, shows empty search state, and clears via button or Escape', async () => {
  const handles = createAppHandles();
  handles.conversations.upsertSummary(makeSummary('c-1', 'Quarterly Earnings Review', '2026-01-03T00:00:00Z'));
  handles.conversations.upsertSummary(makeSummary('c-2', 'OAuth Live Browser Fix', '2026-01-02T00:00:00Z'));

  const sidebar = document.createElement('dl-conversation-sidebar') as DlConversationSidebar;
  sidebar.handles = handles;
  sidebar.enabled = true;
  document.body.appendChild(sidebar);
  await sidebar.updateComplete;

  const input = sidebar.querySelector<HTMLInputElement>('.conversation-search-input')!;
  expect(sidebar.querySelectorAll('[role="listitem"]').length).to.equal(2);
  expect(sidebar.querySelector('[data-clear-conversation-search]') === null).to.equal(true);

  input.value = 'earnings';
  input.dispatchEvent(new Event('input', {bubbles: true}));
  await sidebar.updateComplete;
  await sidebar.querySelector('dl-conversation-list')?.updateComplete;
  expect(sidebar.querySelectorAll('[role="listitem"]').length).to.equal(1);
  expect(sidebar.querySelector('[role="listitem"]')?.textContent).to.contain('Quarterly Earnings Review');

  input.value = 'nonexistent-topic';
  input.dispatchEvent(new Event('input', {bubbles: true}));
  await sidebar.updateComplete;
  await sidebar.querySelector('dl-conversation-list')?.updateComplete;
  expect(sidebar.querySelectorAll('[role="listitem"]').length).to.equal(0);
  expect(sidebar.querySelector('[data-search-empty]')?.textContent).to.contain('No matching conversations.');

  sidebar.querySelector<HTMLButtonElement>('[data-clear-conversation-search]')!.click();
  await sidebar.updateComplete;
  await sidebar.querySelector('dl-conversation-list')?.updateComplete;
  expect(input.value).to.equal('');
  expect(sidebar.querySelectorAll('[role="listitem"]').length).to.equal(2);

  input.value = 'oauth';
  input.dispatchEvent(new Event('input', {bubbles: true}));
  await sidebar.updateComplete;
  input.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}));
  await sidebar.updateComplete;
  expect(input.value).to.equal('');
});

it('shows quick Goals filter tabs when active/paused/failed Goals exist and filters the list cleanly', async () => {
  const handles = createAppHandles();
  handles.conversations.upsertSummary({
    ...makeSummary('c-1', 'Monitoring Competitor Filings', '2026-01-03T00:00:00Z'),
    goalPhase: 'active',
    goalObjective: 'Track every 10-Q release',
  });
  handles.conversations.upsertSummary({
    ...makeSummary('c-2', 'Paused Migration', '2026-01-02T00:00:00Z'),
    goalPhase: 'paused',
    goalObjective: 'Wait for schema review',
  });
  handles.conversations.upsertSummary(makeSummary('c-3', 'Regular Question', '2026-01-01T00:00:00Z'));

  const sidebar = document.createElement('dl-conversation-sidebar') as DlConversationSidebar;
  sidebar.handles = handles;
  sidebar.enabled = true;
  document.body.appendChild(sidebar);
  await sidebar.updateComplete;
  await sidebar.querySelector('dl-conversation-list')?.updateComplete;

  const goalsTab = sidebar.querySelector<HTMLButtonElement>('[data-goals-filter="goals"]')!;
  const allTab = sidebar.querySelector<HTMLButtonElement>('[data-goals-filter="all"]')!;
  expect(goalsTab.textContent?.trim()).to.equal('Goals (2)');
  expect(sidebar.querySelectorAll('[role="listitem"]').length).to.equal(3);

  goalsTab.click();
  await sidebar.updateComplete;
  await sidebar.querySelector('dl-conversation-list')?.updateComplete;
  expect(goalsTab.getAttribute('aria-selected')).to.equal('true');
  expect(sidebar.querySelectorAll('[role="listitem"]').length).to.equal(2);
  expect(sidebar.textContent).to.contain('Monitoring Competitor Filings');
  expect(sidebar.textContent).to.contain('Paused Migration');
  expect(sidebar.textContent).to.not.contain('Regular Question');

  allTab.click();
  await sidebar.updateComplete;
  await sidebar.querySelector('dl-conversation-list')?.updateComplete;
  expect(allTab.getAttribute('aria-selected')).to.equal('true');
  expect(sidebar.querySelectorAll('[role="listitem"]').length).to.equal(3);
});
