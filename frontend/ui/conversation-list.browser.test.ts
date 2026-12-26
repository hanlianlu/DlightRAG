// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** A conversation's actions menu keeps Delete in reach while the conversation is busy, and inert. */

import {expect} from '@esm-bundle/chai';
import {defineDesignSystemElements} from '../design-system/index.ts';
import {createAppHandles, productionHandles} from '../stores/app-handles.ts';
import type {DlConversationList} from './conversation-list.ts';
import './conversation-list.ts';

defineDesignSystemElements();

const {conversations} = productionHandles();

async function frame(): Promise<void> {
  await new Promise<void>((resolve) => { requestAnimationFrame(() => { resolve(); }); });
  await new Promise<void>((resolve) => { setTimeout(resolve, 0); });
}

async function press(key: string, target = document.activeElement as HTMLElement): Promise<void> {
  target.dispatchEvent(new KeyboardEvent('keydown', {key, bubbles: true, composed: true, cancelable: true}));
  await frame();
}

afterEach(() => {
  conversations.dispose();
  document.body.replaceChildren();
});

it('keeps a busy conversation\'s Delete in reach but inert', async () => {
  conversations.upsertSummary({
    conversationId: 'menu-contract',
    title: 'Menu contract',
    createdAt: '2026-01-01T00:00:00Z',
    updatedAt: '2026-01-01T00:00:00Z',
    forkedFromConversationId: null,
    forkedFromTitle: null,
    schedule: null,
    goalPhase: null,
    goalObjective: null,
  });
  const list = document.createElement('dl-conversation-list') as DlConversationList;
  document.body.appendChild(list);
  await list.updateComplete;
  const trigger = list.querySelector<HTMLElement>('.conversation-actions-button')!;
  const menu = (): HTMLElement | null => list.querySelector<HTMLElement>('dl-menu');
  const open = (): boolean => Boolean(menu()?.isConnected) && !menu()?.hidden;
  const deletes: string[] = [];
  list.addEventListener('dl-conversation-delete', (event) => { deletes.push(event.detail.conversationId); });
  list.busy = true;
  await list.updateComplete;

  await press('ArrowUp', trigger);
  const remove = document.activeElement as HTMLButtonElement;
  expect(remove.textContent?.trim(), 'the busy item still takes focus').to.equal('Delete');
  expect(remove.getAttribute('aria-disabled')).to.equal('true');
  expect(remove.disabled).to.equal(false);
  remove.click();
  await frame();
  expect(deletes).to.deep.equal([]);
  expect(open(), 'an inert item leaves the menu open').to.equal(true);

  list.busy = false;
  await list.updateComplete;
  expect(remove.hasAttribute('aria-disabled')).to.equal(false);
  remove.click();
  await frame();
  expect(deletes).to.deep.equal(['menu-contract']);
});

it('marks a conversation a Schedule wrote with a clock before its title, named for that Schedule', async () => {
  const summary = (id: string, schedule: {scheduleId: string; name: string} | null) => ({
    conversationId: id,
    title: `Conversation ${id}`,
    createdAt: '2026-01-01T00:00:00Z',
    updatedAt: id === 'scheduled' ? '2026-01-02T00:00:00Z' : '2026-01-01T00:00:00Z',
    forkedFromConversationId: null,
    forkedFromTitle: null,
    schedule,
    goalPhase: null,
    goalObjective: null,
  });
  conversations.upsertSummary(summary('scheduled', {scheduleId: 'schedule-1', name: 'Weekly review'}));
  conversations.upsertSummary(summary('typed', null));
  const list = document.createElement('dl-conversation-list') as DlConversationList;
  document.body.appendChild(list);
  await list.updateComplete;

  const marked = list.querySelector<HTMLElement>('[data-conversation-id="scheduled"] .conversation-select')!;
  const mark = marked.querySelector<HTMLElement>('.conversation-schedule-mark')!;
  expect(mark.title).to.equal('Weekly review');
  expect(mark.getAttribute('role')).to.equal('img');
  expect(mark.getAttribute('aria-label')).to.equal('Scheduled: Weekly review');
  expect(mark.querySelector('.dl-icon') !== null).to.equal(true);
  // The clock stands before the title, inside the control that opens the conversation.
  expect(marked.firstElementChild === mark).to.equal(true);
  expect(marked.textContent!.trim()).to.equal('Conversation scheduled');
  expect(list.querySelector('[data-conversation-id="typed"] .conversation-schedule-mark') === null).to.equal(true);
});

it('renders accessible checkbox labels without nested buttons in select mode', async () => {
  const handles = createAppHandles();
  handles.conversations.upsertSummary({
    conversationId: 'c-1',
    title: 'Alpha chat',
    createdAt: '2026-01-01T00:00:00Z',
    updatedAt: '2026-01-02T00:00:00Z',
    forkedFromConversationId: null,
    forkedFromTitle: null,
    schedule: null,
    goalPhase: null,
    goalObjective: null,
  });
  handles.conversations.upsertSummary({
    conversationId: 'c-2',
    title: 'Beta chat',
    createdAt: '2026-01-01T00:00:00Z',
    updatedAt: '2026-01-01T00:00:00Z',
    forkedFromConversationId: null,
    forkedFromTitle: null,
    schedule: null,
    goalPhase: null,
    goalObjective: null,
  });
  const list = document.createElement('dl-conversation-list') as DlConversationList;
  list.handles = handles;
  list.selectMode = true;
  list.selectedIds = new Set(['c-1']);
  document.body.appendChild(list);
  await list.updateComplete;

  expect(list.querySelector('.conversation-actions-button') === null).to.equal(true);
  const checkboxes = [...list.querySelectorAll<HTMLInputElement>('input[type="checkbox"].dl-checkbox')];
  expect(checkboxes.length).to.equal(2);
  expect(checkboxes[0]!.checked).to.equal(true);
  expect(checkboxes[1]!.checked).to.equal(false);
  for (const box of checkboxes) {
    const label = box.closest('label');
    expect(label !== null).to.equal(true);
    expect(label?.querySelector('button') === null).to.equal(true);
  }

  const toggled: Array<{conversationId: string; selected: boolean}> = [];
  const selectedEvents: string[] = [];
  list.addEventListener('dl-conversation-toggle-select', (event) => { toggled.push(event.detail); });
  list.addEventListener('dl-conversation-select', (event) => { selectedEvents.push(event.detail.conversationId); });

  checkboxes[1]!.click();
  expect(toggled).to.deep.equal([{conversationId: 'c-2', selected: true}]);
  expect(selectedEvents).to.deep.equal([]);
});

it('navigates directly to parent conversations on fork lineage click, shows fork counts, and renders Goal indicators', async () => {
  const handles = createAppHandles();
  handles.conversations.upsertSummary({
    conversationId: 'parent-1',
    title: 'Primary Research',
    createdAt: '2026-01-01T00:00:00Z',
    updatedAt: '2026-01-03T00:00:00Z',
    forkedFromConversationId: null,
    forkedFromTitle: null,
    schedule: null,
    goalPhase: 'active',
    goalObjective: 'Track quarterly filing updates',
  });
  handles.conversations.upsertSummary({
    conversationId: 'child-1',
    title: 'Sensitivity Check',
    createdAt: '2026-01-02T00:00:00Z',
    updatedAt: '2026-01-02T00:00:00Z',
    forkedFromConversationId: 'parent-1',
    forkedFromTitle: 'Primary Research',
    schedule: null,
    goalPhase: 'paused',
    goalObjective: 'Wait for Q4 guidance',
  });
  handles.conversations.upsertSummary({
    conversationId: 'plain-1',
    title: 'Quick question',
    createdAt: '2026-01-01T00:00:00Z',
    updatedAt: '2026-01-01T00:00:00Z',
    forkedFromConversationId: null,
    forkedFromTitle: null,
    schedule: null,
    goalPhase: null,
    goalObjective: null,
  });

  const list = document.createElement('dl-conversation-list') as DlConversationList;
  list.handles = handles;
  document.body.appendChild(list);
  await list.updateComplete;

  // Parent displays fork count badge and active goal indicator.
  const parentRow = list.querySelector<HTMLElement>('[data-conversation-id="parent-1"]')!;
  expect(parentRow.querySelector('[data-fork-count="1"]')?.textContent?.trim()).to.equal('1 fork');
  expect(parentRow.querySelector('[data-goal-phase="active"]')?.textContent).to.contain('Active goal');
  expect(parentRow.querySelector('[data-goal-phase="active"]')?.textContent).to.contain('Track quarterly filing updates');

  // Clicking "Forked from Primary Research" on child selects parent-1 without selecting child-1.
  const selected: string[] = [];
  list.addEventListener('dl-conversation-select', (event) => { selected.push(event.detail.conversationId); });
  const parentLink = list.querySelector<HTMLButtonElement>('[data-conversation-id="child-1"] [data-fork-parent="parent-1"]')!;
  parentLink.click();
  expect(selected).to.deep.equal(['parent-1']);

  // Filtering to goalsOnly hides plain conversations without active/paused/failed goals.
  list.goalsOnly = true;
  await list.updateComplete;
  expect(list.querySelector('[data-conversation-id="parent-1"]') !== null).to.equal(true);
  expect(list.querySelector('[data-conversation-id="child-1"]') !== null).to.equal(true);
  expect(list.querySelector('[data-conversation-id="plain-1"]') === null).to.equal(true);
});
