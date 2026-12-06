// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The left column of the Scheduled dialog: every Schedule the owner has, one row each, above a pinned New schedule
 * action.
 *
 * It follows the store, so a Schedule the Agent makes while the dialog is open appears at once and one that is
 * deleted goes, and a reader who cannot see it is told the count again. A row says what the Schedule is and when it
 * runs next or that it is not running, and asks the workspace to show it in the right pane.
 */

import {msg, str} from '@lit/localize';
import {html, nothing, type TemplateResult} from 'lit';
import {repeat} from 'lit/directives/repeat.js';
import type {Schedule} from '../api/schedules.ts';
import {icon, rovingFocusKeydown} from '../design-system/index.ts';
import {getLocale} from '../i18n/locale.ts';
import {raise} from '../lib/dom.ts';
import {LightElement, StoreController} from '../lib/lit-host.ts';
import {describeCadence, nextRunText} from '../lib/schedule-cadence.ts';
import {type AppHandles, productionHandles} from '../stores/app-handles.ts';
import styles from '../styles/schedule-dialogs.module.css';
import type {ScheduleIntent} from './schedule-section.ts';

/** The row's second line: the cadence in words, then when it runs next, or that it is paused or done. */
function meta(schedule: Schedule): string {
  const locale = getLocale();
  const cadence = describeCadence(schedule, locale);
  const status = ((): string => {
    switch (schedule.state) {
      case 'paused': return msg('Paused', {id: 'scheduleSection.paused'});
      case 'completed': return msg('Done', {id: 'scheduleSection.done'});
      case 'active':
        return schedule.nextFireAt === null
          ? ''
          : msg(str`Next: ${nextRunText(schedule.nextFireAt, new Date(), schedule.zone, locale)}`, {id: 'schedules.next'});
    }
  })();
  return status === '' ? cadence : `${cadence} · ${status}`;
}

/** How many there are, for the line that tells a reader who is not looking when the list changes. */
function countText(count: number): string {
  if (count === 0) return msg('No schedules', {id: 'scheduleList.count.none'});
  return count === 1
    ? msg('1 schedule', {id: 'scheduleList.count.one'})
    : msg(str`${count} schedules`, {id: 'scheduleList.count.many'});
}

/** The status pill shown on a Schedule row and beside the detail pane title. */
export function scheduleStateBadge(state: Schedule['state']): {label: string; tone: 'action' | 'active' | typeof nothing} {
  switch (state) {
    case 'paused':
      return {label: msg('Paused', {id: 'scheduleSection.paused'}), tone: 'action'};
    case 'completed':
      return {label: msg('Done', {id: 'scheduleSection.done'}), tone: nothing};
    case 'active':
      return {label: msg('Active', {id: 'scheduleList.state.active'}), tone: 'active'};
  }
}

export class DlScheduleList extends LightElement {
  static properties = {
    handles: {attribute: false},
    selectedId: {attribute: false},
  };

  declare handles: AppHandles;
  /** The Schedule currently active in the right pane, marked `aria-current="page"`. */
  declare selectedId: string | null;

  /** The control that had focus at the last update was a row's, so a row that goes does not take focus with it. */
  #rowFocused = false;

  constructor() {
    super();
    this.handles = productionHandles();
    this.selectedId = null;
    /** Store reads: the Schedules, and whether the list has been read. */
    new StoreController(this, () => [this.handles.schedules]);
  }

  protected override willUpdate(): void {
    const active = document.activeElement;
    this.#rowFocused = active instanceof HTMLElement && this.contains(active) && active.closest('[data-schedule-id]') !== null;
  }

  protected override updated(): void {
    // The row that had focus is gone (its Schedule was deleted): focus goes to the list's entry, not to the page.
    if (this.#rowFocused && !this.contains(document.activeElement)) void this.focusEntry(this.selectedId);
  }

  /** Put focus on the chosen row, the first row, or New schedule when none is left. */
  async focusEntry(preferredId: string | null = null): Promise<void> {
    await this.updateComplete;
    const preferred = preferredId === null
      ? null
      : this.querySelector<HTMLElement>(`[data-schedule-id="${CSS.escape(preferredId)}"] button`);
    const target = preferred
      ?? this.querySelector<HTMLElement>('[data-schedule-id] button')
      ?? this.querySelector<HTMLElement>('[data-new]:not(:disabled)');
    target?.focus();
  }

  #ask(intent: ScheduleIntent, scheduleId: string | null, trigger: EventTarget | null): void {
    raise(this, 'dl-schedule-intent', {intent, scheduleId, trigger: trigger instanceof HTMLElement ? trigger : null});
  }

  #listKeydown = (event: KeyboardEvent): void => {
    const items = [...this.querySelectorAll<HTMLElement>('[data-schedule-id] button')];
    if (items.includes(event.target as HTMLElement)) rovingFocusKeydown(event, items);
  };

  #row(schedule: Schedule): TemplateResult {
    const id = schedule.scheduleId;
    const badge = scheduleStateBadge(schedule.state);
    // The row is named by what it shows, both lines: a name that left the second out would not hold the
    // words a reader sees on it (WCAG 2.5.3), as the Settings rows' can only because their detail is hidden.
    return html`
      <li data-schedule-id=${id} data-state=${schedule.state}>
        <button type="button" class="dl-nav-item dl-nav-item--list"
          aria-current=${this.selectedId === id ? 'page' : nothing}
          @click=${(event: Event) => { this.#ask('open', id, event.currentTarget); }}>
          <span class="dl-nav-item-text">
            <span class="dl-nav-item-label" data-name>${schedule.name}</span>
            <span class="dl-nav-item-detail" data-meta>${meta(schedule)}</span>
          </span>
          <span class="dl-tag ${styles.stateBadge}" data-state-badge data-tone=${badge.tone} aria-hidden="true">${badge.label}</span>
          <span class="dl-nav-item-disclosure ${styles.rowDisclosure}" aria-hidden="true">${icon('disclosure', {size: 'sm'})}</span>
        </button>
      </li>`;
  }

  #body(): TemplateResult {
    const store = this.handles.schedules;
    if (store.listState === 'error') {
      return html`
        <p class="dl-note" role="status" data-failed>${msg('Could not load schedules.', {id: 'scheduleSection.loadFailed'})}
          <button type="button" class="dl-text-action" @click=${() => { void store.load(); }}>${msg('Retry', {id: 'scheduleSection.retry'})}</button></p>`;
    }
    if (store.listState !== 'ready') {
      return html`<p class="dl-note" role="status">${msg('Loading schedules…', {id: 'scheduleList.loading'})}</p>`;
    }
    if (store.schedules.length === 0) {
      return html`<p class="dl-note" data-empty>${msg('Nothing is scheduled yet. Ask the Agent in a chat, or add one here.', {id: 'scheduleList.empty'})}</p>`;
    }
    return html`
      <ul class="dl-list-card" role="list" data-schedules>
        ${repeat(store.schedules, (schedule) => schedule.scheduleId, (schedule) => this.#row(schedule))}
      </ul>`;
  }

  protected override render(): TemplateResult {
    const store = this.handles.schedules;
    const ready = store.listState === 'ready';
    return html`
      <header class=${styles.listHeader}>
        <h2 id="schedules-title" class=${styles.listTitle}>${msg('Scheduled', {id: 'scheduleSection.title'})}</h2>
      </header>
      <div class="dl-sr-only" role="status" data-count-status>${ready ? countText(store.schedules.length) : ''}</div>
      <div class=${styles.listBody} data-body @keydown=${this.#listKeydown}>${this.#body()}</div>
      <div class=${styles.listFooter} data-list-footer>
        <button type="button" class="dl-btn dl-btn-primary ${styles.newButton}" data-new ?disabled=${!ready}
          @click=${(event: Event) => { this.#ask('new', null, event.currentTarget); }}>
          ${icon('add', {size: 'xs'})}${msg('New schedule', {id: 'scheduleSection.new'})}
        </button>
      </div>`;
  }
}

customElements.define('dl-schedule-list', DlScheduleList);

declare global {
  interface HTMLElementTagNameMap {
    'dl-schedule-list': DlScheduleList;
  }
}
