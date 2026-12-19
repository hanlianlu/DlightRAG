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
import {live} from 'lit/directives/live.js';
import {createRef, ref, type Ref} from 'lit/directives/ref.js';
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
    busy: {attribute: false},
    selectMode: {state: true},
    checkedIds: {state: true},
  };

  declare handles: AppHandles;
  /** The Schedule currently active in the right pane, marked `aria-current="page"`. */
  declare selectedId: string | null;
  /** A batch operation is currently in flight, so list batch controls pause until it finishes. */
  declare busy: boolean;
  /** Whether the list is in multi-select mode for batch actions. */
  declare selectMode: boolean;
  /** Schedule IDs currently checked in multi-select mode. */
  declare checkedIds: ReadonlySet<string>;

  /** The control that had focus at the last update was a row's, so a row that goes does not take focus with it. */
  #rowFocused = false;
  readonly #newButtonRef: Ref<HTMLButtonElement> = createRef();
  readonly #clearDoneButtonRef: Ref<HTMLButtonElement> = createRef();
  readonly #bulkDeleteButtonRef: Ref<HTMLButtonElement> = createRef();
  readonly #selectToggleButtonRef: Ref<HTMLButtonElement> = createRef();
  readonly #selectCancelButtonRef: Ref<HTMLButtonElement> = createRef();

  constructor() {
    super();
    this.handles = productionHandles();
    this.selectedId = null;
    this.busy = false;
    this.selectMode = false;
    this.checkedIds = new Set();
    /** Store reads: the Schedules, and whether the list has been read. */
    new StoreController(this, () => [this.handles.schedules]);
  }

  protected override willUpdate(): void {
    const active = document.activeElement;
    this.#rowFocused = active instanceof HTMLElement && this.contains(active) && active.closest('[data-schedule-id]') !== null;
    const store = this.handles.schedules;
    if (this.selectMode) {
      if (store.listState !== 'ready' || store.schedules.length === 0) {
        this.selectMode = false;
        this.checkedIds = new Set();
      } else if (this.checkedIds.size > 0) {
        const present = new Set(store.schedules.map((schedule) => schedule.scheduleId));
        let pruned = false;
        for (const id of this.checkedIds) {
          if (!present.has(id)) {
            pruned = true;
            break;
          }
        }
        if (pruned) {
          this.checkedIds = new Set([...this.checkedIds].filter((id) => present.has(id)));
        }
      }
    }
  }

  protected override updated(): void {
    // The row that had focus is gone (its Schedule was deleted): focus goes to the list's entry, not to the page.
    if (this.#rowFocused && !this.contains(document.activeElement)) void this.focusEntry(this.selectedId);
  }

  /** Leave multi-select mode and clear any checked rows. */
  exitSelectMode(): void {
    if (!this.selectMode && this.checkedIds.size === 0) return;
    this.selectMode = false;
    this.checkedIds = new Set();
  }

  /** Stay in multi-select mode with only the given IDs kept checked (e.g. items that failed a batch command). */
  retainSelection(ids: ReadonlySet<string>): void {
    if (ids.size === 0) {
      this.exitSelectMode();
      return;
    }
    this.selectMode = true;
    this.checkedIds = new Set(ids);
  }

  /** The button for one Schedule row, when that row is rendered in normal mode. */
  rowButton(scheduleId: string | null): HTMLElement | null {
    if (scheduleId === null) return null;
    return this.querySelector<HTMLElement>(`[data-schedule-id="${CSS.escape(scheduleId)}"] button`);
  }

  /** One of the list's own action buttons, for callers returning focus after a dialog or form closes. */
  actionControl(
    action: 'new' | 'clear-done' | 'bulk-delete',
    options?: {enabledOnly?: boolean},
  ): HTMLElement | null {
    const button = action === 'new'
      ? this.#newButtonRef.value
      : action === 'clear-done'
        ? this.#clearDoneButtonRef.value
        : this.#bulkDeleteButtonRef.value;
    if (!button) return null;
    if (options?.enabledOnly && button.disabled) return null;
    return button;
  }

  /** Focus the list's initial entry control when the workspace opens; returns whether focus landed here. */
  focusInitial(options?: {preferSelected?: boolean}): boolean {
    const selected = options?.preferSelected
      ? this.querySelector<HTMLElement>('.dl-nav-item[aria-current="page"]')
      : null;
    const target = selected
      ?? this.querySelector<HTMLElement>('[data-schedule-id] button')
      ?? this.actionControl('new', {enabledOnly: true});
    if (!target) return false;
    target.focus();
    return true;
  }

  /** Put focus on the chosen row, the first row, or New schedule when none is left. */
  async focusEntry(preferredId: string | null = null): Promise<void> {
    await this.updateComplete;
    const controlSelector = this.selectMode ? 'input[type="checkbox"]:not(:disabled)' : 'button';
    const preferred = preferredId === null
      ? null
      : this.querySelector<HTMLElement>(`[data-schedule-id="${CSS.escape(preferredId)}"] ${controlSelector}`);
    const target = preferred
      ?? this.querySelector<HTMLElement>(`[data-schedule-id] ${controlSelector}`)
      ?? this.actionControl('new', {enabledOnly: true});
    target?.focus();
  }

  #ask(intent: ScheduleIntent, scheduleId: string | null, trigger: EventTarget | null): void {
    raise(this, 'dl-schedule-intent', {intent, scheduleId, trigger: trigger instanceof HTMLElement ? trigger : null});
  }

  #askBulk(intent: 'bulk-pause' | 'bulk-resume' | 'bulk-delete', scheduleIds: readonly string[], trigger: EventTarget | null): void {
    raise(this, 'dl-schedule-intent', {
      intent,
      scheduleId: null,
      scheduleIds,
      trigger: trigger instanceof HTMLElement ? trigger : null,
    });
  }

  #enterSelectMode = async (): Promise<void> => {
    this.selectMode = true;
    this.checkedIds = new Set();
    await this.updateComplete;
    (this.querySelector<HTMLElement>('[data-schedule-id] input[type="checkbox"]:not(:disabled)')
      ?? this.#selectCancelButtonRef.value)?.focus();
  };

  #cancelSelectMode = async (): Promise<void> => {
    this.selectMode = false;
    this.checkedIds = new Set();
    await this.updateComplete;
    const toggle = this.#selectToggleButtonRef.value;
    if (toggle && !toggle.disabled) toggle.focus();
    else await this.focusEntry(this.selectedId);
  };

  #toggleSelectAll = (): void => {
    const schedules = this.handles.schedules.orderedSchedules;
    if (this.checkedIds.size === schedules.length) {
      this.checkedIds = new Set();
    } else {
      this.checkedIds = new Set(schedules.map((schedule) => schedule.scheduleId));
    }
  };

  #toggleRow(scheduleId: string, checked: boolean): void {
    const next = new Set(this.checkedIds);
    if (checked) next.add(scheduleId);
    else next.delete(scheduleId);
    this.checkedIds = next;
  }

  #listKeydown = (event: KeyboardEvent): void => {
    const selector = this.selectMode ? '[data-schedule-id] input[type="checkbox"]' : '[data-schedule-id] button';
    const items = [...this.querySelectorAll<HTMLElement>(selector)];
    if (items.includes(event.target as HTMLElement)) rovingFocusKeydown(event, items);
  };

  #row(schedule: Schedule): TemplateResult {
    const id = schedule.scheduleId;
    const badge = scheduleStateBadge(schedule.state);
    if (this.selectMode) {
      const checked = this.checkedIds.has(id);
      return html`
        <li data-schedule-id=${id} data-state=${schedule.state}>
          <label class="dl-nav-item dl-nav-item--list ${styles.selectRow}" ?data-selected=${checked}>
            <input type="checkbox" class="dl-checkbox" .checked=${live(checked)} ?disabled=${this.busy}
              @change=${(event: Event) => {
                this.#toggleRow(id, (event.currentTarget as HTMLInputElement).checked);
              }}>
            <span class="dl-nav-item-text">
              <span class="dl-nav-item-label" data-name>${schedule.name}</span>
              <span class="dl-nav-item-detail" data-meta>${meta(schedule)}</span>
            </span>
            <span class="dl-tag ${styles.stateBadge}" data-state-badge data-tone=${badge.tone} aria-hidden="true">${badge.label}</span>
          </label>
        </li>`;
    }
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

  #body(schedules: readonly Schedule[]): TemplateResult {
    const store = this.handles.schedules;
    if (store.listState === 'error') {
      return html`
        <p class="dl-note" role="status" data-failed>${msg('Could not load schedules.', {id: 'scheduleSection.loadFailed'})}
          <button type="button" class="dl-text-action" @click=${() => { void store.load(); }}>${msg('Retry', {id: 'scheduleSection.retry'})}</button></p>`;
    }
    if (store.listState !== 'ready') {
      return html`<p class="dl-note" role="status">${msg('Loading schedules…', {id: 'scheduleList.loading'})}</p>`;
    }
    if (schedules.length === 0) {
      return html`<p class="dl-note" data-empty>${msg('Nothing is scheduled yet. Ask the Agent in a chat, or add one here.', {id: 'scheduleList.empty'})}</p>`;
    }
    return html`
      <ul class="dl-list-card" role="list" data-schedules>
        ${repeat(schedules, (schedule) => schedule.scheduleId, (schedule) => this.#row(schedule))}
      </ul>`;
  }

  #headerActions(ready: boolean, schedules: readonly Schedule[], completedCount: number): TemplateResult | typeof nothing {
    if (!ready || schedules.length === 0) return nothing;
    if (this.selectMode) {
      const allSelected = this.checkedIds.size === schedules.length;
      return html`
        <div class=${styles.listHeaderActions}>
          <button type="button" class="dl-text-action" data-select-all ?disabled=${this.busy}
            @click=${this.#toggleSelectAll}>${allSelected
              ? msg('Deselect all', {id: 'scheduleList.deselectAll'})
              : msg('Select all', {id: 'scheduleList.selectAll'})}</button>
          <button type="button" class="dl-text-action" data-select-cancel ${ref(this.#selectCancelButtonRef)} ?disabled=${this.busy}
            @click=${this.#cancelSelectMode}>${msg('Cancel', {id: 'schedules.cancel'})}</button>
        </div>`;
    }
    return html`
      <div class=${styles.listHeaderActions}>
        ${completedCount > 0 ? html`
          <button type="button" class="dl-text-action" data-clear-done ${ref(this.#clearDoneButtonRef)} ?disabled=${this.busy}
            @click=${(event: Event) => { this.#ask('clear-done', null, event.currentTarget); }}>${msg('Clear done', {id: 'scheduleList.clearDone'})}</button>` : nothing}
        <button type="button" class="dl-text-action" data-select-toggle ${ref(this.#selectToggleButtonRef)} ?disabled=${this.busy}
          @click=${this.#enterSelectMode}>${msg('Select', {id: 'scheduleList.select'})}</button>
      </div>`;
  }

  #footer(ready: boolean, schedules: readonly Schedule[]): TemplateResult {
    if (this.selectMode && ready && schedules.length > 0) {
      const selected = schedules.filter((schedule) => this.checkedIds.has(schedule.scheduleId));
      const activeIds = selected.filter((schedule) => schedule.state === 'active').map((schedule) => schedule.scheduleId);
      const pausedIds = selected.filter((schedule) => schedule.state === 'paused').map((schedule) => schedule.scheduleId);
      const selectedIds = selected.map((schedule) => schedule.scheduleId);
      return html`
        <div class="dl-bulk-bar" data-bulk-bar>
          <span class="dl-bulk-count" data-bulk-count>${msg(str`${selected.length} selected`, {id: 'scheduleList.selectedCount'})}</span>
          <div class=${styles.bulkActions}>
            ${activeIds.length > 0 ? html`
              <button type="button" class="dl-btn" data-bulk-pause ?disabled=${this.busy}
                @click=${(event: Event) => { this.#askBulk('bulk-pause', activeIds, event.currentTarget); }}>${msg('Pause', {id: 'scheduleSection.pause'})}</button>` : nothing}
            ${pausedIds.length > 0 ? html`
              <button type="button" class="dl-btn" data-bulk-resume ?disabled=${this.busy}
                @click=${(event: Event) => { this.#askBulk('bulk-resume', pausedIds, event.currentTarget); }}>${msg('Resume', {id: 'scheduleSection.resume'})}</button>` : nothing}
            <button type="button" class="dl-btn dl-btn-danger-text" data-bulk-delete ${ref(this.#bulkDeleteButtonRef)} ?disabled=${this.busy || selectedIds.length === 0}
              @click=${(event: Event) => { this.#askBulk('bulk-delete', selectedIds, event.currentTarget); }}>${msg('Delete', {id: 'scheduleSection.delete'})}</button>
          </div>
        </div>`;
    }
    return html`
      <button type="button" class="dl-btn dl-btn-primary ${styles.newButton}" data-new ${ref(this.#newButtonRef)} ?disabled=${!ready || this.busy}
        @click=${(event: Event) => { this.#ask('new', null, event.currentTarget); }}>
        ${icon('add', {size: 'xs'})}${msg('New schedule', {id: 'scheduleSection.new'})}
      </button>`;
  }

  protected override render(): TemplateResult {
    const store = this.handles.schedules;
    const ready = store.listState === 'ready';
    const schedules = ready ? store.orderedSchedules : [];
    const completedCount = ready ? schedules.length - store.nonCompletedCount : 0;
    return html`
      <header class=${styles.listHeader}>
        <h2 id="schedules-title" class=${styles.listTitle}>${msg('Scheduled', {id: 'scheduleSection.title'})}</h2>
        ${this.#headerActions(ready, schedules, completedCount)}
      </header>
      <div class="dl-sr-only" role="status" data-count-status>${ready ? countText(schedules.length) : ''}</div>
      <div class=${styles.listBody} data-body @keydown=${this.#listKeydown}>${this.#body(schedules)}</div>
      <div class=${styles.listFooter} data-list-footer>${this.#footer(ready, schedules)}</div>`;
  }
}

customElements.define('dl-schedule-list', DlScheduleList);

declare global {
  interface HTMLElementTagNameMap {
    'dl-schedule-list': DlScheduleList;
  }
}
