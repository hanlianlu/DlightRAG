// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The Notices inbox dialog (ADR 0042 §5).
 *
 *  Shows Open and Resolved tabs (`.dl-tabs`), an optional severity filter (`.dl-chips`) on Open
 *  when multiple severities are present, a `.dl-list-card` of notice rows (`.dl-unread-dot` + bold
 *  title while unread, `.dl-note` body, semantic `.dl-tag` severity, formatted timestamp),
 *  `.dl-text-action` target hand-offs (`conversation`, `schedule`, `settings`) and per-row
 *  "Mark read", `.dl-btn` Done on `reader`-resolved rows, and `.dl-text-action` "Mark all read".
 *  Supports deep-linking to a specific `noticeId` via `/web/notices/{notice_id}`.
 */

import {msg, str} from '@lit/localize';
import {html, nothing, type TemplateResult} from 'lit';
import {live} from 'lit/directives/live.js';
import {repeat} from 'lit/directives/repeat.js';
import type {Notice, NoticeSeverity, NoticeState, NoticeTarget} from '../api/notices.ts';
import {icon, rovingFocusKeydown} from '../design-system/index.ts';
import {getLocale} from '../i18n/locale.ts';
import {raise} from '../lib/dom.ts';
import {FocusReturn} from '../lib/focus-return.ts';
import {LightElement, StoreController} from '../lib/lit-host.ts';
import {type AppHandles, productionHandles} from '../stores/app-handles.ts';
import styles from '../styles/notices-dialog.module.css';
import {modalResult} from './modal.ts';
import type {SettingsSection} from './settings-summary.ts';
import './toast.ts';
import {
  carryOverDialogToasts,
  notifyDialogToast,
  renderDialogToastRegions,
  routeDialogToast,
  type ToastRequestDetail,
} from './toast.ts';

const SEVERITY_ORDER: readonly NoticeSeverity[] = ['alert', 'action', 'info'];
type SeverityFilter = 'all' | NoticeSeverity;

function severityLabel(severity: NoticeSeverity): string {
  switch (severity) {
    case 'alert':
      return msg('Alert', {id: 'noticesDialog.severity.alert'});
    case 'action':
      return msg('Action needed', {id: 'noticesDialog.severity.action'});
    case 'info':
      return msg('Info', {id: 'noticesDialog.severity.info'});
  }
}

function severityTone(severity: NoticeSeverity): 'alert' | 'action' | typeof nothing {
  switch (severity) {
    case 'alert':
      return 'alert';
    case 'action':
      return 'action';
    case 'info':
      return nothing;
  }
}

function targetActionLabel(target: NoticeTarget): string {
  switch (target.kind) {
    case 'conversation':
      return msg('Open the conversation', {id: 'noticesDialog.target.conversation'});
    case 'schedule':
      return msg('Open the Schedule', {id: 'noticesDialog.target.schedule'});
    case 'settings':
      return msg('Open Settings', {id: 'noticesDialog.target.settings'});
  }
}

function formatTime(date: Date, locale: string): string {
  if (Number.isNaN(date.getTime())) return '';
  try {
    return new Intl.DateTimeFormat(locale, {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    }).format(date);
  } catch {
    return date.toLocaleString();
  }
}

export class DlNoticesDialog extends LightElement {
  static properties = {
    handles: {attribute: false},
    shown: {state: true},
    tab: {state: true},
    severityFilter: {state: true},
    focusedNoticeId: {state: true},
  };

  declare handles: AppHandles;
  declare shown: boolean;
  declare tab: NoticeState;
  declare severityFilter: SeverityFilter;
  declare focusedNoticeId: string | null;

  readonly #returnFocus = new FocusReturn();

  constructor() {
    super();
    this.handles = productionHandles();
    this.shown = false;
    this.tab = 'open';
    this.severityFilter = 'all';
    this.focusedNoticeId = null;
    new StoreController(this, () => [this.handles.notices]);
  }

  override disconnectedCallback(): void {
    this.#returnFocus.discard();
    super.disconnectedCallback();
  }

  get openDialog(): HTMLDialogElement | null {
    const dialog = this.querySelector<HTMLDialogElement>('dialog');
    return dialog?.open ? dialog : null;
  }

  /** Open the Notices dialog, optionally focusing a deep-linked `noticeId`. */
  async open(trigger: HTMLElement | null, focusNoticeId: string | null = null): Promise<void> {
    const signal = this.lifetime;
    if (signal.aborted) return;
    if (this.shown) {
      if (focusNoticeId) await this.#focusNotice(focusNoticeId);
      return;
    }
    this.#returnFocus.remember(trigger);
    this.tab = 'open';
    this.severityFilter = 'all';
    this.focusedNoticeId = focusNoticeId;
    this.shown = true;
    const locale = getLocale();
    const loadOpen = this.handles.notices.load('open', locale);
    void this.handles.notices.refreshSummary();
    await this.updateComplete;
    const dialog = this.querySelector<HTMLDialogElement>('dialog');
    if (!dialog) return;

    if (focusNoticeId) {
      void loadOpen.then(() => this.#focusNotice(focusNoticeId));
    }
    await modalResult(
      this,
      dialog,
      () => this.#returnFocus.restoreNow(() => Boolean(this.openDialog)),
      signal,
      {onScrimDismiss: true},
    );
    if (!signal.aborted) carryOverDialogToasts(this, dialog);
    this.shown = false;
    this.focusedNoticeId = null;
    this.severityFilter = 'all';
  }

  close(): void {
    this.querySelector<HTMLDialogElement>('dialog')?.close();
  }

  async #focusNotice(noticeId: string): Promise<void> {
    const locale = getLocale();
    const store = this.handles.notices;
    let found = store.notices('open').find((n) => n.noticeId === noticeId);
    if (!found) {
      await store.load('resolved', locale);
      found = store.notices('resolved').find((n) => n.noticeId === noticeId);
      if (found) this.tab = 'resolved';
    } else {
      this.tab = 'open';
    }
    this.severityFilter = 'all';
    this.focusedNoticeId = noticeId;
    await this.updateComplete;
    const row = this.querySelector<HTMLElement>(`[data-notice-id="${CSS.escape(noticeId)}"]`);
    if (row) {
      row.scrollIntoView({block: 'nearest'});
      row.focus();
    }
    if (found && !found.read) {
      void store.markRead(noticeId);
    }
  }

  #selectTab(next: NoticeState): void {
    if (this.tab === next) return;
    this.tab = next;
    this.severityFilter = 'all';
    void this.handles.notices.load(next, getLocale());
  }

  #onTabKeydown(event: KeyboardEvent): void {
    const tabs = [...this.querySelectorAll<HTMLElement>('[role="tab"]')];
    rovingFocusKeydown(event, tabs, {orientation: 'horizontal'});
  }

  async #markAllRead(): Promise<void> {
    const outcome = await this.handles.notices.markAllRead();
    if (outcome.kind === 'failed') {
      notifyDialogToast(this, this.openDialog, {
        tone: 'error',
        message: outcome.reason ?? msg('Could not mark notices read.', {id: 'noticesDialog.markAllFailed'}),
      });
    }
  }

  async #markDone(notice: Notice): Promise<void> {
    const outcome = await this.handles.notices.done(notice.noticeId, getLocale());
    if (outcome.kind === 'conflict' || outcome.kind === 'failed') {
      notifyDialogToast(this, this.openDialog, {
        tone: 'error',
        message: outcome.reason ?? msg('Could not mark this notice done.', {id: 'noticesDialog.doneFailed'}),
      });
    } else if (outcome.kind === 'gone') {
      notifyDialogToast(this, this.openDialog, {
        tone: 'error',
        message: msg('This notice is no longer available.', {id: 'noticesDialog.gone'}),
      });
    }
  }

  async #togglePush(): Promise<void> {
    const store = this.handles.notices;
    const outcome = await store.setPushEnabled(!store.pushSubscribed, getLocale());
    if (outcome.kind === 'denied') {
      notifyDialogToast(this, this.openDialog, {
        tone: 'error',
        message: msg('Notifications are blocked in your browser settings.', {
          id: 'noticesDialog.pushDenied',
        }),
      });
    } else if (outcome.kind === 'failed') {
      notifyDialogToast(this, this.openDialog, {
        tone: 'error',
        message: outcome.reason ?? msg('Could not update push notifications for this device.', {
          id: 'noticesDialog.pushFailed',
        }),
      });
    }
  }

  #openTarget(notice: Notice): void {
    const target = notice.target;
    if (!target) return;
    if (!notice.read) void this.handles.notices.markRead(notice.noticeId);
    this.close();
    if (target.kind === 'conversation') {
      raise(this, 'dl-conversation-select', {conversationId: target.ref});
    } else if (target.kind === 'schedule') {
      raise(this, 'dl-schedule-intent', {intent: 'open', scheduleId: target.ref, trigger: null});
    } else if (target.kind === 'settings') {
      raise(this, 'dl-settings-request', {page: target.ref as SettingsSection});
    }
  }

  #toastRequested = (event: CustomEvent<ToastRequestDetail>): void => {
    routeDialogToast(this.openDialog, event);
  };

  #onRowInteract(notice: Notice): void {
    if (!notice.read) void this.handles.notices.markRead(notice.noticeId);
  }

  #renderRow(notice: Notice): TemplateResult {
    const locale = getLocale();
    const store = this.handles.notices;
    const pending = store.isPending(notice.noticeId);
    const focused = this.focusedNoticeId === notice.noticeId;
    const time = formatTime(notice.resolvedAt ?? notice.lastRaisedAt, locale);
    const showMarkRead = this.tab === 'open' && !notice.read;
    const showDone = this.tab === 'open' && notice.resolution === 'reader';
    const occurrencesText = notice.occurrences > 1
      ? msg(str`${notice.occurrences} times`, {id: 'noticesDialog.occurrences'})
      : null;

    return html`
      <li
        class=${styles.row}
        data-notice-id=${notice.noticeId}
        data-unread=${notice.read ? 'false' : 'true'}
        data-focused=${focused ? 'true' : nothing}
        tabindex="-1"
        @click=${() => { this.#onRowInteract(notice); }}
      >
        <div class=${styles.rowHead}>
          <div class=${styles.rowTitleGroup}>
            ${!notice.read
              ? html`<span class="dl-unread-dot" data-tone=${notice.severity === 'alert' ? 'alert' : nothing} aria-hidden="true"></span>`
              : nothing}
            <p class=${styles.rowTitle} data-title>${notice.title}</p>
          </div>
          <span
            class="dl-tag"
            data-severity=${notice.severity}
            data-tone=${severityTone(notice.severity)}
          >${severityLabel(notice.severity)}</span>
        </div>
        ${notice.body ? html`<p class="dl-note ${styles.rowBody}" data-body>${notice.body}</p>` : nothing}
        <div class="dl-note ${styles.meta}">
          <time datetime=${(notice.resolvedAt ?? notice.lastRaisedAt).toISOString()}>${time}</time>
          ${occurrencesText ? html`<span>· ${occurrencesText}</span>` : nothing}
        </div>
        ${notice.target || showMarkRead || showDone
          ? html`
            <div class=${styles.rowActions}>
              ${notice.target
                ? html`
                  <button
                    type="button"
                    class="dl-text-action"
                    data-target-kind=${notice.target.kind}
                    @click=${(event: Event) => {
                      event.stopPropagation();
                      this.#openTarget(notice);
                    }}
                  >${targetActionLabel(notice.target)}</button>`
                : nothing}
              ${showMarkRead
                ? html`
                  <button
                    type="button"
                    class="dl-text-action"
                    data-mark-read
                    ?disabled=${pending}
                    @click=${(event: Event) => {
                      event.stopPropagation();
                      void store.markRead(notice.noticeId);
                    }}
                  >${msg('Mark read', {id: 'noticesDialog.markRead'})}</button>`
                : nothing}
              ${showDone
                ? html`
                  <button
                    type="button"
                    class="dl-btn ${styles.doneBtn}"
                    data-done
                    ?disabled=${pending}
                    @click=${(event: Event) => {
                      event.stopPropagation();
                      void this.#markDone(notice);
                    }}
                  >${msg('Done', {id: 'noticesDialog.done'})}</button>`
                : nothing}
            </div>`
          : nothing}
      </li>`;
  }

  #renderSeverityFilter(presentSeverities: readonly NoticeSeverity[], activeFilter: SeverityFilter): TemplateResult {
    return html`
      <div
        class="dl-chips ${styles.filterChips}"
        role="radiogroup"
        aria-label=${msg('Filter by severity', {id: 'noticesDialog.filterLabel'})}
        data-severity-filter
      >
        <label class="dl-chip">
          <input
            type="radio"
            name="notices-severity-filter"
            value="all"
            .checked=${live(activeFilter === 'all')}
            @change=${() => { this.severityFilter = 'all'; }}
          >${msg('All', {id: 'noticesDialog.filterAll'})}
        </label>
        ${presentSeverities.map((severity) => html`
          <label class="dl-chip">
            <input
              type="radio"
              name="notices-severity-filter"
              value=${severity}
              .checked=${live(activeFilter === severity)}
              @change=${() => { this.severityFilter = severity; }}
            >${severityLabel(severity)}
          </label>`)}
      </div>`;
  }

  #renderPanel(): TemplateResult {
    const store = this.handles.notices;
    const state = store.listState(this.tab);
    const items = store.notices(this.tab);
    const nextCursor = store.nextCursor(this.tab);
    const loadingMore = store.isLoadingMore(this.tab);

    if (state === 'loading' && items.length === 0) {
      return html`<p class="dl-note">${msg('Loading notices…', {id: 'noticesDialog.loading'})}</p>`;
    }
    if (state === 'error' && items.length === 0) {
      return html`
        <p class="dl-note">${msg('Could not load notices.', {id: 'noticesDialog.loadFailed'})}</p>
        <div>
          <button type="button" class="dl-btn" @click=${() => { void store.load(this.tab, getLocale()); }}>
            ${msg('Try again', {id: 'noticesDialog.retry'})}
          </button>
        </div>`;
    }
    if (items.length === 0) {
      return html`<p class="dl-note" data-empty>${this.tab === 'open'
        ? msg('Nothing waiting right now.', {id: 'noticesDialog.emptyOpen'})
        : msg('No resolved notices.', {id: 'noticesDialog.emptyResolved'})}</p>`;
    }

    const presentSeverities = this.tab === 'open'
      ? SEVERITY_ORDER.filter((sev) => items.some((n) => n.severity === sev))
      : [];
    const showFilter = this.tab === 'open' && presentSeverities.length > 1;
    const activeFilter: SeverityFilter = showFilter && this.severityFilter !== 'all'
      && presentSeverities.includes(this.severityFilter)
      ? this.severityFilter
      : 'all';
    const visibleItems = activeFilter === 'all'
      ? items
      : items.filter((n) => n.severity === activeFilter);

    return html`
      ${showFilter ? this.#renderSeverityFilter(presentSeverities, activeFilter) : nothing}
      <ul class="dl-list-card" role="list">
        ${repeat(visibleItems, (n) => n.noticeId, (n) => this.#renderRow(n))}
      </ul>
      ${nextCursor
        ? html`
          <button
            type="button"
            class="dl-text-action ${styles.loadMore}"
            data-load-more
            ?disabled=${loadingMore}
            @click=${() => { void store.loadMore(this.tab, getLocale()); }}
          >${loadingMore
            ? msg('Loading…', {id: 'noticesDialog.loadingMore'})
            : msg('Load more', {id: 'noticesDialog.loadMore'})}</button>`
        : nothing}`;
  }

  protected override render(): TemplateResult {
    if (!this.shown) return html``;
    const store = this.handles.notices;
    const openNotices = store.notices('open');
    const hasUnreadOpen = openNotices.length > 0 && (
      openNotices.some((n) => !n.read)
      || store.waitingCount > 0
      || store.summary.info > 0
    );
    const panelId = this.tab === 'open' ? 'notices-panel-open' : 'notices-panel-resolved';
    const tabId = this.tab === 'open' ? 'notices-tab-open' : 'notices-tab-resolved';

    return html`
      <dialog
        id="notices-dialog"
        class="confirm-dialog ${styles.dialog}"
        aria-labelledby="notices-dialog-title"
        @dl-toast-request=${this.#toastRequested}
      >
        <div class=${styles.frame}>
          <header class=${styles.header}>
            <h2 id="notices-dialog-title" class=${styles.title}>
              ${msg('Notices', {id: 'noticesDialog.title'})}
            </h2>
            <div class=${styles.headerActions}>
              ${this.tab === 'open' && hasUnreadOpen
                ? html`
                  <button
                    type="button"
                    class="dl-text-action"
                    data-mark-all-read
                    ?disabled=${store.markingAll}
                    @click=${() => { void this.#markAllRead(); }}
                  >${msg('Mark all read', {id: 'noticesDialog.markAllRead'})}</button>`
                : nothing}
              <button
                type="button"
                class="dl-icon-button"
                data-close-icon
                aria-label=${msg('Close', {id: 'noticesDialog.close'})}
                @click=${() => { this.close(); }}
              >${icon('close', {size: 'sm'})}</button>
            </div>
          </header>
          <div class=${styles.tabsWrap}>
            <div
              class="dl-tabs"
              role="tablist"
              aria-label=${msg('Notice state', {id: 'noticesDialog.tabsLabel'})}
              @keydown=${this.#onTabKeydown}
            >
              <button
                id="notices-tab-open"
                type="button"
                class="dl-tab"
                role="tab"
                aria-selected=${this.tab === 'open' ? 'true' : 'false'}
                aria-controls="notices-panel-open"
                tabindex=${this.tab === 'open' ? '0' : '-1'}
                @click=${() => { this.#selectTab('open'); }}
              >${msg('Open', {id: 'noticesDialog.tabOpen'})}</button>
              <button
                id="notices-tab-resolved"
                type="button"
                class="dl-tab"
                role="tab"
                aria-selected=${this.tab === 'resolved' ? 'true' : 'false'}
                aria-controls="notices-panel-resolved"
                tabindex=${this.tab === 'resolved' ? '0' : '-1'}
                @click=${() => { this.#selectTab('resolved'); }}
              >${msg('Resolved', {id: 'noticesDialog.tabResolved'})}</button>
            </div>
          </div>
          <div
            id=${panelId}
            class=${styles.body}
            role="tabpanel"
            aria-labelledby=${tabId}
          >
            ${this.#renderPanel()}
          </div>
          ${store.pushOffered
            ? html`
              <div class=${styles.pushStrip} data-push-control>
                <span id="notices-push-label" class=${styles.pushLabel}>
                  ${msg('Push to this device', {id: 'noticesDialog.pushLabel'})}
                </span>
                <button
                  type="button"
                  class="dl-switch dl-switch--dense"
                  role="switch"
                  data-push-switch
                  aria-checked=${String(store.pushSubscribed)}
                  aria-labelledby="notices-push-label"
                  ?disabled=${store.pushPending}
                  @click=${() => { void this.#togglePush(); }}
                ></button>
              </div>`
            : nothing}
          <div class="dl-dialog-actions ${styles.actions}">
            <button type="button" class="dl-btn" @click=${() => { this.close(); }}>
              ${msg('Close', {id: 'noticesDialog.close'})}
            </button>
          </div>
        </div>
        ${renderDialogToastRegions()}
      </dialog>`;
  }
}

customElements.define('dl-notices-dialog', DlNoticesDialog);

declare global {
  interface HTMLElementTagNameMap {
    'dl-notices-dialog': DlNoticesDialog;
  }
}
