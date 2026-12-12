// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The Scheduled workspace: one modal dialog holding the Schedule list beside the active Schedule's detail or form,
 * plus the small confirmation dialog for deletion.
 *
 * The Scheduled row, the list, the detail view and the form only say what was asked (`dl-schedule-intent` /
 * `dl-schedule-form-done`); this carries it out, so every ask has one act and one set of words. On a desktop the
 * list column and the right pane sit side by side; on a phone the same markup is two levels (the list, then the
 * pane with a Back button). Notices show in toast regions owned by the dialog so they float above the scrim, and
 * any error or action toast still awaiting the reader when the dialog closes carries over to the shell.
 */

import {msg, str} from '@lit/localize';
import {html, nothing, type PropertyValues, type TemplateResult} from 'lit';
import type {Schedule, ScheduleFire} from '../api/schedules.ts';
import {icon} from '../design-system/index.ts';
import {PHONE_DIALOG_MEDIA} from '../lib/breakpoints.ts';
import {focusedElement} from '../lib/dom.ts';
import {LightElement, MediaController, StoreController} from '../lib/lit-host.ts';
import {type AppHandles, productionHandles} from '../stores/app-handles.ts';
import type {ScheduleOutcome} from '../stores/schedule-store.ts';
import styles from '../styles/schedule-dialogs.module.css';
import shared from '../styles/settings-page.module.css';
import {modalResult, publishModalState, showOwnedModal} from './modal.ts';
import './schedule-detail.ts';
import './schedule-form.ts';
import './schedule-list.ts';
import type {DlScheduleDetail} from './schedule-detail.ts';
import type {DlScheduleForm, ScheduleFormResult} from './schedule-form.ts';
import {type DlScheduleList, scheduleStateBadge} from './schedule-list.ts';
import type {ScheduleIntentDetail} from './schedule-section.ts';
import './toast.ts';
import {requestToast} from './toast-request.ts';
import {type ToastRequestDetail, toastRegionOf} from './toast.ts';

type PaneMode = 'detail' | 'new' | 'edit';

export class DlScheduleDialogs extends LightElement {
  static properties = {
    handles: {attribute: false},
    mounted: {state: true},
    selectedId: {state: true},
    paneMode: {state: true},
    level: {state: true},
    formSession: {state: true},
    deleting: {state: true},
  };

  declare handles: AppHandles;
  /** The workspace contents are mounted while the dialog is open (or about to open). */
  declare mounted: boolean;
  /** The Schedule selected for the right pane, or null when none is selected. */
  declare selectedId: string | null;
  /** What the right pane shows: a Schedule's detail, the create form, or the edit form. */
  declare paneMode: PaneMode;
  /** What a phone shows: the Schedule list, or the right pane (detail or form). */
  declare level: 'list' | 'pane';
  /** Incremented for each new form session so background store refreshes never reset edits. */
  declare formSession: number;
  /** The name of the Schedule the delete dialog is asking about, so its copy can name it. */
  declare deleting: string | null;

  /** Where focus returns when the workspace dialog closes. */
  #returnFocus: HTMLElement | null = null;
  /** Where focus returns when cancelling Form mode (New schedule or Edit). */
  #formReturnFocus: HTMLElement | null = null;
  readonly #phone = new MediaController(this, PHONE_DIALOG_MEDIA);
  /** Schedule IDs from the previous render, used to choose the next item when the selected one disappears. */
  #lastIds: string[] = [];
  #focusAfterDrop = false;

  constructor() {
    super();
    this.handles = productionHandles();
    this.mounted = false;
    this.selectedId = null;
    this.paneMode = 'detail';
    this.level = 'list';
    this.formSession = 0;
    this.deleting = null;
    /** Store reads: Schedules list, loading/error state, and live additions/removals. */
    new StoreController(this, () => [this.handles.schedules]);
  }

  override connectedCallback(): void {
    super.connectedCallback();
    // The list and detail view ask for actions the way the sidebar row does.
    this.addEventListener('dl-schedule-intent', (event) => {
      event.stopPropagation();
      void this.handle(event.detail);
    }, {signal: this.lifetime});
    // Opening a run's conversation closes the Scheduled workspace and lets the sidebar navigate.
    this.addEventListener('dl-conversation-select', () => {
      this.#dialog()?.close();
    }, {signal: this.lifetime});
  }

  protected override willUpdate(): void {
    const store = this.handles.schedules;
    const schedules = store.schedules;
    const ids = schedules.map((schedule) => schedule.scheduleId);
    if (this.mounted && store.listState === 'ready') {
      const active = document.activeElement;
      const pane = this.querySelector<HTMLElement>('[role="region"]');
      const focusInPane = active instanceof HTMLElement && Boolean(pane?.contains(active));
      const dialog = this.#dialog();
      const focusLost = !(active instanceof HTMLElement) || !dialog?.contains(active);

      if (this.selectedId !== null && store.get(this.selectedId) === null) {
        const oldIndex = this.#lastIds.indexOf(this.selectedId);
        const replacement = oldIndex >= 0
          ? (schedules[oldIndex]?.scheduleId ?? schedules[oldIndex - 1]?.scheduleId ?? schedules[0]?.scheduleId ?? null)
          : (schedules[0]?.scheduleId ?? null);
        if (this.paneMode === 'edit') this.paneMode = 'detail';
        if (this.#phone.matches && this.level === 'pane') {
          this.level = 'list';
          this.selectedId = null;
          this.#focusAfterDrop = true;
        } else {
          this.selectedId = this.#phone.matches ? null : replacement;
          if (focusInPane || focusLost) this.#focusAfterDrop = true;
        }
      } else if (this.selectedId === null && this.paneMode === 'detail' && !this.#phone.matches && schedules.length > 0) {
        this.selectedId = schedules[0]?.scheduleId ?? null;
      }
    }
    this.#lastIds = ids;
  }

  protected override updated(changed: PropertyValues<this>): void {
    if (changed.has('selectedId') || changed.has('paneMode')) {
      this.querySelector<HTMLElement>('[data-pane-body]')?.scrollTo({top: 0});
    }
    if (this.#focusAfterDrop) {
      this.#focusAfterDrop = false;
      void this.#list()?.focusEntry(this.selectedId);
    }
  }

  /** The dialog while it is showing, which holds the top layer: a notice is seen there and nowhere else. */
  get openDialog(): HTMLDialogElement | null {
    const dialog = this.#dialog();
    return dialog?.open ? dialog : null;
  }

  #dialog(): HTMLDialogElement | null {
    return this.querySelector<HTMLDialogElement>('#schedules-dialog');
  }

  #list(): DlScheduleList | null {
    return this.querySelector<DlScheduleList>('dl-schedule-list');
  }

  #detail(): DlScheduleDetail | null {
    return this.querySelector<DlScheduleDetail>('dl-schedule-detail');
  }

  #form(): DlScheduleForm | null {
    return this.querySelector<DlScheduleForm>('dl-schedule-form');
  }

  #paneTitle(): HTMLElement | null {
    return this.querySelector<HTMLElement>('#schedule-pane-title');
  }

  #rowButton(scheduleId: string | null): HTMLElement | null {
    if (scheduleId === null) return null;
    return this.querySelector<HTMLElement>(`dl-schedule-list [data-schedule-id="${CSS.escape(scheduleId)}"] button`);
  }

  /** Carry out what was asked of a Schedule or of the Scheduled workspace. */
  async handle(ask: ScheduleIntentDetail): Promise<void> {
    const store = this.handles.schedules;
    const isOpen = this.mounted && this.#dialog()?.open === true;

    if (ask.intent === 'list') {
      if (!isOpen) this.#returnFocus = ask.trigger ?? focusedElement();
      await this.#ensureOpen({mode: 'detail', scheduleId: null, level: 'list', refresh: true});
      return;
    }

    if (ask.intent === 'new') {
      if (!isOpen) {
        this.#returnFocus = ask.trigger ?? focusedElement();
        this.#formReturnFocus = null;
        await this.#ensureOpen({mode: 'new', scheduleId: null, level: 'pane', refresh: true});
      } else {
        this.#formReturnFocus = ask.trigger ?? this.querySelector<HTMLElement>('dl-schedule-list [data-new]');
        this.formSession += 1;
        this.paneMode = 'new';
        this.level = 'pane';
        await this.updateComplete;
        this.#form()?.focusFirstField();
      }
      return;
    }

    if (ask.scheduleId !== null && store.listState !== 'ready') {
      await (store.listState === 'idle' ? store.load() : store.refresh());
    }
    if (ask.scheduleId !== null && store.get(ask.scheduleId) === null && store.listState === 'ready' && !isOpen) {
      await store.refresh();
    }
    const schedule = ask.scheduleId === null ? null : store.get(ask.scheduleId);
    if (schedule === null) return;

    switch (ask.intent) {
      case 'open':
        if (!isOpen) {
          this.#returnFocus = ask.trigger ?? focusedElement();
          await this.#ensureOpen({mode: 'detail', scheduleId: schedule.scheduleId, level: 'pane', refresh: false});
        } else {
          this.selectedId = schedule.scheduleId;
          this.paneMode = 'detail';
          this.level = 'pane';
          if (this.#phone.matches) {
            await this.updateComplete;
            this.#paneTitle()?.focus();
          }
        }
        return;
      case 'edit':
        if (!isOpen) {
          this.#returnFocus = ask.trigger ?? focusedElement();
          this.#formReturnFocus = null;
          await this.#ensureOpen({mode: 'edit', scheduleId: schedule.scheduleId, level: 'pane', refresh: false});
        } else {
          this.#formReturnFocus = ask.trigger
            ?? this.querySelector<HTMLElement>('dl-schedule-detail [data-action="edit"]')
            ?? this.#rowButton(schedule.scheduleId);
          this.selectedId = schedule.scheduleId;
          this.formSession += 1;
          this.paneMode = 'edit';
          this.level = 'pane';
          await this.updateComplete;
          this.#form()?.focusFirstField();
        }
        return;
      case 'run': return this.#run(schedule);
      case 'pause': return this.#setPaused(schedule, true);
      case 'resume': return this.#setPaused(schedule, false);
      case 'delete': return this.#delete(schedule, ask.trigger);
    }
  }

  async #ensureOpen(options: {
    mode: PaneMode;
    scheduleId: string | null;
    level: 'list' | 'pane';
    refresh: boolean;
  }): Promise<void> {
    const signal = this.lifetime;
    if (signal.aborted) return;
    if (this.mounted && this.#dialog()?.open === false) {
      // A previous close event is still queued: reset cleanly before starting this session.
      this.mounted = false;
      await this.updateComplete;
      if (signal.aborted) return;
    }
    const store = this.handles.schedules;
    if (options.refresh) {
      void (store.listState === 'ready' ? store.refresh() : store.load());
    }
    this.paneMode = options.mode;
    if (options.mode !== 'detail') this.formSession += 1;
    if (options.scheduleId !== null) {
      this.selectedId = options.scheduleId;
    } else if (options.mode === 'detail' && !this.#phone.matches && store.listState === 'ready' && store.schedules.length > 0) {
      this.selectedId = store.schedules[0]?.scheduleId ?? null;
    } else {
      this.selectedId = null;
    }
    this.level = options.level;
    this.mounted = true;
    await this.updateComplete;
    if (signal.aborted) return;
    const dialog = this.#dialog();
    if (!dialog) return;
    if (!dialog.open) {
      dialog.returnValue = '';
      showOwnedModal(this, dialog);
    }
    this.#focusEntry();
  }

  #focusEntry(): void {
    if (this.paneMode !== 'detail') {
      this.#form()?.focusFirstField();
      return;
    }
    if (!this.#phone.matches) {
      (this.querySelector<HTMLElement>('dl-schedule-list .dl-nav-item[aria-current="page"]')
        ?? this.querySelector<HTMLElement>('dl-schedule-list [data-schedule-id] button')
        ?? this.querySelector<HTMLElement>('dl-schedule-list [data-new]:not(:disabled)')
        ?? this.querySelector<HTMLElement>('[data-close]'))?.focus();
    } else if (this.level === 'list') {
      (this.querySelector<HTMLElement>('dl-schedule-list [data-schedule-id] button')
        ?? this.querySelector<HTMLElement>('dl-schedule-list [data-new]:not(:disabled)')
        ?? this.querySelector<HTMLElement>('[data-close]'))?.focus();
    } else {
      this.#paneTitle()?.focus();
    }
  }

  async #cancelForm(): Promise<void> {
    if (this.paneMode === 'detail' || this.#form()?.saving) return;
    const wasNew = this.paneMode === 'new';
    const trigger = this.#formReturnFocus;
    this.#formReturnFocus = null;
    this.paneMode = 'detail';
    if (wasNew) {
      if (this.#phone.matches) {
        this.level = 'list';
      } else if (this.selectedId === null && this.handles.schedules.schedules.length > 0) {
        this.selectedId = this.handles.schedules.schedules[0]?.scheduleId ?? null;
      }
    }
    await this.updateComplete;
    if (wasNew) {
      const target = trigger?.isConnected
        ? trigger
        : (this.querySelector<HTMLElement>('dl-schedule-list [data-new]:not(:disabled)') ?? this.#rowButton(this.selectedId));
      target?.focus();
    } else {
      const target = this.querySelector<HTMLElement>('dl-schedule-detail [data-action="edit"]')
        ?? (trigger?.isConnected ? trigger : null)
        ?? this.#rowButton(this.selectedId)
        ?? this.#paneTitle();
      target?.focus();
    }
  }

  #formDone = async (event: CustomEvent<ScheduleFormResult>): Promise<void> => {
    event.stopPropagation();
    const result = event.detail;
    if (result.kind === 'cancel') {
      await this.#cancelForm();
      return;
    }
    this.#formReturnFocus = null;
    if (result.kind === 'saved') {
      this.selectedId = result.schedule.scheduleId;
      this.paneMode = 'detail';
      this.level = 'pane';
      await this.updateComplete;
      if (this.#phone.matches) {
        this.#paneTitle()?.focus();
      } else if (result.created) {
        this.#rowButton(result.schedule.scheduleId)?.focus();
      } else {
        (this.querySelector<HTMLElement>('dl-schedule-detail [data-action="edit"]')
          ?? this.#rowButton(result.schedule.scheduleId))?.focus();
      }
      return;
    }
    if (result.kind === 'unchanged') {
      this.selectedId = result.scheduleId;
      this.paneMode = 'detail';
      await this.updateComplete;
      if (this.#phone.matches) {
        this.#paneTitle()?.focus();
      } else {
        (this.querySelector<HTMLElement>('dl-schedule-detail [data-action="edit"]')
          ?? this.#rowButton(result.scheduleId))?.focus();
      }
      return;
    }
    // `gone`: the edited Schedule no longer exists.
    this.paneMode = 'detail';
    const remaining = this.handles.schedules.schedules;
    if (this.#phone.matches) {
      this.level = 'list';
      this.selectedId = null;
    } else {
      this.selectedId = remaining[0]?.scheduleId ?? null;
    }
    await this.updateComplete;
    await this.#list()?.focusEntry(this.selectedId);
  };

  #back = async (): Promise<void> => {
    if (this.paneMode !== 'detail') {
      await this.#cancelForm();
      return;
    }
    const leaving = this.selectedId;
    this.level = 'list';
    await this.updateComplete;
    await this.#list()?.focusEntry(leaving);
  };

  #close = (): void => {
    this.#dialog()?.close();
  };

  /** Escape in Form mode cancels the form while keeping the workspace open; otherwise it closes the workspace. */
  #cancelled = (event: Event): void => {
    if (event.target !== this.#dialog()) return;
    if (this.paneMode === 'detail') return;
    event.preventDefault();
    void this.#cancelForm();
  };

  #scrimClick = (event: MouseEvent): void => {
    if (event.target === this.#dialog()) this.#close();
  };

  /** Route a toast from the workspace itself into its open dialog region, or fall back to the shell. */
  #notify(detail: ToastRequestDetail): void {
    const dialog = this.openDialog;
    const toast = dialog ? toastRegionOf(dialog, detail.tone) : undefined;
    if (toast) {
      toast.show(detail);
      return;
    }
    requestToast(this, detail);
  }

  /** While the workspace is open its own region shows child notices above the scrim; otherwise the shell does. */
  #toastRequested = (event: CustomEvent<ToastRequestDetail>): void => {
    const dialog = this.openDialog;
    const toast = dialog ? toastRegionOf(dialog, event.detail.tone) : undefined;
    if (!toast) return;
    event.stopPropagation();
    toast.show(event.detail);
  };

  #closed = (event: Event): void => {
    if (event.target !== this.#dialog()) return;
    if (this.#dialog()?.open) return;
    // Carry over any error or action toast that still awaits the reader when the workspace closes.
    for (const toast of this.querySelectorAll('dl-toast-region')) {
      const notice = toast.visible && !toast.pending ? toast.request : null;
      if (notice && (notice.action || toast.tone === 'error')) {
        requestToast(this, {...notice, tone: toast.tone, action: notice.action && {...notice.action, focus: false}});
      }
    }
    this.mounted = false;
    this.selectedId = null;
    this.paneMode = 'detail';
    this.level = 'list';
    this.#formReturnFocus = null;
    publishModalState(this);
    const returnFocus = this.#returnFocus;
    this.#returnFocus = null;
    if (returnFocus?.isConnected) returnFocus.focus();
  };

  /** Tell the reader how a command ended when it did not end well; whether it did. */
  #told<T>(outcome: ScheduleOutcome<T>, schedule: Schedule, failure: string): outcome is {kind: 'ok'; value: T} {
    if (outcome.kind === 'gone') {
      this.#notify({
        tone: 'error',
        message: msg(str`${schedule.name} no longer exists, so it was removed from the list.`, {id: 'schedules.gone'}),
      });
    } else if (outcome.kind === 'failed') {
      this.#notify({tone: 'error', message: outcome.reason ?? failure});
    }
    return outcome.kind === 'ok';
  }

  async #setPaused(schedule: Schedule, pause: boolean): Promise<void> {
    const store = this.handles.schedules;
    this.#told(
      await (pause ? store.pause(schedule.scheduleId) : store.resume(schedule.scheduleId)),
      schedule,
      pause
        ? msg(str`Could not pause ${schedule.name}.`, {id: 'schedules.pauseFailed'})
        : msg(str`Could not resume ${schedule.name}.`, {id: 'schedules.resumeFailed'}),
    );
  }

  async #run(schedule: Schedule): Promise<void> {
    const outcome = await this.handles.schedules.run(schedule.scheduleId);
    if (!this.#told(outcome, schedule, msg(str`Could not run ${schedule.name}.`, {id: 'schedules.runFailed'}))) return;
    const fire: ScheduleFire = outcome.value;
    if (fire.state === 'pending' || fire.state === 'started') {
      this.#notify({message: msg(str`Started ${schedule.name}.`, {id: 'schedules.runStarted'})});
    } else {
      // A Fire that started nothing says why: the owner's own limit, a busy Run, an access they lost.
      this.#notify({
        tone: 'error',
        message: fire.reason ?? msg(str`${schedule.name} did not start.`, {id: 'schedules.runNotStarted'}),
      });
    }
    // The Fire is the newest line of the history the detail may be showing.
    if (this.paneMode === 'detail' && this.#detail()?.shows === schedule.scheduleId) this.#detail()?.reload();
  }

  async #delete(schedule: Schedule, trigger: HTMLElement | null): Promise<void> {
    const signal = this.lifetime;
    const dialog = this.querySelector<HTMLDialogElement>('#schedule-delete-dialog');
    if (signal.aborted || !dialog || this.handles.schedules.isPending(schedule.scheduleId)) return;
    const returnControl = trigger ?? this.querySelector<HTMLElement>('dl-schedule-detail [data-action="delete"]');
    this.deleting = schedule.name;
    await this.updateComplete;
    const answer = await modalResult(this, dialog, () => {
      if (returnControl?.isConnected) returnControl.focus();
    }, signal);
    this.deleting = null;
    if (answer !== 'delete' || signal.aborted) return;
    const outcome = await this.handles.schedules.remove(schedule.scheduleId);
    if (signal.aborted) return;
    if (this.#told(outcome, schedule, msg(str`Could not delete ${schedule.name}.`, {id: 'schedules.deleteFailed'}))) {
      this.#notify({message: msg(str`Deleted ${schedule.name}.`, {id: 'schedules.deleted'})});
    }
  }

  #renderPaneBody(selectedSchedule: Schedule | null): TemplateResult {
    if (this.paneMode === 'new') {
      return html`
        <dl-schedule-form class=${styles.paneFormHost} .handles=${this.handles}
          .schedule=${null} .sessionKey=${this.formSession}></dl-schedule-form>`;
    }
    if (this.paneMode === 'edit' && selectedSchedule !== null) {
      return html`
        <dl-schedule-form class=${styles.paneFormHost} .handles=${this.handles}
          .schedule=${selectedSchedule} .sessionKey=${this.formSession}></dl-schedule-form>`;
    }
    if (selectedSchedule !== null) {
      return html`
        <dl-schedule-detail .handles=${this.handles} .scheduleId=${selectedSchedule.scheduleId}></dl-schedule-detail>`;
    }
    const store = this.handles.schedules;
    if (store.listState !== 'ready') {
      return html`<div class=${styles.emptyPane} data-pane-placeholder></div>`;
    }
    const empty = store.schedules.length === 0;
    return html`
      <div class=${styles.emptyPane} data-pane-empty>
        <div class=${styles.emptyIcon} aria-hidden="true">${icon('clock', {size: 'md'})}</div>
        <p class=${styles.emptyTitle}>${empty
          ? msg('No schedules yet', {id: 'schedules.emptyPaneTitle'})
          : msg('Select a schedule', {id: 'schedules.selectPaneTitle'})}</p>
        <p class=${styles.emptyBody}>${msg(
          'Scheduled tasks run prompts or goals automatically on your cadence.',
          {id: 'schedules.emptyPaneBody'},
        )}</p>
      </div>`;
  }

  protected override render(): TemplateResult {
    const phone = this.#phone.matches;
    const store = this.handles.schedules;
    const selectedSchedule = this.selectedId === null ? null : store.get(this.selectedId);
    const inForm = this.paneMode === 'new' || (this.paneMode === 'edit' && selectedSchedule !== null);
    const navSelectedId = this.paneMode === 'new' || (phone && this.level === 'list') ? null : this.selectedId;

    const paneTitle = this.paneMode === 'new'
      ? msg('New schedule', {id: 'scheduleForm.titleNew'})
      : this.paneMode === 'edit' && selectedSchedule !== null
        ? msg('Edit schedule', {id: 'scheduleForm.titleEdit'})
        : selectedSchedule !== null
          ? selectedSchedule.name
          : msg('Schedule details', {id: 'schedules.paneTitleFallback'});
    const paneTitleQuiet = !inForm && selectedSchedule === null;
    const paneBadge = !inForm && selectedSchedule !== null ? scheduleStateBadge(selectedSchedule.state) : null;

    return html`
      <dialog id="schedules-dialog" class="schedules-dialog" aria-labelledby="schedules-title"
        @click=${this.#scrimClick} @cancel=${this.#cancelled} @close=${this.#closed}
        @dl-toast-request=${this.#toastRequested} @dl-schedule-form-done=${this.#formDone}>
        ${this.mounted ? html`
          <div class=${styles.frame} data-level=${this.level}>
            <dl-icon-button class="${styles.close} ${shared.iconAction}" name="close" size="sm"
              data-close aria-label=${msg('Close', {id: 'scheduleDetail.close'})}
              @click=${this.#close}></dl-icon-button>
            <dl-schedule-list class=${styles.listCol} .handles=${this.handles}
              .selectedId=${navSelectedId}></dl-schedule-list>
            <section class=${styles.pane} role="region" aria-labelledby="schedule-pane-title">
              <header class=${styles.paneHeader}>
                <dl-icon-button class=${styles.back} name="previous" size="md" data-back
                  aria-label=${msg('Back', {id: 'schedules.back'})}
                  @click=${this.#back}></dl-icon-button>
                <div class=${styles.paneTitleGroup}>
                  <h3 id="schedule-pane-title" class="${styles.paneTitle} ${paneTitleQuiet ? 'dl-sr-only' : ''}"
                    tabindex="-1">${paneTitle}</h3>
                  ${paneBadge ? html`<span class="dl-tag ${styles.stateBadge}" data-pane-state-badge
                    data-tone=${paneBadge.tone}>${paneBadge.label}</span>` : nothing}
                </div>
              </header>
              <div class="${styles.paneBody} ${inForm ? styles.paneFill : ''}" data-pane-body>
                ${this.#renderPaneBody(selectedSchedule)}
              </div>
            </section>
          </div>
          <dl-toast-region class="toast"></dl-toast-region>
          <dl-toast-region class="toast" tone="error"></dl-toast-region>` : nothing}
        <dialog id="schedule-delete-dialog" class="confirm-dialog" aria-labelledby="schedule-delete-title">
          <form method="dialog" novalidate>
            <h2 id="schedule-delete-title">${this.deleting
              ? msg(str`Delete ${this.deleting}?`, {id: 'schedules.deleteTitle'})
              : msg('Delete this schedule?', {id: 'schedules.deleteTitleEmpty'})}</h2>
            <p>${msg(
              'This stops its future runs and deletes its history. The conversations its runs wrote stay.',
              {id: 'schedules.deleteBody'},
            )}</p>
            <div class="dl-dialog-actions">
              <button type="submit" value="cancel">${msg('Cancel', {id: 'schedules.cancel'})}</button>
              <button type="submit" value="delete" class="dl-dialog-danger">${msg('Delete schedule', {id: 'schedules.deleteConfirm'})}</button>
            </div>
          </form>
        </dialog>
      </dialog>`;
  }
}

customElements.define('dl-schedule-dialogs', DlScheduleDialogs);

declare global {
  interface HTMLElementTagNameMap {
    'dl-schedule-dialogs': DlScheduleDialogs;
  }
}
