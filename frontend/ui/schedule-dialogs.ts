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
import {createRef, ref, type Ref} from 'lit/directives/ref.js';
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
import {type ToastRequestDetail, toastRegionOf} from './toast.ts';
import {requestToast} from './toast-request.ts';

type PaneMode = 'detail' | 'new' | 'edit';

type DeleteConfirm =
  | {kind: 'single'; name: string}
  | {kind: 'clear-done'; count: number}
  | {kind: 'bulk'; count: number};

const BULK_CONCURRENCY = 4;

async function runBounded<T, R>(
  items: readonly T[],
  limit: number,
  work: (item: T) => Promise<R>,
): Promise<R[]> {
  const results: R[] = new Array<R>(items.length);
  let cursor = 0;
  const worker = async (): Promise<void> => {
    while (cursor < items.length) {
      const index = cursor;
      cursor += 1;
      const item = items[index];
      if (item !== undefined) results[index] = await work(item);
    }
  };
  await Promise.all(Array.from({length: Math.min(limit, items.length)}, () => worker()));
  return results;
}

export class DlScheduleDialogs extends LightElement {
  static properties = {
    handles: {attribute: false},
    mounted: {state: true},
    selectedId: {state: true},
    paneMode: {state: true},
    level: {state: true},
    formSession: {state: true},
    confirmDelete: {state: true},
    bulkBusy: {state: true},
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
  /** What the confirmation dialog is asking to delete (one Schedule, completed Schedules, or a batch). */
  declare confirmDelete: DeleteConfirm | null;
  /** True while a batch operation (Clear done, bulk pause/resume/delete) is running. */
  declare bulkBusy: boolean;

  /** Where focus returns when the workspace dialog closes. */
  #returnFocus: HTMLElement | null = null;
  /** Where focus returns when cancelling Form mode (New schedule or Edit). */
  #formReturnFocus: HTMLElement | null = null;
  readonly #phone = new MediaController(this, PHONE_DIALOG_MEDIA);
  /** Schedule IDs from the previous render, used to choose the next item when the selected one disappears. */
  #lastIds: string[] = [];
  #focusAfterDrop = false;
  readonly #dialogRef: Ref<HTMLDialogElement> = createRef();
  readonly #deleteDialogRef: Ref<HTMLDialogElement> = createRef();
  readonly #closeButtonRef: Ref<HTMLElement> = createRef();
  readonly #paneRef: Ref<HTMLElement> = createRef();
  readonly #paneTitleRef: Ref<HTMLElement> = createRef();
  readonly #paneBodyRef: Ref<HTMLElement> = createRef();
  readonly #listRef: Ref<DlScheduleList> = createRef();
  readonly #detailRef: Ref<DlScheduleDetail> = createRef();
  readonly #formRef: Ref<DlScheduleForm> = createRef();
  readonly #noticeToastRef: Ref<HTMLElementTagNameMap['dl-toast-region']> = createRef();
  readonly #errorToastRef: Ref<HTMLElementTagNameMap['dl-toast-region']> = createRef();

  constructor() {
    super();
    this.handles = productionHandles();
    this.#list()?.exitSelectMode();
    this.bulkBusy = false;
    this.confirmDelete = null;
    this.mounted = false;
    this.selectedId = null;
    this.paneMode = 'detail';
    this.level = 'list';
    this.formSession = 0;
    this.confirmDelete = null;
    this.bulkBusy = false;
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
    const schedules = store.orderedSchedules;
    const ids = schedules.map((schedule) => schedule.scheduleId);
    if (this.mounted && store.listState === 'ready') {
      const active = document.activeElement;
      const pane = this.#paneRef.value;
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
      this.#paneBodyRef.value?.scrollTo({top: 0});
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
    return this.#dialogRef.value ?? null;
  }

  #list(): DlScheduleList | null {
    return this.#listRef.value ?? null;
  }

  #detail(): DlScheduleDetail | null {
    return this.#detailRef.value ?? null;
  }

  #form(): DlScheduleForm | null {
    return this.#formRef.value ?? null;
  }

  #paneTitle(): HTMLElement | null {
    return this.#paneTitleRef.value ?? null;
  }

  #rowButton(scheduleId: string | null): HTMLElement | null {
    return this.#list()?.rowButton(scheduleId) ?? null;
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
        this.#formReturnFocus = ask.trigger ?? this.#list()?.actionControl('new') ?? null;
        this.formSession += 1;
        this.paneMode = 'new';
        this.level = 'pane';
        await this.updateComplete;
        this.#form()?.focusFirstField();
      }
      return;
    }

    if (ask.intent === 'clear-done') {
      return this.#clearDone(ask.trigger);
    }
    if (ask.intent === 'bulk-pause') {
      return this.#bulkSetPaused(ask.scheduleIds ?? [], true);
    }
    if (ask.intent === 'bulk-resume') {
      return this.#bulkSetPaused(ask.scheduleIds ?? [], false);
    }
    if (ask.intent === 'bulk-delete') {
      return this.#bulkDelete(ask.scheduleIds ?? [], ask.trigger);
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
            ?? this.#detail()?.actionControl('edit')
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
      this.#list()?.exitSelectMode();
    this.bulkBusy = false;
    this.confirmDelete = null;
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
    } else if (options.mode === 'detail' && !this.#phone.matches && store.listState === 'ready' && store.orderedSchedules.length > 0) {
      this.selectedId = store.orderedSchedules[0]?.scheduleId ?? null;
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
      showOwnedModal(this, dialog, {onScrimDismiss: true});
    }
    this.#focusEntry();
  }

  #focusEntry(): void {
    if (this.paneMode !== 'detail') {
      this.#form()?.focusFirstField();
      return;
    }
    if (!this.#phone.matches) {
      if (!this.#list()?.focusInitial({preferSelected: true})) this.#closeButtonRef.value?.focus();
    } else if (this.level === 'list') {
      if (!this.#list()?.focusInitial({preferSelected: false})) this.#closeButtonRef.value?.focus();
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
      const ordered = this.handles.schedules.orderedSchedules;
      if (this.#phone.matches) {
        this.level = 'list';
      } else if (this.selectedId === null && ordered.length > 0) {
        this.selectedId = ordered[0]?.scheduleId ?? null;
      }
    }
    await this.updateComplete;
    if (wasNew) {
      const target = trigger?.isConnected
        ? trigger
        : (this.#list()?.actionControl('new', {enabledOnly: true}) ?? this.#rowButton(this.selectedId));
      target?.focus();
    } else {
      const target = this.#detail()?.actionControl('edit')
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
        (this.#detail()?.actionControl('edit')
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
        (this.#detail()?.actionControl('edit')
          ?? this.#rowButton(result.scheduleId))?.focus();
      }
      return;
    }
    // `gone`: the edited Schedule no longer exists.
    this.paneMode = 'detail';
    const remaining = this.handles.schedules.orderedSchedules;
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
    for (const toast of [this.#noticeToastRef.value, this.#errorToastRef.value]) {
      if (!toast) continue;
      const notice = toast.visible && !toast.pending ? toast.request : null;
      if (notice && (notice.action || toast.tone === 'error')) {
        requestToast(this, {...notice, tone: toast.tone, action: notice.action && {...notice.action, focus: false}});
      }
    }
    this.#list()?.exitSelectMode();
    this.bulkBusy = false;
    this.confirmDelete = null;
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
    const dialog = this.#deleteDialogRef.value;
    if (signal.aborted || !dialog || this.bulkBusy || this.handles.schedules.isPending(schedule.scheduleId)) return;
    const returnControl = trigger ?? this.#detail()?.actionControl('delete') ?? null;
    this.confirmDelete = {kind: 'single', name: schedule.name};
    await this.updateComplete;
    const answer = await modalResult(this, dialog, () => {
      if (returnControl?.isConnected) returnControl.focus();
    }, signal);
    this.confirmDelete = null;
    if (answer !== 'delete' || signal.aborted) return;
    const outcome = await this.handles.schedules.remove(schedule.scheduleId);
    if (signal.aborted) return;
    if (outcome.kind === 'ok' || outcome.kind === 'gone') {
      this.handles.notices.onTargetDeleted('schedule', [schedule.scheduleId]);
    }
    if (this.#told(outcome, schedule, msg(str`Could not delete ${schedule.name}.`, {id: 'schedules.deleteFailed'}))) {
      this.#notify({message: msg(str`Deleted ${schedule.name}.`, {id: 'schedules.deleted'})});
    }
  }

  async #keepFocusInDialog(): Promise<void> {
    await this.updateComplete;
    const open = this.openDialog;
    if (!open) return;
    const active = document.activeElement;
    if (!(active instanceof HTMLElement) || !open.contains(active)) {
      await this.#list()?.focusEntry(this.selectedId);
    }
  }

  async #clearDone(trigger: HTMLElement | null): Promise<void> {
    const signal = this.lifetime;
    const store = this.handles.schedules;
    const dialog = this.#deleteDialogRef.value;
    if (signal.aborted || !dialog || this.bulkBusy) return;
    const completed = store.schedules.filter((schedule) => schedule.state === 'completed');
    if (completed.length === 0) return;
    const returnControl = trigger ?? this.#list()?.actionControl('clear-done') ?? null;
    this.confirmDelete = {kind: 'clear-done', count: completed.length};
    await this.updateComplete;
    const answer = await modalResult(this, dialog, () => {
      if (returnControl?.isConnected) returnControl.focus();
    }, signal);
    this.confirmDelete = null;
    if (answer !== 'delete' || signal.aborted) return;
    const ids = store.schedules.filter((schedule) => schedule.state === 'completed').map((schedule) => schedule.scheduleId);
    if (ids.length === 0) return;
    this.bulkBusy = true;
    let outcomes: ScheduleOutcome<null>[];
    try {
      outcomes = await runBounded(ids, BULK_CONCURRENCY, (id) => store.remove(id));
    } finally {
      this.bulkBusy = false;
    }
    if (signal.aborted) return;
    const clearedIds: string[] = [];
    let failed = 0;
    for (let i = 0; i < outcomes.length; i += 1) {
      const outcome = outcomes[i];
      if (outcome.kind === 'ok' || outcome.kind === 'gone') clearedIds.push(ids[i]);
      else failed += 1;
    }
    const cleared = clearedIds.length;
    if (cleared > 0) this.handles.notices.onTargetDeleted('schedule', clearedIds);
    if (failed === 0 && cleared > 0) {
      this.#notify({
        message: cleared === 1
          ? msg('Cleared 1 completed schedule.', {id: 'schedules.clearedDoneOne'})
          : msg(str`Cleared ${cleared} completed schedules.`, {id: 'schedules.clearedDoneMany'}),
      });
    } else if (failed > 0 && cleared > 0) {
      this.#notify({
        tone: 'error',
        message: msg(str`Cleared ${cleared} completed; ${failed} failed.`, {id: 'schedules.clearedDonePartial'}),
      });
    } else if (failed > 0) {
      this.#notify({
        tone: 'error',
        message: msg('Could not clear completed schedules.', {id: 'schedules.clearDoneFailed'}),
      });
    }
    await this.#keepFocusInDialog();
  }

  async #bulkSetPaused(scheduleIds: readonly string[], pause: boolean): Promise<void> {
    const signal = this.lifetime;
    const store = this.handles.schedules;
    if (signal.aborted || this.bulkBusy) return;
    const expectedState = pause ? 'active' : 'paused';
    const ids = scheduleIds.filter((id) => store.get(id)?.state === expectedState);
    if (ids.length === 0) return;
    this.bulkBusy = true;
    let results: {id: string; outcome: ScheduleOutcome<Schedule>}[];
    try {
      results = await runBounded(ids, BULK_CONCURRENCY, async (id) => ({
        id,
        outcome: await (pause ? store.pause(id) : store.resume(id)),
      }));
    } finally {
      this.bulkBusy = false;
    }
    if (signal.aborted) return;
    let changed = 0;
    let gone = 0;
    const failedIds: string[] = [];
    for (const {id, outcome} of results) {
      if (outcome.kind === 'ok') changed += 1;
      else if (outcome.kind === 'gone') gone += 1;
      else failedIds.push(id);
    }
    if (failedIds.length === 0) this.#list()?.exitSelectMode();
    else this.#list()?.retainSelection(new Set(failedIds));

    if (failedIds.length === 0 && changed > 0) {
      this.#notify({
        message: pause
          ? (changed === 1
            ? msg('Paused 1 schedule.', {id: 'schedules.bulkPausedOne'})
            : msg(str`Paused ${changed} schedules.`, {id: 'schedules.bulkPausedMany'}))
          : (changed === 1
            ? msg('Resumed 1 schedule.', {id: 'schedules.bulkResumedOne'})
            : msg(str`Resumed ${changed} schedules.`, {id: 'schedules.bulkResumedMany'})),
      });
    } else if (failedIds.length > 0 && changed > 0) {
      this.#notify({
        tone: 'error',
        message: pause
          ? msg(str`Paused ${changed}; ${failedIds.length} failed.`, {id: 'schedules.bulkPausedPartial'})
          : msg(str`Resumed ${changed}; ${failedIds.length} failed.`, {id: 'schedules.bulkResumedPartial'}),
      });
    } else if (failedIds.length > 0) {
      this.#notify({
        tone: 'error',
        message: pause
          ? msg('Could not pause selected schedules.', {id: 'schedules.bulkPauseFailed'})
          : msg('Could not resume selected schedules.', {id: 'schedules.bulkResumeFailed'}),
      });
    } else if (gone > 0) {
      this.#notify({
        tone: 'error',
        message: msg('Selected schedules no longer exist.', {id: 'schedules.bulkGone'}),
      });
    }
    await this.#keepFocusInDialog();
  }

  async #bulkDelete(scheduleIds: readonly string[], trigger: HTMLElement | null): Promise<void> {
    const signal = this.lifetime;
    const store = this.handles.schedules;
    const dialog = this.#deleteDialogRef.value;
    if (signal.aborted || !dialog || this.bulkBusy) return;
    const initialIds = scheduleIds.filter((id) => store.get(id) !== null);
    if (initialIds.length === 0) return;
    const returnControl = trigger ?? this.#list()?.actionControl('bulk-delete') ?? null;
    this.confirmDelete = {kind: 'bulk', count: initialIds.length};
    await this.updateComplete;
    const answer = await modalResult(this, dialog, () => {
      if (returnControl?.isConnected) returnControl.focus();
    }, signal);
    this.confirmDelete = null;
    if (answer !== 'delete' || signal.aborted) return;
    const ids = initialIds.filter((id) => store.get(id) !== null);
    if (ids.length === 0) {
      this.#list()?.exitSelectMode();
      await this.#keepFocusInDialog();
      return;
    }
    this.bulkBusy = true;
    let results: {id: string; outcome: ScheduleOutcome<null>}[];
    try {
      results = await runBounded(ids, BULK_CONCURRENCY, async (id) => ({
        id,
        outcome: await store.remove(id),
      }));
    } finally {
      this.bulkBusy = false;
    }
    if (signal.aborted) return;
    const deletedIds: string[] = [];
    const failedIds: string[] = [];
    for (const {id, outcome} of results) {
      if (outcome.kind === 'ok' || outcome.kind === 'gone') deletedIds.push(id);
      else failedIds.push(id);
    }
    const deleted = deletedIds.length;
    if (deleted > 0) this.handles.notices.onTargetDeleted('schedule', deletedIds);
    if (failedIds.length === 0) this.#list()?.exitSelectMode();
    else this.#list()?.retainSelection(new Set(failedIds));

    if (failedIds.length === 0 && deleted > 0) {
      this.#notify({
        message: deleted === 1
          ? msg('Deleted 1 schedule.', {id: 'schedules.bulkDeletedOne'})
          : msg(str`Deleted ${deleted} schedules.`, {id: 'schedules.bulkDeletedMany'}),
      });
    } else if (failedIds.length > 0 && deleted > 0) {
      this.#notify({
        tone: 'error',
        message: msg(str`Deleted ${deleted}; ${failedIds.length} failed.`, {id: 'schedules.bulkDeletedPartial'}),
      });
    } else if (failedIds.length > 0) {
      this.#notify({
        tone: 'error',
        message: msg('Could not delete selected schedules.', {id: 'schedules.bulkDeleteFailed'}),
      });
    }
    await this.#keepFocusInDialog();
  }

  #deleteDialogCopy(confirm: DeleteConfirm | null): {title: string; body: string; confirmLabel: string} {
    if (confirm?.kind === 'clear-done') {
      return {
        title: confirm.count === 1
          ? msg('Clear 1 completed schedule?', {id: 'schedules.clearDoneTitleOne'})
          : msg(str`Clear ${confirm.count} completed schedules?`, {id: 'schedules.clearDoneTitleMany'}),
        body: msg(
          'This deletes their schedule records and run logs. The conversations their runs wrote stay.',
          {id: 'schedules.clearDoneBody'},
        ),
        confirmLabel: msg('Clear done', {id: 'schedules.clearDoneConfirm'}),
      };
    }
    if (confirm?.kind === 'bulk') {
      return {
        title: confirm.count === 1
          ? msg('Delete 1 schedule?', {id: 'schedules.bulkDeleteTitleOne'})
          : msg(str`Delete ${confirm.count} schedules?`, {id: 'schedules.bulkDeleteTitleMany'}),
        body: msg(
          'This stops their future runs and deletes their history. The conversations their runs wrote stay.',
          {id: 'schedules.bulkDeleteBody'},
        ),
        confirmLabel: confirm.count === 1
          ? msg('Delete schedule', {id: 'schedules.deleteConfirm'})
          : msg('Delete schedules', {id: 'schedules.bulkDeleteConfirm'}),
      };
    }
    return {
      title: confirm?.kind === 'single'
        ? msg(str`Delete ${confirm.name}?`, {id: 'schedules.deleteTitle'})
        : msg('Delete this schedule?', {id: 'schedules.deleteTitleEmpty'}),
      body: msg(
        'This stops its future runs and deletes its history. The conversations its runs wrote stay.',
        {id: 'schedules.deleteBody'},
      ),
      confirmLabel: msg('Delete schedule', {id: 'schedules.deleteConfirm'}),
    };
  }

  #renderPaneBody(selectedSchedule: Schedule | null): TemplateResult {
    if (this.paneMode === 'new') {
      return html`
        <dl-schedule-form class=${styles.paneFormHost} ${ref(this.#formRef)} .handles=${this.handles}
          .schedule=${null} .sessionKey=${this.formSession}></dl-schedule-form>`;
    }
    if (this.paneMode === 'edit' && selectedSchedule !== null) {
      return html`
        <dl-schedule-form class=${styles.paneFormHost} ${ref(this.#formRef)} .handles=${this.handles}
          .schedule=${selectedSchedule} .sessionKey=${this.formSession}></dl-schedule-form>`;
    }
    if (selectedSchedule !== null) {
      return html`
        <dl-schedule-detail ${ref(this.#detailRef)} .handles=${this.handles} .scheduleId=${selectedSchedule.scheduleId}></dl-schedule-detail>`;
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
        <p class="dl-note ${styles.emptyBody}">${msg(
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
        ${ref(this.#dialogRef)}
        @cancel=${this.#cancelled} @close=${this.#closed}
        @dl-toast-request=${this.#toastRequested} @dl-schedule-form-done=${this.#formDone}>
        ${this.mounted ? html`
          <div class=${styles.frame} data-level=${this.level}>
            <dl-icon-button class="${styles.close} ${shared.iconAction}" name="close" size="sm"
              data-close ${ref(this.#closeButtonRef)} aria-label=${msg('Close', {id: 'scheduleDetail.close'})}
              @click=${this.#close}></dl-icon-button>
            <dl-schedule-list class=${styles.listCol} ${ref(this.#listRef)} .handles=${this.handles}
              .selectedId=${navSelectedId} .busy=${this.bulkBusy}></dl-schedule-list>
            <section class=${styles.pane} role="region" aria-labelledby="schedule-pane-title" ${ref(this.#paneRef)}>
              <header class=${styles.paneHeader}>
                <dl-icon-button class=${styles.back} name="previous" size="md" data-back
                  aria-label=${msg('Back', {id: 'schedules.back'})}
                  @click=${this.#back}></dl-icon-button>
                <div class=${styles.paneTitleGroup}>
                  <h3 id="schedule-pane-title" class="${styles.paneTitle} ${paneTitleQuiet ? 'dl-sr-only' : ''}"
                    tabindex="-1" ${ref(this.#paneTitleRef)}>${paneTitle}</h3>
                  ${paneBadge ? html`<span class="dl-tag ${styles.stateBadge}" data-pane-state-badge
                    data-tone=${paneBadge.tone}>${paneBadge.label}</span>` : nothing}
                </div>
              </header>
              <div class="${styles.paneBody} ${inForm ? styles.paneFill : ''}" data-pane-body ${ref(this.#paneBodyRef)}>
                ${this.#renderPaneBody(selectedSchedule)}
              </div>
            </section>
          </div>
          <dl-toast-region class="toast" ${ref(this.#noticeToastRef)}></dl-toast-region>
          <dl-toast-region class="toast" tone="error" ${ref(this.#errorToastRef)}></dl-toast-region>` : nothing}
        ${this.#renderDeleteDialog()}
      </dialog>`;
  }

  #renderDeleteDialog(): TemplateResult {
    const copy = this.#deleteDialogCopy(this.confirmDelete);
    return html`
      <dialog id="schedule-delete-dialog" class="confirm-dialog" aria-labelledby="schedule-delete-title"
        ${ref(this.#deleteDialogRef)}>
        <form method="dialog" novalidate>
          <h2 id="schedule-delete-title">${copy.title}</h2>
          <p>${copy.body}</p>
          <div class="dl-dialog-actions">
            <button type="submit" value="cancel">${msg('Cancel', {id: 'schedules.cancel'})}</button>
            <button type="submit" value="delete" class="dl-dialog-danger">${copy.confirmLabel}</button>
          </div>
        </form>
      </dialog>`;
  }
}

customElements.define('dl-schedule-dialogs', DlScheduleDialogs);

declare global {
  interface HTMLElementTagNameMap {
    'dl-schedule-dialogs': DlScheduleDialogs;
  }
}
