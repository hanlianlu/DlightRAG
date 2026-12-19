// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The detail view inside the Scheduled workspace's right pane: what a Schedule is, when it runs next or why it does
 * not, what it asks, the actions on it, and its recent runs.
 *
 * It follows the Schedule in the store, so a pause, a resume or an edit made from anywhere shows here at once. It
 * carries out nothing itself: an action is an intent that the workspace acts on. A run's Fire history is read here,
 * newest first and a page at a time, and any in-flight read is cancelled when the selected Schedule changes.
 */

import {msg, str} from '@lit/localize';
import {html, nothing, type PropertyValues, type TemplateResult} from 'lit';
import {createRef, ref, type Ref} from 'lit/directives/ref.js';
import {type CheckResult, listScheduleFires, type Schedule, type ScheduleFire} from '../api/schedules.ts';
import {ApiError} from '../api/wire.ts';
import {getLocale} from '../i18n/locale.ts';
import {dateTime} from '../lib/date-format.ts';
import {raise} from '../lib/dom.ts';
import {LatestRequest} from '../lib/latest-request.ts';
import {LightElement, StoreController} from '../lib/lit-host.ts';
import {describeCadence, nextRunText, slotText} from '../lib/schedule-cadence.ts';
import {browserZone} from '../lib/zoned-time.ts';
import {type AppHandles, productionHandles} from '../stores/app-handles.ts';
import styles from '../styles/schedule-dialogs.module.css';
import type {ScheduleIntent} from './schedule-section.ts';

/** A prompt longer than this is folded to a few lines until the reader asks for the rest. */
const FOLDED_PROMPT_CHARS = 280;
const FOLDED_PROMPT_LINES = 4;

type History =
  | {kind: 'loading'}
  | {kind: 'loaded'; items: readonly ScheduleFire[]; nextCursor: string | null}
  | {kind: 'failed'};

type Tone = 'live' | 'good' | 'bad' | 'quiet';

/** The states of a Fire that has a Run. */
const STARTED_RUN: ReadonlySet<ScheduleFire['state']> = new Set(['started', 'succeeded', 'failed', 'cancelled']);

function fireState(fire: ScheduleFire): {label: string; tone: Tone} {
  switch (fire.state) {
    case 'pending': return {label: msg('Starting', {id: 'schedules.fire.pending'}), tone: 'live'};
    case 'started': return {label: msg('Running', {id: 'schedules.fire.started'}), tone: 'live'};
    case 'succeeded': return {label: msg('Succeeded', {id: 'schedules.fire.succeeded'}), tone: 'good'};
    case 'failed': return {label: msg('Failed', {id: 'schedules.fire.failed'}), tone: 'bad'};
    case 'refused': return {label: msg('Refused', {id: 'schedules.fire.refused'}), tone: 'bad'};
    case 'cancelled': return {label: msg('Cancelled', {id: 'schedules.fire.cancelled'}), tone: 'quiet'};
    case 'skipped_busy': return {label: msg('Skipped, still busy', {id: 'schedules.fire.skippedBusy'}), tone: 'quiet'};
    case 'skipped_limit': return {label: msg('Skipped, at the run limit', {id: 'schedules.fire.skippedLimit'}), tone: 'quiet'};
    case 'skipped_standing': return {label: msg('Skipped, waiting for you to confirm', {id: 'schedules.fire.skippedStanding'}), tone: 'quiet'};
    case 'check_failed': return {label: msg('Check failed', {id: 'schedules.fire.checkFailed'}), tone: 'bad'};
    case 'missed':
      return {
        label: fire.missedCount !== null && fire.missedCount > 1
          ? msg(str`Missed ${fire.missedCount} times`, {id: 'schedules.fire.missedMany'})
          : msg('Missed', {id: 'schedules.fire.missed'}),
        tone: 'quiet',
      };
  }
}

/** What the latest check of a Schedule's command did, in the owner's words. */
function checkResult(result: CheckResult): string {
  switch (result) {
    case 'quiet': return msg('nothing printed', {id: 'scheduleDetail.checkQuiet'});
    case 'started': return msg('printed something and started a run', {id: 'scheduleDetail.checkStarted'});
    case 'held': return msg('printed something, which waits for a run to be allowed', {id: 'scheduleDetail.checkHeld'});
    case 'failed': return msg('failed', {id: 'scheduleDetail.checkFailed'});
    case 'skipped': return msg('not run', {id: 'scheduleDetail.checkSkipped'});
  }
}

/** Seconds of sandbox time as the whole minutes a day's allowance is read in; a part of a minute counts as one. */
function minutes(seconds: number): number {
  return Math.ceil(seconds / 60);
}

export class DlScheduleDetail extends LightElement {
  static properties = {
    handles: {attribute: false},
    scheduleId: {attribute: false},
    expanded: {state: true},
    history: {state: true},
  };

  declare handles: AppHandles;
  /** The Schedule shown, or null when nothing is selected. */
  declare scheduleId: string | null;
  /** The whole prompt shows, not its first lines. */
  declare expanded: boolean;
  declare history: History;

  readonly #reads = new LatestRequest();
  readonly #editButtonRef: Ref<HTMLButtonElement> = createRef();
  readonly #deleteButtonRef: Ref<HTMLButtonElement> = createRef();

  constructor() {
    super();
    this.handles = productionHandles();
    this.scheduleId = null;
    this.expanded = false;
    this.history = {kind: 'loading'};
    /** Store reads: the Schedule shown, and whether a command on it is in flight. */
    new StoreController(this, () => [this.handles.schedules]);
  }

  override disconnectedCallback(): void {
    this.#reads.cancel();
    super.disconnectedCallback();
  }

  protected override willUpdate(changed: PropertyValues<this>): void {
    if (changed.has('scheduleId')) {
      this.expanded = false;
      this.#reads.cancel();
      this.history = {kind: 'loading'};
      if (this.scheduleId !== null) void this.#read(null, true);
    }
  }

  get shows(): string | null {
    return this.scheduleId;
  }

  /** Read the history again, as after a run that has just added its newest line. */
  reload(): void {
    if (this.scheduleId !== null) void this.#read(null, false);
  }

  /** One of the detail view's own action buttons, for returning focus after editing or confirmation. */
  actionControl(action: 'edit' | 'delete'): HTMLElement | null {
    return (action === 'edit' ? this.#editButtonRef.value : this.#deleteButtonRef.value) ?? null;
  }

  /** Read one page of the Schedule's Fires: the first page replaces what was read, a later one follows it. */
  async #read(cursor: string | null, reset = false): Promise<void> {
    const scheduleId = this.scheduleId;
    if (scheduleId === null) return;
    const before = this.history;
    if (reset || (cursor === null && before.kind !== 'loaded')) this.history = {kind: 'loading'};
    const signal = this.#reads.start();
    try {
      const page = await listScheduleFires(scheduleId, cursor, signal);
      if (!this.#reads.isCurrent(signal)) return;
      const earlier = cursor !== null && before.kind === 'loaded' ? before.items : [];
      this.history = {kind: 'loaded', items: [...earlier, ...page.items], nextCursor: page.nextCursor};
    } catch (error) {
      if (!this.#reads.isCurrent(signal)) return;
      if (error instanceof ApiError && error.status === 404) this.handles.schedules.drop(scheduleId);
      else this.history = {kind: 'failed'};
    } finally {
      this.#reads.finish(signal);
    }
  }

  #ask(intent: ScheduleIntent, trigger?: EventTarget | null): void {
    if (this.scheduleId === null) return;
    raise(this, 'dl-schedule-intent', {
      intent,
      scheduleId: this.scheduleId,
      trigger: trigger instanceof HTMLElement ? trigger : null,
    });
  }

  #open(conversationId: string): void {
    raise(this, 'dl-conversation-select', {conversationId});
  }

  #when(schedule: Schedule): TemplateResult | typeof nothing {
    const locale = getLocale();
    switch (schedule.state) {
      case 'active': {
        if (schedule.nextFireAt === null) return nothing;
        const now = new Date();
        const mine = browserZone();
        return html`
          <p class=${styles.status} data-when>
            ${msg(str`Next run: ${nextRunText(schedule.nextFireAt, now, schedule.zone, locale)}`, {id: 'scheduleDetail.next'})}
            ${schedule.zone === mine ? nothing : html`<span class="dl-note">${
              msg(str`(your time ${slotText(schedule.nextFireAt, now, mine, locale)})`, {id: 'schedules.yourTime'})}</span>`}
            ${this.#why(schedule)}
          </p>`;
      }
      case 'paused':
        return html`
          <p class=${styles.status} data-when>${msg('Paused', {id: 'scheduleSection.paused'})}${
            schedule.pauseReason === null ? nothing : html`<span class="dl-note" data-pause-reason> · ${schedule.pauseReason}</span>`}${this.#why(schedule)}</p>`;
      case 'completed':
        return html`<p class=${styles.status} data-when>${msg('Done', {id: 'scheduleSection.done'})}${this.#why(schedule)}</p>`;
    }
  }

  /** The line the Schedule's own run gave for the last change it made to it: when it looks next, a pause, an end. It is the
   *  run's words, shown as text beside the state they explain. */
  #why(schedule: Schedule): TemplateResult | typeof nothing {
    return schedule.changeReason === null
      ? nothing
      : html`<span class="dl-note" data-change-reason> · ${schedule.changeReason}</span>`;
  }

  /** The command each slot runs in place of a run, shown whole and as text, with what its checks have done. A quiet
   *  check leaves no row below: it is the count and the time here. */
  #check(schedule: Schedule): TemplateResult | typeof nothing {
    const check = schedule.check;
    if (check === null) return nothing;
    const locale = getLocale();
    return html`
      <section class=${styles.section} data-check>
        <h4 class="dl-field-label">${msg('Check command', {id: 'scheduleDetail.check'})}</h4>
        <code class=${styles.command} data-check-command>${check.command}</code>
        <p class="dl-note" data-check-last>${
          check.lastAt === null || check.lastResult === null
            ? msg('It has not checked yet.', {id: 'scheduleDetail.checkNone'})
            : msg(str`Last check ${dateTime(check.lastAt.toISOString(), locale)}: ${checkResult(check.lastResult)}`, {id: 'scheduleDetail.checkLast'})
        }${check.lastNote === null ? nothing : html` · <span data-check-note>${check.lastNote}</span>`}</p>
        <p class="dl-note" data-check-today>${msg(str`${check.checksToday} checks today`, {id: 'scheduleDetail.checksToday'})} · ${
          msg(str`${minutes(check.secondsToday)} of ${minutes(check.limitSeconds)} minutes of sandbox time used`, {id: 'scheduleDetail.checkTime'})
        }</p>
      </section>`;
  }

  #prompt(schedule: Schedule): TemplateResult {
    const long = schedule.prompt.length > FOLDED_PROMPT_CHARS || schedule.prompt.split('\n').length > FOLDED_PROMPT_LINES;
    return html`
      <section class=${styles.section}>
        <h4 class="dl-field-label">${schedule.goalMaxRounds !== null
          ? msg('Goal objective', {id: 'schedules.objective'})
          : msg('Prompt', {id: 'schedules.prompt'})}</h4>
        <p class="${styles.promptText} ${long && !this.expanded ? styles.folded : ''}" data-prompt>${schedule.prompt}</p>
        ${long ? html`
          <button type="button" class="dl-text-action dl-text-action--disclosure" data-expand
            aria-expanded=${String(this.expanded)}
            @click=${() => { this.expanded = !this.expanded; }}>${
              this.expanded ? msg('Show less', {id: 'scheduleDetail.less'}) : msg('Show more', {id: 'scheduleDetail.more'})}</button>` : nothing}
      </section>`;
  }

  #actions(schedule: Schedule): TemplateResult {
    const pending = this.handles.schedules.isPending(schedule.scheduleId);
    const done = schedule.state === 'completed';
    const paused = schedule.state === 'paused';
    return html`
      <div class=${styles.buttons}>
        ${done ? nothing : html`
          <button type="button" class="dl-btn" data-action="run" ?disabled=${pending}
            @click=${(event: Event) => { this.#ask('run', event.currentTarget); }}>${
              msg('Run now', {id: 'scheduleSection.run'})}</button>
          <button type="button" class="dl-btn" data-action=${paused ? 'resume' : 'pause'} ?disabled=${pending}
            @click=${(event: Event) => { this.#ask(paused ? 'resume' : 'pause', event.currentTarget); }}>${
              paused ? msg('Resume', {id: 'scheduleSection.resume'}) : msg('Pause', {id: 'scheduleSection.pause'})}</button>
          <button type="button" class="dl-btn" data-action="edit" ${ref(this.#editButtonRef)} ?disabled=${pending}
            @click=${(event: Event) => { this.#ask('edit', event.currentTarget); }}>${
              msg('Edit', {id: 'scheduleSection.edit'})}</button>`}
        <button type="button" class="dl-btn dl-btn-danger-text" data-action="delete" ${ref(this.#deleteButtonRef)} ?disabled=${pending}
          @click=${(event: Event) => { this.#ask('delete', event.currentTarget); }}>${msg('Delete', {id: 'scheduleSection.delete'})}</button>
      </div>`;
  }

  #openLink(conversationId: string): TemplateResult {
    return html`
      <button type="button" class="dl-text-action ${styles.open}" data-open=${conversationId}
        @click=${() => { this.#open(conversationId); }}>${msg('Open', {id: 'scheduleDetail.open'})}</button>`;
  }

  /** What the run said of its own result: the line it told its owner, or, for a run that could have and did not, that
   *  there was nothing to report. A run that started nothing, or failed, says why in its reason instead. */
  #outcome(fire: ScheduleFire): TemplateResult | typeof nothing {
    if (fire.flagMessage !== null) {
      return html`
        <span class=${styles.outcome} data-outcome="told">
          <span class="dl-tag" data-tone="action">${msg('Told you', {id: 'scheduleDetail.told'})}</span>
          <span data-outcome-text>${fire.flagMessage}</span>
        </span>`;
    }
    if (fire.state === 'succeeded') {
      return html`<span class="dl-note ${styles.outcome}" data-outcome="nothing">${
        msg('Nothing to report', {id: 'scheduleDetail.nothing'})}</span>`;
    }
    return nothing;
  }

  /** That a check command or a call from outside started this run, and the first line of the text it was given: text
   *  that someone else wrote, shown as text. */
  #started(fire: ScheduleFire): TemplateResult | typeof nothing {
    // A Fire of either kind that started no run (it failed, was skipped or was refused) says why in its reason instead.
    if ((fire.origin !== 'check' && fire.origin !== 'external') || !STARTED_RUN.has(fire.state)) return nothing;
    return html`
      <span class=${styles.outcome} data-outcome=${fire.origin}>
        <span class="dl-tag">${fire.origin === 'check'
          ? msg('Started by a check', {id: 'scheduleDetail.startedByCheck'})
          : msg('Started by an outside call', {id: 'scheduleDetail.startedByCall'})}</span>
        ${fire.inputPreview === null ? nothing : html`<span class="dl-note" data-input-preview>${fire.inputPreview}</span>`}
      </span>`;
  }

  /** What the run decided about its Schedule's clock, with the reason it gave, in its own words. */
  #plan(fire: ScheduleFire, schedule: Schedule): TemplateResult | typeof nothing {
    const plan = fire.plan;
    if (plan === null) return nothing;
    const locale = getLocale();
    const at = plan.at === null ? '' : slotText(plan.at, new Date(), schedule.zone, locale);
    const what = plan.kind === 'next'
      ? msg(str`Next check ${at}`, {id: 'scheduleDetail.planNext'})
      : plan.kind === 'recurrence'
        ? msg(str`New recurrence, next check ${at}`, {id: 'scheduleDetail.planRecurrence'})
        : plan.kind === 'paused'
          ? msg('Paused it', {id: 'scheduleDetail.planPaused'})
          : plan.kind === 'check'
            ? msg('Changed its check command', {id: 'scheduleDetail.planCheck'})
            : plan.kind === 'watch'
              ? msg(str`Set a check command, next check ${at}`, {id: 'scheduleDetail.planWatch'})
              : msg('Ended it', {id: 'scheduleDetail.planEnded'});
    return html`
      <span class="dl-note ${styles.plan}" data-plan=${plan.kind}>${what} · <span data-plan-reason>${plan.reason}</span></span>`;
  }

  #fires(schedule: Schedule): TemplateResult {
    const history = this.history;
    if (history.kind === 'failed') {
      return html`
        <p class="dl-note" role="alert">${msg('Could not load the history.', {id: 'schedules.historyFailed'})}
          <button type="button" class="dl-text-action" @click=${() => { void this.#read(null, true); }}>${msg('Retry', {id: 'scheduleSection.retry'})}</button></p>`;
    }
    if (history.kind === 'loading') {
      return html`<p class="dl-note" role="status">${msg('Loading history…', {id: 'schedules.historyLoading'})}</p>`;
    }
    if (history.items.length === 0) return html`<p class="dl-note">${msg('It has not run yet.', {id: 'scheduleDetail.noRuns'})}</p>`;
    const locale = getLocale();
    return html`
      <ul class=${styles.fires} role="list" data-fires>
        ${history.items.map((fire) => {
          const state = fireState(fire);
          return html`
            <li class=${styles.fire} data-fire=${fire.state}>
              <span class=${styles.slot}>${dateTime(fire.slot.toISOString(), locale)}</span>
              <span class=${styles.state} data-tone=${state.tone}>${state.label}</span>
              ${fire.conversationId === null ? nothing : this.#openLink(fire.conversationId)}
              ${this.#started(fire)}
              ${this.#outcome(fire)}
              ${fire.reason === null ? nothing : html`<span class="dl-note ${styles.reason}">${fire.reason}</span>`}
              ${this.#plan(fire, schedule)}
            </li>`;
        })}
      </ul>
      ${history.nextCursor === null ? nothing : html`
        <button type="button" class="dl-btn ${styles.older}" data-older
          @click=${() => { void this.#read(history.nextCursor); }}>${msg('Show older', {id: 'schedules.older'})}</button>`}`;
  }

  protected override render(): TemplateResult | typeof nothing {
    const schedule = this.scheduleId === null ? null : this.handles.schedules.get(this.scheduleId);
    if (schedule === null) return nothing;
    return html`
      <div class=${styles.detail} data-detail=${schedule.scheduleId}>
        <div class=${styles.lead}>
          <p class=${styles.cadence} data-cadence>${describeCadence(schedule, getLocale())} · ${schedule.zone}</p>
          ${this.#when(schedule)}
          ${schedule.independent ? html`<p class="dl-note" data-independent>${msg('Each run is independent: it reads and contacts none of your other conversations.', {id: 'scheduleDetail.independent'})}</p>` : nothing}
          ${schedule.changedBy === 'agent' ? html`<p class="dl-note" data-changed-by>${msg('Last changed by the Agent.', {id: 'scheduleDetail.changedByAgent'})}</p>` : nothing}
          ${schedule.changedBy === 'system' ? html`<p class="dl-note" data-changed-by>${msg('Started by the deployment.', {id: 'scheduleDetail.changedBySystem'})}</p>` : nothing}
        </div>
        ${this.#prompt(schedule)}
        ${this.#check(schedule)}
        ${this.#actions(schedule)}
        <section class=${styles.section}>
          <h4 class="dl-field-label">${msg('Recent runs', {id: 'scheduleDetail.recent'})}</h4>
          ${this.#fires(schedule)}
        </section>
      </div>`;
  }
}

customElements.define('dl-schedule-detail', DlScheduleDetail);

declare global {
  interface HTMLElementTagNameMap {
    'dl-schedule-detail': DlScheduleDetail;
  }
}
