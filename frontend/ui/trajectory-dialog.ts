// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Wide Trajectory Inspector workspace dialog: causal Turn + Waterfall trajectory tree beside a
 *  structured Master-Detail Step Inspector and full-width Run Overview.
 *
 * Built exclusively from design-system primitives (`.dl-wide-dialog`, `dl-split-layout`,
 * `.dl-search-field`, `.dl-nav-item`, `.dl-tabs`, `.dl-chips`, `.dl-tag`, `.dl-aside`,
 * `.dl-callout`, `.dl-quote-card`, `.dl-action-row`, `.dl-empty-state`, `.dl-btn`, `.dl-icon-button`).
 */

import {msg, str} from '@lit/localize';
import {html, nothing, type TemplateResult} from 'lit';
import {live} from 'lit/directives/live.js';
import {createRef, ref, type Ref} from 'lit/directives/ref.js';
import {repeat} from 'lit/directives/repeat.js';
import type {
  ActivityEntryDetail,
  ActivityMessage,
  ActivityPage,
  AgentRunStatus,
  AnswerPresentation,
  RunOverview,
} from '../api/conversations.ts';
import {icon, isImeKey, rovingFocusKeydown} from '../design-system/index.ts';
import {getLocale} from '../i18n/locale.ts';
import {
  type ActivityCounts,
  type ActivityFilter,
  type ActivityStep,
  extractAgentspacePath,
  filterActivitySteps,
  joinActivity,
  mergeActivityMessages,
  projectActivity,
  summarizeActivitySteps,
} from '../lib/activity.ts';
import {type AgentId, agentIdOf, agentKey, agentOfRow, MAIN_AGENT, RUN_AGENT, sameAgent} from '../lib/agent-id.ts';
import {agentName, childDisplayTitle} from '../lib/agent-name.ts';
import {PHONE_DIALOG_MEDIA} from '../lib/breakpoints.ts';
import {elapsed, toolTime} from '../lib/date-format.ts';
import {focusedElement} from '../lib/dom.ts';
import {LightElement, MediaController} from '../lib/lit-host.ts';
import {KeysetPager} from '../lib/paged.ts';
import {runDurationMs, runTokens} from '../lib/run-overview.ts';
import {
  groupTrajectoryTurns,
  matchChildForTool,
  maxStepDurationMs,
  parseStructuredArgs,
  type TrajectoryEntry,
  type TrajectoryTurn,
  waterfallRatio,
} from '../lib/trajectory.ts';
import type {TracesSource} from '../stores/traces-source.ts';
import shared from '../styles/settings-page.module.css';
import styles from '../styles/trajectory-dialog.module.css';
import type {TraceOpenFileDetail} from './activity.ts';
import {agentGlyph} from './agent-status.ts';
import {publishModalState, showOwnedModal} from './modal.ts';
import './run-overview.ts';
import type {ListedChild} from './run-overview.ts';
import './toast.ts';
import {type ToastRequestDetail, toastRegionOf} from './toast.ts';
import {requestToast} from './toast-request.ts';
import {tokenCountLabel} from './token-count.ts';

const TREE_DEFAULT_WIDTH = 420;
const TREE_MIN_WIDTH = 300;
const TREE_MAX_WIDTH = 620;
const LIVE_FOLLOW_INTERVAL_MS = 1500;

export interface TrajectoryOpenOptions {
  readonly source: TracesSource;
  readonly agent: AgentId;
  readonly entries: readonly ListedChild[];
  readonly run: AgentRunStatus | null;
  readonly overview: RunOverview | null;
  readonly presentation: AnswerPresentation | null;
  readonly focusKey?: string | null;
  readonly focusSequence?: number | null;
  readonly trigger?: HTMLElement | null;
}

function formatCompactTokens(value: unknown): string | null {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) return null;
  if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(1)}M`;
  if (value >= 1_000) return `${(value / 1_000).toFixed(1)}k`;
  return String(Math.round(value));
}

function usageSummary(usage: Readonly<Record<string, unknown>> | null): string[] {
  if (usage === null) return [];
  const parts: string[] = [];
  const input = formatCompactTokens(usage.input_tokens ?? usage.prompt_tokens);
  const cached = formatCompactTokens(
    usage.cached_tokens ?? usage.cache_read_input_tokens ?? usage.cached_input_tokens,
  );
  const output = formatCompactTokens(usage.output_tokens ?? usage.completion_tokens);
  if (input !== null) parts.push(`${input} in`);
  if (cached !== null && cached !== '0') parts.push(`${cached} cached`);
  if (output !== null) parts.push(`${output} out`);
  return parts;
}

function stepMatchesQuery(entry: TrajectoryEntry, needle: string): boolean {
  if (needle === '') return true;
  const s = entry.step;
  if (entry.meta?.toolName?.toLowerCase().includes(needle)) return true;
  if (entry.displaySubject.toLowerCase().includes(needle)) return true;
  switch (s.kind) {
    case 'tool':
      return s.verb.toLowerCase().includes(needle)
        || s.subject.toLowerCase().includes(needle)
        || s.excerpt.toLowerCase().includes(needle)
        || s.full.toLowerCase().includes(needle);
    case 'thinking':
    case 'delivery':
    case 'compaction':
      return s.text.toLowerCase().includes(needle);
    case 'say':
    case 'brief':
      return s.text.toLowerCase().includes(needle) || (s.reasoning?.toLowerCase().includes(needle) ?? false);
    case 'instruction':
      return s.text.toLowerCase().includes(needle) || s.sender.toLowerCase().includes(needle);
  }
}

export class DlTrajectoryDialog extends LightElement {
  static properties = {
    mounted: {state: true},
    expanded: {state: true},
    treeWidth: {state: true},
    level: {state: true},
    rightMode: {state: true},
    detailTab: {state: true},
    activeAgent: {state: true},
    messages: {state: true},
    running: {state: true},
    loaded: {state: true},
    failed: {state: true},
    filter: {state: true},
    query: {state: true},
    selectedKey: {state: true},
    entries: {attribute: false},
    run: {attribute: false},
    overview: {attribute: false},
    presentation: {attribute: false},
  };

  declare mounted: boolean;
  declare expanded: boolean;
  declare treeWidth: number;
  declare level: 'list' | 'detail';
  declare rightMode: 'step' | 'overview';
  declare detailTab: 'structured' | 'raw';
  declare activeAgent: AgentId;
  declare messages: readonly ActivityMessage[];
  declare running: boolean;
  declare loaded: boolean;
  declare failed: boolean;
  declare filter: ActivityFilter;
  declare query: string;
  declare selectedKey: string | null;
  declare entries: readonly ListedChild[];
  declare run: AgentRunStatus | null;
  declare overview: RunOverview | null;
  declare presentation: AnswerPresentation | null;

  #source: TracesSource | null = null;
  #returnFocus: HTMLElement | null = null;
  #pendingFocusKey: string | null = null;
  #pendingFocusSequence: number | null = null;
  #focusAutoLoads = 0;
  #details = new Map<string, ActivityEntryDetail | 'loading' | 'failed'>();
  #detailAborts = new Map<string, AbortController>();
  #followTimer: ReturnType<typeof setTimeout> | null = null;
  #liveAbort: AbortController | null = null;
  #fetchedFilter: ActivityFilter = 'all';
  #serverCounts: ActivityCounts | null = null;
  readonly #phone = new MediaController(this, PHONE_DIALOG_MEDIA);
  readonly #dialogRef: Ref<HTMLDialogElement> = createRef();
  readonly #searchRef: Ref<HTMLInputElement> = createRef();
  readonly #detailPaneRef: Ref<HTMLElement> = createRef();
  readonly #noticeToastRef: Ref<HTMLElementTagNameMap['dl-toast-region']> = createRef();
  readonly #errorToastRef: Ref<HTMLElementTagNameMap['dl-toast-region']> = createRef();
  readonly #pager = new KeysetPager<ActivityPage>(
    (cursor, signal) => this.#source === null
      ? Promise.reject(new Error('No trace source'))
      : this.#source.activity(
        this.#agentWire(),
        cursor,
        signal,
        this.#fetchedFilter === 'all' ? undefined : this.#fetchedFilter,
      ),
    () => { this.requestUpdate(); },
  );

  constructor() {
    super();
    this.mounted = false;
    this.expanded = false;
    this.treeWidth = TREE_DEFAULT_WIDTH;
    this.level = 'list';
    this.rightMode = 'step';
    this.detailTab = 'structured';
    this.activeAgent = RUN_AGENT;
    this.messages = [];
    this.running = false;
    this.loaded = false;
    this.failed = false;
    this.filter = 'all';
    this.query = '';
    this.selectedKey = null;
    this.entries = [];
    this.run = null;
    this.overview = null;
    this.presentation = null;
  }

  override disconnectedCallback(): void {
    this.#stopFollow();
    this.#clearDetails();
    this.#pager.reset(null);
    super.disconnectedCallback();
  }

  get openDialog(): HTMLDialogElement | null {
    const dialog = this.#dialogRef.value;
    return dialog?.open ? dialog : null;
  }

  async open(options: TrajectoryOpenOptions): Promise<void> {
    const signal = this.lifetime;
    if (signal.aborted) return;
    if (!this.openDialog) {
      this.#returnFocus = options.trigger ?? focusedElement();
    }
    this.#source = options.source;
    this.activeAgent = options.agent;
    this.entries = options.entries;
    this.run = options.run;
    this.overview = options.overview;
    this.presentation = options.presentation;
    this.filter = 'all';
    this.query = '';
    this.rightMode = 'step';
    this.detailTab = 'structured';
    this.level = 'list';
    this.selectedKey = null;
    this.#pendingFocusKey = options.focusKey ?? null;
    this.#pendingFocusSequence = options.focusSequence ?? null;
    this.#focusAutoLoads = 0;
    this.mounted = true;
    await this.updateComplete;
    if (signal.aborted) return;
    const dialog = this.#dialogRef.value;
    if (!dialog) return;
    if (!dialog.open) {
      dialog.returnValue = '';
      showOwnedModal(this, dialog);
    }
    this.#searchRef.value?.focus();
    if (this.overview === null || this.#isRunActive()) {
      void this.#refreshGlobal(options.source, signal);
    }
    await this.#loadAgent(options.agent);
  }

  #isRunActive(): boolean {
    return this.running || this.run?.status === 'running';
  }

  async #refreshGlobal(source: TracesSource, signal: AbortSignal): Promise<void> {
    if (signal.aborted || !this.openDialog) return;
    const overviewPromise = source.overview(signal).catch(() => null);
    const pagePromise = this.run?.status === 'running'
      ? source.page(null, signal).catch(() => null)
      : Promise.resolve(null);
    const [nextOverview, rosterPage] = await Promise.all([overviewPromise, pagePromise]);
    if (signal.aborted || !this.openDialog || this.#source !== source) return;
    if (nextOverview !== null) this.overview = nextOverview;
    if (rosterPage !== null) {
      if (rosterPage.run !== null) this.run = rosterPage.run;
      const listed = rosterPage.children.filter(
        (child): child is ListedChild => typeof child.childSessionId === 'string' && child.childSessionId !== '',
      );
      if (rosterPage.nextCursor === null) {
        this.entries = listed;
      } else if (listed.length > 0) {
        const merged = new Map(this.entries.map((item) => [item.childSessionId, item]));
        for (const child of listed) merged.set(child.childSessionId, child);
        this.entries = [...merged.values()];
      }
    }
  }

  #agentWire(): string | null {
    return sameAgent(this.activeAgent, RUN_AGENT) ? null : agentKey(this.activeAgent);
  }

  #detailCacheKey(agent: AgentId, sequence: number): string {
    return `${agentKey(agent)}:${sequence}`;
  }

  #clearDetails(): void {
    for (const controller of this.#detailAborts.values()) controller.abort();
    this.#detailAborts.clear();
    this.#details.clear();
  }

  async #loadAgent(agent: AgentId, filter: ActivityFilter = 'all'): Promise<void> {
    this.#stopFollow();
    const agentChanged = !sameAgent(this.activeAgent, agent);
    this.activeAgent = agent;
    this.filter = filter;
    this.#fetchedFilter = filter;
    if (agentChanged) this.#serverCounts = null;
    this.messages = [];
    this.running = false;
    this.loaded = false;
    this.failed = false;
    this.selectedKey = null;
    this.#pager.reset(null);
    await this.#pager.start((page) => {
      this.messages = page.messages;
      this.running = page.running;
      if (page.counts) this.#serverCounts = page.counts;
      this.loaded = true;
      this.#selectInitialStep();
      if (this.#isRunActive() && this.openDialog) this.#scheduleFollow();
    }, () => {
      this.failed = true;
    });
  }

  #selectFilter(next: ActivityFilter): void {
    if (this.filter === next) return;
    if (this.#fetchedFilter === 'all' && !this.#pager.hasOlder && this.loaded) {
      this.filter = next;
      return;
    }
    void this.#loadAgent(this.activeAgent, next);
  }

  #stopFollow(): void {
    if (this.#followTimer !== null) {
      clearTimeout(this.#followTimer);
      this.#followTimer = null;
    }
    this.#liveAbort?.abort();
    this.#liveAbort = null;
  }

  #scheduleFollow(): void {
    if (this.#followTimer !== null || !this.#isRunActive() || !this.openDialog || !this.#source) return;
    this.#followTimer = setTimeout(() => {
      this.#followTimer = null;
      void this.#pollLive();
    }, LIVE_FOLLOW_INTERVAL_MS);
  }

  async #pollLive(): Promise<void> {
    const source = this.#source;
    if (!source || !this.#isRunActive() || !this.openDialog) return;
    const agent = this.activeAgent;
    const agentWire = this.#agentWire();
    this.#liveAbort?.abort();
    const controller = new AbortController();
    this.#liveAbort = controller;
    try {
      const globalRefresh = this.#refreshGlobal(source, controller.signal);
      if (this.running) {
        const held = this.messages.reduce((newest, message) => Math.max(newest, message.sequence), 0);
        const filterParam = this.#fetchedFilter === 'all' ? undefined : this.#fetchedFilter;
        if (held > 0 && source.since) {
          const delta = await source.since(agentWire, held, controller.signal, filterParam);
          if (controller.signal.aborted || !sameAgent(this.activeAgent, agent)) return;
          if (delta.counts) this.#serverCounts = delta.counts;
          const hadOnlyInitial = this.messages.length <= 1 && delta.messages.length > 0;
          if (delta.messages.length > 0) {
            this.messages = mergeActivityMessages(this.messages, delta.messages);
          }
          this.running = delta.running;
          if (this.selectedKey === null || hadOnlyInitial) {
            this.#selectInitialStep();
          }
        } else {
          const page = await source.activity(agentWire, null, controller.signal, filterParam);
          if (controller.signal.aborted || !sameAgent(this.activeAgent, agent)) return;
          if (page.counts) this.#serverCounts = page.counts;
          const joined = joinActivity(this.messages, page.messages);
          if (joined === null) this.#pager.reset(page.nextCursor);
          const nextMessages = joined ?? page.messages;
          const hadOnlyInitial = this.messages.length <= 1 && nextMessages.length > this.messages.length;
          this.messages = nextMessages;
          this.running = page.running;
          if (this.selectedKey === null || hadOnlyInitial) {
            this.#selectInitialStep();
          }
        }
      }
      await globalRefresh;
    } catch {
      // Transient poll errors retry on the next tick while the Run is still active.
    } finally {
      if (this.#liveAbort === controller) this.#liveAbort = null;
      if (this.#isRunActive() && this.openDialog && sameAgent(this.activeAgent, agent)) {
        this.#scheduleFollow();
      }
    }
  }

  #projectedSteps(): readonly ActivityStep[] {
    const activeEntry = sameAgent(this.activeAgent, RUN_AGENT)
      ? this.#source?.mainAgent(this.run) ?? null
      : this.entries.find((child) => sameAgent(agentOfRow(child), this.activeAgent)) ?? null;
    return projectActivity(this.messages, {
      objective: sameAgent(this.activeAgent, RUN_AGENT) ? '' : (activeEntry?.objective ?? ''),
      running: this.running,
      controls: [],
      brief: activeEntry?.summary ?? '',
      now: Date.now(),
    });
  }

  #selectInitialStep(): void {
    const steps = this.#projectedSteps();
    const turns = groupTrajectoryTurns(steps, this.messages);
    const allEntries = turns.flatMap((turn) => turn.entries);
    if (allEntries.length === 0) return;

    let target: TrajectoryEntry | undefined;
    if (this.#pendingFocusKey !== null) {
      target = allEntries.find((entry) => entry.step.key === this.#pendingFocusKey);
      this.#pendingFocusKey = null;
    } else if (this.#pendingFocusSequence !== null) {
      const seq = this.#pendingFocusSequence;
      target = allEntries.find((entry) => entry.resultSequence === seq)
        ?? allEntries.find((entry) => entry.sequence === seq);
      if (target === undefined && this.#pager.hasOlder && this.#focusAutoLoads < 5) {
        const oldest = this.messages.reduce(
          (min, message) => Math.min(min, message.sequence),
          Number.POSITIVE_INFINITY,
        );
        if (seq < oldest) {
          this.#focusAutoLoads += 1;
          void this.#pager.loadNext((page) => {
            if (page.counts) this.#serverCounts = page.counts;
            this.messages = mergeActivityMessages(page.messages, this.messages);
            this.#selectInitialStep();
          });
          return;
        }
      }
      this.#pendingFocusSequence = null;
    }
    if (target === undefined) {
      // Default to the first failed step if present, otherwise the most recent tool or step.
      target = allEntries.find((entry) => entry.step.kind === 'tool' && entry.step.state === 'failed')
        ?? [...allEntries].reverse().find((entry) => entry.step.kind === 'tool')
        ?? allEntries.at(-1);
    }
    if (target) {
      const targetKey = target.step.key;
      this.#selectEntry(target, {switchPhoneLevel: false});
      void this.updateComplete.then(() => {
        this.querySelector<HTMLElement>(`[data-trajectory-step="${CSS.escape(targetKey)}"]`)
          ?.scrollIntoView({block: 'nearest'});
      });
    }
  }

  #selectEntry(entry: TrajectoryEntry, options: {switchPhoneLevel?: boolean} = {}): void {
    this.selectedKey = entry.step.key;
    this.rightMode = 'step';
    this.detailTab = 'structured';
    if (options.switchPhoneLevel !== false) this.level = 'detail';
    this.#detailPaneRef.value?.scrollTo({top: 0});
    if (
      (entry.step.kind === 'tool' || entry.step.kind === 'thinking' || entry.step.kind === 'say')
      && entry.sequence !== null
    ) {
      this.#ensureEntryDetail(entry.sequence);
    }
  }

  #ensureEntryDetail(sequence: number): void {
    const source = this.#source;
    if (!source?.entryDetail) return;
    const agent = this.activeAgent;
    const cacheKey = this.#detailCacheKey(agent, sequence);
    const existing = this.#details.get(cacheKey);
    if (existing !== undefined && existing !== 'failed') return;
    const controller = new AbortController();
    this.#detailAborts.get(cacheKey)?.abort();
    this.#detailAborts.set(cacheKey, controller);
    this.#details.set(cacheKey, 'loading');
    this.requestUpdate();
    void source.entryDetail(this.#agentWire(), sequence, controller.signal).then(
      (detail) => {
        if (this.#detailAborts.get(cacheKey) !== controller) return;
        this.#detailAborts.delete(cacheKey);
        this.#details.set(cacheKey, detail);
        this.requestUpdate();
      },
      () => {
        if (this.#detailAborts.get(cacheKey) !== controller) return;
        this.#detailAborts.delete(cacheKey);
        this.#details.set(cacheKey, 'failed');
        this.requestUpdate();
      },
    );
  }

  #loadOlder = (): void => {
    void this.#pager.loadNext((page) => {
      if (page.counts) this.#serverCounts = page.counts;
      this.messages = mergeActivityMessages(page.messages, this.messages);
    });
  };

  #close = (): void => {
    this.#dialogRef.value?.close();
  };

  #scrimClick = (event: MouseEvent): void => {
    if (event.target === this.#dialogRef.value) this.#close();
  };

  #cancelled = (event: Event): void => {
    if (event.target !== this.#dialogRef.value) return;
    if (this.query.trim() !== '') {
      event.preventDefault();
      this.query = '';
      this.#searchRef.value?.focus();
    }
  };

  #closed = (event: Event): void => {
    if (event.target !== this.#dialogRef.value) return;
    if (this.#dialogRef.value?.open) return;
    this.#stopFollow();
    this.#clearDetails();
    this.#pager.reset(null);
    this.#source = null;
    this.mounted = false;
    this.expanded = false;
    this.level = 'list';
    this.query = '';
    this.filter = 'all';
    this.#fetchedFilter = 'all';
    this.#serverCounts = null;
    this.selectedKey = null;
    this.messages = [];
    publishModalState(this);
    const returnFocus = this.#returnFocus;
    this.#returnFocus = null;
    if (returnFocus?.isConnected) returnFocus.focus();
  };

  #dialogKeydown = (event: KeyboardEvent): void => {
    if (isImeKey(event)) return;
    if (event.key === '/' && !event.metaKey && !event.ctrlKey && !event.altKey) {
      const target = event.target as HTMLElement | null;
      const typing = target?.tagName === 'INPUT' || target?.tagName === 'TEXTAREA' || target?.isContentEditable;
      if (!typing) {
        event.preventDefault();
        this.#searchRef.value?.focus();
        this.#searchRef.value?.select();
      }
    }
  };

  #onTreeKeydown = (event: KeyboardEvent): void => {
    const buttons = Array.from(this.querySelectorAll<HTMLButtonElement>('[data-trajectory-step]'));
    if (buttons.includes(event.target as HTMLButtonElement)) {
      rovingFocusKeydown(event, buttons);
    }
  };

  #onTabKeydown = (event: KeyboardEvent): void => {
    const tabs = Array.from(this.querySelectorAll<HTMLButtonElement>('[data-detail-tab]'));
    if (tabs.includes(event.target as HTMLButtonElement)) {
      rovingFocusKeydown(event, tabs, {orientation: 'horizontal'});
    }
  };

  #notify(detail: ToastRequestDetail): void {
    const dialog = this.openDialog;
    const toast = dialog ? toastRegionOf(dialog, detail.tone) : undefined;
    if (toast) {
      toast.show(detail);
      return;
    }
    requestToast(this, detail);
  }

  #toastRequested = (event: CustomEvent<ToastRequestDetail>): void => {
    const dialog = this.openDialog;
    const toast = dialog ? toastRegionOf(dialog, event.detail.tone) : undefined;
    if (!toast) return;
    event.stopPropagation();
    toast.show(event.detail);
  };

  async #copyText(text: string): Promise<void> {
    try {
      await navigator.clipboard.writeText(text);
      this.#notify({tone: 'receipt', message: msg('Copied to clipboard.', {id: 'trajectory.copied'})});
    } catch {
      this.#notify({tone: 'error', message: msg('Could not copy text.', {id: 'trajectory.copyFailed'})});
    }
  }

  #openAgentspaceFile(path: string): void {
    const runId = this.#source?.runId ?? null;
    this.#close();
    this.dispatchEvent(new CustomEvent<TraceOpenFileDetail>('dl-trace-open-file', {
      bubbles: true,
      composed: true,
      detail: {runId, path},
    }));
  }

  #jumpToAgent(agent: AgentId, focusSequence: number | null = null): void {
    this.#pendingFocusSequence = focusSequence;
    this.#pendingFocusKey = null;
    this.#focusAutoLoads = 0;
    this.rightMode = 'step';
    this.query = '';
    if (sameAgent(this.activeAgent, agent) && this.loaded && this.#fetchedFilter === 'all') {
      this.filter = 'all';
      this.#selectInitialStep();
      return;
    }
    void this.#loadAgent(agent, 'all');
  }

  #renderTopbar(agentFailedCount: number): TemplateResult {
    const overview = this.overview;
    const runRunning = this.#isRunActive();
    const agentCount = overview
      ? overview.agents.length
      : (this.entries.length > 0 ? this.entries.length + 1 : 0);
    const duration = overview ? runDurationMs(overview, this.run, Date.now()) : null;
    const tokens = overview ? runTokens(overview).total : null;
    const globalFailed = overview ? overview.totals.marks.failed : agentFailedCount;
    const hasQuery = this.query.length > 0;
    return html`
      <header class=${styles.topbar}>
        <div class=${styles.titleGroup}>
          <dl-icon-button class="${styles.back} ${shared.iconAction}" name="previous" size="md"
            data-back aria-label=${msg('Back to trajectory', {id: 'trajectory.back'})}
            @click=${() => { this.level = 'list'; }}></dl-icon-button>
          <h2 id="trajectory-title" class=${styles.title}>
            ${msg('Trajectory Inspector', {id: 'trajectory.title'})}
          </h2>
        </div>

        <div class="dl-action-row ${styles.metricsRow}" data-trajectory-metrics>
          ${runRunning ? html`
            <span class="dl-tag" data-tone="action" data-trajectory-live>
              ${msg('Running', {id: 'agentSession.state.running'})}
            </span>` : nothing}
          ${agentCount > 1 ? html`
            <span class="dl-note" data-trajectory-agents>
              ${msg(str`${agentCount} agents`, {id: 'tracesPanel.overviewAgents'})}
            </span>` : nothing}
          ${overview ? html`
            <span class="dl-note" data-trajectory-steps>
              ${msg(str`${overview.totals.steps} steps`, {id: 'tracesPanel.overviewSteps'})}
            </span>` : nothing}
          ${duration !== null ? html`<span class="dl-note">${elapsed(duration, getLocale())}</span>` : nothing}
          ${tokens !== null ? html`<span class="dl-note">${tokenCountLabel(tokens)}</span>` : nothing}
          ${globalFailed > 0 ? html`
            <button
              type="button"
              class=${styles.failedBadgeBtn}
              data-jump-failed
              @click=${() => {
                if (agentFailedCount > 0) {
                  this.#selectFilter(this.filter === 'failed' ? 'all' : 'failed');
                  this.rightMode = 'step';
                } else if (overview !== null) {
                  this.rightMode = 'overview';
                  this.level = 'detail';
                  void this.updateComplete.then(() => {
                    this.querySelector<HTMLButtonElement>('dl-run-overview [data-overview-tab="quality"]')?.click();
                  });
                }
              }}
            >
              <span class="dl-tag" data-tone="alert">
                ${msg(str`${globalFailed} failed`, {id: 'trajectory.failedPill'})}
              </span>
            </button>` : nothing}
        </div>

        <div class="dl-search-field ${styles.searchWrap}">
          <span class="dl-search-field-icon" aria-hidden="true">${icon('search', {size: 'sm'})}</span>
          <input
            type="search"
            class="dl-input"
            data-trajectory-search
            ${ref(this.#searchRef)}
            aria-label=${msg('Filter steps in this agent', {id: 'trajectory.searchLabel'})}
            placeholder=${msg('Filter thinking, commands, tools, output…', {id: 'trajectory.searchPlaceholder'})}
            .value=${this.query}
            @input=${(event: Event) => { this.query = (event.target as HTMLInputElement).value; }}
          >
          <span class="dl-search-field-end">
            ${hasQuery
              ? html`<dl-icon-button class="dl-icon-button--dense ${shared.iconAction}" name="close" size="xs"
                  data-clear-search aria-label=${msg('Clear filter', {id: 'trajectory.clearSearch'})}
                  @click=${() => {
                    this.query = '';
                    this.#searchRef.value?.focus();
                  }}></dl-icon-button>`
              : html`<kbd class="dl-search-field-kbd" aria-hidden="true">/</kbd>`}
          </span>
        </div>

        <div class=${styles.topbarActions}>
          ${overview !== null ? html`
            <button
              type="button"
              class="dl-btn dl-btn-quiet"
              data-overview-toggle
              aria-pressed=${this.rightMode === 'overview' ? 'true' : 'false'}
              @click=${() => {
                this.rightMode = this.rightMode === 'overview' ? 'step' : 'overview';
                if (this.rightMode === 'overview') this.level = 'detail';
              }}
            >${msg('Run overview', {id: 'tracesPanel.overview'})}</button>` : nothing}
          <dl-icon-button class="${styles.expandBtn} ${shared.iconAction}"
            name=${this.expanded ? 'collapse' : 'expand'} size="sm"
            data-expand-toggle aria-pressed=${this.expanded ? 'true' : 'false'}
            aria-label=${this.expanded
              ? msg('Restore window size', {id: 'trajectory.restoreSize'})
              : msg('Expand workspace', {id: 'trajectory.expandWorkspace'})}
            @click=${() => { this.expanded = !this.expanded; }}></dl-icon-button>
          <dl-icon-button class=${shared.iconAction} name="close" size="sm"
            data-close aria-label=${msg('Close', {id: 'trajectory.close'})}
            @click=${this.#close}></dl-icon-button>
        </div>
      </header>`;
  }

  #renderAgentStrip(): TemplateResult | typeof nothing {
    if (this.entries.length === 0) return nothing;
    const lead = this.#source?.mainAgent(this.run) ?? null;
    const rollups = new Map((this.overview?.agents ?? []).map((item) => [item.agent, item]));
    const agentBadge = (key: string): TemplateResult | typeof nothing => {
      const rollup = rollups.get(key);
      if (!rollup || rollup.steps <= 0) return nothing;
      return html`
        <span class=${styles.chipCount} data-agent-chip-steps=${key}>${rollup.steps}</span>
        ${rollup.marks.failed > 0 ? html`
          <span class=${styles.chipFailed} data-agent-chip-failed=${key}
                aria-label=${msg(str`${rollup.marks.failed} failed`, {id: 'trajectory.failedPill'})}>
            · ${rollup.marks.failed}
          </span>` : nothing}
      `;
    };
    return html`
      <div class=${styles.agentStrip}>
        <div class="dl-chips ${styles.agentChips}" role="radiogroup"
             aria-label=${msg('Switch agent', {id: 'trajectory.switchAgent'})}>
          <label class="dl-chip">
            <input
              type="radio"
              name="trajectory-agent"
              value=${MAIN_AGENT}
              .checked=${live(sameAgent(this.activeAgent, RUN_AGENT))}
              @change=${() => { this.#jumpToAgent(RUN_AGENT); }}
            >
            <span class=${styles.agentChipLabel}>
              ${lead ? agentGlyph(lead) : nothing}
              <span class=${styles.agentChipText}>${agentName(RUN_AGENT)}</span>
              ${agentBadge(MAIN_AGENT)}
            </span>
          </label>
          ${this.entries.map((child) => {
            const id = agentOfRow(child);
            const selected = sameAgent(this.activeAgent, id);
            const label = childDisplayTitle(child.title, child.objective) || agentName(id);
            return html`
              <label class="dl-chip" title=${child.objective ?? label}>
                <input
                  type="radio"
                  name="trajectory-agent"
                  value=${child.childSessionId}
                  .checked=${live(selected)}
                  @change=${() => { this.#jumpToAgent(id); }}
                >
                <span class=${styles.agentChipLabel}>
                  ${agentGlyph(child)}
                  <span class=${styles.agentChipText}>${label}</span>
                  ${agentBadge(child.childSessionId)}
                </span>
              </label>`;
          })}
        </div>
      </div>`;
  }

  #stepDotState(step: ActivityStep): string {
    if (step.kind === 'tool') return step.state;
    if (step.kind === 'compaction') return 'compaction';
    if (step.kind === 'brief') return 'brief';
    return 'neutral';
  }

  #stepTitle(entry: TrajectoryEntry): string {
    const s = entry.step;
    switch (s.kind) {
      case 'tool':
        return entry.displaySubject ? `${s.verb} · ${entry.displaySubject}` : s.verb;
      case 'thinking':
        return entry.preview
          ? `${msg('Thinking', {id: 'activity.thinking'})} · ${entry.preview}`
          : msg('Thinking', {id: 'activity.thinking'});
      case 'say':
        return s.text.split('\n').find((line) => line.trim() !== '')?.trim()
          ?? msg('Said', {id: 'tracesPanel.searchSaid'});
      case 'brief':
        return sameAgent(this.activeAgent, RUN_AGENT)
          ? msg('Final answer', {id: 'activity.finalAnswer'})
          : msg('Brief', {id: 'activity.brief'});
      case 'instruction':
        return msg('Instruction', {id: 'tracesPanel.searchInstruction'});
      case 'delivery':
        return msg('Delivery note', {id: 'activity.deliveryNote'});
      case 'compaction':
        return s.coveredThrough !== null
          ? msg(str`Context compacted through step ${s.coveredThrough}`, {id: 'activity.compactedThrough'})
          : msg('Context compacted', {id: 'activity.compacted'});
    }
  }

  #renderTurn(turn: TrajectoryTurn, maxDuration: number): TemplateResult {
    const turnTime = turn.totalDurationMs !== null ? toolTime(turn.totalDurationMs, turn.runningCount > 0) : '';
    return html`
      <li class=${styles.turnBlock} data-turn-block=${turn.turnNumber ?? 'standalone'}>
        ${turn.turnNumber !== null ? html`
          <div class=${styles.turnHead}>
            <span class=${styles.turnBadge}>${msg(str`Turn ${turn.turnNumber}`, {id: 'activity.turn'})}</span>
            ${turn.toolCount >= 2 ? html`
              <span class="dl-tag">${msg(str`${turn.toolCount} parallel`, {id: 'trajectory.parallelTag'})}</span>
            ` : nothing}
            ${turn.failedCount > 0 ? html`
              <span class="dl-tag" data-tone="alert">
                ${msg(str`${turn.failedCount} failed`, {id: 'trajectory.failedPill'})}
              </span>` : nothing}
            ${turnTime !== '' ? html`<span class="dl-note ${styles.turnDuration}">${turnTime}</span>` : nothing}
          </div>` : nothing}
        <ol class=${styles.stepList} role="list">
          ${repeat(turn.entries, (entry) => entry.step.key, (entry) => {
            const s = entry.step;
            const selected = this.rightMode === 'step' && this.selectedKey === s.key;
            const duration = s.kind === 'tool' ? toolTime(s.durationMs, s.state === 'running') : '';
            const ratio = s.kind === 'tool' ? waterfallRatio(s.durationMs, maxDuration) : 0;
            const failed = s.kind === 'tool' && s.state === 'failed';
            const excerpt = s.kind === 'tool' ? s.excerpt : '';
            return html`
              <li>
                <button
                  type="button"
                  class="dl-nav-item ${styles.stepBtn}"
                  data-trajectory-step=${s.key}
                  data-kind=${s.kind}
                  aria-current=${selected ? 'page' : nothing}
                  @click=${() => { this.#selectEntry(entry); }}
                >
                  <span class=${styles.stepTop}>
                    <span class=${styles.stepDot} data-state=${this.#stepDotState(s)} aria-hidden="true"></span>
                    <span class=${styles.stepTitle} title=${s.kind === 'tool' ? s.subject : ''}>
                      ${this.#stepTitle(entry)}
                    </span>
                    ${duration !== '' ? html`
                      <span class=${styles.stepTiming}>
                        <span class="dl-note ${styles.stepDuration}">${duration}</span>
                        ${ratio > 0 ? html`
                          <span class=${styles.waterfallTrack} aria-hidden="true">
                            <span class=${styles.waterfallFill}
                              data-state=${failed ? 'failed' : 'ok'}
                              style=${`--wf: ${Math.round(ratio * 100)}%`}></span>
                          </span>` : nothing}
                      </span>` : nothing}
                  </span>
                  ${excerpt !== '' ? html`
                    <span class=${failed ? styles.stepSubFailed : `dl-note ${styles.stepSub}`}>
                      ${excerpt}
                    </span>` : nothing}
                </button>
              </li>`;
          })}
        </ol>
      </li>`;
  }

  #renderTree(
    turns: readonly TrajectoryTurn[],
    counts: ActivityCounts,
    localCounts: ActivityCounts,
    activeFilter: ActivityFilter,
    maxDuration: number,
  ): TemplateResult {
    const filters: {readonly key: ActivityFilter; readonly label: string; readonly count: number; readonly show: boolean}[] = [
      {key: 'all', label: msg('All', {id: 'trajectory.filterAll'}), count: counts.all, show: true},
      {key: 'tools', label: msg('Tools', {id: 'trajectory.filterTools'}), count: counts.tools, show: counts.tools > 0},
      {key: 'thinking', label: msg('Thinking', {id: 'trajectory.filterThinking'}), count: counts.thinking, show: counts.thinking > 0},
      {key: 'failed', label: msg('Failed', {id: 'trajectory.filterFailed'}), count: counts.failed, show: counts.failed > 0},
      {key: 'compaction', label: msg('Compacted', {id: 'trajectory.filterCompaction'}), count: counts.compaction, show: counts.compaction > 0},
    ];
    const loadedForFilter = localCounts[activeFilter];
    const totalForFilter = counts[activeFilter] > loadedForFilter ? counts[activeFilter] : null;
    return html`
      <aside class=${styles.treePane} slot="start"
             aria-label=${msg('Trajectory steps', {id: 'trajectory.treeLabel'})}>
        <div class=${styles.treeControls}>
          <div class="dl-chips" role="radiogroup" aria-label=${msg('Filter steps', {id: 'activity.filterAria'})}>
            ${filters.filter((item) => item.show).map((item) => html`
              <label class="dl-chip">
                <input
                  type="radio"
                  name="trajectory-filter"
                  value=${item.key}
                  .checked=${live(this.filter === item.key)}
                  @change=${() => { this.#selectFilter(item.key); }}
                >${item.label}
                <span class=${styles.chipCount}>${item.count}</span>
              </label>`)}
          </div>
          ${this.#pager.hasOlder ? html`
            <p class="dl-note ${styles.treeScopeNote}" data-trajectory-scope>
              ${totalForFilter !== null
                ? msg(str`Showing latest ${loadedForFilter} of ${totalForFilter} steps`, {id: 'activity.loadedOfTotal'})
                : msg(str`Showing latest ${loadedForFilter} steps (earlier steps not loaded)`, {id: 'activity.loadedPartial'})}
            </p>` : nothing}
        </div>

        <div class=${styles.treeScroll}>
          ${this.#pager.hasOlder ? html`
            <div class=${styles.olderRow}>
              <button
                type="button"
                class="dl-btn"
                ?disabled=${this.#pager.state === 'loading'}
                @click=${this.#loadOlder}
              >${this.#pager.state === 'loading'
                ? msg('Loading earlier steps…', {id: 'activity.loadingOlder'})
                : msg('Show earlier steps', {id: 'activity.loadOlder'})}</button>
            </div>` : nothing}
          ${!this.loaded
            ? html`
              <div class="dl-empty-state">
                ${this.failed
                  ? html`
                    <p class="dl-callout" data-tone="alert" role="alert">
                      ${msg('Activity could not be loaded.', {id: 'activity.loadFailed'})}
                    </p>
                    <button type="button" class="dl-btn" @click=${() => { void this.#loadAgent(this.activeAgent); }}>
                      ${msg('Retry', {id: 'activity.retry'})}
                    </button>`
                  : html`<p class="dl-note dl-empty-state-body">${msg('Loading activity…', {id: 'activity.loading'})}</p>`}
              </div>`
            : turns.length === 0
              ? html`
                <div class="dl-empty-state">
                  <p class="dl-note dl-empty-state-body">
                    ${this.query.trim() !== '' || this.filter !== 'all'
                      ? msg('No steps match the current filter.', {id: 'trajectory.noMatches'})
                      : msg('No activity yet.', {id: 'activity.none'})}
                  </p>
                </div>`
              : html`
                <ol class=${styles.turnList} role="list" @keydown=${this.#onTreeKeydown}>
                  ${turns.map((turn) => this.#renderTurn(turn, maxDuration))}
                </ol>`}
        </div>
      </aside>`;
  }

  #renderToolDetail(entry: TrajectoryEntry): TemplateResult {
    const step = entry.step as Extract<ActivityStep, {kind: 'tool'}>;
    const cacheKey = entry.sequence !== null ? this.#detailCacheKey(this.activeAgent, entry.sequence) : null;
    const detailState = cacheKey !== null ? this.#details.get(cacheKey) : undefined;
    const loadedDetail = detailState !== undefined && detailState !== 'loading' && detailState !== 'failed'
      ? detailState
      : null;
    const call = loadedDetail
      ? ((entry.callId ? loadedDetail.toolCalls.find((item) => item.id === entry.callId) : undefined)
        ?? loadedDetail.toolCalls.find((item) => item.name === entry.meta?.toolName)
        ?? loadedDetail.toolCalls[0]
        ?? null)
      : null;
    const parsedArgs = parseStructuredArgs(entry.meta?.toolName, call?.arguments);
    const pills = usageSummary(loadedDetail?.usage ?? null);
    const targetPath = extractAgentspacePath(entry.meta?.toolName, step.subject, call?.arguments);
    const matchedChild = matchChildForTool(entry.meta?.toolName, step.subject, step.full, this.entries);
    const duration = toolTime(step.durationMs, step.state === 'running');
    const outputText = step.full.trim() !== '' ? step.full : step.excerpt;

    return html`
      <div class=${styles.detailInner} data-trajectory-detail=${step.key}>
        <header class=${styles.detailHeader}>
          <div class=${styles.detailTitleRow}>
            <h3 class=${styles.detailHeading}>${entry.displaySubject || step.verb}</h3>
            <div class=${styles.detailActions}>
              ${matchedChild !== null ? html`
                <button type="button" class="dl-btn" data-drill-subagent=${matchedChild.childSessionId}
                  @click=${() => { this.#jumpToAgent(agentOfRow(matchedChild)); }}>
                  ${msg('Open subagent trajectory', {id: 'trajectory.openSubagent'})}
                </button>` : nothing}
              ${targetPath !== null ? html`
                <button type="button" class="dl-btn" data-open-agentspace-file
                  @click=${() => { this.#openAgentspaceFile(targetPath); }}>
                  ${icon('agentspace', {size: 'xs'})}
                  <span>${msg(str`Open ${targetPath}`, {id: 'trajectory.openFile'})}</span>
                </button>` : nothing}
            </div>
          </div>

          <div class=${styles.detailBadges}>
            ${entry.meta?.turn ? html`<span class="dl-tag ${styles.monoTag}">${msg(str`Turn ${entry.meta.turn}`, {id: 'activity.turn'})}</span>` : nothing}
            ${entry.meta?.toolName ? html`<span class="dl-tag ${styles.monoTag}">${entry.meta.toolName}</span>` : nothing}
            <span class="dl-tag" data-tone=${step.state === 'failed' ? 'alert' : step.state === 'running' ? 'action' : 'active'}>
              ${step.state === 'failed'
                ? msg('Failed', {id: 'agentSession.state.failed'})
                : step.state === 'running'
                  ? msg('Running', {id: 'agentSession.state.running'})
                  : msg('Done', {id: 'agentSession.state.done'})}
            </span>
            ${duration !== '' ? html`<span class="dl-tag ${styles.monoTag}">${duration}</span>` : nothing}
            ${pills.map((pill) => html`<span class="dl-tag ${styles.monoTag}">${pill}</span>`)}
          </div>

          <div class="dl-tabs" role="tablist" aria-label=${msg('Step detail view', {id: 'trajectory.detailViewAria'})}
               @keydown=${this.#onTabKeydown}>
            <button type="button" class="dl-tab" role="tab" data-detail-tab="structured"
              tabindex=${this.detailTab === 'structured' ? '0' : '-1'}
              aria-selected=${this.detailTab === 'structured' ? 'true' : 'false'}
              @click=${() => { this.detailTab = 'structured'; }}>
              ${msg('Structured', {id: 'trajectory.tabStructured'})}
            </button>
            <button type="button" class="dl-tab" role="tab" data-detail-tab="raw"
              tabindex=${this.detailTab === 'raw' ? '0' : '-1'}
              aria-selected=${this.detailTab === 'raw' ? 'true' : 'false'}
              @click=${() => { this.detailTab = 'raw'; }}>
              ${msg('Raw payload', {id: 'trajectory.tabRaw'})}
            </button>
          </div>
        </header>

        ${detailState === 'loading' ? html`
          <p class="dl-note" role="status">${msg('Loading step details…', {id: 'activity.loadingDetail'})}</p>
        ` : nothing}
        ${detailState === 'failed' ? html`
          <p class="dl-callout" data-tone="alert" role="alert">
            ${msg('Step arguments could not be loaded.', {id: 'activity.detailFailed'})}
          </p>` : nothing}

        ${this.detailTab === 'raw' ? html`
          ${parsedArgs.raw !== '' ? html`
            <section class=${styles.sectionBlock}>
              <div class=${styles.sectionHead}>
                <h4 class=${styles.sectionLabel}>${msg('Arguments', {id: 'activity.arguments'})}</h4>
                <button type="button" class="dl-text-action" data-copy-raw-args
                  @click=${() => { void this.#copyText(parsedArgs.raw); }}>
                  ${icon('copy', {size: 'xs'})}
                  <span>${msg('Copy', {id: 'activity.copyArgs'})}</span>
                </button>
              </div>
              <pre class=${styles.codeBlock} tabindex="0">${parsedArgs.raw}</pre>
            </section>` : nothing}
          <section class=${styles.sectionBlock}>
            <div class=${styles.sectionHead}>
              <h4 class=${styles.sectionLabel}>${msg('Output', {id: 'trajectory.output'})}</h4>
              ${outputText !== '' ? html`
                <button type="button" class="dl-text-action" data-copy-output
                  @click=${() => { void this.#copyText(outputText); }}>
                  ${icon('copy', {size: 'xs'})}
                  <span>${msg('Copy', {id: 'activity.copyArgs'})}</span>
                </button>` : nothing}
            </div>
            <pre class=${styles.codeBlock} tabindex="0">${outputText || msg('No output.', {id: 'activity.noOutput'})}</pre>
          </section>
        ` : html`
          ${parsedArgs.codeBlock !== null ? html`
            <section class=${styles.sectionBlock} data-structured-command>
              <div class=${styles.sectionHead}>
                <h4 class=${styles.sectionLabel}>${msg('Command / Script', {id: 'trajectory.command'})}</h4>
                <button type="button" class="dl-text-action" data-copy-command
                  @click=${() => { void this.#copyText(parsedArgs.codeBlock?.code ?? ''); }}>
                  ${icon('copy', {size: 'xs'})}
                  <span>${msg('Copy', {id: 'activity.copyArgs'})}</span>
                </button>
              </div>
              <pre class=${styles.codeBlock} tabindex="0">${parsedArgs.codeBlock.code}</pre>
            </section>` : nothing}

          ${parsedArgs.fields.length > 0 ? html`
            <section class=${styles.sectionBlock}>
              <h4 class=${styles.sectionLabel}>${msg('Parameters', {id: 'trajectory.parameters'})}</h4>
              <dl class="dl-aside dl-aside--terms">
                ${parsedArgs.fields.map((field) => html`
                  <dt>${field.key}</dt>
                  <dd class=${styles.paramValue}>${field.value}</dd>`)}
              </dl>
            </section>` : nothing}

          ${parsedArgs.blocks.map((block) => html`
            <section class=${styles.sectionBlock}>
              <div class=${styles.sectionHead}>
                <h4 class=${styles.sectionLabel}>${block.key}</h4>
                <button type="button" class="dl-text-action"
                  @click=${() => { void this.#copyText(block.text); }}>
                  ${icon('copy', {size: 'xs'})}
                  <span>${msg('Copy', {id: 'activity.copyArgs'})}</span>
                </button>
              </div>
              <pre class=${styles.codeBlock} tabindex="0">${block.text}</pre>
            </section>`)}

          <section class=${styles.sectionBlock}>
            <div class=${styles.sectionHead}>
              <h4 class=${styles.sectionLabel}>${msg('Output', {id: 'trajectory.output'})}</h4>
              ${outputText !== '' ? html`
                <button type="button" class="dl-text-action" data-copy-output
                  @click=${() => { void this.#copyText(outputText); }}>
                  ${icon('copy', {size: 'xs'})}
                  <span>${msg('Copy', {id: 'activity.copyArgs'})}</span>
                </button>` : nothing}
            </div>
            ${step.state === 'failed' ? html`
              <p class="dl-callout" data-tone="alert" role="status">
                ${step.excerpt || msg('Tool call failed.', {id: 'trajectory.toolFailed'})}
              </p>` : nothing}
            <pre class=${styles.codeBlock} tabindex="0">${outputText || msg('No output.', {id: 'activity.noOutput'})}</pre>
          </section>
        `}
      </div>`;
  }

  #stepKindLabel(kind: ActivityStep['kind']): string {
    switch (kind) {
      case 'thinking':
        return msg('Thinking', {id: 'activity.thinking'});
      case 'say':
        return msg('Assistant', {id: 'trajectory.kindSay'});
      case 'brief':
        return sameAgent(this.activeAgent, RUN_AGENT)
          ? msg('Final answer', {id: 'activity.finalAnswer'})
          : msg('Brief', {id: 'activity.brief'});
      case 'instruction':
        return msg('Instruction', {id: 'tracesPanel.searchInstruction'});
      case 'delivery':
        return msg('Delivery note', {id: 'activity.deliveryNote'});
      case 'compaction':
        return msg('Context compacted', {id: 'activity.compacted'});
      case 'tool':
        return msg('Tools', {id: 'trajectory.filterTools'});
    }
  }

  #renderDetailPane(allEntries: readonly TrajectoryEntry[]): TemplateResult {
    if (this.rightMode === 'overview' && this.overview !== null) {
      return html`
        <section class=${styles.detailPane} slot="end" ${ref(this.#detailPaneRef)}
                 aria-label=${msg('Run overview', {id: 'tracesPanel.overview'})}>
          <div class=${styles.detailInner}>
            <dl-run-overview
              .overview=${this.overview}
              .loading=${false}
              .failed=${false}
              .entries=${this.entries}
              .lead=${this.#source?.mainAgent(this.run) ?? null}
              .run=${this.run}
              .presentation=${this.presentation}
              .selected=${agentKey(this.activeAgent)}
              @dl-run-agent-select=${(event: CustomEvent<{agent: string}>) => {
                this.#jumpToAgent(agentIdOf(event.detail.agent));
              }}
              @dl-run-finding-select=${(event: CustomEvent<{agent: string; sequence: number}>) => {
                this.#jumpToAgent(agentIdOf(event.detail.agent), event.detail.sequence);
              }}
            ></dl-run-overview>
          </div>
        </section>`;
    }

    const selected = this.selectedKey !== null
      ? allEntries.find((entry) => entry.step.key === this.selectedKey) ?? null
      : null;

    if (selected === null) {
      return html`
        <section class=${styles.detailPane} slot="end" ${ref(this.#detailPaneRef)}
                 aria-label=${msg('Step detail', {id: 'trajectory.detailLabel'})}>
          <div class="dl-empty-state">
            <p class="dl-empty-state-title">${msg('Select a step', {id: 'trajectory.selectTitle'})}</p>
            <p class="dl-note dl-empty-state-body">
              ${msg(
                'Inspect full thinking, structured tool commands, token spend, and outputs without losing your place in the trajectory.',
                {id: 'trajectory.selectBody'},
              )}
            </p>
          </div>
        </section>`;
    }

    if (selected.step.kind === 'tool') {
      return html`
        <section class=${styles.detailPane} slot="end" tabindex="0" ${ref(this.#detailPaneRef)}
                 aria-label=${msg('Step detail', {id: 'trajectory.detailLabel'})}>
          ${this.#renderToolDetail(selected)}
        </section>`;
    }

    const step = selected.step;
    const text = step.text;
    const reasoning = (step.kind === 'say' || step.kind === 'brief') ? step.reasoning : undefined;
    const cacheKey = selected.sequence !== null ? this.#detailCacheKey(this.activeAgent, selected.sequence) : null;
    const detailState = cacheKey !== null ? this.#details.get(cacheKey) : undefined;
    const loadedDetail = detailState !== undefined && detailState !== 'loading' && detailState !== 'failed'
      ? detailState
      : null;
    const pills = usageSummary(loadedDetail?.usage ?? null);
    return html`
      <section class=${styles.detailPane} slot="end" tabindex="0" ${ref(this.#detailPaneRef)}
               aria-label=${msg('Step detail', {id: 'trajectory.detailLabel'})}>
        <div class=${styles.detailInner} data-trajectory-detail=${step.key}>
          <header class=${styles.detailHeader}>
            <div class=${styles.detailTitleRow}>
              <h3 class=${styles.detailHeading}>${this.#stepTitle(selected)}</h3>
              <button type="button" class="dl-btn" @click=${() => { void this.#copyText(text); }}>
                ${icon('copy', {size: 'xs'})}
                <span>${msg('Copy', {id: 'activity.copyArgs'})}</span>
              </button>
            </div>
            <div class=${styles.detailBadges}>
              ${selected.meta?.turn ? html`<span class="dl-tag ${styles.monoTag}">${msg(str`Turn ${selected.meta.turn}`, {id: 'activity.turn'})}</span>` : nothing}
              <span class="dl-tag">${this.#stepKindLabel(step.kind)}</span>
              ${pills.map((pill) => html`<span class="dl-tag ${styles.monoTag}">${pill}</span>`)}
            </div>
          </header>

          ${reasoning ? html`
            <article class="dl-quote-card" data-tone="quiet">
              <div class="dl-quote-card-head">
                <span class="dl-quote-card-title">${msg('Thinking', {id: 'activity.thinking'})}</span>
              </div>
              <div class="dl-quote-card-text">${reasoning}</div>
            </article>` : nothing}

          <p class=${styles.proseBlock}>${text}</p>
        </div>
      </section>`;
  }

  protected override render(): TemplateResult {
    const steps = this.mounted ? this.#projectedSteps() : [];
    const localCounts = summarizeActivitySteps(steps);
    const counts = this.#serverCounts ?? localCounts;
    const activeFilter =
      (this.filter === 'failed' && counts.failed === 0)
      || (this.filter === 'thinking' && counts.thinking === 0)
      || (this.filter === 'compaction' && counts.compaction === 0)
        ? 'all'
        : this.filter;
    const filteredSteps = filterActivitySteps(steps, activeFilter);
    const allTurns = groupTrajectoryTurns(filteredSteps, this.messages);
    const needle = this.query.trim().toLowerCase();
    const visibleTurns = needle === ''
      ? allTurns
      : allTurns
        .map((turn) => ({...turn, entries: turn.entries.filter((entry) => stepMatchesQuery(entry, needle))}))
        .filter((turn) => turn.entries.length > 0);
    const allEntries = groupTrajectoryTurns(steps, this.messages).flatMap((turn) => turn.entries);
    const maxDuration = maxStepDurationMs(steps);

    return html`
      <dialog
        id="trajectory-dialog"
        class="dl-wide-dialog"
        aria-labelledby="trajectory-title"
        data-expanded=${this.expanded ? 'true' : 'false'}
        ${ref(this.#dialogRef)}
        @click=${this.#scrimClick}
        @cancel=${this.#cancelled}
        @close=${this.#closed}
        @keydown=${this.#dialogKeydown}
        @dl-toast-request=${this.#toastRequested}
      >
        ${this.mounted ? html`
          <div class=${styles.frame} data-level=${this.level}>
            ${this.#renderTopbar(counts.failed)}
            ${this.#renderAgentStrip()}
            <div class=${styles.body}>
              ${this.#phone.matches
                ? (this.level === 'list'
                  ? this.#renderTree(visibleTurns, counts, localCounts, activeFilter, maxDuration)
                  : this.#renderDetailPane(allEntries))
                : html`
                  <dl-split-layout
                    class=${styles.split}
                    primary="start"
                    orientation="horizontal"
                    size=${String(this.treeWidth)}
                    min=${String(TREE_MIN_WIDTH)}
                    max=${String(TREE_MAX_WIDTH)}
                    label=${msg('Resize trajectory steps', {id: 'trajectory.resizeTree'})}
                    @dl-split-change=${(event: CustomEvent<{position: number}>) => {
                      if (event.detail.position >= TREE_MIN_WIDTH) this.treeWidth = event.detail.position;
                    }}
                    @dl-split-reset=${() => { this.treeWidth = TREE_DEFAULT_WIDTH; }}
                  >
                    ${this.#renderTree(visibleTurns, counts, localCounts, activeFilter, maxDuration)}
                    ${this.#renderDetailPane(allEntries)}
                  </dl-split-layout>`}
            </div>
          </div>
          <dl-toast-region class="toast" ${ref(this.#noticeToastRef)}></dl-toast-region>
          <dl-toast-region class="toast" tone="error" ${ref(this.#errorToastRef)}></dl-toast-region>` : nothing}
      </dialog>`;
  }
}

customElements.define('dl-trajectory-dialog', DlTrajectoryDialog);

declare global {
  interface HTMLElementTagNameMap {
    'dl-trajectory-dialog': DlTrajectoryDialog;
  }
}
