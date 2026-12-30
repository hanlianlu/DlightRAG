// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** One agent's activity as a fold in its page: what it said, each tool it called beside what came back, and
 * what it was told.
 *
 * Paging, live polling, entry detail caching, sequence-anchored finding jumps, and memoized projection
 * live in the shared `TrajectoryController` (`lib/trajectory-controller.ts`), keeping this view thin.
 */

import {msg, str} from '@lit/localize';
import {html, nothing, type PropertyValues, type TemplateResult} from 'lit';
import {keyed} from 'lit/directives/keyed.js';
import {repeat} from 'lit/directives/repeat.js';
import type {ActivityMessage} from '../api/conversations.ts';
import {icon, rovingFocusKeydown} from '../design-system/index.ts';
import {getLocale} from '../i18n/locale.ts';
import {
  type ActivityControl,
  type ActivityCounts,
  type ActivityFilter,
  type ActivityStep,
  type ActivityStepMeta,
  extractAgentspacePath,
  filterActivitySteps,
} from '../lib/activity.ts';
import {
  type ActivityReader,
  findToolCall,
  formatToolArgs,
  TrajectoryController,
  type TrajectoryProjection,
  usagePills,
} from '../lib/trajectory-controller.ts';
import {
  maxStepDurationMs,
  summarizeToolSubject,
  thinkingPreview,
  waterfallRatio,
} from '../lib/trajectory.ts';
import {toolTime} from '../lib/date-format.ts';
import {LightElement} from '../lib/lit-host.ts';
import {roomBelow} from '../lib/window-fit.ts';
import styles from '../styles/activity.module.css';
import sessionStyles from '../styles/agent-session.module.css';
import stepRowStyles from '../styles/step-row.module.css';
import {foldView} from './fold.ts';
import './live-elapsed.ts';
import {loadOlderControl} from './load-older.ts';
import {markedText} from './marked-text.ts';
import {requestToast} from './toast-request.ts';

export interface TraceOpenFileDetail {
  readonly runId: string | null;
  readonly path: string;
}

export interface TraceInspectStepDetail {
  readonly key: string;
  readonly sequence: number | null;
  readonly trigger: HTMLElement | null;
}

/** Who wrote an instruction, as the timeline labels it. */
export function senderText(origin: string | null): string {
  switch (origin) {
    case 'user': return msg('You', {id: 'agentSession.you'});
    case 'parent': return msg('Parent', {id: 'agentSession.parent'});
    default: return '';
  }
}

/** Whether a pane is scrolled to within one line of its bottom, as a pane that fits its content is. */
function scrolledToBottom(pane: HTMLElement): boolean {
  const line = Number.parseFloat(getComputedStyle(pane).lineHeight);
  return pane.scrollHeight - pane.scrollTop - pane.clientHeight <= (Number.isFinite(line) ? line : 1);
}

/** What a window can hold without becoming a scroll of its own: about eight lines of words. */
const WINDOW_WORDS = 600;

/** The least a window may shrink to, when the page it sits in has almost no room left. */
const MIN_WINDOW = 160;

/** Whether these words are laid out or opened in a window. A search is about finding words, so
 *  nothing that holds them is folded away while one is on. */
function folded(text: string, searching: boolean): boolean {
  return !searching && (text.length > WINDOW_WORDS || text.split('\n').length > 8);
}

/** The first line of a long message, so the fold says what it holds. */
function opening(text: string): string {
  const line = text.split('\n').find((one) => one.trim() !== '')?.trim() ?? '';
  return line.length > 110 ? `${line.slice(0, 109)}…` : line;
}

export class DlActivity extends LightElement {
  static properties = {
    source: {attribute: false},
    agent: {attribute: false},
    controls: {attribute: false},
    objective: {attribute: false},
    terms: {attribute: false},
    brief: {attribute: false},
    found: {attribute: false},
    focusSequence: {attribute: false},
    focusNonce: {attribute: false},
  };

  declare source: ActivityReader | null;
  /** The child to show; null for the Run's main agent. */
  declare agent: string | null;
  /** The agent's control records, which name who sent each steer. */
  declare controls: readonly ActivityControl[];
  /** The agent's task, which its first user message records and the timeline leaves out. */
  declare objective: string;
  /** The messages a search found in this agent. While they are here, they are the pane. */
  declare found: readonly ActivityMessage[] | null;
  /** What this agent ended with — a Run's answer, or the brief a child handed back. */
  declare brief: string;
  /** The words a reader searched for: marked in the steps, so a narrowed pane says why. */
  declare terms: readonly string[];
  /** The step a finding sent the reader to, by its sequence in this agent's Session; null when none. */
  declare focusSequence: number | null;
  declare focusNonce: number;

  readonly #trajectory = new TrajectoryController(this, {
    onLoaded: ({initial}) => {
      if (initial) {
        this.#placed = false;
        this.#following = false;
        this.#pausedByScroll = false;
        this.#anchor = null;
      }
    },
  });
  /** The page of words this pane has already gone to, so it goes there once. */
  #revealed: string | null = null;
  /** Whether a newly asked step still has to be scrolled to: it may not be loaded yet. */
  #focusPending = false;
  #scroller: HTMLElement | null = null;
  /** The pane has been put on the newest step since it was last folded away. */
  #placed = false;
  /** The reader is at the bottom of an agent that is working, so the bottom stays in view as steps arrive. */
  #following = false;
  /** Where the pane stood before older steps came in above what the reader is looking at. */
  #anchor: {height: number; top: number} | null = null;
  /** The scroller this window is fitted to, and what watches it + pre-pane siblings for changes. */
  #room: HTMLElement | null = null;
  #roomObserver: ResizeObserver | null = null;
  #observedTargets = new Set<Element>();
  #fitDirty = true;
  #lastMaxHeight: number | null = null;
  #fitFrame: number | null = null;
  #hadHeaderBar = false;
  /** Fold keys the reader currently has open (for lazy body mounting of long tool/thinking steps). */
  #openFolds = new Set<string>();
  /** True when the reader scrolled up from bottom during a live run (shows Jump to latest). */
  #pausedByScroll = false;

  constructor() {
    super();
    this.source = null;
    this.agent = null;
    this.controls = [];
    this.objective = '';
    this.terms = [];
    this.brief = '';
    this.found = null;
    this.focusSequence = null;
    this.focusNonce = 0;
  }

  get loaded(): boolean {
    return this.#trajectory.loaded;
  }

  get messages(): readonly ActivityMessage[] {
    return this.#trajectory.messages;
  }

  get running(): boolean {
    return this.#trajectory.running;
  }

  override connectedCallback(): void {
    super.connectedCallback();
    this.classList.add(styles.root);
  }

  override disconnectedCallback(): void {
    this.#roomObserver?.disconnect();
    this.#roomObserver = null;
    this.#observedTargets.clear();
    this.#room = null;
    if (this.#fitFrame !== null) {
      cancelAnimationFrame(this.#fitFrame);
      this.#fitFrame = null;
    }
    this.#scroller?.removeEventListener('scroll', this.#scrolled);
    this.#scroller = null;
    super.disconnectedCallback();
  }

  /** Read the newest page again and join it to what is shown, which stays until it lands. */
  refresh(): void {
    this.#trajectory.refresh(this.found !== null);
  }

  protected override willUpdate(changed: PropertyValues<this>): void {
    if (changed.has('source') || changed.has('agent') || changed.has('found')) {
      this.#placed = false;
      this.#following = false;
      this.#pausedByScroll = false;
      this.#anchor = null;
      this.#revealed = null;
      this.#fitDirty = true;
      this.#lastMaxHeight = null;
      if (changed.has('source') || changed.has('agent')) this.#openFolds.clear();
      void this.#trajectory.load(this.source, this.agent, {
        skipStart: this.found !== null,
      });
    }
    if (changed.has('focusSequence') || changed.has('focusNonce')) {
      if (this.focusSequence !== null) {
        const wasServerFiltered = this.#trajectory.fetchedFilter !== 'all';
        this.#trajectory.filter = 'all';
        this.#following = false;
        if (wasServerFiltered && this.source && this.found === null) {
          void this.#trajectory.load(this.source, this.agent, {filter: 'all', keepCounts: true});
        }
      }
      this.#focusPending = true;
    }
    const pane = this.#scroller;
    if (this.#following && !(this.#trajectory.running && pane && scrolledToBottom(pane))) {
      this.#following = false;
    }
    if (this.#pausedByScroll && (!this.#trajectory.running || (pane !== null && scrolledToBottom(pane)))) {
      this.#pausedByScroll = false;
    }
  }

  protected override updated(): void {
    this.#revealFirstMark();
    const prevScroller = this.#scroller;
    const pane = this.#bindScroller();
    if (!pane) {
      this.#anchor = null;
      return;
    }
    if (pane !== prevScroller || this.#fitDirty) {
      this.#fitWindow(pane);
    } else if (this.#room !== null) {
      // Cheaply sync observed siblings/filter bar (pointer walks only, zero layout reads) so
      // replaced agent headers, late child observations, or filter wrapping always refit.
      this.#syncFitObservers(this.#room);
    }
    if (pane.clientHeight === 0) this.#placed = false;
    if (this.#anchor) {
      pane.scrollTop = this.#anchor.top + (pane.scrollHeight - this.#anchor.height);
      this.#anchor = null;
    } else if (!this.#placed && this.#trajectory.loaded && pane.clientHeight > 0) {
      this.#placed = true;
      this.#following = this.#trajectory.running;
      this.#pausedByScroll = false;
      pane.scrollTop = pane.scrollHeight;
    } else if (this.#following) {
      pane.scrollTop = pane.scrollHeight;
    }
    this.#revealFocus();
  }

  #captureAnchor = (): void => {
    const pane = this.#scroller;
    if (pane) this.#anchor = {height: pane.scrollHeight, top: pane.scrollTop};
  };

  /** Ring the step a finding asked for, using sequence-anchored loading if it predates the held slice. */
  #revealFocus(): void {
    const wanted = this.focusSequence;
    if (wanted === null) {
      for (const step of this.querySelectorAll<HTMLElement>('[data-focus]')) {
        step.removeAttribute('data-focus');
      }
      this.#focusPending = false;
      return;
    }
    const step =
      [...this.querySelectorAll<HTMLElement>('[data-result-sequence]')]
        .find((candidate) => Number(candidate.dataset.resultSequence) === wanted)
      ?? [...this.querySelectorAll<HTMLElement>('[data-sequence]')]
        .find((candidate) => Number(candidate.dataset.sequence) === wanted)
      ?? null;
    if (step === null) {
      if (this.#focusPending && this.found === null) {
        this.#trajectory.ensureSequenceLoaded(wanted, this.#captureAnchor);
      }
      return;
    }
    for (const other of this.querySelectorAll<HTMLElement>('[data-focus]')) {
      if (other !== step) other.removeAttribute('data-focus');
    }
    step.setAttribute('data-focus', 'true');
    if (this.#focusPending) {
      this.#following = false;
      const fold = step.querySelector<HTMLDetailsElement>(':scope > details, :scope > div > details');
      const foldKey = step.dataset.stepKey;
      const seqNum = step.dataset.sequence !== undefined ? Number(step.dataset.sequence) : Number.NaN;
      let needsMount = false;
      if (foldKey && !this.#openFolds.has(foldKey)) {
        this.#openFolds.add(foldKey);
        needsMount = true;
      }
      if (step.dataset.stepKind === 'tool' && Number.isFinite(seqNum)) {
        this.#trajectory.ensureDetail(seqNum, {callId: step.dataset.callId});
      }
      if (fold !== null && !fold.open) fold.open = true;
      this.#focusPending = false;
      if (needsMount) {
        this.requestUpdate();
        void this.updateComplete.then(() => {
          if (step.isConnected) step.scrollIntoView({block: 'center'});
        });
      } else {
        step.scrollIntoView({block: 'center'});
      }
    }
  }

  #scheduleFit(pane: HTMLElement): void {
    if (this.#fitFrame !== null) return;
    this.#fitFrame = requestAnimationFrame(() => {
      this.#fitFrame = null;
      if (this.isConnected && this.#scroller === pane) this.#fitWindow(pane);
    });
  }

  #syncFitObservers(scroller: HTMLElement): void {
    if (this.#roomObserver === null) {
      this.#roomObserver = new ResizeObserver(() => {
        if (this.#scroller) this.#scheduleFit(this.#scroller);
      });
    }
    const desired = new Set<Element>([scroller]);
    for (let sibling = this.previousElementSibling; sibling !== null; sibling = sibling.previousElementSibling) {
      desired.add(sibling);
    }
    const filterBar = this.querySelector<HTMLElement>('[data-activity-filters]');
    if (filterBar) desired.add(filterBar);

    let changed = false;
    for (const target of this.#observedTargets) {
      if (!desired.has(target)) {
        this.#roomObserver.unobserve(target);
        this.#observedTargets.delete(target);
        changed = true;
      }
    }
    for (const target of desired) {
      if (!this.#observedTargets.has(target)) {
        this.#roomObserver.observe(target);
        this.#observedTargets.add(target);
        changed = true;
      }
    }
    if (changed && this.#scroller) this.#scheduleFit(this.#scroller);
  }

  #fitWindow(pane: HTMLElement): void {
    this.#fitDirty = false;
    const scroller = this.#scrollerAbove();
    if (scroller === null) {
      this.#roomObserver?.disconnect();
      this.#roomObserver = null;
      this.#observedTargets.clear();
      this.#room = null;
      if (this.#lastMaxHeight !== null) {
        pane.style.removeProperty('max-height');
        this.#lastMaxHeight = null;
      }
      return;
    }
    const room = roomBelow({
      height: scroller.clientHeight,
      top: pane.getBoundingClientRect().top,
      scrollerTop: scroller.getBoundingClientRect().top,
      paddingBottom: Number.parseFloat(getComputedStyle(scroller).paddingBottom) || 0,
    });
    const nextPx = Math.max(MIN_WINDOW, Math.round(room));
    const shrunk = this.#lastMaxHeight !== null && nextPx < this.#lastMaxHeight;
    if (nextPx !== this.#lastMaxHeight) {
      pane.style.maxHeight = `${nextPx}px`;
      this.#lastMaxHeight = nextPx;
      // Keep bottom-pinned followers pinned when a taller sibling shrinks maxHeight.
      if (shrunk && this.#following) pane.scrollTop = pane.scrollHeight;
    }
    if (this.#room !== scroller) {
      this.#roomObserver?.disconnect();
      this.#roomObserver = null;
      this.#observedTargets.clear();
      this.#room = scroller;
    }
    this.#syncFitObservers(scroller);
  }

  #scrollerAbove(): HTMLElement | null {
    for (let node = this.parentElement; node !== null; node = node.parentElement) {
      const overflow = getComputedStyle(node).overflowY;
      if (overflow === 'auto' || overflow === 'scroll') return node;
    }
    return null;
  }

  #bindScroller(): HTMLElement | null {
    const pane = this.querySelector<HTMLElement>('[data-activity-pane]');
    if (pane !== this.#scroller) {
      this.#scroller?.removeEventListener('scroll', this.#scrolled);
      this.#scroller = pane;
      pane?.addEventListener('scroll', this.#scrolled, {passive: true});
    }
    return pane;
  }

  #scrolled = (): void => {
    const pane = this.#scroller;
    const atBottom = pane !== null && scrolledToBottom(pane);
    this.#following = this.#trajectory.running && atBottom;
    const paused = this.#trajectory.running && !atBottom && !this.#trajectory.hasNewer;
    if (paused !== this.#pausedByScroll) {
      this.#pausedByScroll = paused;
      this.requestUpdate();
    }
  };

  #selectFilter(next: ActivityFilter): void {
    if (this.#trajectory.filter === next) return;
    this.#openFolds.clear();
    if (this.#trajectory.fetchedFilter === 'all'
      && !this.#trajectory.pager.hasOlder
      && !this.#trajectory.hasNewer
      && this.#trajectory.loaded) {
      this.#pausedByScroll = false;
    }
    this.#trajectory.selectFilter(next);
  }

  #jumpToLatest = (): void => {
    if (!this.#trajectory.hasNewer && this.#scroller) {
      this.#following = this.#trajectory.running;
      this.#pausedByScroll = false;
      this.#scroller.scrollTop = this.#scroller.scrollHeight;
      this.requestUpdate();
      return;
    }
    this.#placed = false;
    this.#following = false;
    this.#pausedByScroll = false;
    this.#anchor = null;
    this.#focusPending = false;
    void this.#trajectory.jumpToLatest();
  };

  #setFoldOpen(
    foldKey: string,
    open: boolean,
    sequence?: number | typeof nothing,
    callId?: string,
  ): void {
    const had = this.#openFolds.has(foldKey);
    if (open) {
      // Opening a fold at the bottom expands below the summary; release live auto-scroll so
      // mounting the lazy body does not yank the clicked summary off-screen.
      if (this.#following) {
        this.#following = false;
        if (this.#trajectory.running && !this.#trajectory.hasNewer) {
          this.#pausedByScroll = true;
        }
      }
      this.#openFolds.add(foldKey);
      if (typeof sequence === 'number') this.#trajectory.ensureDetail(sequence, {callId});
    } else {
      this.#openFolds.delete(foldKey);
    }
    if (had !== open) this.requestUpdate();
  }

  #revealFirstMark(): void {
    if (this.terms.length === 0) {
      this.#revealed = null;
      return;
    }
    const messages = this.found ?? this.#trajectory.messages;
    const first = messages[0]?.sequence ?? 0;
    const last = messages[messages.length - 1]?.sequence ?? 0;
    const key = `${first}:${last}:${this.terms.join(',')}`;
    if (this.#revealed === key) return;
    const mark = this.querySelector('mark');
    if (mark === null) return;
    this.#revealed = key;
    mark.scrollIntoView({block: 'center'});
  }

  #loadOlder = (): void => {
    void this.#trajectory.loadOlder(this.#captureAnchor);
  };

  #retry = (): void => {
    void this.#trajectory.start();
  };

  protected override render(): TemplateResult | typeof nothing {
    if (!this.source) return nothing;
    const messages = this.found ?? this.#trajectory.messages;
    const projection = this.#trajectory.project({
      messages,
      objective: this.objective,
      running: this.#trajectory.running,
      controls: this.controls,
      terms: this.terms,
      brief: this.brief,
      locale: getLocale(),
    });
    const ready = this.#trajectory.loaded || this.found !== null;
    const localCounts = ready ? projection.localCounts : null;
    const counts = this.found === null && this.#trajectory.serverCounts !== null
      ? this.#trajectory.serverCounts
      : localCounts;
    const activeFilter: ActivityFilter =
      counts === null
      || this.found !== null
      || (this.#trajectory.filter === 'failed' && counts.failed === 0)
      || (this.#trajectory.filter === 'thinking' && counts.thinking === 0)
      || (this.#trajectory.filter === 'compaction' && counts.compaction === 0)
        ? 'all'
        : this.#trajectory.filter;
    const showFilterBar =
      counts !== null
      && this.found === null
      && (counts.failed > 0
        || counts.compaction > 0
        || (counts.all >= 6 && counts.tools > 0 && counts.thinking > 0));
    const showScopeNote =
      ready
      && localCounts !== null
      && this.found === null
      && (this.#trajectory.pager.hasOlder
        || this.#trajectory.hasNewer
        || this.#trajectory.filterLoading
        || this.#pausedByScroll);
    const hasHeaderBar = (showFilterBar || showScopeNote) && counts !== null;
    if (hasHeaderBar !== this.#hadHeaderBar) {
      this.#hadHeaderBar = hasHeaderBar;
      this.#fitDirty = true;
    }
    const loadedForFilter = localCounts === null ? 0 : localCounts[activeFilter];
    const totalForFilter = counts !== null && counts[activeFilter] > loadedForFilter
      ? counts[activeFilter]
      : null;

    return html`
      ${hasHeaderBar ? html`
        <div class=${styles.filterBarWrap} data-activity-filters>
          ${showFilterBar ? this.#filterBar(counts, activeFilter) : nothing}
          ${showScopeNote ? html`
            <span class="dl-note ${styles.scopeNote}" data-activity-scope
                  data-activity-anchored=${this.#trajectory.hasNewer ? 'true' : nothing}>
              ${this.#trajectory.filterLoading
                ? html`<span role="status">${msg('Loading activity…', {id: 'activity.loading'})}</span>`
                : this.#trajectory.hasNewer
                  ? html`
                    <span>${msg('Showing earlier steps', {id: 'activity.showingEarlier'})}</span>
                    <button type="button" class="dl-text-action" data-jump-latest @click=${this.#jumpToLatest}>
                      ${msg('Jump to latest', {id: 'activity.jumpToLatest'})}
                    </button>`
                  : html`
                    ${this.#trajectory.pager.hasOlder
                      ? (totalForFilter !== null
                        ? msg(str`Showing latest ${loadedForFilter} of ${totalForFilter} steps`, {id: 'activity.loadedOfTotal'})
                        : msg(str`Showing latest ${loadedForFilter} steps (earlier steps not loaded)`, {id: 'activity.loadedPartial'}))
                      : nothing}
                    ${this.#pausedByScroll
                      ? html`
                        <button type="button" class="dl-text-action" data-jump-latest @click=${this.#jumpToLatest}>
                          ${msg('Jump to latest', {id: 'activity.jumpToLatest'})}
                        </button>`
                      : nothing}`}
            </span>
          ` : nothing}
        </div>
      ` : nothing}
      <div class=${styles.pane} data-activity-pane tabindex="0" role="region"
           aria-label=${msg('Agent timeline', {id: 'activity.title'})}>${this.#timeline(projection, activeFilter)}</div>
    `;
  }

  #timeline(projection: TrajectoryProjection, activeFilter: ActivityFilter): TemplateResult {
    if (!this.#trajectory.loaded && this.found === null) {
      return this.#trajectory.failed
        ? html`
          <div class=${sessionStyles.failed}>
            <p role="alert">${msg('Activity could not be loaded.', {id: 'activity.loadFailed'})}</p>
            <button type="button" class="dl-btn" @click=${this.#retry}>${msg('Retry', {id: 'activity.retry'})}</button>
          </div>`
        : html`<p class="dl-note ${sessionStyles.quiet}" role="status">${msg('Loading activity…', {id: 'activity.loading'})}</p>`;
    }
    const shownSteps = filterActivitySteps(projection.steps, activeFilter);
    const maxDuration = maxStepDurationMs(shownSteps);
    const totalTurns = new Set([...projection.turnIndex.values()].map((item) => item.turn)).size;
    return html`
      ${this.found !== null ? nothing : loadOlderControl({
        list: 'activity',
        pages: this.#trajectory.pager,
        label: msg('Show earlier steps', {id: 'activity.loadOlder'}),
        retryLabel: msg('Retry showing earlier steps', {id: 'activity.retryLoadOlder'}),
        loading: msg('Loading earlier steps…', {id: 'activity.loadingOlder'}),
        loaded: msg('Earlier steps loaded.', {id: 'activity.loadedOlder'}),
        failed: msg('Earlier steps could not be loaded.', {id: 'activity.olderFailed'}),
        onLoad: this.#loadOlder,
        rowClass: styles.older,
        buttonClass: 'dl-btn',
      })}
      ${shownSteps.length === 0 && this.brief.trim() === ''
        ? html`<p class="dl-note ${sessionStyles.quiet}">${msg('No activity yet.', {id: 'activity.none'})}</p>`
        : keyed(
          `${this.source?.runId ?? ''}:${this.agent ?? ''}:${this.#trajectory.fetchedFilter}`,
          html`<ol class=${styles.steps} role="list">
            ${repeat(shownSteps, (step) => step.key, (step) => this.#step(step, projection, maxDuration, totalTurns))}
          </ol>`,
        )}
    `;
  }

  #onFilterKeydown = (event: KeyboardEvent): void => {
    const tabs = Array.from(this.querySelectorAll<HTMLButtonElement>('[data-activity-filter]'));
    if (tabs.includes(event.target as HTMLButtonElement)) {
      rovingFocusKeydown(event, tabs, {orientation: 'horizontal'});
    }
  };

  #filterBar(counts: ActivityCounts, active: ActivityFilter): TemplateResult {
    const select = (next: ActivityFilter) => () => {
      this.#selectFilter(next);
    };
    return html`
      <div class="dl-tabs ${styles.filterBar}" role="tablist" aria-label=${msg('Filter steps', {
        id: 'activity.filterAria',
      })} @keydown=${this.#onFilterKeydown}>
        <button type="button" class="dl-tab" role="tab" data-activity-filter="all"
                tabindex=${active === 'all' ? '0' : '-1'}
                aria-selected=${active === 'all' ? 'true' : 'false'}
                @click=${select('all')}>
          ${msg(str`All (${counts.all})`, {id: 'activity.filterAll'})}
        </button>
        ${counts.tools > 0 ? html`
          <button type="button" class="dl-tab" role="tab" data-activity-filter="tools"
                  tabindex=${active === 'tools' ? '0' : '-1'}
                  aria-selected=${active === 'tools' ? 'true' : 'false'}
                  @click=${select('tools')}>
            ${msg(str`Tools (${counts.tools})`, {id: 'activity.filterTools'})}
          </button>
        ` : nothing}
        ${counts.thinking > 0 ? html`
          <button type="button" class="dl-tab" role="tab" data-activity-filter="thinking"
                  tabindex=${active === 'thinking' ? '0' : '-1'}
                  aria-selected=${active === 'thinking' ? 'true' : 'false'}
                  @click=${select('thinking')}>
            ${msg(str`Thinking (${counts.thinking})`, {id: 'activity.filterThinking'})}
          </button>
        ` : nothing}
        ${counts.failed > 0 ? html`
          <button type="button" class="dl-tab ${styles.filterFailed}" role="tab" data-activity-filter="failed"
                  tabindex=${active === 'failed' ? '0' : '-1'}
                  aria-selected=${active === 'failed' ? 'true' : 'false'}
                  @click=${select('failed')}>
            ${msg(str`Failed (${counts.failed})`, {id: 'activity.filterFailed'})}
          </button>
        ` : nothing}
        ${counts.compaction > 0 ? html`
          <button type="button" class="dl-tab" role="tab" data-activity-filter="compaction"
                  tabindex=${active === 'compaction' ? '0' : '-1'}
                  aria-selected=${active === 'compaction' ? 'true' : 'false'}
                  @click=${select('compaction')}>
            ${msg(str`Compacted (${counts.compaction})`, {id: 'activity.filterCompaction'})}
          </button>
        ` : nothing}
      </div>
    `;
  }

  #openAgentspaceFile(path: string): void {
    this.dispatchEvent(new CustomEvent<TraceOpenFileDetail>('dl-trace-open-file', {
      bubbles: true,
      composed: true,
      detail: {runId: this.source?.runId ?? null, path},
    }));
  }

  #inspectStep(key: string, sequence: number | typeof nothing, trigger: HTMLElement | null): void {
    this.dispatchEvent(new CustomEvent<TraceInspectStepDetail>('dl-trace-inspect-step', {
      bubbles: true,
      composed: true,
      detail: {key, sequence: typeof sequence === 'number' ? sequence : null, trigger},
    }));
  }

  async #copyArguments(text: string): Promise<void> {
    try {
      await navigator.clipboard.writeText(text);
      requestToast(this, {
        tone: 'receipt',
        message: msg('Arguments copied.', {id: 'activity.argsCopied'}),
      });
    } catch {
      requestToast(this, {
        tone: 'error',
        message: msg('Could not copy arguments.', {id: 'activity.argsCopyFailed'}),
      });
    }
  }

  #turnHeader(meta: ActivityStepMeta | undefined, totalTurns: number): TemplateResult | typeof nothing {
    if (meta === undefined || !meta.turnFirst) return nothing;
    if (meta.turnToolCount < 2 && totalTurns < 2) return nothing;
    return html`
      <div class=${styles.turnHeader} data-turn=${meta.turn}>
        <span class=${styles.turnBadge}>${msg(str`Turn ${meta.turn}`, {id: 'activity.turn'})}</span>
        ${meta.turnToolCount >= 2 ? html`
          <span class="dl-note">${msg(str`${meta.turnToolCount} parallel tools`, {
            id: 'activity.turnParallelTools',
          })}</span>
        ` : nothing}
      </div>
    `;
  }

  #toolDetailPanel(
    step: Extract<ActivityStep, {kind: 'tool'}>,
    meta: ActivityStepMeta | undefined,
    sequence: number | typeof nothing,
    callId: string | undefined,
  ): TemplateResult | typeof nothing {
    if (typeof sequence !== 'number') return nothing;
    const state = this.#trajectory.detailOf(sequence, callId);
    const subjectPath = extractAgentspacePath(meta?.toolName, step.subject);
    if (state === undefined) {
      return subjectPath === null ? nothing : html`
        <div class=${styles.detailMeta}>
          <button type="button" class="dl-text-action" data-open-agentspace-file
                  @click=${() => this.#openAgentspaceFile(subjectPath)}>
            ${icon('agentspace', {size: 'xs'})}${msg(str`Open ${subjectPath} in Agentspace`, {
              id: 'activity.openInAgentspace',
            })}
          </button>
        </div>
      `;
    }
    if (state === 'loading') {
      return html`<p class="dl-note ${styles.detailStatus}" role="status">${msg('Loading step details…', {
        id: 'activity.loadingDetail',
      })}</p>`;
    }
    if (state === 'failed') {
      return html`<p class="dl-note ${styles.detailStatus}">${msg('Step arguments could not be loaded.', {
        id: 'activity.detailFailed',
      })}</p>`;
    }
    const call = findToolCall(state, callId, meta?.toolName);
    const formattedArgs = call ? formatToolArgs(call.arguments) : '';
    const pills = usagePills(state.usage);
    const targetPath = extractAgentspacePath(meta?.toolName, step.subject, call?.arguments);
    return html`
      <div class=${styles.detailBox} data-step-detail>
        <div class=${styles.detailMeta}>
          ${pills.length > 0 ? html`<span class="dl-note ${styles.usagePill}">${pills.join(' · ')}</span>` : nothing}
          <div class="dl-action-row">
            ${targetPath !== null ? html`
              <button type="button" class="dl-text-action" data-open-agentspace-file
                      @click=${() => this.#openAgentspaceFile(targetPath)}>
                ${icon('agentspace', {size: 'xs'})}${msg(str`Open ${targetPath} in Agentspace`, {
                  id: 'activity.openInAgentspace',
                })}
              </button>
            ` : nothing}
            <button type="button" class="dl-text-action" data-inspect-step
                    @click=${(event: Event) => {
                      const trigger = event.currentTarget instanceof HTMLElement ? event.currentTarget : null;
                      this.#inspectStep(step.key, sequence, trigger);
                    }}>
              ${icon('expand', {size: 'xs'})}${msg('Inspect in full view', {id: 'activity.inspectStep'})}
            </button>
          </div>
        </div>
        ${formattedArgs !== '' ? html`
          <div class=${styles.argsHeader}>
            <span class=${styles.argsLabel}>${msg('Arguments', {id: 'activity.arguments'})}</span>
            <button type="button" class="dl-text-action" data-copy-args
                    @click=${() => void this.#copyArguments(formattedArgs)}>
              ${msg('Copy', {id: 'activity.copyArgs'})}
            </button>
          </div>
          <pre class=${styles.argsPre} tabindex="0">${formattedArgs}</pre>
        ` : nothing}
      </div>
    `;
  }

  #sequenceOf(step: ActivityStep, toolSequences: ReadonlyMap<string, number>): number | typeof nothing {
    const match = /^(?:say|thinking|told|delivery|compaction):(\d+)$/.exec(step.key);
    if (match !== null) return Number(match[1]);
    return toolSequences.get(step.key) ?? nothing;
  }

  #step(
    step: ActivityStep,
    projection: TrajectoryProjection,
    maxDuration: number,
    totalTurns: number,
  ): TemplateResult {
    const sequence = this.#sequenceOf(step, projection.toolSequences);
    const resultSequence = projection.toolResultSequences.get(step.key) ?? nothing;
    const meta = projection.turnIndex.get(step.key);
    if (step.kind === 'brief') {
      return foldView({
        className: styles.brief,
        label: html`<span class=${styles.verb}>${this.agent === null
          ? msg('Final answer', {id: 'activity.finalAnswer'})
          : msg('Brief', {id: 'activity.brief'})}</span>`,
        body: step.reasoning === undefined
          ? step.text
          : html`${this.#thinkingFold(step.reasoning, `${step.key}:thinking`)}${step.text}`,
        wordless: step.reasoning !== undefined,
        stepKind: 'brief',
      });
    }
    if (step.kind === 'thinking') {
      return html`<li class=${styles.step} data-sequence=${sequence} data-step-kind="thinking" data-step-key=${step.key}>${this.#turnHeader(meta, totalTurns)}${this.#thinkingFold(step.text, step.key)}</li>`;
    }
    if (step.kind === 'compaction') {
      const range =
        step.coveredThrough !== null
          ? msg(str`Context compacted through step ${step.coveredThrough}`, {
              id: 'activity.compactedThrough',
            })
          : msg('Context compacted', {id: 'activity.compacted'});
      if (step.text === '') {
        return html`
          <li class="${styles.step} ${styles.stepCompaction}" data-sequence=${sequence} data-step-kind="compaction">
            <span class=${styles.compactionLabel}>${range}</span>
          </li>
        `;
      }
      return foldView({
        label: html`<span class=${styles.compactionLabel}>${range}</span>`,
        body: step.text,
        wordless: true,
        prose: true,
        tone: styles.stepCompaction,
        sequence,
        stepKind: 'compaction',
      });
    }
    if (step.kind === 'say') {
      const thinking = step.reasoning === undefined ? nothing : this.#thinkingFold(step.reasoning, `${step.key}:thinking`);
      return folded(step.text, this.terms.length > 0)
        ? html`<li class=${styles.step} data-sequence=${sequence} data-step-kind="say">${thinking}${foldView({
          as: 'div',
          label: markedText(opening(step.text), this.terms),
          body: markedText(step.text, this.terms),
          wordless: true, prose: true,
        })}</li>`
        : html`<li class=${styles.step} data-sequence=${sequence} data-step-kind="say">${thinking}<p class=${styles.say}>${markedText(step.text, this.terms)}</p></li>`;
    }
    if (step.kind === 'delivery') {
      return html`
        <li class=${styles.step} data-sequence=${sequence} data-step-kind="delivery">
          <p class=${styles.deliveryCheck}>${msg('Delivery note', {id: 'activity.deliveryNote'})}</p>
          <p class=${styles.deliveryText}>${markedText(step.text, this.terms)}</p>
        </li>
      `;
    }
    if (step.kind === 'instruction') {
      const sender = senderText(step.sender);
      if (folded(step.text, this.terms.length > 0)) {
        return foldView({
          label: html`${sender ? html`<span class="dl-note">${sender}</span> ` : nothing}${markedText(opening(step.text), this.terms)}`,
          body: markedText(step.text, this.terms),
          wordless: true, prose: true, sequence, stepKind: 'instruction',
        });
      }
      return html`
        <li class=${styles.step} data-sequence=${sequence} data-step-kind="instruction">
          ${sender ? html`<p class="dl-note">${sender}</p>` : nothing}
          <p class=${styles.toldText}>${markedText(step.text, this.terms)}</p>
        </li>
      `;
    }
    const state = step.state === 'running'
      ? msg('Running', {id: 'agentSession.state.running'})
      : step.state === 'review'
        ? msg('Review', {id: 'tracesPanel.markReview'})
        : step.state === 'failed'
          ? msg('Failed', {id: 'agentSession.state.failed'})
          : '';
    const runningSince = step.state === 'running' ? projection.runningToolStarts.get(step.key) : undefined;
    const duration = runningSince !== undefined ? '' : toolTime(step.durationMs, step.state === 'running');
    const ratio = waterfallRatio(step.durationMs, maxDuration);
    const displaySubject = summarizeToolSubject(meta?.toolName, step.subject);
    const line = html`
      ${state ? html`<span class="dl-sr-only">${state}: </span>` : nothing}
      <span class=${styles.verb}>
        <span class=${styles.verbAction}>${step.verb}</span>
        ${displaySubject ? html`<span class="dl-note ${styles.subject}" title=${step.subject}>${displaySubject}</span>` : nothing}
        ${runningSince !== undefined
          ? html`
            <span class=${styles.durationGroup}>
              <span class=${styles.duration}>
                <dl-live-elapsed mode="tool" .since=${runningSince} .live=${true}></dl-live-elapsed>
              </span>
            </span>`
          : duration === ''
            ? nothing
            : html`
              <span class=${styles.durationGroup}>
                <span class=${styles.duration}>${duration}</span>
                ${ratio > 0 ? html`
                  <span class=${stepRowStyles.waterfallTrack} aria-hidden="true">
                    <span class=${stepRowStyles.waterfallFill}
                      data-state=${step.state === 'failed' ? 'failed' : 'ok'}
                      style=${`--wf: ${Math.round(ratio * 100)}%`}></span>
                  </span>` : nothing}
              </span>`}
      </span>
      ${step.excerpt ? html`<span class="dl-note ${styles.excerpt}">${step.excerpt}</span>` : nothing}
    `;
    const tone = step.state === 'running'
      ? styles.stepRunning
      : step.state === 'review'
        ? styles.stepReview
        : step.state === 'failed'
          ? styles.stepFailed
          : '';
    const callId = step.key.startsWith('tool:') && !/^\d+\.\d+$/.test(step.key.slice(5))
      ? step.key.slice(5)
      : undefined;
    const prefix = this.#turnHeader(meta, totalTurns);
    const canInspect = typeof sequence === 'number' && this.source?.entryDetail !== undefined;
    const hasLongOutput = step.full.trim() !== step.excerpt;
    const isOpen = this.#openFolds.has(step.key);
    const onToggle = (open: boolean) => {
      this.#setFoldOpen(step.key, open, canInspect ? sequence : nothing, callId);
    };
    const detailPanel = isOpen || this.terms.length > 0
      ? this.#toolDetailPanel(step, meta, sequence, callId)
      : nothing;
    if (!hasLongOutput && !canInspect) {
      return html`<li class="${styles.step} ${tone}" data-sequence=${sequence} data-result-sequence=${resultSequence} data-call-id=${callId ?? nothing} data-step-kind="tool">${prefix}${line}</li>`;
    }
    return foldView({
      label: line,
      body: step.full.trim() !== '' ? step.full : (step.excerpt || msg('No output.', {id: 'activity.noOutput'})),
      wordless: step.full.trim() === '',
      tone,
      callId,
      sequence,
      resultSequence,
      stepKind: 'tool',
      stepKey: step.key,
      prefix,
      after: detailPanel,
      lazy: this.terms.length === 0,
      open: isOpen,
      onToggle,
    });
  }

  #thinkingFold(text: string, foldKey: string): TemplateResult {
    const preview = thinkingPreview(text);
    const isOpen = this.#openFolds.has(foldKey);
    return html`<div class=${styles.thinking}>${foldView({
      as: 'div',
      label: html`
        <span class=${styles.verb}>
          <span>${msg('Thinking', {id: 'activity.thinking'})}</span>
          ${preview ? html`<span class="dl-note ${styles.thinkingPreview}">${preview}</span>` : nothing}
        </span>
      `,
      body: text,
      wordless: true,
      prose: true,
      lazy: this.terms.length === 0,
      open: isOpen,
      onToggle: (open) => { this.#setFoldOpen(foldKey, open); },
    })}</div>`;
  }
}

customElements.define('dl-activity', DlActivity);

declare global {
  interface HTMLElementTagNameMap {
    'dl-activity': DlActivity;
  }

  interface HTMLElementEventMap {
    'dl-trace-open-file': CustomEvent<TraceOpenFileDetail>;
    'dl-trace-inspect-step': CustomEvent<TraceInspectStepDetail>;
  }
}
