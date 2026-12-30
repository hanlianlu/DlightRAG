// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Shared Lit ReactiveController for agent trajectory paging, live polling,
 *  on-demand entry detail caching, sequence-anchored finding jumps, memoized
 *  step/turn projection, and token usage formatting.
 *
 *  Consumed by both the Inspector's inline activity pane (`ui/activity.ts`) and
 *  the wide Trajectory Inspector dialog (`ui/trajectory-dialog.ts`) so both views
 *  stay thin and consistent.
 */

import {LOCALE_STATUS_EVENT} from '@lit/localize';
import type {ReactiveController, ReactiveControllerHost} from 'lit';
import type {ActivityEntryDetail, ActivityMessage, ActivityPage} from '../api/conversations.ts';
import {
  type ActivityControl,
  type ActivityCounts,
  type ActivityFilter,
  type ActivityStep,
  type ActivityStepMeta,
  activityTurnIndex,
  joinActivity,
  mergeActivityMessages,
  projectActivity,
  summarizeActivitySteps,
} from './activity.ts';
import {KeysetPager} from './paged.ts';
import {groupTrajectoryTurns, type TrajectoryTurn} from './trajectory.ts';

/** Resolve the matching tool call from an entry detail (by call id, then tool name, then first call). */
export function findToolCall(
  detail: ActivityEntryDetail | null | undefined,
  callId: string | null | undefined,
  toolName: string | null | undefined,
): ActivityEntryDetail['toolCalls'][number] | null {
  if (!detail || detail.toolCalls.length === 0) return null;
  if (callId) {
    const byId = detail.toolCalls.find((item) => item.id === callId);
    if (byId) return byId;
  }
  if (toolName) {
    const byName = detail.toolCalls.find((item) => item.name === toolName);
    if (byName) return byName;
  }
  return detail.toolCalls[0] ?? null;
}

/** Where a trajectory view reads from: one page of an agent's transcript (`agent` is null for main). */
export interface ActivityReader {
  readonly runId?: string;
  activity(agent: string | null, cursor: string | null, signal: AbortSignal, filter?: string): Promise<ActivityPage>;
  since?(agent: string | null, sequence: number, signal: AbortSignal, filter?: string): Promise<ActivityPage>;
  entryDetail?(agent: string | null, sequence: number, signal: AbortSignal): Promise<ActivityEntryDetail>;
  peekActivity?(agent: string | null, filter?: string): ActivityPage | null;
  peekEntryDetail?(agent: string | null, sequence: number): ActivityEntryDetail | null;
}

export type EntryDetailState = ActivityEntryDetail | 'loading' | 'failed';

export interface TrajectoryProjectionInput {
  readonly messages: readonly ActivityMessage[];
  readonly objective: string;
  readonly running: boolean;
  readonly controls: readonly ActivityControl[];
  readonly terms?: readonly string[];
  readonly brief?: string;
  /** Active display locale (`getLocale()`), included in the memoization key so language switches
   *  re-project localized tool verbs instead of returning stale translated steps. */
  readonly locale?: string;
}

export interface TrajectoryProjection {
  readonly steps: readonly ActivityStep[];
  readonly localCounts: ActivityCounts;
  readonly turnIndex: ReadonlyMap<string, ActivityStepMeta>;
  readonly toolSequences: ReadonlyMap<string, number>;
  readonly toolResultSequences: ReadonlyMap<string, number>;
  /** Epoch ms start timestamp for each currently running tool step, keyed by `step.key`. */
  readonly runningToolStarts: ReadonlyMap<string, number>;
  /** Lazily computed causal turn grouping (used by the wide Trajectory Inspector dialog). */
  turns(): readonly TrajectoryTurn[];
}

export interface TrajectoryControllerOptions {
  /** Whether live polling should stay active (e.g. while a dialog is open). Defaults to true. */
  readonly canFollow?: () => boolean;
  /** Additional liveness predicate beyond the current agent (e.g. overall Run is still running). */
  readonly isFollowActive?: () => boolean;
  /** Called after an initial page or live poll updates messages (e.g. to refresh run overview or initial selection). */
  readonly onLoaded?: (info: {initial: boolean; previousCount: number; currentCount: number}) => void;
  /** Called alongside live polling (e.g. dialog global overview/roster refresh). */
  readonly onPoll?: (source: ActivityReader, signal: AbortSignal) => Promise<void>;
  /** Polling cadence in milliseconds while an agent is working. */
  readonly followIntervalMs?: number;
}

const DEFAULT_FOLLOW_MS = 1500;
/** Direct sequence-anchored fetch kicks in when the target is further back than this many sequences. */
const ANCHOR_JUMP_GAP = 40;
/** Offset ahead of the wanted sequence when performing a direct `before=` anchored fetch so the target
 *  and its surrounding assistant/tool pair land inside one page. */
const ANCHOR_LOOKAHEAD = 15;
/** Generous ceiling on sequential fallback walks so malformed/infinite cursors cannot loop forever. */
const MAX_FOCUS_PAGE_WALKS = 60;
/** Minimum delta size that could indicate a server-capped `since` page (matches backend ACTIVITY_PAGE_DEFAULT_LIMIT = 30). */
const SINCE_PAGE_FULL_THRESHOLD = 30;

/** Format a token count compactly (`1.2M`, `4.2k`, `310`), or null if absent/invalid. */
export function formatCompactTokens(value: unknown): string | null {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) return null;
  if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(1)}M`;
  if (value >= 1_000) return `${(value / 1_000).toFixed(1)}k`;
  return String(Math.round(value));
}

/** Pretty-print tool call arguments (parsing JSON strings when possible). */
export function formatToolArgs(args: unknown): string {
  if (args === undefined || args === null) return '';
  if (typeof args === 'string') {
    const trimmed = args.trim();
    if (trimmed === '') return '';
    try {
      return JSON.stringify(JSON.parse(trimmed), null, 2);
    } catch {
      return trimmed;
    }
  }
  try {
    return JSON.stringify(args, null, 2);
  } catch {
    return String(args);
  }
}

/** Format input / cached / output token usage into compact badge strings. */
export function usagePills(usage: Readonly<Record<string, unknown>> | null): string[] {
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

function buildToolMaps(messages: readonly ActivityMessage[], running: boolean): {
  toolSequences: ReadonlyMap<string, number>;
  toolResultSequences: ReadonlyMap<string, number>;
  runningToolStarts: ReadonlyMap<string, number>;
} {
  const results = new Map<string, ActivityMessage>();
  for (const message of messages) {
    if (message.role === 'tool' && message.toolCallId && !results.has(message.toolCallId)) {
      results.set(message.toolCallId, message);
    }
  }
  const toolSequences = new Map<string, number>();
  const toolResultSequences = new Map<string, number>();
  const runningToolStarts = new Map<string, number>();
  for (const message of messages) {
    if (message.role !== 'assistant') continue;
    const calledAt = message.at === null ? Number.NaN : Date.parse(message.at);
    message.toolCalls.forEach((call, order) => {
      const key = call.id ? `tool:${call.id}` : `tool:${message.sequence}.${order}`;
      toolSequences.set(key, message.sequence);
      const result = call.id ? results.get(call.id) : undefined;
      if (result !== undefined) {
        toolResultSequences.set(key, result.sequence);
      } else if (running && !Number.isNaN(calledAt)) {
        runningToolStarts.set(key, calledAt);
      }
    });
  }
  return {toolSequences, toolResultSequences, runningToolStarts};
}

function sameStringArray(
  left: readonly string[] | undefined,
  right: readonly string[] | undefined,
): boolean {
  const a = left ?? [];
  const b = right ?? [];
  if (a === b) return true;
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

export interface DetailLookupOptions {
  readonly callId?: string;
  readonly usageOnly?: boolean;
}

function normalizeDetailOptions(options?: string | DetailLookupOptions): DetailLookupOptions {
  return typeof options === 'string' ? {callId: options} : (options ?? {});
}

function inlineDetailOf(
  messages: readonly ActivityMessage[],
  sequence: number,
  options?: string | DetailLookupOptions,
): ActivityEntryDetail | null {
  const {callId, usageOnly = false} = normalizeDetailOptions(options);
  const message = messages.find((item) => item.sequence === sequence && item.role === 'assistant');
  if (!message) return null;
  const calls = message.toolCalls;
  const hasInlineMetadata =
    message.usage !== undefined
    || message.stopReason !== undefined
    || calls.some((call) => 'arguments' in call || call.argumentsOmitted === true);
  if (!hasInlineMetadata) return null;
  if (usageOnly) {
    if (message.usage === undefined && message.stopReason === undefined) return null;
  } else if (callId !== undefined) {
    const matched = calls.find((call) => call.id === callId);
    if (!matched || matched.argumentsOmitted || !('arguments' in matched)) return null;
  } else if (calls.some((call) => call.argumentsOmitted || !('arguments' in call))) {
    return null;
  }
  return {
    sequence: message.sequence,
    role: message.role,
    content: message.content,
    at: message.at,
    reasoning: message.reasoning || null,
    stopReason: message.stopReason ?? null,
    toolCalls: calls.map((call) => ({
      id: call.id || null,
      name: call.name || null,
      arguments: 'arguments' in call ? call.arguments : undefined,
      argumentError: call.argumentError ?? null,
    })),
    usage: message.usage ?? null,
  };
}

export class TrajectoryController implements ReactiveController {
  readonly #host: ReactiveControllerHost;
  readonly #options: TrajectoryControllerOptions;
  readonly #followMs: number;

  source: ActivityReader | null = null;
  agent: string | null = null;
  messages: readonly ActivityMessage[] = [];
  running = false;
  loaded = false;
  failed = false;
  /** True while a background server-filtered slice is loading without blanking the existing list. */
  filterLoading = false;
  filter: ActivityFilter = 'all';
  fetchedFilter: ActivityFilter = 'all';
  serverCounts: ActivityCounts | null = null;
  /** True when a sequence-anchored jump discarded newer head messages so the loaded slice is an
   *  earlier historical window rather than the latest tail of the transcript. */
  hasNewer = false;

  readonly pager: KeysetPager<ActivityPage>;

  #connected = false;
  #headAbort: AbortController | null = null;
  #headQueued = false;
  #followTimer: ReturnType<typeof setTimeout> | null = null;
  #lastPoke = 0;
  #generation = 0;
  #anchorAbort: AbortController | null = null;
  #anchorAttemptedFor: number | null = null;
  #headReloadAttemptedFor: number | null = null;
  #headNewestSequence = 0;
  #focusWalks = 0;
  #focusTarget: number | null = null;
  #nextCursor: string | null = null;
  /** Committed slice metadata used to cleanly roll back `preserveWhileLoading` on failure or double clicks. */
  #committedFilter: ActivityFilter = 'all';
  #committedFetchedFilter: ActivityFilter = 'all';
  #committedNextCursor: string | null = null;
  #committedHasNewer = false;
  #committedHeadNewestSequence = 0;
  #details = new Map<string, EntryDetailState>();
  #detailAborts = new Map<string, AbortController>();

  #localeVersion = 0;
  #cachedLocaleVersion = -1;
  #cachedInput: TrajectoryProjectionInput | null = null;
  #cachedProjection: TrajectoryProjection | null = null;

  constructor(host: ReactiveControllerHost, options: TrajectoryControllerOptions = {}) {
    this.#host = host;
    this.#options = options;
    this.#followMs = options.followIntervalMs ?? DEFAULT_FOLLOW_MS;
    this.pager = new KeysetPager<ActivityPage>(
      (cursor, signal) => this.source === null
        ? Promise.reject(new Error('No activity source to read from'))
        : this.source.activity(
          this.agent,
          cursor,
          signal,
          this.fetchedFilter === 'all' ? undefined : this.fetchedFilter,
        ),
      () => { this.#host.requestUpdate(); },
    );
    host.addController(this);
  }

  hostConnected(): void {
    this.#connected = true;
    if (typeof window !== 'undefined') {
      window.addEventListener(LOCALE_STATUS_EVENT, this.#onLocaleStatus);
    }
  }

  hostDisconnected(): void {
    this.#connected = false;
    if (typeof window !== 'undefined') {
      window.removeEventListener(LOCALE_STATUS_EVENT, this.#onLocaleStatus);
    }
    this.stopFollow();
    this.#anchorAbort?.abort();
    this.#anchorAbort = null;
    this.clearDetails();
    this.pager.cancel();
  }

  #onLocaleStatus = (event: Event): void => {
    const detail = (event as CustomEvent<{status?: string}>).detail;
    if (detail?.status !== 'ready') return;
    this.#localeVersion += 1;
    this.#cachedInput = null;
    this.#cachedProjection = null;
    this.#host.requestUpdate();
  };

  #canFollow(): boolean {
    if (!this.#connected) return false;
    return this.#options.canFollow ? this.#options.canFollow() : true;
  }

  /** Whether an older-page walk or sequence-anchored jump is currently in flight. */
  get isLoadingPages(): boolean {
    return this.pager.state === 'loading' || this.#anchorAbort !== null;
  }

  #detailKey(sequence: number): string {
    return `${this.agent ?? 'main'}:${sequence}`;
  }

  detailOf(sequence: number, options?: string | DetailLookupOptions): EntryDetailState | undefined {
    const key = this.#detailKey(sequence);
    const held = this.#details.get(key);
    if (held !== undefined && held !== 'loading' && held !== 'failed') return held;
    const cached = this.source?.peekEntryDetail?.(this.agent, sequence) ?? null;
    if (cached !== null) return cached;
    // Consult bounded inline metadata BEFORE returning 'loading'/'failed' so an in-flight
    // fetch for an oversized sibling tool call never clobbers an already-inlined call.
    const inline = inlineDetailOf(this.messages, sequence, options);
    if (inline !== null) return inline;
    return held;
  }

  ensureDetail(sequence: number, options?: string | DetailLookupOptions): void {
    const source = this.source;
    if (!source?.entryDetail) return;
    // Skip the HTTP round-trip whenever the cached entry or bounded inline page payload already
    // holds this step's full detail.
    const available = this.detailOf(sequence, options);
    if (available !== undefined && available !== 'failed') return;
    const key = this.#detailKey(sequence);
    const controller = new AbortController();
    this.#detailAborts.get(key)?.abort();
    this.#detailAborts.set(key, controller);
    this.#details.set(key, 'loading');
    this.#host.requestUpdate();
    void source.entryDetail(this.agent, sequence, controller.signal).then(
      (detail) => {
        if (this.#detailAborts.get(key) !== controller) return;
        this.#detailAborts.delete(key);
        this.#details.set(key, detail);
        this.#host.requestUpdate();
      },
      () => {
        if (this.#detailAborts.get(key) !== controller) return;
        this.#detailAborts.delete(key);
        this.#details.set(key, 'failed');
        this.#host.requestUpdate();
      },
    );
  }

  clearDetails(): void {
    for (const controller of this.#detailAborts.values()) controller.abort();
    this.#detailAborts.clear();
    this.#details.clear();
  }

  /** Reset all loaded transcript state (used when closing a dialog or clearing source). */
  reset(options: {keepDetails?: boolean} = {}): void {
    this.#generation += 1;
    this.stopFollow();
    this.#anchorAbort?.abort();
    this.#anchorAbort = null;
    this.#anchorAttemptedFor = null;
    this.#headReloadAttemptedFor = null;
    this.#headNewestSequence = 0;
    this.#focusWalks = 0;
    this.#focusTarget = null;
    this.#nextCursor = null;
    this.#lastPoke = 0;
    this.pager.reset(null);
    this.messages = [];
    this.running = false;
    this.loaded = false;
    this.failed = false;
    this.filterLoading = false;
    this.hasNewer = false;
    this.filter = 'all';
    this.fetchedFilter = 'all';
    this.#committedFilter = 'all';
    this.#committedFetchedFilter = 'all';
    this.#committedNextCursor = null;
    this.#committedHasNewer = false;
    this.#committedHeadNewestSequence = 0;
    this.serverCounts = null;
    if (!options.keepDetails) this.clearDetails();
    this.#host.requestUpdate();
  }

  #rememberCommitted(): void {
    this.#committedFilter = this.filter;
    this.#committedFetchedFilter = this.fetchedFilter;
    this.#committedNextCursor = this.#nextCursor;
    this.#committedHasNewer = this.hasNewer;
    this.#committedHeadNewestSequence = this.#headNewestSequence;
  }

  /** Load an agent's transcript from its newest page under the requested category filter.
   *
   *  When `source.peekActivity` already holds a snapshot (from an earlier open or agent visit),
   *  hydrates synchronously on frame 0 with zero loading flash, then silently catches up via a
   *  lightweight `?since=` delta whenever the agent is still running. When switching filters
   *  with `preserveWhileLoading`, keeps the current steps visible while the global slice arrives
   *  and rolls back all committed filter/cursor state cleanly if the fetch fails.
   */
  async load(
    source: ActivityReader | null,
    agent: string | null,
    options: {
      filter?: ActivityFilter;
      keepCounts?: boolean;
      keepDetails?: boolean;
      skipStart?: boolean;
      preserveWhileLoading?: boolean;
    } = {},
  ): Promise<void> {
    const filter = options.filter ?? 'all';
    const agentChanged = this.source !== source || this.agent !== agent;
    this.#generation += 1;
    this.stopFollow();
    this.#anchorAbort?.abort();
    this.#anchorAbort = null;
    this.#anchorAttemptedFor = null;
    this.#headReloadAttemptedFor = null;
    this.#focusWalks = 0;
    this.#focusTarget = null;
    this.#lastPoke = 0;
    this.source = source;
    this.agent = agent;
    if (agentChanged || !options.keepCounts) this.serverCounts = null;
    if (agentChanged && !options.keepDetails) this.clearDetails();
    this.failed = false;

    const filterParam = filter === 'all' ? undefined : filter;
    const snapshot = source && !options.skipStart
      ? (source.peekActivity?.(agent, filterParam) ?? null)
      : null;

    if (snapshot !== null) {
      this.filter = filter;
      this.fetchedFilter = filter;
      this.hasNewer = false;
      this.#nextCursor = snapshot.nextCursor;
      this.pager.reset(snapshot.nextCursor);
      this.messages = snapshot.messages;
      this.running = snapshot.running;
      this.loaded = true;
      this.filterLoading = false;
      this.#headNewestSequence = this.#newestSequence();
      if (snapshot.counts) this.serverCounts = snapshot.counts;
      this.#rememberCommitted();
      this.#lastPoke = performance.now();
      this.#options.onLoaded?.({initial: true, previousCount: 0, currentCount: snapshot.messages.length});
      this.#host.requestUpdate();
      if (snapshot.running && source) {
        // Stale-while-revalidate: immediately catch up via tiny `?since=` delta while keeping
        // the hydrated steps visible with zero loading flash.
        await this.#pollOnce(source, true);
      } else {
        this.#scheduleFollow();
      }
      return;
    }

    if (options.preserveWhileLoading && this.loaded && source && !options.skipStart) {
      const rollback = {
        filter: this.#committedFilter,
        fetchedFilter: this.#committedFetchedFilter,
        nextCursor: this.#committedNextCursor,
        hasNewer: this.#committedHasNewer,
        headNewestSequence: this.#committedHeadNewestSequence,
      };
      this.filter = filter;
      this.fetchedFilter = filter;
      this.hasNewer = false;
      this.#nextCursor = null;
      this.pager.reset(null);
      this.filterLoading = true;
      this.#host.requestUpdate();
      await this.start({
        onFailure: () => {
          this.filter = rollback.filter;
          this.fetchedFilter = rollback.fetchedFilter;
          this.#nextCursor = rollback.nextCursor;
          this.pager.reset(rollback.nextCursor);
          this.hasNewer = rollback.hasNewer;
          this.#headNewestSequence = rollback.headNewestSequence;
        },
      });
      return;
    }

    this.filter = filter;
    this.fetchedFilter = filter;
    this.hasNewer = false;
    this.#headNewestSequence = 0;
    this.#nextCursor = null;
    this.pager.reset(null);
    this.messages = [];
    this.running = false;
    this.loaded = false;
    this.filterLoading = false;
    this.#rememberCommitted();
    this.#host.requestUpdate();
    if (!source || options.skipStart) return;
    await this.start();
  }

  /** Reload from the newest transcript head, clearing any earlier anchored window (`hasNewer`). */
  async jumpToLatest(): Promise<void> {
    if (!this.source) return;
    await this.load(this.source, this.agent, {
      filter: this.filter,
      keepCounts: true,
      keepDetails: true,
    });
  }

  /** Start reading the newest page of the currently configured `(source, agent, fetchedFilter)`. */
  async start(options: {onFailure?: () => void} = {}): Promise<void> {
    if (!this.source) return;
    const generation = this.#generation;
    this.failed = false;
    this.#host.requestUpdate();
    await this.pager.start((page) => {
      if (this.#generation !== generation) return;
      const previousCount = this.messages.length;
      this.messages = page.messages;
      this.#nextCursor = page.nextCursor;
      this.running = page.running;
      this.hasNewer = false;
      this.#headNewestSequence = this.#newestSequence();
      if (page.counts) this.serverCounts = page.counts;
      this.loaded = true;
      this.filterLoading = false;
      this.#rememberCommitted();
      this.#lastPoke = performance.now();
      this.#options.onLoaded?.({initial: true, previousCount, currentCount: page.messages.length});
    }, () => {
      if (this.#generation !== generation) return;
      this.filterLoading = false;
      options.onFailure?.();
      if (!this.loaded) this.failed = true;
    });
    if (this.#generation === generation) {
      this.filterLoading = false;
      this.#host.requestUpdate();
      this.#scheduleFollow();
    }
  }

  /** Switch category filter, filtering in memory only when the entire unfiltered agent transcript
   *  is loaded (neither older nor newer slices missing); otherwise fetch a global server-filtered
   *  slice while keeping existing matching steps visible (zero blank-pane flash). */
  selectFilter(next: ActivityFilter): void {
    if (this.filter === next) return;
    if (this.fetchedFilter === 'all' && !this.pager.hasOlder && !this.hasNewer && this.loaded) {
      this.filter = next;
      this.#rememberCommitted();
      this.#host.requestUpdate();
      return;
    }
    void this.load(this.source, this.agent, {
      filter: next,
      keepCounts: true,
      keepDetails: true,
      preserveWhileLoading: true,
    });
  }

  /** Load the next older page and merge it chronologically ahead of held messages. */
  async loadOlder(beforeApply?: () => void): Promise<boolean> {
    const generation = this.#generation;
    const beforeCount = this.messages.length;
    const beforeOldest = this.#oldestSequence();
    await this.pager.loadNext((page) => {
      if (this.#generation !== generation) return;
      beforeApply?.();
      if (page.counts) this.serverCounts = page.counts;
      this.#nextCursor = page.nextCursor;
      this.messages = mergeActivityMessages(page.messages, this.messages);
      this.#rememberCommitted();
    });
    if (this.#generation !== generation) return false;
    this.#host.requestUpdate();
    return this.messages.length > beforeCount || this.#oldestSequence() < beforeOldest;
  }

  /** Ensure a target sequence (e.g. from a Run Overview finding or step search hit) is loaded into
   *  `this.messages`, using a direct `before=` anchored fetch when jumping far back in a long Run,
   *  reloading/re-anchoring forward when jumping to a sequence newer than an earlier anchored window,
   *  and falling back cleanly to paged walks without a brittle 5-page cap.
   *
   *  Returns `true` if a load was initiated (so the caller should re-check after the update).
   */
  ensureSequenceLoaded(wanted: number, beforeApply?: () => void): boolean {
    if (!this.source || !this.loaded) return false;
    if (this.messages.some((message) => message.sequence === wanted)) return false;
    if (this.pager.state === 'loading' || this.#anchorAbort !== null) return false;

    if (this.#focusTarget !== wanted) {
      this.#focusTarget = wanted;
      this.#focusWalks = 0;
      this.#anchorAttemptedFor = null;
      this.#headReloadAttemptedFor = null;
    }

    const newest = this.#newestSequence();
    const oldest = this.#oldestSequence();

    // Forward jump: target is newer than what is currently held (e.g. after an earlier anchored
    // jump discarded newer steps, or a live run produced newer steps beyond our current slice).
    if (wanted > newest) {
      if (
        this.hasNewer
        && this.#headNewestSequence > 0
        && this.#headNewestSequence - wanted > ANCHOR_JUMP_GAP
        && this.#anchorAttemptedFor !== wanted
      ) {
        this.#anchorAttemptedFor = wanted;
        void this.#loadAnchoredSlice(wanted, beforeApply);
        return true;
      }
      if (this.#headReloadAttemptedFor !== wanted) {
        this.#headReloadAttemptedFor = wanted;
        void this.#reloadFromHead(beforeApply);
        return true;
      }
      return false;
    }

    if (wanted >= oldest) return false;
    if (!this.pager.hasOlder) return false;

    // Fast path: when jumping far back on a numeric sequence cursor, fetch one page anchored
    // just past `wanted` in O(1) instead of walking dozens of intermediate pages sequentially.
    const nextCursor = this.#nextCursor;
    const numericCursor = nextCursor !== null && /^\d+$/.test(nextCursor);
    if (
      numericCursor
      && oldest - wanted > ANCHOR_JUMP_GAP
      && this.#anchorAttemptedFor !== wanted
    ) {
      this.#anchorAttemptedFor = wanted;
      void this.#loadAnchoredSlice(wanted, beforeApply);
      return true;
    }

    if (this.#focusWalks >= MAX_FOCUS_PAGE_WALKS) return false;
    this.#focusWalks += 1;
    void this.loadOlder(beforeApply);
    return true;
  }

  async #reloadFromHead(beforeApply?: () => void): Promise<void> {
    const source = this.source;
    if (!source) return;
    const generation = this.#generation;
    const controller = new AbortController();
    this.#anchorAbort?.abort();
    this.#anchorAbort = controller;
    try {
      const filterParam = this.fetchedFilter === 'all' ? undefined : this.fetchedFilter;
      const page = await source.activity(this.agent, null, controller.signal, filterParam);
      if (controller.signal.aborted || this.#generation !== generation) return;
      beforeApply?.();
      if (page.counts) this.serverCounts = page.counts;
      this.messages = page.messages;
      this.#nextCursor = page.nextCursor;
      this.pager.reset(page.nextCursor);
      this.running = page.running;
      this.hasNewer = false;
      this.#headNewestSequence = Math.max(this.#headNewestSequence, this.#newestSequence());
      this.#rememberCommitted();
      this.#lastPoke = performance.now();
      this.#host.requestUpdate();
      this.#scheduleFollow();
    } catch {
      // Leave current window intact on transient reload failure.
    } finally {
      if (this.#anchorAbort === controller) {
        this.#anchorAbort = null;
        this.#host.requestUpdate();
      }
    }
  }

  async #loadAnchoredSlice(wanted: number, beforeApply?: () => void): Promise<void> {
    const source = this.source;
    if (!source) return;
    const generation = this.#generation;
    const controller = new AbortController();
    this.#anchorAbort?.abort();
    this.#anchorAbort = controller;
    try {
      const anchorCursor = String(wanted + ANCHOR_LOOKAHEAD);
      const filterParam = this.fetchedFilter === 'all' ? undefined : this.fetchedFilter;
      const page = await source.activity(this.agent, anchorCursor, controller.signal, filterParam);
      if (controller.signal.aborted || this.#generation !== generation) return;
      if (page.counts) this.serverCounts = page.counts;
      const hasTarget = page.messages.some((message) => message.sequence === wanted);
      if (hasTarget || (page.messages.length > 0 && (page.messages[0]?.sequence ?? Number.POSITIVE_INFINITY) <= wanted)) {
        beforeApply?.();
        // Merge only when the fetched slice is contiguous with the held window; otherwise replace
        // cleanly and record `hasNewer = true` whenever newer messages were discarded.
        const pageMin = page.messages.reduce(
          (min, message) => Math.min(min, message.sequence),
          Number.POSITIVE_INFINITY,
        );
        const pageMax = page.messages.reduce((max, message) => Math.max(max, message.sequence), 0);
        const heldMin = this.#oldestSequence();
        const heldMax = this.#newestSequence();
        const contiguous =
          this.messages.length > 0 && pageMax + 1 >= heldMin && heldMax + 1 >= pageMin;
        if (contiguous) {
          this.messages = mergeActivityMessages(page.messages, this.messages);
          if (pageMin < heldMin) {
            this.#nextCursor = page.nextCursor;
            this.pager.reset(page.nextCursor);
          }
        } else {
          this.messages = page.messages;
          this.#nextCursor = page.nextCursor;
          this.pager.reset(page.nextCursor);
          this.hasNewer = true;
        }
        this.#rememberCommitted();
        this.#host.requestUpdate();
        return;
      }
      // If the anchored slice didn't contain `wanted`, fall back in the direction of `wanted`.
      if (wanted < this.#oldestSequence() && this.pager.hasOlder) {
        this.#focusWalks += 1;
        await this.loadOlder(beforeApply);
      } else if (wanted > this.#newestSequence() && this.#headReloadAttemptedFor !== wanted) {
        this.#headReloadAttemptedFor = wanted;
        this.#anchorAbort = null;
        await this.#reloadFromHead(beforeApply);
        return;
      }
    } catch {
      if (!controller.signal.aborted && this.#generation === generation) {
        if (wanted < this.#oldestSequence() && this.pager.hasOlder) {
          this.#focusWalks += 1;
          void this.loadOlder(beforeApply);
        }
      }
    } finally {
      if (this.#anchorAbort === controller) {
        this.#anchorAbort = null;
        this.#host.requestUpdate();
      }
    }
  }

  /** External liveness poke from a parent dock (accelerates polling without cancelling in-flight reads). */
  refresh(hasSearchOverlay = false): void {
    if (!this.source) return;
    this.#lastPoke = performance.now();
    if (!this.loaded && !hasSearchOverlay) {
      if (this.failed) void this.start();
      return;
    }
    if (hasSearchOverlay || this.hasNewer) return;
    void this.#pollOnce(this.source, true);
  }

  /** Start or continue periodic live follow polling while the agent (or host) is active. */
  scheduleFollow(forceActive = false): void {
    this.#scheduleFollow(forceActive);
  }

  stopFollow(): void {
    if (this.#followTimer !== null) {
      clearTimeout(this.#followTimer);
      this.#followTimer = null;
    }
    this.#headAbort?.abort();
    this.#headAbort = null;
    this.#headQueued = false;
  }

  #scheduleFollow(forceActive = false): void {
    if (this.#followTimer !== null) {
      clearTimeout(this.#followTimer);
      this.#followTimer = null;
    }
    const active = this.running || forceActive || (this.#options.isFollowActive?.() ?? false);
    if (!active || !this.#canFollow() || this.source === null) return;
    if (this.hasNewer && !this.#options.onPoll) return;
    const generation = this.#generation;
    this.#followTimer = setTimeout(() => {
      this.#followTimer = null;
      const stillActive = this.running || forceActive || (this.#options.isFollowActive?.() ?? false);
      if (this.#generation !== generation || !this.#canFollow() || this.source === null) return;
      if (!stillActive) return;
      if (this.hasNewer && !this.#options.onPoll) return;
      if (performance.now() - this.#lastPoke >= this.#followMs / 2) {
        this.#lastPoke = performance.now();
        void this.#pollOnce(this.source);
      } else {
        this.#scheduleFollow(forceActive);
      }
    }, this.#followMs);
  }

  async #pollOnce(source: ActivityReader, forceTranscript = false): Promise<void> {
    if (this.#headAbort !== null) {
      this.#headQueued = true;
      return;
    }
    const generation = this.#generation;
    const controller = new AbortController();
    this.#headAbort = controller;
    this.#headQueued = false;
    try {
      const extraPoll = this.#options.onPoll?.(source, controller.signal).catch(() => undefined);
      const previousCount = this.messages.length;
      const held = this.#newestSequence();
      const filterParam = this.fetchedFilter === 'all' ? undefined : this.fetchedFilter;
      // Never poll `since(olderMax)` or replace the window with head while the reader is viewing
      // an earlier sequence-anchored slice (`hasNewer === true`).
      if (!this.hasNewer && (forceTranscript || this.running || !this.loaded || held === 0)) {
        if (held > 0 && source.since) {
          let cursorSeq = held;
          let delta = await source.since(this.agent, cursorSeq, controller.signal, filterParam);
          if (this.#headAbort !== controller || this.#generation !== generation) return;
          if (delta.counts) this.serverCounts = delta.counts;
          if (delta.messages.length > 0) {
            this.messages = mergeActivityMessages(this.messages, delta.messages);
          }
          // When the agent settled (`running === false`) while the panel was closed and emitted
          // a full server-capped `since` page (>= 30 messages), drain up to 3 extra delta pages
          // (or fall back to a fresh head read) so the tail is never silently truncated.
          let drains = 0;
          while (!delta.running && delta.messages.length >= SINCE_PAGE_FULL_THRESHOLD && drains < 3) {
            const nextSeq = this.#newestSequence();
            if (nextSeq <= cursorSeq) break;
            cursorSeq = nextSeq;
            drains += 1;
            delta = await source.since(this.agent, cursorSeq, controller.signal, filterParam);
            if (this.#headAbort !== controller || this.#generation !== generation) return;
            if (delta.counts) this.serverCounts = delta.counts;
            if (delta.messages.length > 0) {
              this.messages = mergeActivityMessages(this.messages, delta.messages);
            }
          }
          if (!delta.running && delta.messages.length >= SINCE_PAGE_FULL_THRESHOLD) {
            const fresh = await source.activity(this.agent, null, controller.signal, filterParam);
            if (this.#headAbort !== controller || this.#generation !== generation) return;
            if (fresh.counts) this.serverCounts = fresh.counts;
            const joined = joinActivity(this.messages, fresh.messages);
            if (joined === null) {
              this.#nextCursor = fresh.nextCursor;
              this.pager.reset(fresh.nextCursor);
            }
            this.messages = joined ?? fresh.messages;
            this.running = fresh.running;
          } else {
            this.running = delta.running;
          }
          this.#headNewestSequence = Math.max(this.#headNewestSequence, this.#newestSequence());
          this.#rememberCommitted();
        } else {
          const wasEmpty = this.messages.length === 0;
          const page = await source.activity(this.agent, null, controller.signal, filterParam);
          if (this.#headAbort !== controller || this.#generation !== generation) return;
          if (page.counts) this.serverCounts = page.counts;
          const joined = joinActivity(this.messages, page.messages);
          if (wasEmpty || joined === null) {
            this.#nextCursor = page.nextCursor;
            this.pager.reset(page.nextCursor);
          }
          this.messages = joined ?? page.messages;
          this.#headNewestSequence = Math.max(this.#headNewestSequence, this.#newestSequence());
          this.running = page.running;
          this.#rememberCommitted();
        }
        this.#options.onLoaded?.({
          initial: false,
          previousCount,
          currentCount: this.messages.length,
        });
      }
      await extraPoll;
      if (this.#generation === generation) this.#host.requestUpdate();
    } catch {
      // Transient poll errors leave existing steps on screen until the next tick.
    } finally {
      if (this.#headAbort === controller) {
        this.#headAbort = null;
        this.#lastPoke = performance.now();
        if (this.#headQueued && this.#generation === generation && this.#canFollow() && this.source === source) {
          this.#headQueued = false;
          void this.#pollOnce(source);
        } else if (this.#generation === generation) {
          this.#scheduleFollow();
        }
      }
    }
  }

  #newestSequence(): number {
    return this.messages.reduce((newest, message) => Math.max(newest, message.sequence), 0);
  }

  #oldestSequence(): number {
    return this.messages.reduce(
      (oldest, message) => Math.min(oldest, message.sequence),
      Number.POSITIVE_INFINITY,
    );
  }

  /** Memoized step & turn projection: avoids re-projecting 1,000+ steps when unrelated UI state
   *  or a 1 Hz elapsed clock changes. */
  project(input: TrajectoryProjectionInput): TrajectoryProjection {
    const prev = this.#cachedInput;
    if (
      prev !== null
      && this.#cachedProjection !== null
      && this.#cachedLocaleVersion === this.#localeVersion
      && prev.locale === input.locale
      && prev.messages === input.messages
      && prev.objective === input.objective
      && prev.running === input.running
      && prev.controls === input.controls
      && prev.brief === input.brief
      && sameStringArray(prev.terms, input.terms)
    ) {
      return this.#cachedProjection;
    }

    const steps = projectActivity(input.messages, {
      objective: input.objective,
      running: input.running,
      controls: input.controls,
      terms: input.terms,
      brief: input.brief,
    });
    const localCounts = summarizeActivitySteps(steps);
    const turnIndex = (input.terms?.length ?? 0) > 0
      ? new Map<string, ActivityStepMeta>()
      : activityTurnIndex(input.messages);
    const {toolSequences, toolResultSequences, runningToolStarts} = buildToolMaps(
      input.messages,
      input.running,
    );
    let cachedTurns: readonly TrajectoryTurn[] | null = null;
    const projection: TrajectoryProjection = {
      steps,
      localCounts,
      turnIndex,
      toolSequences,
      toolResultSequences,
      runningToolStarts,
      turns: () => {
        if (cachedTurns === null) {
          cachedTurns = groupTrajectoryTurns(steps, input.messages);
        }
        return cachedTurns;
      },
    };
    this.#cachedInput = input;
    this.#cachedLocaleVersion = this.#localeVersion;
    this.#cachedProjection = projection;
    return projection;
  }
}
