// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {
  BATCH_DELETE_CONVERSATIONS_MAX,
  deleteAllConversations,
  deleteConversation,
  deleteConversations,
  getConversationHistory,
  listConversations,
  renameConversation,
  type BatchDeleteConversationsResult,
  type ConversationCommand,
  type ConversationMessage,
  type ConversationHistory,
  type ConversationPage,
  type ConversationSummary,
} from '../api/conversations.ts';
import {ApiError} from '../api/wire.ts';
import {isAbortError} from '../lib/errors.ts';
import {LatestRequest} from '../lib/latest-request.ts';
import {KeysetPager, type KeysetPagerStatus} from '../lib/paged.ts';
import {Store} from './base.ts';

type ConversationListState = 'loading' | 'ready' | 'error' | 'empty-error';
type ConversationViewState = 'new' | 'loading' | 'ready' | 'unavailable' | 'error';
type ConversationOpenResult = 'ready' | 'unavailable' | 'error' | 'stale';
export type ConversationMutationResult = 'ok' | 'missing' | 'error';

export interface ConversationApi {
  list(cursor: string | null, signal?: AbortSignal): Promise<ConversationPage>;
  history(
    conversationId: string,
    cursor?: string | null,
    limit?: number,
    signal?: AbortSignal,
  ): Promise<ConversationHistory>;
  rename(
    conversationId: string,
    title: string,
    signal?: AbortSignal,
  ): Promise<ConversationSummary>;
  delete(conversationId: string, signal?: AbortSignal): Promise<void>;
  deleteMany?(
    conversationIds: readonly string[],
    signal?: AbortSignal,
  ): Promise<BatchDeleteConversationsResult>;
  deleteAll(signal?: AbortSignal): Promise<void>;
}

const browserConversationApi: ConversationApi = {
  list: listConversations,
  history: getConversationHistory,
  rename: renameConversation,
  delete: deleteConversation,
  deleteMany: deleteConversations,
  deleteAll: deleteAllConversations,
};

const HISTORY_CACHE_LIMIT = 20;

/** Route-selected conversation data and its async lifecycle. */
export class ConversationStore extends Store {
  readonly #api: ConversationApi;
  #conversations: ConversationSummary[] = [];
  #activeConversationId: string | null = null;
  #history: ConversationHistory | null = null;
  /** Bounded LRU cache of loaded conversation histories for instant stale-while-revalidate switching. */
  readonly #historyCache = new Map<string, ConversationHistory>();
  /** Commands the server executed for a conversation whose history is not loaded yet. The next
   *  history page states them again; keeping them here means a command posted into a view that is
   *  open but not read does not disappear until the page arrives. */
  readonly #unloadedCommands = new Map<string, ConversationCommand[]>();
  #listState: ConversationListState = 'loading';
  #viewState: ConversationViewState = 'new';
  #viewRevision = 0;
  #listRevision = 0;
  #mutationPending = false;
  #resetEpoch = 0;
  /** The read that fills the view; opening, closing, or deleting a conversation ends the one under way. */
  readonly #viewRead = new LatestRequest();
  readonly #listPages: KeysetPager<ConversationPage>;
  readonly #olderMessages: KeysetPager<ConversationHistory>;

  constructor(api: ConversationApi = browserConversationApi) {
    super();
    this.#api = api;
    this.#listPages = new KeysetPager<ConversationPage>(
      (cursor, signal) => api.list(cursor, signal),
      () => this.changed(),
    );
    this.#olderMessages = new KeysetPager<ConversationHistory>(async (cursor, signal) => {
      const conversationId = this.#activeConversationId;
      if (conversationId === null) throw new Error('no conversation is open');
      const older = await api.history(conversationId, cursor, undefined, signal);
      if (older.conversation.conversationId !== conversationId) {
        throw new Error('older history response changed conversation identity');
      }
      return older;
    }, () => this.#publishView());
  }

  get conversations(): readonly ConversationSummary[] {
    return this.#conversations;
  }

  get activeConversationId(): string | null {
    return this.#activeConversationId;
  }

  get history(): ConversationHistory | null {
    return this.#history;
  }

  /** The server-executed commands this store holds for the open conversation, oldest first: the loaded
   *  history's, or the ones posted into a conversation whose history is not read yet. */
  get commands(): readonly ConversationCommand[] {
    if (this.#history !== null) return this.#history.commands;
    const active = this.#activeConversationId;
    return active === null ? [] : this.#unloadedCommands.get(active) ?? [];
  }

  /** The messages between this owner's conversations that the open conversation's record holds,
   *  oldest first: the loaded history's. */
  get messages(): readonly ConversationMessage[] {
    return this.#history?.messages ?? [];
  }

  get listState(): ConversationListState {
    return this.#listState;
  }

  /** The conversation list's next-page control reads this. */
  get olderConversations(): KeysetPagerStatus {
    return this.#listPages.snapshot();
  }

  /** The message list's next-page control reads this. */
  get olderMessages(): KeysetPagerStatus {
    return this.#olderMessages.snapshot();
  }

  get viewState(): ConversationViewState {
    return this.#viewState;
  }

  get viewRevision(): number {
    return this.#viewRevision;
  }

  /** Monotonic revision incremented whenever the sidebar conversation list changes (loadList,
   *  loadOlder, rename, delete, deleteAll, upsertSummary) so views can refresh lineage/childForks
   *  without triggering a full turn reset. */
  get listRevision(): number {
    return this.#listRevision;
  }

  get mutationPending(): boolean {
    return this.#mutationPending;
  }

  get canAnswer(): boolean {
    return this.#viewState === 'new' || this.#viewState === 'ready';
  }

  get answerConversationId(): string | null {
    return this.#viewState === 'ready' ? this.#activeConversationId : null;
  }

  get fallbackConversationId(): string | null {
    return this.#conversations[0]?.conversationId ?? null;
  }

  loadList(): Promise<void> {
    this.#listState = 'loading';
    return this.#listPages.start((page) => {
      this.#conversations = this.#merge([], page.items);
      this.#listRevision += 1;
      this.#listState = 'ready';
    }, () => {
      this.#listState = this.#conversations.length > 0 ? 'error' : 'empty-error';
    });
  }

  loadOlder(): Promise<void> {
    return this.#listPages.loadNext((page) => {
      this.#conversations = this.#merge(this.#conversations, page.items);
      this.#listRevision += 1;
    });
  }

  openNew(): void {
    this.#abortView();
    this.#activeConversationId = null;
    this.#history = null;
    this.#olderMessages.reset(null);
    this.#viewState = 'new';
    this.#publishView();
  }

  async open(
    conversationId: string,
    options: {showLoading?: boolean; preserveOnError?: boolean} = {},
  ): Promise<ConversationOpenResult> {
    const sameConversation = this.#activeConversationId === conversationId;
    const cached = sameConversation ? this.#history : (this.#historyCache.get(conversationId) ?? null);
    const hadHistory = cached !== null;
    const showing = sameConversation && this.#viewState === 'ready';
    const restoredFromCache = !sameConversation && cached !== null;
    // A refresh in place keeps an older page the reader already asked for.
    this.#abortView({keepOlderMessages: sameConversation && this.#history !== null});
    const signal = this.#viewRead.start();
    this.#activeConversationId = conversationId;
    if (restoredFromCache) {
      this.#history = cached;
      this.#olderMessages.reset(cached.nextCursor ?? null);
      this.#viewState = 'ready';
      this.#publishView();
    } else if (!sameConversation) {
      this.#history = null;
      this.#olderMessages.reset(null);
      if (options.showLoading !== false) {
        this.#viewState = 'loading';
        this.#publishView();
      }
    } else if (options.showLoading !== false && !hadHistory) {
      this.#viewState = 'loading';
      this.#publishView();
    }

    try {
      const recent = await this.#api.history(conversationId, null, undefined, signal);
      if (!this.#viewRead.isCurrent(signal)) return 'stale';
      if (recent.conversation.conversationId !== conversationId) {
        throw new Error('conversation history response changed conversation identity');
      }
      const base = this.#history !== null && this.#history.conversation.conversationId === conversationId
        ? this.#history
        : null;
      const replaceHistory = base !== null && this.#recentPageHasGap(base.turns, recent.turns);
      const turns = base !== null && !replaceHistory
        ? this.#mergeTurns(base.turns, recent.turns, true)
        : this.#mergeTurns([], recent.turns, true);
      // Commands share the turns' ordering space and arrive on the same page. A refresh that joins the
      // loaded range keeps the commands already read; one that opens a gap drops them with the turns.
      // A command posted before the conversation's history was ever read is waiting here to join it.
      const heldCommands = base !== null && !replaceHistory
        ? base.commands ?? []
        : [];
      const pendingCommands = this.#unloadedCommands.get(conversationId) ?? [];
      this.#unloadedCommands.delete(conversationId);
      const commands = this.#mergeCommands(heldCommands, [
        ...recent.commands,
        ...pendingCommands,
      ]);
      // A refresh that joins the loaded range keeps paging from its oldest
      // page, and any older page in flight still extends it.
      const nextCursor = base !== null && !replaceHistory
        ? base.nextCursor ?? null
        : recent.nextCursor ?? null;
      // Messages share the ordering space too and arrive on the same page, a window of it each.
      const messages = this.#mergeMessages(
        base !== null && !replaceHistory
          ? base.messages
          : [],
        recent.messages,
      );
      this.#history = {...recent, turns, commands, messages, nextCursor};
      this.#cacheHistory(conversationId, this.#history);
      if (base === null || replaceHistory) this.#olderMessages.reset(nextCursor);
      this.#activeConversationId = conversationId;
      this.#upsertHead(recent.conversation);
      this.#viewState = 'ready';
      this.#publishView();
      return 'ready';
    } catch (error) {
      if (isAbortError(error) || !this.#viewRead.isCurrent(signal)) return 'stale';
      if (this.#isRouteUnavailable(error)) {
        this.#removeSummary(conversationId);
        this.#historyCache.delete(conversationId);
        this.#history = null;
        this.#olderMessages.reset(null);
        this.#activeConversationId = conversationId;
        this.#viewState = 'unavailable';
        this.#publishView();
        return 'unavailable';
      }
      // An adopted conversation is ready with its live answer on screen and no
      // loaded history; a failed refresh leaves that view alone, as it leaves a
      // loaded or cached history alone.
      if ((options.preserveOnError && showing) || restoredFromCache) {
        return 'error';
      }
      this.#history = null;
      this.#olderMessages.reset(null);
      this.#viewState = 'error';
      this.#publishView();
      return 'error';
    } finally {
      this.#viewRead.finish(signal);
    }
  }

  loadOlderMessages(): Promise<void> {
    if (!this.#activeConversationId || this.#viewState !== 'ready') return Promise.resolve();
    return this.#olderMessages.loadNext((older) => {
      if (this.#history === null) return;
      this.#history = {
        ...this.#history,
        conversation: older.conversation,
        turns: this.#mergeTurns(this.#history.turns, older.turns, false),
        commands: this.#mergeCommands(this.#history.commands, older.commands),
        messages: this.#mergeMessages(this.#history.messages, older.messages),
        nextCursor: older.nextCursor,
      };
      this.#cacheHistory(older.conversation.conversationId, this.#history);
      this.#upsertHead(older.conversation);
    });
  }

  /** Keep a command the server has just executed, so it appears where it belongs without reading the
   *  conversation's history again. A conversation whose history is not loaded yet holds it until the
   *  page that states it arrives. */
  appendCommand(conversationId: string, command: ConversationCommand): void {
    if (this.#activeConversationId === conversationId && this.#history !== null) {
      this.#history = {
        ...this.#history,
        commands: this.#mergeCommands(this.#history.commands ?? [], [command]),
      };
      this.#cacheHistory(conversationId, this.#history);
      this.#publishView();
      return;
    }
    const cached = this.#historyCache.get(conversationId);
    if (cached !== undefined) {
      this.#cacheHistory(conversationId, {
        ...cached,
        commands: this.#mergeCommands(cached.commands ?? [], [command]),
      });
    }
    const waiting = this.#unloadedCommands.get(conversationId) ?? [];
    this.#unloadedCommands.set(
      conversationId,
      this.#mergeCommands(waiting, [command]),
    );
  }

  async refreshActive(): Promise<ConversationOpenResult> {
    const conversationId = this.#activeConversationId;
    if (!conversationId) return 'stale';
    return this.open(conversationId, {showLoading: false, preserveOnError: true});
  }

  adoptCreatedConversation(summary: ConversationSummary): void {
    this.#abortView();
    this.#upsert(summary);
    this.#activeConversationId = summary.conversationId;
    this.#history = null;
    this.#olderMessages.reset(null);
    this.#viewState = 'ready';
    // The live answer already owns the viewport; only list consumers update.
    this.changed();
  }

  upsertSummary(summary: ConversationSummary): void {
    this.#upsert(summary);
    this.changed();
  }

  async rename(
    conversationId: string,
    title: string,
    signal?: AbortSignal,
  ): Promise<ConversationMutationResult> {
    return this.#mutate(async (isStale) => {
      try {
        const renamed = await this.#api.rename(conversationId, title, signal);
        if (isStale()) return 'error';
        this.#upsert(renamed);
        const cached = this.#historyCache.get(conversationId);
        if (cached !== undefined) {
          this.#cacheHistory(conversationId, {...cached, conversation: renamed});
        }
        return 'ok';
      } catch (error) {
        if (isStale() || !this.#isMissing(error)) return 'error';
        this.#removeSummary(conversationId);
        this.#historyCache.delete(conversationId);
        if (this.#activeConversationId === conversationId) {
          this.#abortView();
          this.#history = null;
          this.#olderMessages.reset(null);
          this.#viewState = 'unavailable';
          this.#publishView();
        }
        return 'missing';
      }
    });
  }

  async delete(
    conversationId: string,
    signal?: AbortSignal,
  ): Promise<ConversationMutationResult> {
    return this.#mutate(async (isStale) => {
      // Only a deletion that goes ahead ends the read that fills the view: one refused because another
      // change is under way would leave the view loading, and nothing to say it had stopped.
      if (this.#activeConversationId === conversationId) this.#abortView();
      let result: ConversationMutationResult = 'ok';
      try {
        await this.#api.delete(conversationId, signal);
      } catch (error) {
        if (isStale() || !this.#isMissing(error)) return 'error';
        result = 'missing';
      }
      if (isStale()) return 'error';
      this.#removeSummary(conversationId);
      this.#historyCache.delete(conversationId);
      this.#unloadedCommands.delete(conversationId);
      if (this.#activeConversationId === conversationId) {
        this.#abortView();
        this.#activeConversationId = conversationId;
        this.#history = null;
        this.#olderMessages.reset(null);
        this.#viewState = 'unavailable';
        this.#publishView();
      }
      return result;
    });
  }

  async deleteMany(
    conversationIds: readonly string[],
    signal?: AbortSignal,
  ): Promise<{readonly deletedIds: readonly string[]; readonly failedIds: readonly string[]}> {
    const uniqueIds = [...new Set(conversationIds)];
    if (uniqueIds.length === 0) return {deletedIds: [], failedIds: []};
    return this.#runMutation(async (isStale) => {
      const targetSet = new Set(uniqueIds);
      if (this.#activeConversationId !== null && targetSet.has(this.#activeConversationId)) {
        this.#abortView();
      }
      const deletedIds: string[] = [];
      const failedIds: string[] = [];
      const batchDelete = this.#api.deleteMany;
      if (batchDelete) {
        for (let start = 0; start < uniqueIds.length; start += BATCH_DELETE_CONVERSATIONS_MAX) {
          if (signal?.aborted || isStale()) break;
          const chunk = uniqueIds.slice(start, start + BATCH_DELETE_CONVERSATIONS_MAX);
          try {
            await batchDelete(chunk, signal);
            if (isStale()) break;
            deletedIds.push(...chunk);
          } catch (error) {
            if (isAbortError(error) || signal?.aborted || isStale()) break;
            failedIds.push(...chunk);
          }
        }
      } else {
        for (const id of uniqueIds) {
          if (signal?.aborted || isStale()) break;
          try {
            await this.#api.delete(id, signal);
            if (isStale()) break;
            deletedIds.push(id);
          } catch (error) {
            if (isAbortError(error) || signal?.aborted || isStale()) break;
            if (this.#isMissing(error)) {
              deletedIds.push(id);
            } else {
              failedIds.push(id);
            }
          }
        }
      }
      if (isStale()) return {deletedIds: [], failedIds: uniqueIds};
      if (deletedIds.length > 0) {
        const deletedSet = new Set(deletedIds);
        const before = this.#conversations.length;
        this.#conversations = this.#conversations.filter(
          (item) => !deletedSet.has(item.conversationId),
        );
        for (const id of deletedIds) {
          this.#historyCache.delete(id);
          this.#unloadedCommands.delete(id);
        }
        if (this.#conversations.length !== before) {
          this.#listRevision += 1;
          this.changed();
        }
        if (this.#activeConversationId !== null && deletedSet.has(this.#activeConversationId)) {
          this.#abortView();
          this.#history = null;
          this.#olderMessages.reset(null);
          this.#viewState = 'unavailable';
          this.#publishView();
        }
      }
      return {deletedIds, failedIds};
    }, {deletedIds: [], failedIds: uniqueIds});
  }

  async deleteAll(signal?: AbortSignal): Promise<ConversationMutationResult> {
    return this.#mutate(async (isStale) => {
      this.#abortView();
      try {
        await this.#api.deleteAll(signal);
      } catch {
        return 'error';
      }
      if (isStale()) return 'error';
      this.#conversations = [];
      this.#listRevision += 1;
      this.#historyCache.clear();
      this.#unloadedCommands.clear();
      this.openNew();
      return 'ok';
    });
  }

  dispose(): void {
    this.#listPages.cancel();
    this.#abortView();
    this.#historyCache.clear();
  }

  /** Forget every conversation, cached history, and in-flight read (used on sign-out). */
  reset(): void {
    this.#resetEpoch += 1;
    this.#listPages.reset(null);
    this.#viewRead.cancel();
    this.#olderMessages.reset(null);
    this.#conversations = [];
    this.#activeConversationId = null;
    this.#history = null;
    this.#historyCache.clear();
    this.#unloadedCommands.clear();
    this.#listState = 'loading';
    this.#viewState = 'new';
    this.#mutationPending = false;
    this.#listRevision += 1;
    this.#viewRevision += 1;
    this.changed();
  }

  #cacheHistory(conversationId: string, entry: ConversationHistory): void {
    this.#historyCache.delete(conversationId);
    this.#historyCache.set(conversationId, entry);
    while (this.#historyCache.size > HISTORY_CACHE_LIMIT) {
      const oldest = this.#historyCache.keys().next().value;
      if (oldest !== undefined) this.#historyCache.delete(oldest);
      else break;
    }
  }

  async #runMutation<T>(
    operation: (isStale: () => boolean) => Promise<T>,
    onBusy: T,
  ): Promise<T> {
    if (this.#mutationPending) return onBusy;
    const epoch = this.#resetEpoch;
    const isStale = (): boolean => epoch !== this.#resetEpoch;
    this.#mutationPending = true;
    this.changed();
    try {
      return await operation(isStale);
    } finally {
      if (!isStale()) {
        this.#mutationPending = false;
        this.changed();
      }
    }
  }

  async #mutate(
    operation: (isStale: () => boolean) => Promise<ConversationMutationResult>,
  ): Promise<ConversationMutationResult> {
    return this.#runMutation(operation, 'error');
  }

  #publishView(): void {
    this.#viewRevision += 1;
    this.changed();
  }

  #abortView({keepOlderMessages = false}: {keepOlderMessages?: boolean} = {}): void {
    this.#viewRead.cancel();
    if (!keepOlderMessages) this.#olderMessages.cancel();
  }

  #upsert(summary: ConversationSummary): void {
    this.#conversations = this.#merge(this.#conversations, [summary]);
    this.#listRevision += 1;
  }

  /** A history page names its conversation by identity, title and times: it is a head, and says nothing of
   *  what a list row also shows (where the conversation was forked from, and the Schedule that wrote it), so
   *  what the list last read of those stays. Goal fields (`goalPhase` / `goalObjective`) are authoritative
   *  on every head response (explicitly `null` when cleared) and overwrite any stale row values. */
  #upsertHead(head: ConversationSummary): void {
    const row = this.#conversations.find((conversation) => conversation.conversationId === head.conversationId);
    this.#upsert(row === undefined ? head : {
      ...head,
      forkedFromConversationId: head.forkedFromConversationId ?? row.forkedFromConversationId,
      forkedFromTitle: head.forkedFromTitle ?? row.forkedFromTitle,
      schedule: head.schedule ?? row.schedule,
      goalPhase: head.goalPhase !== undefined ? head.goalPhase : (row.goalPhase ?? null),
      goalObjective: head.goalObjective !== undefined ? head.goalObjective : (row.goalObjective ?? null),
    });
  }

  #removeSummary(conversationId: string): void {
    const next = this.#conversations.filter(
      (conversation) => conversation.conversationId !== conversationId,
    );
    if (next.length !== this.#conversations.length) {
      this.#conversations = next;
      this.#listRevision += 1;
    }
  }

  #merge(
    existing: readonly ConversationSummary[],
    incoming: readonly ConversationSummary[],
  ): ConversationSummary[] {
    const byId = new Map(existing.map((conversation) => [
      conversation.conversationId,
      conversation,
    ]));
    for (const conversation of incoming) byId.set(conversation.conversationId, conversation);
    return this.#sort([...byId.values()]);
  }

  #recentPageHasGap(
    existing: readonly ConversationHistory['turns'][number][],
    recent: readonly ConversationHistory['turns'][number][],
  ): boolean {
    if (existing.length === 0 || recent.length === 0) return false;
    const newestExisting = Math.max(...existing.map((turn) => turn.turnNumber));
    const oldestRecent = Math.min(...recent.map((turn) => turn.turnNumber));
    return oldestRecent > newestExisting + 1;
  }

  #mergeTurns(
    existing: readonly ConversationHistory['turns'][number][],
    incoming: readonly ConversationHistory['turns'][number][],
    incomingWins: boolean,
  ): ConversationHistory['turns'] {
    const byId = new Map(existing.map((turn) => [turn.turnId, turn]));
    const byNumber = new Map(existing.map((turn) => [turn.turnNumber, turn]));
    for (const turn of incoming) {
      const sameId = byId.get(turn.turnId);
      const sameNumber = byNumber.get(turn.turnNumber);
      if (
        (sameId && (
          sameId.turnNumber !== turn.turnNumber
          || sameId.answerRunId !== turn.answerRunId
        ))
        || (sameNumber && sameNumber.turnId !== turn.turnId)
      ) {
        throw new Error('conversation turn identity changed across history pages');
      }
      const kept = !sameId || incomingWins ? turn : sameId;
      byId.set(turn.turnId, kept);
      byNumber.set(turn.turnNumber, kept);
    }
    return [...byId.values()].sort((left, right) => left.turnNumber - right.turnNumber);
  }

  /** Commands of the loaded range, oldest first. A page states the newest version of a command it
   *  repeated; a command whose place in the ordering changed would mean the two pages disagree about
   *  the same command, which is not something the store can draw. */
  #mergeCommands(
    existing: readonly ConversationCommand[],
    incoming: readonly ConversationCommand[],
  ): ConversationCommand[] {
    const byId = new Map(existing.map((command) => [command.commandId, command]));
    for (const command of incoming) {
      const same = byId.get(command.commandId);
      if (same && same.sequence !== command.sequence) {
        throw new Error('conversation command identity changed across history pages');
      }
      byId.set(command.commandId, command);
    }
    return [...byId.values()].sort((left, right) => left.sequence - right.sequence);
  }

  /** The messages of two pages as one list in order, a message on both pages once. */
  #mergeMessages(
    existing: readonly ConversationMessage[],
    incoming: readonly ConversationMessage[],
  ): ConversationMessage[] {
    const byId = new Map(existing.map((message) => [message.messageId, message]));
    for (const message of incoming) byId.set(message.messageId, message);
    return [...byId.values()].sort((left, right) => left.sequence - right.sequence);
  }

  #sort(conversations: readonly ConversationSummary[]): ConversationSummary[] {
    return [...conversations].sort((left, right) => {
      const leftMillis = Date.parse(left.updatedAt);
      const rightMillis = Date.parse(right.updatedAt);
      if (leftMillis !== rightMillis) return rightMillis - leftMillis;
      const microsecondOrder = this.#microsecondRemainder(right.updatedAt)
        - this.#microsecondRemainder(left.updatedAt);
      if (microsecondOrder !== 0) return microsecondOrder;
      return right.conversationId.localeCompare(left.conversationId);
    });
  }

  #microsecondRemainder(timestamp: string): number {
    const fraction = /\.(\d+)(?:Z|[+-]\d\d:\d\d)$/.exec(timestamp)?.[1] ?? '';
    return Number(fraction.padEnd(6, '0').slice(3, 6) || 0);
  }

  #isMissing(error: unknown): boolean {
    return error instanceof ApiError && error.status === 404;
  }

  #isRouteUnavailable(error: unknown): boolean {
    return this.#isMissing(error) || (error instanceof ApiError && error.status === 422);
  }
}
