// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Shared store for the Web Notices inbox (ADR 0131 Decision 11).
 *
 * Holds the unread summary for the sidebar row and compact drawer opener, the open and resolved
 * pages for the Notices dialog, freshness polling (on start, every 60 seconds while visible, on
 * visibility restore, and when a Run settles), and app-icon badge updates where supported.
 */

import {
  type ListNoticesOptions,
  listNotices,
  markAllNoticesRead,
  markNoticeDone,
  markNoticeRead,
  type Notice,
  type NoticeState,
  type NoticeUnread,
  readNoticesSummary,
} from '../api/notices.ts';
import {deletePushSubscription, putPushSubscription} from '../api/push.ts';
import {ApiError} from '../api/wire.ts';
import {LatestRequest} from '../lib/latest-request.ts';
import {readStored, writeStored} from '../lib/storage.ts';
import {type BrowserPushDriver, browserPushDriver} from '../lib/web-push.ts';
import {Store} from './base.ts';

const PUSH_OPT_OUT_KEY = 'dlightrag-push-disabled';

export type NoticeListState = 'idle' | 'loading' | 'ready' | 'error';

export type NoticeOutcome =
  | {kind: 'ok'}
  | {kind: 'gone'}
  | {kind: 'conflict'; reason: string | null}
  | {kind: 'failed'; reason: string | null}
  | {kind: 'busy'};

export type PushToggleOutcome =
  | {kind: 'ok'}
  | {kind: 'denied'}
  | {kind: 'unsupported'}
  | {kind: 'failed'; reason: string | null};

export interface NoticeApi {
  list: (options?: ListNoticesOptions) => ReturnType<typeof listNotices>;
  summary: typeof readNoticesSummary;
  markRead: typeof markNoticeRead;
  markAllRead: typeof markAllNoticesRead;
  done: typeof markNoticeDone;
  putPushSubscription: typeof putPushSubscription;
  deletePushSubscription: typeof deletePushSubscription;
}

const WIRE: NoticeApi = {
  list: listNotices,
  summary: readNoticesSummary,
  markRead: markNoticeRead,
  markAllRead: markAllNoticesRead,
  done: markNoticeDone,
  putPushSubscription,
  deletePushSubscription,
};

export const SUMMARY_POLL_MS = 60_000;

const ZERO_UNREAD: NoticeUnread = {action: 0, alert: 0, info: 0};

interface BadgeHost {
  setAppBadge?: (contents?: number) => Promise<void>;
  clearAppBadge?: () => Promise<void>;
}

function defaultApplyBadge(count: number): void {
  if (typeof navigator === 'undefined') return;
  const nav = navigator as Navigator & BadgeHost;
  if (count > 0) {
    if (typeof nav.setAppBadge === 'function') void nav.setAppBadge(count).catch(() => {});
  } else if (typeof nav.clearAppBadge === 'function') {
    void nav.clearAppBadge().catch(() => {});
  }
}

export interface NoticeStoreOptions {
  api?: Partial<NoticeApi>;
  pollIntervalMs?: number;
  applyBadge?: (count: number) => void;
  pushDriver?: BrowserPushDriver;
}

export class NoticeStore extends Store {
  readonly #api: NoticeApi;
  readonly #pollIntervalMs: number;
  readonly #applyBadge: (count: number) => void;
  readonly #pushDriver: BrowserPushDriver;
  readonly #summaryReads = new LatestRequest();
  readonly #openReads = new LatestRequest();
  readonly #resolvedReads = new LatestRequest();
  readonly #pending = new Set<string>();

  #summary: NoticeUnread = ZERO_UNREAD;
  #openNotices: readonly Notice[] = [];
  #resolvedNotices: readonly Notice[] = [];
  #openNextCursor: string | null = null;
  #resolvedNextCursor: string | null = null;
  #openState: NoticeListState = 'idle';
  #resolvedState: NoticeListState = 'idle';
  #loadingMore: Record<NoticeState, boolean> = {open: false, resolved: false};
  #markingAll = false;

  #pushOffered = false;
  #pushVapidPublicKey: string | null = null;
  #pushSubscribed = false;
  #pushPending = false;
  #pushMessageCleanup: (() => void) | null = null;

  #polling = false;
  #timer: ReturnType<typeof setInterval> | null = null;
  #visibilityCleanup: (() => void) | null = null;

  constructor(options: NoticeStoreOptions = {}) {
    super();
    this.#api = {...WIRE, ...options.api};
    this.#pollIntervalMs = options.pollIntervalMs ?? SUMMARY_POLL_MS;
    this.#applyBadge = options.applyBadge ?? defaultApplyBadge;
    this.#pushDriver = options.pushDriver ?? browserPushDriver();
  }

  get summary(): NoticeUnread { return this.#summary; }

  /** Unread open Notices that wait on the reader (`action` + `alert`; `info` never counts). */
  get waitingCount(): number { return this.#summary.action + this.#summary.alert; }

  /** Whether any unread open Notice is an `alert` (paints the pill in the danger role). */
  get hasAlert(): boolean { return this.#summary.alert > 0; }

  notices(state: NoticeState): readonly Notice[] {
    return state === 'open' ? this.#openNotices : this.#resolvedNotices;
  }

  listState(state: NoticeState): NoticeListState {
    return state === 'open' ? this.#openState : this.#resolvedState;
  }

  nextCursor(state: NoticeState): string | null {
    return state === 'open' ? this.#openNextCursor : this.#resolvedNextCursor;
  }

  isLoadingMore(state: NoticeState): boolean {
    return this.#loadingMore[state];
  }

  isPending(noticeId: string): boolean {
    return this.#pending.has(noticeId);
  }

  get markingAll(): boolean { return this.#markingAll; }

  /** Whether the deployment offers Web Push and this browser supports it. */
  get pushOffered(): boolean {
    return this.#pushOffered && this.#pushVapidPublicKey !== null && this.#pushDriver.isSupported();
  }

  /** Whether this browser currently holds an active Web Push subscription. */
  get pushSubscribed(): boolean { return this.#pushSubscribed; }

  /** Whether a push subscribe/unsubscribe toggle is currently in flight. */
  get pushPending(): boolean { return this.#pushPending; }

  /** Configure Web Push from bootstrap and renew the subscription on load if permission is granted. */
  async configurePush(enabled: boolean, vapidPublicKey: string | null, locale: string): Promise<void> {
    this.#pushOffered = enabled && vapidPublicKey !== null;
    this.#pushVapidPublicKey = enabled ? vapidPublicKey : null;
    this.#pushMessageCleanup?.();
    this.#pushMessageCleanup = null;

    if (!this.pushOffered || !this.#pushVapidPublicKey) {
      this.#pushSubscribed = false;
      this.changed();
      return;
    }

    this.#pushMessageCleanup = this.#pushDriver.onPushArrived(() => {
      void this.refreshSummary();
    });

    if (this.#pushDriver.permission() !== 'granted') {
      this.#pushSubscribed = false;
      this.changed();
      return;
    }

    const optedOut = readStored(PUSH_OPT_OUT_KEY) === '1';
    try {
      const existing = await this.#pushDriver.getSubscription();
      if (optedOut && !existing) {
        this.#pushSubscribed = false;
        this.changed();
        return;
      }
      // Always route through subscribe(vapidPublicKey) so a rotated VAPID key unsubscribes
      // the stale browser subscription and creates a fresh one before renewing with the server.
      const sub = await this.#pushDriver.subscribe(this.#pushVapidPublicKey);
      await this.#api.putPushSubscription({
        endpoint: sub.endpoint,
        keys: {p256dh: sub.p256dh, auth: sub.auth},
        locale,
      });
      this.#pushSubscribed = true;
    } catch {
      this.#pushSubscribed = false;
    }
    this.changed();
  }

  /** Turn Web Push on or off for this browser. */
  async setPushEnabled(enabled: boolean, locale: string): Promise<PushToggleOutcome> {
    if (this.#pushPending) return {kind: 'failed', reason: null};
    if (!this.pushOffered || !this.#pushVapidPublicKey) return {kind: 'unsupported'};

    this.#pushPending = true;
    this.changed();
    try {
      if (enabled) {
        let permission = this.#pushDriver.permission();
        if (permission === 'default') {
          permission = await this.#pushDriver.requestPermission();
        }
        if (permission !== 'granted') {
          this.#pushSubscribed = false;
          return {kind: 'denied'};
        }
        const sub = await this.#pushDriver.subscribe(this.#pushVapidPublicKey);
        await this.#api.putPushSubscription({
          endpoint: sub.endpoint,
          keys: {p256dh: sub.p256dh, auth: sub.auth},
          locale,
        });
        writeStored(PUSH_OPT_OUT_KEY, null);
        this.#pushSubscribed = true;
        return {kind: 'ok'};
      }

      const endpoint = await this.#pushDriver.unsubscribe();
      if (endpoint) {
        await this.#api.deletePushSubscription(endpoint);
      }
      writeStored(PUSH_OPT_OUT_KEY, '1');
      this.#pushSubscribed = false;
      return {kind: 'ok'};
    } catch (error) {
      return {kind: 'failed', reason: error instanceof ApiError ? error.detail : null};
    } finally {
      this.#pushPending = false;
      this.changed();
    }
  }

  /** Start freshness polling: read summary now, every 60s while visible, and on visibility restore. */
  startPolling(): void {
    if (this.#polling) return;
    this.#polling = true;
    const visible = (): boolean =>
      typeof document === 'undefined' || document.visibilityState === 'visible';
    if (visible()) void this.refreshSummary();
    this.#timer = setInterval(() => {
      if (visible()) void this.refreshSummary();
    }, this.#pollIntervalMs);
    if (typeof document !== 'undefined') {
      const onVisibility = (): void => {
        if (document.visibilityState === 'visible') void this.refreshSummary();
      };
      document.addEventListener('visibilitychange', onVisibility);
      this.#visibilityCleanup = () => {
        document.removeEventListener('visibilitychange', onVisibility);
      };
    }
  }

  stopPolling(): void {
    if (!this.#polling) return;
    this.#polling = false;
    if (this.#timer !== null) {
      clearInterval(this.#timer);
      this.#timer = null;
    }
    this.#visibilityCleanup?.();
    this.#visibilityCleanup = null;
  }

  /** Refresh the summary whenever a watched Run settles (most Notices follow one). */
  followRuns(runs: {subscribeSettled(handler: () => void): () => void}): () => void {
    return runs.subscribeSettled(() => {
      if (this.#polling) void this.refreshSummary();
    });
  }

  async refreshSummary(): Promise<void> {
    const signal = this.#summaryReads.start();
    try {
      const unread = await this.#api.summary(signal);
      if (!this.#summaryReads.isCurrent(signal)) return;
      this.#setSummary(unread);
    } catch {
      // A failed background summary poll leaves the last known count intact.
    } finally {
      this.#summaryReads.finish(signal);
    }
  }

  async load(state: NoticeState, locale: string): Promise<void> {
    const tracker = state === 'open' ? this.#openReads : this.#resolvedReads;
    const hadReady = this.listState(state) === 'ready';
    if (!hadReady) {
      this.#setListState(state, 'loading');
      this.changed();
    }
    const signal = tracker.start();
    try {
      const page = await this.#api.list({state, locale, signal});
      if (!tracker.isCurrent(signal)) return;
      if (state === 'open') {
        this.#openNotices = page.notices;
        this.#openNextCursor = page.nextCursor;
        this.#openState = 'ready';
      } else {
        this.#resolvedNotices = page.notices;
        this.#resolvedNextCursor = page.nextCursor;
        this.#resolvedState = 'ready';
      }
      this.changed();
    } catch {
      if (!tracker.isCurrent(signal)) return;
      if (!hadReady) {
        this.#setListState(state, 'error');
        this.changed();
      }
    } finally {
      tracker.finish(signal);
    }
  }

  async loadMore(state: NoticeState, locale: string): Promise<void> {
    const cursor = this.nextCursor(state);
    if (!cursor || this.#loadingMore[state]) return;
    this.#loadingMore[state] = true;
    this.changed();
    try {
      const page = await this.#api.list({state, locale, cursor});
      const existing = this.notices(state);
      const seen = new Set(existing.map((n) => n.noticeId));
      const merged = [...existing, ...page.notices.filter((n) => !seen.has(n.noticeId))];
      if (state === 'open') {
        this.#openNotices = merged;
        this.#openNextCursor = page.nextCursor;
      } else {
        this.#resolvedNotices = merged;
        this.#resolvedNextCursor = page.nextCursor;
      }
    } catch {
      // Keep the items already loaded; the user can retry Load more.
    } finally {
      this.#loadingMore[state] = false;
      this.changed();
    }
  }

  async markRead(noticeId: string): Promise<NoticeOutcome> {
    if (this.#pending.has(noticeId)) return {kind: 'busy'};
    this.#pending.add(noticeId);
    this.changed();
    try {
      await this.#api.markRead(noticeId);
      const openTarget = this.#openNotices.find((n) => n.noticeId === noticeId);
      if (openTarget && !openTarget.read) {
        this.#openNotices = this.#openNotices.map((n) =>
          n.noticeId === noticeId ? {...n, read: true} : n,
        );
        this.#decrementSummary(openTarget.severity);
      }
      this.#resolvedNotices = this.#resolvedNotices.map((n) =>
        n.noticeId === noticeId ? {...n, read: true} : n,
      );
      this.changed();
      void this.refreshSummary();
      return {kind: 'ok'};
    } catch (error) {
      if (error instanceof ApiError && error.status === 404) {
        this.#drop(noticeId);
        return {kind: 'gone'};
      }
      return {kind: 'failed', reason: error instanceof ApiError ? error.detail : null};
    } finally {
      this.#pending.delete(noticeId);
      this.changed();
    }
  }

  async markAllRead(): Promise<NoticeOutcome> {
    if (this.#markingAll) return {kind: 'busy'};
    if (this.#openNotices.length === 0) return {kind: 'ok'};
    const upToSeq = Math.max(...this.#openNotices.map((n) => n.openedSeq));
    this.#markingAll = true;
    this.changed();
    try {
      await this.#api.markAllRead(upToSeq);
      this.#openNotices = this.#openNotices.map((n) =>
        n.openedSeq <= upToSeq ? {...n, read: true} : n,
      );
      this.changed();
      await this.refreshSummary();
      return {kind: 'ok'};
    } catch (error) {
      return {kind: 'failed', reason: error instanceof ApiError ? error.detail : null};
    } finally {
      this.#markingAll = false;
      this.changed();
    }
  }

  async done(noticeId: string, locale: string): Promise<NoticeOutcome> {
    if (this.#pending.has(noticeId)) return {kind: 'busy'};
    this.#pending.add(noticeId);
    this.changed();
    try {
      await this.#api.done(noticeId);
      const removed = this.#openNotices.find((n) => n.noticeId === noticeId);
      this.#openNotices = this.#openNotices.filter((n) => n.noticeId !== noticeId);
      if (removed && !removed.read) this.#decrementSummary(removed.severity);
      this.changed();
      void this.refreshSummary();
      if (this.#resolvedState === 'ready') void this.load('resolved', locale);
      return {kind: 'ok'};
    } catch (error) {
      if (error instanceof ApiError && error.status === 404) {
        this.#drop(noticeId);
        return {kind: 'gone'};
      }
      if (error instanceof ApiError && error.status === 409) {
        return {kind: 'conflict', reason: error.detail};
      }
      return {kind: 'failed', reason: error instanceof ApiError ? error.detail : null};
    } finally {
      this.#pending.delete(noticeId);
      this.changed();
    }
  }

  forget(): void {
    this.stopPolling();
    this.#pushMessageCleanup?.();
    this.#pushMessageCleanup = null;
    this.#pushOffered = false;
    this.#pushVapidPublicKey = null;
    this.#pushSubscribed = false;
    this.#pushPending = false;
    this.#summaryReads.cancel();
    this.#openReads.cancel();
    this.#resolvedReads.cancel();
    this.#pending.clear();
    this.#openNotices = [];
    this.#resolvedNotices = [];
    this.#openNextCursor = null;
    this.#resolvedNextCursor = null;
    this.#openState = 'idle';
    this.#resolvedState = 'idle';
    this.#loadingMore = {open: false, resolved: false};
    this.#markingAll = false;
    this.#setSummary(ZERO_UNREAD);
  }

  #setSummary(next: NoticeUnread): void {
    const prev = this.#summary;
    const same = prev.action === next.action && prev.alert === next.alert && prev.info === next.info;
    this.#summary = next;
    this.#applyBadge(next.action + next.alert);
    if (!same) this.changed();
  }

  #decrementSummary(severity: Notice['severity']): void {
    this.#setSummary({
      action: severity === 'action' ? Math.max(0, this.#summary.action - 1) : this.#summary.action,
      alert: severity === 'alert' ? Math.max(0, this.#summary.alert - 1) : this.#summary.alert,
      info: severity === 'info' ? Math.max(0, this.#summary.info - 1) : this.#summary.info,
    });
  }

  #setListState(state: NoticeState, next: NoticeListState): void {
    if (state === 'open') this.#openState = next;
    else this.#resolvedState = next;
  }

  #drop(noticeId: string): void {
    const before = this.#openNotices.length;
    this.#openNotices = this.#openNotices.filter((n) => n.noticeId !== noticeId);
    if (this.#openNotices.length !== before) this.changed();
  }
}
