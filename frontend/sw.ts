// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** DlightRAG Web Push service worker (`/web/sw.js`, scoped to `/web/`).
 *
 * Handles ONLY `push` and `notificationclick` (ADR 0131 Decision 12). No `fetch` handler and no
 * Cache Storage, so it can never serve a stale application shell. On `pushsubscriptionchange` it
 * does nothing: the next page load registers the replacement subscription and 410 removes the old.
 */

import {
  handleNotificationClick,
  handlePushEvent,
  type NotificationClickHost,
  type PushEventHost,
  type SwWindowClient,
} from './lib/push-sw.ts';

interface SwPushEvent extends Event {
  readonly data: {json(): unknown} | null;
  waitUntil(promise: Promise<unknown>): void;
}

interface SwNotificationClickEvent extends Event {
  readonly notification: {
    readonly data: unknown;
    close(): void;
  };
  waitUntil(promise: Promise<unknown>): void;
}

interface SwGlobalScope {
  readonly location: {readonly origin: string};
  readonly registration: {
    showNotification(title: string, options?: NotificationOptions): Promise<void>;
  };
  readonly clients: {
    matchAll(options: {type: 'window'; includeUncontrolled: boolean}): Promise<SwWindowClient[]>;
    openWindow(url: string): Promise<unknown>;
  };
  addEventListener(type: 'push', listener: (event: SwPushEvent) => void): void;
  addEventListener(
    type: 'notificationclick',
    listener: (event: SwNotificationClickEvent) => void,
  ): void;
}

const sw = globalThis as unknown as SwGlobalScope;

const pushHost: PushEventHost = {
  showNotification: (title, options) => sw.registration.showNotification(title, options),
  listClients: () => sw.clients.matchAll({type: 'window', includeUncontrolled: true}),
};

const clickHost: NotificationClickHost = {
  get origin() { return sw.location.origin; },
  listClients: () => sw.clients.matchAll({type: 'window', includeUncontrolled: true}),
  openWindow: (url) => sw.clients.openWindow(url),
};

sw.addEventListener('push', (event) => {
  let parsed: unknown = null;
  try {
    parsed = event.data?.json() ?? null;
  } catch {
    return;
  }
  event.waitUntil(handlePushEvent(parsed, pushHost));
});

sw.addEventListener('notificationclick', (event) => {
  event.notification.close();
  event.waitUntil(handleNotificationClick(event.notification.data, clickHost));
});
