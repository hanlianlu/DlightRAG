// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Pure handlers for the Web Push service worker (ADR 0131 Decision 12).
 *
 * Kept free of DOM/ServiceWorker globals so Node unit tests exercise payload validation,
 * notification options, client messaging, and click navigation directly without a browser.
 */

export const PUSH_ARRIVED_MESSAGE = 'dlightrag:push-arrived';
export const PUSH_NAVIGATE_MESSAGE = 'dlightrag:push-navigate';
export const DEFAULT_NOTICE_URL = '/web/notices';
export const NOTIFICATION_ICON_URL = '/static/app/icons/icon-192.png';

export interface PushNoticePayload {
  readonly v: 1;
  readonly notice_id?: string;
  readonly count?: number;
  readonly title: string;
  readonly body: string;
  readonly severity: 'info' | 'action' | 'alert';
  readonly url: string;
  readonly tag: string;
}

export interface SwWindowClient {
  readonly url: string;
  postMessage(message: unknown): void;
  focus(): Promise<unknown>;
  navigate?(url: string): Promise<unknown>;
}

export interface PushEventHost {
  showNotification(title: string, options: {
    body: string;
    tag: string;
    icon: string;
    data: {url: string; noticeId: string | null};
  }): Promise<void>;
  listClients(): Promise<readonly SwWindowClient[]>;
}

export interface NotificationClickHost {
  readonly origin: string;
  listClients(): Promise<readonly SwWindowClient[]>;
  openWindow(url: string): Promise<unknown>;
}

/** Ensure a push notification URL stays inside the Web application's `/web` scope. */
export function sanitizeNotificationUrl(value: unknown): string {
  if (typeof value !== 'string') return DEFAULT_NOTICE_URL;
  const trimmed = value.trim();
  if (!trimmed || trimmed.includes('\\') || /[\r\n]/.test(trimmed)) {
    return DEFAULT_NOTICE_URL;
  }
  try {
    const parsed = new URL(trimmed, 'https://dlightrag.invalid');
    if (
      parsed.origin !== 'https://dlightrag.invalid'
      || (parsed.pathname !== '/web' && !parsed.pathname.startsWith('/web/'))
    ) {
      return DEFAULT_NOTICE_URL;
    }
    return `${parsed.pathname}${parsed.search}${parsed.hash}`;
  } catch {
    return DEFAULT_NOTICE_URL;
  }
}

/** Parse and validate a v1 Web Push payload from the server. */
export function parsePushPayload(raw: unknown): PushNoticePayload | null {
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const record = raw as Record<string, unknown>;
  if (record.v !== 1) return null;
  if (typeof record.title !== 'string' || !record.title.trim()) return null;
  if (typeof record.body !== 'string') return null;
  if (record.severity !== 'info' && record.severity !== 'action' && record.severity !== 'alert') {
    return null;
  }
  if (typeof record.tag !== 'string' || !record.tag.trim()) return null;
  const noticeId = typeof record.notice_id === 'string' && record.notice_id.trim()
    ? record.notice_id.trim()
    : undefined;
  const count = typeof record.count === 'number' && Number.isInteger(record.count) && record.count > 0
    ? record.count
    : undefined;
  return {
    v: 1,
    ...(noticeId !== undefined ? {notice_id: noticeId} : {}),
    ...(count !== undefined ? {count} : {}),
    title: record.title,
    body: record.body,
    severity: record.severity,
    url: sanitizeNotificationUrl(record.url),
    tag: record.tag,
  };
}

/** Handle one incoming `push` event: display the notification and tell open pages to refresh. */
export async function handlePushEvent(raw: unknown, host: PushEventHost): Promise<boolean> {
  const payload = parsePushPayload(raw);
  if (payload === null) return false;

  await host.showNotification(payload.title, {
    body: payload.body,
    tag: payload.tag,
    icon: NOTIFICATION_ICON_URL,
    data: {
      url: payload.url,
      noticeId: payload.notice_id ?? null,
    },
  });

  const clients = await host.listClients();
  for (const client of clients) {
    try {
      client.postMessage({
        type: PUSH_ARRIVED_MESSAGE,
        noticeId: payload.notice_id ?? null,
      });
    } catch {
      // A closing window client cannot receive messages; continue with the rest.
    }
  }
  return true;
}

/** Handle `notificationclick`: focus an open `/web` page and navigate it, or open a new window. */
export async function handleNotificationClick(
  data: unknown,
  host: NotificationClickHost,
): Promise<string> {
  const rawUrl = data !== null && typeof data === 'object' && !Array.isArray(data)
    ? (data as Record<string, unknown>).url
    : undefined;
  const url = sanitizeNotificationUrl(rawUrl);

  const clients = await host.listClients();
  const webPrefix = `${host.origin}/web`;
  const existing = clients.find(
    (client) => client.url === webPrefix || client.url.startsWith(`${webPrefix}/`),
  );

  if (existing) {
    await existing.focus();
    try {
      existing.postMessage({type: PUSH_NAVIGATE_MESSAGE, url});
    } catch {
      // Fallback to direct navigation if messaging fails.
    }
    if (typeof existing.navigate === 'function') {
      try {
        await existing.navigate(url);
      } catch {
        // Focusing + postMessage already hands off the URL if navigate is restricted.
      }
    }
    return url;
  }

  await host.openWindow(url);
  return url;
}
