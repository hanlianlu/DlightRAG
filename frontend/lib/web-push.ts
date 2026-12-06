// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Browser Web Push registration and subscription helpers (ADR 0131 Decision 12). */

export const PUSH_ARRIVED_MESSAGE = 'dlightrag:push-arrived';
export const SERVICE_WORKER_URL = '/web/sw.js';
export const SERVICE_WORKER_SCOPE = '/web/';

export interface PushSubscriptionData {
  readonly endpoint: string;
  readonly p256dh: string;
  readonly auth: string;
}

export interface BrowserPushDriver {
  isSupported(): boolean;
  permission(): NotificationPermission;
  requestPermission(): Promise<NotificationPermission>;
  getSubscription(): Promise<PushSubscriptionData | null>;
  subscribe(vapidPublicKey: string): Promise<PushSubscriptionData>;
  unsubscribe(): Promise<string | null>;
  onPushArrived(handler: () => void): () => void;
}

/** Decode an unpadded URL-safe base64 VAPID public key into bytes for `PushManager.subscribe`. */
export function urlBase64ToUint8Array(base64Url: string): Uint8Array<ArrayBuffer> {
  const padding = '='.repeat((4 - (base64Url.length % 4)) % 4);
  const base64 = (base64Url + padding).replaceAll('-', '+').replaceAll('_', '/');
  const raw = atob(base64);
  const bytes = new Uint8Array(new ArrayBuffer(raw.length));
  for (let i = 0; i < raw.length; i += 1) {
    bytes[i] = raw.charCodeAt(i);
  }
  return bytes;
}

/** Whether an existing PushSubscription's applicationServerKey matches the current VAPID key. */
export function applicationServerKeysMatch(
  existingKey: ArrayBuffer | null | undefined,
  vapidPublicKey: string,
): boolean {
  if (!existingKey) return false;
  let expected: Uint8Array<ArrayBuffer>;
  try {
    expected = urlBase64ToUint8Array(vapidPublicKey);
  } catch {
    return false;
  }
  const actual = new Uint8Array(existingKey);
  if (actual.length !== expected.length) return false;
  for (let i = 0; i < actual.length; i += 1) {
    if (actual[i] !== expected[i]) return false;
  }
  return true;
}

function extractSubscriptionData(subscription: PushSubscription): PushSubscriptionData | null {
  const json = subscription.toJSON();
  const endpoint = json.endpoint ?? subscription.endpoint;
  const p256dh = json.keys?.p256dh;
  const auth = json.keys?.auth;
  if (!endpoint || !p256dh || !auth) return null;
  return {endpoint, p256dh, auth};
}

async function getOrRegisterWorker(): Promise<ServiceWorkerRegistration> {
  const existing = await navigator.serviceWorker.getRegistration(SERVICE_WORKER_SCOPE);
  if (existing) return existing;
  return navigator.serviceWorker.register(SERVICE_WORKER_URL, {scope: SERVICE_WORKER_SCOPE});
}

export function browserPushDriver(): BrowserPushDriver {
  return {
    isSupported(): boolean {
      return typeof window !== 'undefined'
        && 'serviceWorker' in navigator
        && 'PushManager' in window
        && 'Notification' in window;
    },
    permission(): NotificationPermission {
      if (typeof window === 'undefined' || !('Notification' in window)) return 'denied';
      return Notification.permission;
    },
    requestPermission(): Promise<NotificationPermission> {
      return Notification.requestPermission();
    },
    async getSubscription(): Promise<PushSubscriptionData | null> {
      if (!this.isSupported()) return null;
      const reg = await navigator.serviceWorker.getRegistration(SERVICE_WORKER_SCOPE);
      if (!reg) return null;
      const sub = await reg.pushManager.getSubscription();
      return sub ? extractSubscriptionData(sub) : null;
    },
    async subscribe(vapidPublicKey: string): Promise<PushSubscriptionData> {
      const reg = await getOrRegisterWorker();
      let existing = await reg.pushManager.getSubscription();
      if (existing && !applicationServerKeysMatch(existing.options?.applicationServerKey, vapidPublicKey)) {
        await existing.unsubscribe();
        existing = null;
      }
      const sub = existing ?? await reg.pushManager.subscribe({
        userVisibleOnly: true,
        applicationServerKey: urlBase64ToUint8Array(vapidPublicKey),
      });
      const data = extractSubscriptionData(sub);
      if (!data) throw new Error('Browser push subscription did not include encryption keys');
      return data;
    },
    async unsubscribe(): Promise<string | null> {
      if (!this.isSupported()) return null;
      const reg = await navigator.serviceWorker.getRegistration(SERVICE_WORKER_SCOPE);
      const sub = await reg?.pushManager.getSubscription();
      if (!sub) return null;
      const endpoint = sub.endpoint;
      await sub.unsubscribe();
      return endpoint;
    },
    onPushArrived(handler: () => void): () => void {
      if (typeof navigator === 'undefined' || !('serviceWorker' in navigator)) {
        return () => {};
      }
      const listener = (event: MessageEvent): void => {
        const data = event.data as {type?: unknown} | null;
        if (data?.type === PUSH_ARRIVED_MESSAGE) handler();
      };
      navigator.serviceWorker.addEventListener('message', listener);
      return () => {
        navigator.serviceWorker.removeEventListener('message', listener);
      };
    },
  };
}
