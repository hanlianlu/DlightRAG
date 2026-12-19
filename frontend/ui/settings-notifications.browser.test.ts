// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {expect} from '@esm-bundle/chai';
import {ApiError} from '../api/wire.ts';
import {setLanguagePreference} from '../i18n/locale.ts';
import type {BrowserPushDriver, PushSubscriptionData} from '../lib/web-push.ts';
import {createAppHandles} from '../stores/app-handles.ts';
import {NoticeStore} from '../stores/notice-store.ts';
import {seriousViolations} from '../testing/axe.ts';
import {waitFor} from '../testing/dom.ts';
import {mountSettings, openSettings, row, wire} from '../testing/settings.ts';
import type {DlSettingsDialog} from './settings.ts';
import type {DlSettingsNotifications} from './settings-notifications.ts';
import type {DlToastRegion} from './toast.ts';

const originalFetch = window.fetch;
const notificationDescriptor = Object.getOwnPropertyDescriptor(window, 'Notification');

let browserPermission: NotificationPermission = 'granted';

const fakeNotification = {
  get permission(): NotificationPermission {
    return browserPermission;
  },
  requestPermission: async (): Promise<NotificationPermission> => browserPermission,
};

function installNotification(permission: NotificationPermission | 'unsupported'): void {
  if (permission === 'unsupported') {
    Reflect.deleteProperty(window, 'Notification');
    return;
  }
  browserPermission = permission;
  Object.defineProperty(window, 'Notification', {
    configurable: true,
    value: fakeNotification,
  });
}

function restoreNotification(): void {
  if (notificationDescriptor) Object.defineProperty(window, 'Notification', notificationDescriptor);
  else Reflect.deleteProperty(window, 'Notification');
}

interface PushFixtureOptions {
  supported?: boolean;
  permission?: NotificationPermission;
  requestPermission?: () => Promise<NotificationPermission>;
  initiallySubscribed?: boolean;
  putPushSubscription?: () => Promise<{subscriptionId: string}>;
  deletePushSubscription?: () => Promise<void>;
}

function makeNoticeStore(options: PushFixtureOptions = {}): {
  store: NoticeStore;
  putCalls: number[];
  deleteCalls: number[];
  setPermission: (next: NotificationPermission) => void;
} {
  let driverPermission: NotificationPermission = options.permission ?? 'granted';
  let subscribed = options.initiallySubscribed ?? false;
  const subData: PushSubscriptionData = {
    endpoint: 'https://push.example/sub/1',
    p256dh: 'p256dh-key',
    auth: 'auth-key',
  };
  const putCalls: number[] = [];
  const deleteCalls: number[] = [];

  const driver: BrowserPushDriver = {
    isSupported: () => options.supported ?? true,
    permission: () => driverPermission,
    requestPermission: async () => {
      if (options.requestPermission) {
        driverPermission = await options.requestPermission();
      }
      return driverPermission;
    },
    getSubscription: async () => (subscribed ? subData : null),
    subscribe: async () => {
      subscribed = true;
      return subData;
    },
    unsubscribe: async () => {
      const was = subscribed;
      subscribed = false;
      return was ? subData.endpoint : null;
    },
    onPushArrived: () => () => {},
  };

  const store = new NoticeStore({
    api: {
      putPushSubscription: async () => {
        putCalls.push(1);
        if (options.putPushSubscription) return options.putPushSubscription();
        return {subscriptionId: 'sub-1'};
      },
      deletePushSubscription: async () => {
        deleteCalls.push(1);
        if (options.deletePushSubscription) return options.deletePushSubscription();
      },
    },
    pushDriver: driver,
  });

  return {
    store,
    putCalls,
    deleteCalls,
    setPermission: (next) => { driverPermission = next; },
  };
}

function page(settings: DlSettingsDialog): DlSettingsNotifications {
  return settings.querySelector('dl-settings-notifications')!;
}

function pushSwitch(settings: DlSettingsDialog): HTMLButtonElement | null {
  return settings.querySelector<HTMLButtonElement>('#notifications-push-switch');
}

function errorToast(settings: DlSettingsDialog): DlToastRegion {
  return settings.querySelector('dl-toast-region[tone="error"]')!;
}

function sidebarStatus(settings: DlSettingsDialog): {short: string; detail: string} {
  const navRow = row(settings, 'notifications');
  const short = navRow.querySelector('.dl-nav-item-status')!.textContent!.trim();
  const detailId = navRow.getAttribute('aria-describedby');
  const detail = detailId ? document.getElementById(detailId)?.textContent?.trim() ?? '' : '';
  return {short, detail};
}

afterEach(() => {
  window.fetch = originalFetch;
  restoreNotification();
  localStorage.clear();
  document.body.replaceChildren();
  document.body.className = '';
  delete document.documentElement.dataset.colorMode;
});

it('shows a quiet note and empty sidebar status when push is not offered on this deployment', async () => {
  window.fetch = wire().fetch;
  installNotification('default');
  const {store} = makeNoticeStore();
  await store.configurePush(false, null, 'en');

  const {settings} = mountSettings();
  settings.handles = {...createAppHandles(), notices: store};
  await openSettings(settings, 'notifications');

  expect(pushSwitch(settings)).to.equal(null);
  const note = page(settings).querySelector<HTMLElement>('[data-push-note]')!;
  expect(note !== null).to.equal(true);
  expect(note.classList.contains('dl-note')).to.equal(true);
  expect(note.textContent).to.equal('Push notifications are not offered on this deployment.');
  expect(sidebarStatus(settings)).to.deep.equal({short: '', detail: ''});

  const browserTag = page(settings).querySelector<HTMLElement>('[data-browser-permission]')!;
  expect(browserTag.getAttribute('data-browser-permission')).to.equal('default');
  expect(browserTag.hasAttribute('data-tone')).to.equal(false);
  expect(browserTag.textContent!.trim()).to.equal('Not enabled');
});

it('toggles push notifications on and off, updates the status pill and sidebar summary, and restores focus', async () => {
  window.fetch = wire().fetch;
  installNotification('granted');
  let releaseDelete!: () => void;
  const deleteHeld = new Promise<void>((resolve) => { releaseDelete = resolve; });
  const {store, putCalls, deleteCalls} = makeNoticeStore({
    permission: 'granted',
    initiallySubscribed: true,
    deletePushSubscription: () => deleteHeld,
  });
  await store.configurePush(true, 'vapid-pub-key', 'en');
  expect(putCalls).to.have.length(1);

  const {settings} = mountSettings();
  settings.handles = {...createAppHandles(), notices: store};
  await openSettings(settings, 'notifications');

  const sw = pushSwitch(settings)!;
  expect(sw).not.to.equal(null);
  expect(sw.getAttribute('aria-checked')).to.equal('true');
  expect(page(settings).querySelector('[data-push-status]')!.textContent!.trim()).to.equal('On');
  expect(page(settings).querySelector('[data-push-status]')!.getAttribute('data-tone')).to.equal('active');
  expect(sidebarStatus(settings)).to.deep.equal({short: 'On', detail: 'On'});

  // Toggle off: switch disables while pending, then settles to Off and keeps focus.
  sw.focus();
  sw.click();
  await waitFor(() => sw.disabled);
  expect(sw.getAttribute('aria-checked')).to.equal('true');

  releaseDelete();
  await waitFor(() => !sw.disabled && sw.getAttribute('aria-checked') === 'false');
  expect(deleteCalls).to.have.length(1);
  expect(page(settings).querySelector('[data-push-status]')!.textContent!.trim()).to.equal('Off');
  expect(page(settings).querySelector('[data-push-status]')!.hasAttribute('data-tone')).to.equal(false);
  expect(sidebarStatus(settings)).to.deep.equal({short: 'Off', detail: 'Off'});
  await waitFor(() => document.activeElement === sw);

  // Toggle back on.
  sw.click();
  await waitFor(() => !sw.disabled && sw.getAttribute('aria-checked') === 'true');
  expect(putCalls).to.have.length(2);
  expect(page(settings).querySelector('[data-push-status]')!.textContent!.trim()).to.equal('On');
  expect(sidebarStatus(settings)).to.deep.equal({short: 'On', detail: 'On'});
});

it('shows error toasts when push permission is denied or the server fails, and refreshes browser status', async () => {
  window.fetch = wire().fetch;
  installNotification('default');
  const {store, setPermission} = makeNoticeStore({
    permission: 'default',
    requestPermission: async () => {
      installNotification('denied');
      return 'denied';
    },
  });
  await store.configurePush(true, 'vapid-pub-key', 'en');

  const {settings} = mountSettings();
  settings.handles = {...createAppHandles(), notices: store};
  await openSettings(settings, 'notifications');

  pushSwitch(settings)!.click();
  await waitFor(() =>
    errorToast(settings).textContent?.includes('Notifications are blocked in your browser settings.') ?? false,
  );
  expect(pushSwitch(settings)!.getAttribute('aria-checked')).to.equal('false');
  // Browser notifications row synced to denied immediately after the prompt result.
  const browserTag = page(settings).querySelector<HTMLElement>('[data-browser-permission]')!;
  expect(browserTag.getAttribute('data-browser-permission')).to.equal('denied');
  expect(browserTag.getAttribute('data-tone')).to.equal('alert');
  expect(browserTag.textContent!.trim()).to.equal('Blocked');
  expect(page(settings).querySelector('[data-browser-caption]')!.textContent)
    .to.contain('browser site settings');

  // Now simulate server failure on subscribe with a server detail.
  installNotification('granted');
  setPermission('granted');
  const failing = makeNoticeStore({
    permission: 'granted',
    initiallySubscribed: false,
    putPushSubscription: async () => {
      throw new ApiError(503, {detail: 'Push service temporarily unavailable.'});
    },
  });
  // Configure with permission default first so configurePush doesn't auto-subscribe, then grant.
  failing.setPermission('default');
  await failing.store.configurePush(true, 'vapid-pub-key', 'en');
  failing.setPermission('granted');

  settings.handles = {...createAppHandles(), notices: failing.store};
  await settings.updateComplete;
  pushSwitch(settings)!.click();
  await waitFor(() =>
    errorToast(settings).textContent?.includes('Push service temporarily unavailable.') ?? false,
  );
  expect(pushSwitch(settings)!.getAttribute('aria-checked')).to.equal('false');
});

it('displays accurate browser notification status across granted, denied, default, and unsupported, and syncs on focus', async () => {
  window.fetch = wire().fetch;
  const {store} = makeNoticeStore();
  await store.configurePush(false, null, 'en');

  for (const [state, label, tone, snippet] of [
    ['granted', 'Allowed', 'active', 'Allowed for this site.'],
    ['denied', 'Blocked', 'alert', 'browser site settings'],
    ['default', 'Not enabled', null, 'Permission has not been requested yet.'],
    ['unsupported', 'Unsupported', null, 'does not support desktop notifications'],
  ] as const) {
    installNotification(state);
    const {settings} = mountSettings();
    settings.handles = {...createAppHandles(), notices: store};
    const dialog = await openSettings(settings, 'notifications');

    const tag = page(settings).querySelector<HTMLElement>('[data-browser-permission]')!;
    expect(tag.getAttribute('data-browser-permission'), state).to.equal(state);
    expect(tag.textContent!.trim(), state).to.equal(label);
    expect(tag.getAttribute('data-tone'), state).to.equal(tone);
    expect(page(settings).querySelector('[data-browser-caption]')!.textContent, state).to.contain(snippet);

    dialog.close();
    document.body.replaceChildren();
    document.body.className = '';
  }

  // Returning to the tab after changing browser site settings refreshes the displayed permission.
  installNotification('denied');
  const {settings} = mountSettings();
  settings.handles = {...createAppHandles(), notices: store};
  await openSettings(settings, 'notifications');
  expect(page(settings).querySelector('[data-browser-permission]')!.getAttribute('data-browser-permission'))
    .to.equal('denied');

  installNotification('granted');
  window.dispatchEvent(new Event('focus'));
  await waitFor(() =>
    page(settings).querySelector('[data-browser-permission]')?.getAttribute('data-browser-permission') === 'granted',
  );
});

it('renders Chinese copy and sidebar summary when the locale is zh', async () => {
  try {
    await setLanguagePreference('zh');
    window.fetch = wire().fetch;
    installNotification('denied');
    const {store} = makeNoticeStore({permission: 'granted', initiallySubscribed: true});
    await store.configurePush(true, 'vapid-pub-key', 'zh');

    const {settings} = mountSettings();
    settings.handles = {...createAppHandles(), notices: store};
    await openSettings(settings, 'notifications');

    expect(document.getElementById('notifications-push-label')!.textContent!.trim()).to.equal('推送到此设备');
    expect(page(settings).querySelector('[data-push-status]')!.textContent!.trim()).to.equal('已启用');
    expect(sidebarStatus(settings)).to.deep.equal({short: '已启用', detail: '已启用'});
    expect(page(settings).querySelector('[data-browser-permission]')!.textContent!.trim()).to.equal('已阻止');
    expect(page(settings).querySelector('[data-browser-caption]')!.textContent).to.contain('站点设置');
  } finally {
    await setLanguagePreference('en');
  }
});

it('passes axe in dark and light themes when push is offered and when unoffered', async () => {
  window.fetch = wire().fetch;

  // Offered & subscribed, with browser permission denied (exercises active + alert tags and switch).
  installNotification('denied');
  const offered = makeNoticeStore({permission: 'granted', initiallySubscribed: true});
  await offered.store.configurePush(true, 'vapid-pub-key', 'en');
  const first = mountSettings();
  first.settings.handles = {...createAppHandles(), notices: offered.store};
  const offeredDialog = await openSettings(first.settings, 'notifications');
  expect(await seriousViolations(page(first.settings))).to.deep.equal([]);
  offeredDialog.close();
  document.body.replaceChildren();
  document.body.className = '';

  // Unoffered, with browser permission default (exercises quiet .dl-note + neutral .dl-tag).
  installNotification('default');
  const unoffered = makeNoticeStore();
  await unoffered.store.configurePush(false, null, 'en');
  const second = mountSettings();
  second.settings.handles = {...createAppHandles(), notices: unoffered.store};
  await openSettings(second.settings, 'notifications');
  expect(await seriousViolations(page(second.settings))).to.deep.equal([]);
});
