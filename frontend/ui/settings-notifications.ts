// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Settings → Notifications: device Web Push subscription and browser notification permission.
 *
 * The NoticeStore owns Web Push availability and subscription state; this page binds to it via
 * StoreController, surfaces the browser's live Notification.permission state, and reports a typed
 * summary so the Settings navigation row reflects whether push is on or off for this device.
 */

import {msg} from '@lit/localize';
import {html, nothing, type PropertyValues, type TemplateResult} from 'lit';
import {getLocale} from '../i18n/locale.ts';
import {LightElement, StoreController} from '../lib/lit-host.ts';
import {type AppHandles, productionHandles} from '../stores/app-handles.ts';
import shared from '../styles/settings-page.module.css';
import {reportSettingsSummary} from './settings-summary.ts';
import {requestToast} from './toast-request.ts';

export type BrowserNotificationPermission = NotificationPermission | 'unsupported';

function readBrowserPermission(): BrowserNotificationPermission {
  if (typeof window === 'undefined' || !('Notification' in window) || !window.Notification) {
    return 'unsupported';
  }
  return window.Notification.permission;
}

function permissionLabel(state: BrowserNotificationPermission): string {
  switch (state) {
    case 'granted':
      return msg('Allowed', {id: 'settings.notifications.permissionGranted'});
    case 'denied':
      return msg('Blocked', {id: 'settings.notifications.permissionDenied'});
    case 'default':
      return msg('Not enabled', {id: 'settings.notifications.permissionDefault'});
    case 'unsupported':
      return msg('Unsupported', {id: 'settings.notifications.permissionUnsupported'});
  }
}

function permissionTone(state: BrowserNotificationPermission): 'active' | 'alert' | typeof nothing {
  switch (state) {
    case 'granted':
      return 'active';
    case 'denied':
      return 'alert';
    case 'default':
    case 'unsupported':
      return nothing;
  }
}

function permissionExplanation(state: BrowserNotificationPermission): string {
  switch (state) {
    case 'granted':
      return msg(
        'Allowed for this site. Completed runs and subscribed notices can alert you here.',
        {id: 'settings.notifications.browserGranted'},
      );
    case 'denied':
      return msg(
        'Blocked in this browser. To turn notifications back on, allow them in your browser site settings.',
        {id: 'settings.notifications.browserDenied'},
      );
    case 'default':
      return msg(
        'Permission has not been requested yet. Your browser will ask when you enable notifications.',
        {id: 'settings.notifications.browserDefault'},
      );
    case 'unsupported':
      return msg(
        'This browser does not support desktop notifications.',
        {id: 'settings.notifications.browserUnsupported'},
      );
  }
}

export class DlSettingsNotifications extends LightElement {
  static properties = {
    handles: {attribute: false},
    permission: {state: true},
  };

  declare handles: AppHandles;
  declare permission: BrowserNotificationPermission;

  #reported: {pushOffered: boolean; pushSubscribed: boolean} | null = null;

  constructor() {
    super();
    this.handles = productionHandles();
    this.permission = readBrowserPermission();
    /** Store reads: notices.pushOffered, notices.pushSubscribed, notices.pushPending. */
    new StoreController(this, () => [this.handles.notices]);
  }

  override connectedCallback(): void {
    super.connectedCallback();
    this.#syncPermission();
    window.addEventListener('focus', this.#syncPermission, {signal: this.lifetime});
    document.addEventListener('visibilitychange', this.#onVisibilityChange, {signal: this.lifetime});
  }

  protected override updated(_changed: PropertyValues<this>): void {
    const {pushOffered, pushSubscribed} = this.handles.notices;
    if (
      this.#reported
      && this.#reported.pushOffered === pushOffered
      && this.#reported.pushSubscribed === pushSubscribed
    ) {
      return;
    }
    this.#reported = {pushOffered, pushSubscribed};
    reportSettingsSummary(this, {section: 'notifications', pushOffered, pushSubscribed});
  }

  #syncPermission = (): void => {
    const next = readBrowserPermission();
    if (next !== this.permission) this.permission = next;
  };

  #onVisibilityChange = (): void => {
    if (!document.hidden) this.#syncPermission();
  };

  #togglePush = async (event: Event): Promise<void> => {
    const store = this.handles.notices;
    const toggle = event.currentTarget instanceof HTMLElement ? event.currentTarget : null;
    const signal = this.lifetime;
    if (signal.aborted || store.pushPending) return;
    const focused = toggle !== null && document.activeElement === toggle;
    const outcome = await store.setPushEnabled(!store.pushSubscribed, getLocale());
    if (signal.aborted) return;
    this.#syncPermission();
    if (outcome.kind === 'denied') {
      requestToast(this, {
        tone: 'error',
        message: msg('Notifications are blocked in your browser settings.', {
          id: 'settings.notifications.pushDenied',
        }),
      });
    } else if (outcome.kind === 'failed') {
      requestToast(this, {
        tone: 'error',
        message: outcome.reason ?? msg('Could not update push notifications for this device.', {
          id: 'settings.notifications.pushFailed',
        }),
      });
    }
    if (focused && toggle?.isConnected) {
      await this.updateComplete;
      if (!signal.aborted && toggle.isConnected) toggle.focus();
    }
  };

  #pushRow(): TemplateResult {
    const store = this.handles.notices;
    const label = msg('Push to this device', {id: 'settings.notifications.pushLabel'});
    if (!store.pushOffered) {
      return html`
        <div class=${shared.row} data-push-row data-push-unoffered>
          <div class=${shared.rowText}>
            <span class="${shared.rowLabel} ${shared.rowLabelMuted}">${label}</span>
            <p class="dl-note ${shared.rowCaption}" data-push-note>${msg(
              'Push notifications are not offered on this deployment.',
              {id: 'settings.notifications.pushUnavailable'},
            )}</p>
          </div>
        </div>`;
    }
    const subscribed = store.pushSubscribed;
    const caption = subscribed
      ? msg(
        'On: alerts for Notices are sent to this browser even when the tab is closed.',
        {id: 'settings.notifications.pushCaptionOn'},
      )
      : msg(
        'Off: send alerts for Notices to this browser when the tab is closed.',
        {id: 'settings.notifications.pushCaptionOff'},
      );
    return html`
      <label class=${shared.row} data-push-row>
        <span class=${shared.rowText}>
          <span id="notifications-push-label" class=${shared.rowLabel}>${label}</span>
          <span id="notifications-push-caption" class=${shared.rowCaption}>${caption}</span>
        </span>
        <span class="dl-tag" data-push-status data-tone=${subscribed ? 'active' : nothing}>
          ${subscribed
            ? msg('On', {id: 'settings.notifications.pushOn'})
            : msg('Off', {id: 'settings.notifications.pushOff'})}
        </span>
        <button
          id="notifications-push-switch"
          class="dl-switch dl-switch--dense"
          type="button"
          role="switch"
          data-push-switch
          aria-checked=${String(subscribed)}
          aria-labelledby="notifications-push-label"
          aria-describedby="notifications-push-caption"
          ?disabled=${store.pushPending}
          @click=${this.#togglePush}
        ></button>
      </label>`;
  }

  #browserRow(): TemplateResult {
    const state = this.permission;
    return html`
      <div class=${shared.row} data-browser-row>
        <div class=${shared.rowText}>
          <span class=${shared.rowLabel}>${msg('Browser notifications', {id: 'settings.notifications.browserLabel'})}</span>
          <p class="dl-note ${shared.rowCaption}" data-browser-caption>${permissionExplanation(state)}</p>
        </div>
        <span class="dl-tag" data-browser-permission=${state} data-tone=${permissionTone(state)}>
          ${permissionLabel(state)}
        </span>
      </div>`;
  }

  protected override render(): TemplateResult {
    return html`
      <div class=${shared.stack}>
        <div class="dl-list-card">
          ${this.#pushRow()}
          ${this.#browserRow()}
        </div>
      </div>`;
  }
}

customElements.define('dl-settings-notifications', DlSettingsNotifications);

declare global {
  interface HTMLElementTagNameMap {
    'dl-settings-notifications': DlSettingsNotifications;
  }
}
