// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The notification permission Offer Feature.

 * Only the ask lives here: after the reader leaves a running answer and comes back to its finished
 * one, the answer they missed earns the permission offer once. Either answer is remembered, and a
 * browser notification is never constructed here: `dl-run-notifications` is the page's one
 * completion-notification owner, for every conversation and with no duplicate by construction.
 */

import {msg} from '@lit/localize';
import {html, type PropertyValues, type TemplateResult} from 'lit';
import {LightElement} from '../lib/lit-host.ts';
import {readStored, writeStored} from '../lib/storage.ts';

const ASKED_STORAGE_KEY = 'dlightrag-notify-asked';

function away(): boolean {
  // App switching can preserve visibility; focus completes the browser signal.
  return document.hidden || !document.hasFocus();
}

function supported(): boolean {
  return typeof window !== 'undefined' && 'Notification' in window;
}

function alreadyAsked(): boolean {
  return readStored(ASKED_STORAGE_KEY) === '1';
}

function rememberAsked(): void {
  writeStored(ASKED_STORAGE_KEY, '1');
}

/** Owns missed-answer state, permission intent, and page-presence listeners. */
export class DlNotificationOffer extends LightElement {
  static properties = {
    running: {attribute: false},
    visible: {state: true},
  };

  declare running: boolean;
  declare visible: boolean;

  #missedAnswer = false;

  constructor() {
    super();
    this.running = false;
    this.visible = false;
  }

  override connectedCallback(): void {
    super.connectedCallback();
    window.addEventListener('blur', this.#leftPage, {signal: this.lifetime});
    window.addEventListener('focus', this.#cameBack, {signal: this.lifetime});
    document.addEventListener('visibilitychange', this.#visibilityChanged, {signal: this.lifetime});
    this.#syncHost();
  }

  protected override updated(changed: PropertyValues<this>): void {
    if (changed.has('running')) {
      const previous = Boolean(changed.get('running'));
      if (this.running && !previous) {
        this.#missedAnswer = away();
      } else if (!this.running && previous && away()) {
        // The answer finished while the reader was away: the offer is theirs to see on return.
        this.#missedAnswer = true;
      }
    }
    this.#syncHost();
  }

  protected override render(): TemplateResult {
    return html`
      <span class="notify-offer-text">${msg('Notify you when an answer finishes?', {id: 'notifications.offerText'})}</span>
      <button class="dl-btn" type="button" @click=${this.#accept}>${msg('Enable', {id: 'notifications.enable'})}</button>
      <button class="dl-btn" type="button" @click=${this.#decline}>${msg('Not now', {id: 'notifications.notNow'})}</button>
    `;
  }

  #syncHost(): void {
    this.hidden = !supported() || !this.visible;
  }

  #leftPage = (): void => {
    if (this.running) this.#missedAnswer = true;
  };

  #cameBack = (): void => {
    if (away()) return;
    if (!this.running && this.#missedAnswer && supported()
        && Notification.permission === 'default' && !alreadyAsked()) {
      this.visible = true;
    }
    this.#missedAnswer = false;
  };

  #visibilityChanged = (): void => {
    if (document.hidden) this.#leftPage();
    else this.#cameBack();
  };

  #accept = async (): Promise<void> => {
    this.visible = false;
    try {
      const result = await Notification.requestPermission();
      if (result !== 'default') rememberAsked();
      if (result === 'granted') {
        this.dispatchEvent(new CustomEvent('dl-notifications-granted', {bubbles: true}));
      }
    } catch {
      rememberAsked();
    }
  };

  #decline = (): void => {
    rememberAsked();
    this.visible = false;
  };
}

customElements.define('dl-notification-offer', DlNotificationOffer);

declare global {
  interface HTMLElementTagNameMap {
    'dl-notification-offer': DlNotificationOffer;
  }
}
