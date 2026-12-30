// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The sidebar's Notices row: one nav item with a bell icon and a waiting-count pill that opens
 *  the Notices dialog (ADR 0042 §5).
 *
 *  Starts the store's freshness polling once the page is ready (`enabled`), and stops it on
 *  disconnect. The row's accessible name carries the count in words ("Notices, 3 waiting"); the
 *  pill itself is aria-hidden so screen readers do not repeat the number.
 */

import {msg, str} from '@lit/localize';
import {html, nothing, type TemplateResult} from 'lit';
import {icon} from '../design-system/index.ts';
import {raise} from '../lib/dom.ts';
import {LightElement, StoreController} from '../lib/lit-host.ts';
import {type AppHandles, productionHandles} from '../stores/app-handles.ts';
import type {NoticeStore} from '../stores/notice-store.ts';

export interface NoticesIntentDetail {
  noticeId: string | null;
  trigger: HTMLElement | null;
}

export class DlNoticesSection extends LightElement {
  static properties = {
    handles: {attribute: false},
    enabled: {attribute: false},
  };

  declare handles: AppHandles;
  /** The page is ready for the owner's data: summary polling starts once it is. */
  declare enabled: boolean;

  #polledStore: NoticeStore | null = null;

  constructor() {
    super();
    this.handles = productionHandles();
    this.enabled = false;
    new StoreController(this, () => [this.handles.notices]);
  }

  override connectedCallback(): void {
    super.connectedCallback();
    this.#syncPolling();
  }

  override disconnectedCallback(): void {
    this.#polledStore?.stopPolling();
    this.#polledStore = null;
    super.disconnectedCallback();
  }

  protected override willUpdate(): void {
    this.#syncPolling();
  }

  #syncPolling(): void {
    const target = this.isConnected && this.enabled ? this.handles.notices : null;
    if (target === this.#polledStore) return;
    this.#polledStore?.stopPolling();
    this.#polledStore = target;
    target?.startPolling();
  }

  protected override render(): TemplateResult {
    const store = this.handles.notices;
    const count = store.waitingCount;
    const hasAlert = store.hasAlert;
    const label = count > 0
      ? msg(str`Notices, ${count} waiting`, {id: 'noticesSection.labelWaiting'})
      : msg('Notices', {id: 'noticesSection.title'});
    return html`
      <button type="button" id="notices-btn" class="dl-nav-item" aria-haspopup="dialog"
        aria-label=${label}
        @click=${(event: Event) => {
          const trigger = event.currentTarget instanceof HTMLElement ? event.currentTarget : null;
          raise(this, 'dl-notices-intent', {noticeId: null, trigger});
        }}>
        <span class="dl-nav-item-icon">${icon('bell', {size: 'sm'})}</span>
        <span class="dl-nav-item-text">
          <span class="dl-nav-item-label">${msg('Notices', {id: 'noticesSection.title'})}</span>
        </span>
        ${count > 0
          ? html`<span class="dl-nav-item-status dl-nav-item-status--count" data-count
              data-tone=${hasAlert ? 'alert' : nothing} aria-hidden="true">${count}</span>`
          : nothing}
      </button>`;
  }
}

customElements.define('dl-notices-section', DlNoticesSection);

declare global {
  interface HTMLElementTagNameMap {
    'dl-notices-section': DlNoticesSection;
  }

  interface HTMLElementEventMap {
    'dl-notices-intent': CustomEvent<NoticesIntentDetail>;
  }
}
