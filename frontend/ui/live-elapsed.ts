// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Isolated 1 Hz elapsed-time leaf component.
 *
 *  Shares one page-wide 1-second interval across all live clocks (stopped automatically when no
 *  live clock is connected) and updates its own text node synchronously on each tick, so parent
 *  views (`DlAgentSession`, `DlActivity`) never re-render or re-project 1,000+ steps just to
 *  advance a duration label.
 */

import {getLocale} from '../i18n/locale.ts';
import {elapsed, toolTime} from '../lib/date-format.ts';
import {LightElement} from '../lib/lit-host.ts';
import {html, type PropertyValues, type TemplateResult} from 'lit';

const TICK_MS = 1000;
const subscribers = new Set<() => void>();
let sharedTimer: ReturnType<typeof setInterval> | null = null;

export function subscribeSecondTick(listener: () => void): () => void {
  subscribers.add(listener);
  if (sharedTimer === null) {
    sharedTimer = setInterval(() => {
      for (const callback of [...subscribers]) callback();
    }, TICK_MS);
  }
  return () => {
    subscribers.delete(listener);
    if (subscribers.size === 0 && sharedTimer !== null) {
      clearInterval(sharedTimer);
      sharedTimer = null;
    }
  };
}

export class DlLiveElapsed extends LightElement {
  static override properties = {
    since: {attribute: false},
    mode: {type: String},
    live: {type: Boolean},
  };

  /** Start timestamp in epoch milliseconds. */
  declare since: number | null;
  /** Formatting style: `'elapsed'` (agent duration) or `'tool'` (tool step duration). */
  declare mode: 'elapsed' | 'tool';
  /** Whether the duration is still climbing. */
  declare live: boolean;

  #unsubscribe: (() => void) | null = null;

  constructor() {
    super();
    this.since = null;
    this.mode = 'elapsed';
    this.live = false;
  }

  override connectedCallback(): void {
    super.connectedCallback();
    this.#syncClock();
  }

  override disconnectedCallback(): void {
    this.#stopClock();
    super.disconnectedCallback();
  }

  protected override updated(_changed: PropertyValues<this>): void {
    this.#syncClock();
    this.#writeText();
  }

  #syncClock(): void {
    if (this.isConnected && this.live && this.since !== null) {
      if (this.#unsubscribe === null) {
        this.#unsubscribe = subscribeSecondTick(() => {
          this.#writeText();
        });
      }
    } else {
      this.#stopClock();
    }
  }

  #stopClock(): void {
    this.#unsubscribe?.();
    this.#unsubscribe = null;
  }

  #format(): string {
    if (this.since === null || !Number.isFinite(this.since)) return '';
    const ms = Math.max(0, Date.now() - this.since);
    return this.mode === 'tool' ? toolTime(ms, this.live) : elapsed(ms, getLocale());
  }

  #writeText(): void {
    const span = this.querySelector<HTMLSpanElement>('[data-live-elapsed-text]');
    if (span) span.textContent = this.#format();
  }

  protected override render(): TemplateResult {
    return html`<span data-live-elapsed-text>${this.#format()}</span>`;
  }
}

customElements.define('dl-live-elapsed', DlLiveElapsed);

declare global {
  interface HTMLElementTagNameMap {
    'dl-live-elapsed': DlLiveElapsed;
  }
}
