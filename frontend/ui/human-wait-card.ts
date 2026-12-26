// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Interactive human-wait card rendered above the composer when an active Run pauses
 *  in `WaitingForHuman` for either structured clarification (`ask_user`) or interactive
 *  Live Browser takeover (`browser_takeover`) (ADR 0136). */

import {msg} from '@lit/localize';
import {html, nothing, type PropertyValues, type TemplateResult} from 'lit';
import {submitHumanResponse, type HumanWait} from '../api/human-wait.ts';
import {ApiError} from '../api/wire.ts';
import {icon, isImeKey} from '../design-system/index.ts';
import {raise} from '../lib/dom.ts';
import {LightElement} from '../lib/lit-host.ts';
import styles from '../styles/human-wait-card.module.css';

export interface HumanWaitResolvedDetail {
  readonly runId: string;
  readonly waitId: string;
}

export interface HumanWaitHandBackDetail {
  readonly runId: string;
  readonly waitId: string;
  /** Register an async pre-hand-back task (such as releasing an open Live Browser seat).
   *  Resolves to `true` when that task released live browser control. */
  waitUntil(promise: Promise<boolean>): void;
}

export class DlHumanWaitCard extends LightElement {
  static override properties = {
    runId: {attribute: false},
    wait: {attribute: false},
    selectedOption: {state: true},
    draft: {state: true},
    submitting: {state: true},
    errorMessage: {state: true},
  };

  declare runId: string | null;
  declare wait: HumanWait | null;
  declare selectedOption: string | null;
  declare draft: string;
  declare submitting: boolean;
  declare errorMessage: string | null;

  #lastWaitId: string | null = null;
  #requestAbort: AbortController | null = null;

  constructor() {
    super();
    this.runId = null;
    this.wait = null;
    this.selectedOption = null;
    this.draft = '';
    this.submitting = false;
    this.errorMessage = null;
  }

  override disconnectedCallback(): void {
    this.#requestAbort?.abort();
    this.#requestAbort = null;
    super.disconnectedCallback();
  }

  protected override willUpdate(changed: PropertyValues<this>): void {
    if (changed.has('wait')) {
      const nextId = this.wait?.waitId ?? null;
      if (nextId !== this.#lastWaitId) {
        this.#lastWaitId = nextId;
        this.#requestAbort?.abort();
        this.#requestAbort = null;
        this.selectedOption = null;
        this.draft = '';
        this.submitting = false;
        this.errorMessage = null;
      }
    }
  }

  #toggleOption(option: string): void {
    if (this.submitting) return;
    this.selectedOption = this.selectedOption === option ? null : option;
    this.errorMessage = null;
  }

  #openLiveBrowser = (): void => {
    const runId = this.runId;
    if (!runId) return;
    raise(this, 'dl-chat-run-action', {action: 'live' as const, runId});
  };

  async #submitAskUser(event?: Event): Promise<void> {
    event?.preventDefault();
    const runId = this.runId;
    const wait = this.wait;
    if (!runId || !wait || this.submitting) return;
    const trimmed = this.draft.trim();
    const allowFreeText = wait.prompt.allowFreeText !== false;
    const text = allowFreeText && trimmed !== '' ? trimmed : null;
    const selectedOption = this.selectedOption;
    if (selectedOption === null && text === null) return;

    this.submitting = true;
    this.errorMessage = null;
    const controller = new AbortController();
    this.#requestAbort?.abort();
    this.#requestAbort = controller;
    try {
      await submitHumanResponse(
        runId,
        {
          waitId: wait.waitId,
          action: 'reply',
          selectedOption,
          text,
        },
        AbortSignal.any([this.lifetime, controller.signal]),
      );
      if (controller.signal.aborted || this.wait?.waitId !== wait.waitId) return;
      raise(this, 'dl-human-wait-resolved', {runId, waitId: wait.waitId});
    } catch (error) {
      if (controller.signal.aborted || !this.isConnected) return;
      if (error instanceof ApiError && error.status === 409) {
        raise(this, 'dl-human-wait-stale', {runId, waitId: wait.waitId});
        return;
      }
      this.errorMessage = error instanceof ApiError && error.detail
        ? error.detail
        : msg('Could not send your response. Try again.', {id: 'humanWait.replyFailed'});
    } finally {
      if (this.#requestAbort === controller) {
        this.#requestAbort = null;
        this.submitting = false;
      }
    }
  }

  async #handBack(): Promise<void> {
    const runId = this.runId;
    const wait = this.wait;
    if (!runId || !wait || this.submitting) return;

    this.submitting = true;
    this.errorMessage = null;
    const controller = new AbortController();
    this.#requestAbort?.abort();
    this.#requestAbort = controller;
    let releasedLiveSeat = false;
    try {
      // Give the Shell / Live Browser dock a chance to release its active seat credential first
      // so the server's live session returns to `agent` before or alongside the wait hand-back.
      const pending: Promise<boolean>[] = [];
      raise(this, 'dl-human-wait-hand-back', {
        runId,
        waitId: wait.waitId,
        waitUntil: (promise: Promise<boolean>) => {
          pending.push(promise);
        },
      });
      if (pending.length > 0) {
        const results = await Promise.all(pending.map((task) => task.catch(() => false)));
        releasedLiveSeat = results.some(Boolean);
        if (controller.signal.aborted || this.wait?.waitId !== wait.waitId) return;
      }
      await submitHumanResponse(
        runId,
        {waitId: wait.waitId, action: 'hand_back'},
        AbortSignal.any([this.lifetime, controller.signal]),
      );
      if (controller.signal.aborted || this.wait?.waitId !== wait.waitId) return;
      raise(this, 'dl-human-wait-resolved', {runId, waitId: wait.waitId});
    } catch (error) {
      if (controller.signal.aborted || !this.isConnected) return;
      if (error instanceof ApiError && error.status === 409) {
        if (releasedLiveSeat) {
          raise(this, 'dl-human-wait-resolved', {runId, waitId: wait.waitId});
        } else {
          raise(this, 'dl-human-wait-stale', {runId, waitId: wait.waitId});
        }
        return;
      }
      this.errorMessage = error instanceof ApiError && error.detail
        ? error.detail
        : msg('Could not hand control back. Try again.', {id: 'humanWait.handBackFailed'});
    } finally {
      if (this.#requestAbort === controller) {
        this.#requestAbort = null;
        this.submitting = false;
      }
    }
  }

  #renderAskUser(wait: HumanWait): TemplateResult {
    const {question, options, allowFreeText} = wait.prompt;
    const canSubmit = !this.submitting && (
      this.selectedOption !== null || (allowFreeText && this.draft.trim() !== '')
    );
    return html`
      <div class=${styles.header}>
        <span class=${styles.badge}>
          <span class=${styles.pulse} aria-hidden="true">${icon('status-dot', {size: 'xs'})}</span>
          ${msg('Needs your input', {id: 'humanWait.askUserTitle'})}
        </span>
      </div>
      ${question ? html`<p class=${styles.question} data-human-wait-question>${question}</p>` : nothing}
      ${options.length > 0 ? html`
        <div class=${styles.options} role="group" aria-label=${msg('Suggested options', {id: 'humanWait.optionsAria'})}>
          ${options.map((option) => {
            const pressed = this.selectedOption === option;
            return html`
              <button
                type="button"
                class=${styles.optionChip}
                data-human-wait-option=${option}
                aria-pressed=${pressed ? 'true' : 'false'}
                ?disabled=${this.submitting}
                @click=${() => this.#toggleOption(option)}
              >
                ${pressed ? icon('check', {size: 'xs'}) : nothing}
                <span>${option}</span>
              </button>
            `;
          })}
        </div>
      ` : nothing}
      <form class=${allowFreeText ? styles.replyRow : styles.actions} @submit=${(event: Event) => void this.#submitAskUser(event)}>
        ${allowFreeText ? html`
          <input
            type="text"
            class="dl-input ${styles.replyInput}"
            data-human-wait-input
            aria-label=${msg('Your reply', {id: 'humanWait.replyAria'})}
            placeholder=${options.length > 0
              ? msg('Add details or write another reply…', {id: 'humanWait.replyPlaceholderWithOptions'})
              : msg('Type your reply…', {id: 'humanWait.replyPlaceholder'})}
            .value=${this.draft}
            ?disabled=${this.submitting}
            @input=${(event: Event) => {
              this.draft = (event.currentTarget as HTMLInputElement).value;
              this.errorMessage = null;
            }}
            @keydown=${(event: KeyboardEvent) => {
              if (isImeKey(event)) return;
              if (event.key === 'Enter') {
                event.preventDefault();
                void this.#submitAskUser();
              }
            }}
          >
        ` : nothing}
        <button
          type="submit"
          class="dl-btn dl-btn-primary ${styles.submitBtn}"
          data-human-wait-submit
          ?disabled=${!canSubmit}
        >
          ${icon('send', {size: 'xs'})}
          <span>${this.submitting
            ? msg('Sending…', {id: 'humanWait.sending'})
            : msg('Send reply', {id: 'humanWait.submit'})}</span>
        </button>
      </form>
    `;
  }

  #renderBrowserTakeover(wait: HumanWait): TemplateResult {
    const reason = wait.prompt.reason
      || msg('The agent paused the browser so you can finish signing in or verifying.', {
        id: 'humanWait.browserTakeoverDefaultReason',
      });
    return html`
      <div class=${styles.header}>
        <span class=${styles.badge}>
          <span class=${styles.pulse} aria-hidden="true">${icon('status-dot', {size: 'xs'})}</span>
          ${msg('Browser needs your help', {id: 'humanWait.browserTakeoverTitle'})}
        </span>
      </div>
      <p class=${styles.question} data-human-wait-reason>${reason}</p>
      ${wait.prompt.url ? html`<p class=${styles.url} title=${wait.prompt.url} data-human-wait-url>${wait.prompt.url}</p>` : nothing}
      <div class=${styles.takeoverActions}>
        <button
          type="button"
          class="dl-btn dl-btn-primary ${styles.submitBtn}"
          data-human-wait-open-live
          @click=${this.#openLiveBrowser}
        >
          ${icon('system', {size: 'xs'})}
          <span>${msg('Open Live Browser', {id: 'humanWait.openLiveBrowser'})}</span>
        </button>
        <button
          type="button"
          class="dl-btn ${styles.submitBtn}"
          data-human-wait-hand-back
          ?disabled=${this.submitting}
          @click=${() => void this.#handBack()}
        >
          ${icon('check', {size: 'xs'})}
          <span>${this.submitting
            ? msg('Handing back…', {id: 'humanWait.handingBack'})
            : msg('Hand back to agent', {id: 'humanWait.handBack'})}</span>
        </button>
      </div>
    `;
  }

  protected override render(): TemplateResult | typeof nothing {
    const wait = this.wait;
    if (!this.runId || !wait) return nothing;
    return html`
      <div class=${styles.region}>
        <section
          class=${styles.card}
          role="region"
          data-human-wait=${wait.waitKind}
          data-wait-id=${wait.waitId}
          aria-label=${wait.waitKind === 'ask_user'
            ? msg('Agent question awaiting your reply', {id: 'humanWait.askUserRegionAria'})
            : msg('Browser takeover awaiting your action', {id: 'humanWait.browserTakeoverRegionAria'})}
        >
          ${wait.waitKind === 'ask_user'
            ? this.#renderAskUser(wait)
            : this.#renderBrowserTakeover(wait)}
          ${this.errorMessage ? html`
            <p class="dl-callout" data-tone="alert" role="alert" data-human-wait-error>${this.errorMessage}</p>
          ` : nothing}
        </section>
      </div>
    `;
  }
}

customElements.define('dl-human-wait-card', DlHumanWaitCard);

declare global {
  interface HTMLElementTagNameMap {
    'dl-human-wait-card': DlHumanWaitCard;
  }

  interface HTMLElementEventMap {
    'dl-human-wait-resolved': CustomEvent<HumanWaitResolvedDetail>;
    'dl-human-wait-stale': CustomEvent<HumanWaitResolvedDetail>;
    'dl-human-wait-hand-back': CustomEvent<HumanWaitHandBackDetail>;
  }
}
