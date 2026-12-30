// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {msg, str} from '@lit/localize';
import {html, nothing, type PropertyValues, type TemplateResult} from 'lit';
import {repeat} from 'lit/directives/repeat.js';
import type {ConversationGoalPhase, ConversationSummary} from '../api/conversations.ts';
import {
  Dismissal,
  type DlMenu,
  icon,
  isImeKey,
  menuButtonFocus,
  type MenuDismissDetail,
  type MenuFocus,
} from '../design-system/index.ts';
import {raise} from '../lib/dom.ts';
import {LightElement, StoreController} from '../lib/lit-host.ts';
import {type AppHandles, productionHandles } from '../stores/app-handles.ts';
import {loadOlderControl} from './load-older.ts';

/** Goal phases that warrant immediate visibility across conversations in the sidebar. */
export function isAttentionGoalPhase(phase: ConversationGoalPhase | undefined | null): boolean {
  return phase === 'active' || phase === 'paused' || phase === 'blocked' || phase === 'failed';
}

export interface ConversationIntentDetail {
  conversationId: string;
}

export interface ConversationRenameDetail extends ConversationIntentDetail {
  title: string;
}

export interface ConversationRetryDetail {
  kind: 'reload' | 'new';
}

export interface ConversationToggleSelectDetail extends ConversationIntentDetail {
  selected: boolean;
}

const SKELETON_COUNT = 3;

function actionsMenuId(conversationId: string): string {
  return `conversation-actions-${conversationId}`;
}

/** Conversation rows, row accessibility, and item intent. */
export class DlConversationList extends LightElement {
  static properties = {
    handles: {attribute: false},
    busy: {attribute: false},
    selectMode: {attribute: false},
    selectedIds: {attribute: false},
    filterQuery: {attribute: false},
    goalsOnly: {attribute: false},
    openMenuId: {state: true},
    renameId: {state: true},
  };

  declare handles: AppHandles;
  declare busy: boolean;
  declare selectMode: boolean;
  declare selectedIds: ReadonlySet<string>;
  declare filterQuery: string;
  declare goalsOnly: boolean;
  declare openMenuId: string | null;
  declare renameId: string | null;

  readonly #menuDismissal = new Dismissal({
    root: () => (this.openMenuId ? this.#row(this.openMenuId) : null),
    dismiss: (restoreFocus) => { this.closeMenu(restoreFocus); },
  });

  constructor() {
    super();
    this.handles = productionHandles();
    this.busy = false;
    this.selectMode = false;
    this.selectedIds = new Set();
    this.filterQuery = '';
    this.goalsOnly = false;
    this.openMenuId = null;
    this.renameId = null;
    /** Store reads: conversations, listState, olderConversations, activeConversationId, and the
     *  Run activity that puts a running or unread marker on a row. */
    new StoreController(this, () => [this.handles.conversations, this.handles.runActivity]);
  }

  override disconnectedCallback(): void {
    this.#menuDismissal.disarm();
    this.openMenuId = null;
    super.disconnectedCallback();
  }

  protected override updated(): void {
    if (this.isConnected && this.openMenuId !== null) this.#menuDismissal.arm();
    else this.#menuDismissal.disarm();
  }

  protected override willUpdate(changed: PropertyValues<this>): void {
    if (changed.has('selectMode') && this.selectMode) {
      this.openMenuId = null;
      this.renameId = null;
    }
  }

  get menuOpen(): boolean {
    return this.openMenuId !== null;
  }

  closeMenu(restoreFocus = false): void {
    const conversationId = this.openMenuId;
    if (conversationId === null) return;
    this.openMenuId = null;
    if (restoreFocus) void this.focusActions(conversationId);
  }

  async focusConversation(conversationId: string): Promise<boolean> {
    return this.#focusAfterRender('.conversation-select', conversationId);
  }

  async focusActions(conversationId: string): Promise<boolean> {
    return this.#focusAfterRender('.conversation-actions-button', conversationId);
  }

  #row(conversationId: string): HTMLElement | null {
    return this.querySelector<HTMLElement>(
      `[data-conversation-id="${CSS.escape(conversationId)}"]`,
    );
  }

  async #focusAfterRender(selector: string, conversationId: string): Promise<boolean> {
    await this.updateComplete;
    const target = this.#row(conversationId)?.querySelector<HTMLElement>(selector);
    if (!target) return false;
    target.focus();
    return true;
  }

  #openMenu(conversationId: string, focus: MenuFocus = 'first'): void {
    this.openMenuId = conversationId;
    this.renameId = null;
    void this.updateComplete.then(() => {
      this.#row(conversationId)?.querySelector<DlMenu>('dl-menu')?.focusItem(focus);
    });
  }

  #rowIdFromEvent(event: Event): string | null {
    const target = event.target;
    if (!(target instanceof Element)) return null;
    if (target.closest('dl-menu, .conversation-actions-button, .conversation-lineage--link, input')) return null;
    return target.closest('[data-conversation-id]')?.getAttribute('data-conversation-id') ?? null;
  }

  #selectFromPointer = (event: MouseEvent): void => {
    if (this.busy || this.selectMode) return;
    if (event.detail >= 2) return;
    const conversationId = this.#rowIdFromEvent(event);
    if (!conversationId) return;
    raise(this, 'dl-conversation-select', {conversationId});
  };

  #renameFromPointer = (event: MouseEvent): void => {
    if (this.selectMode) return;
    const conversationId = this.#rowIdFromEvent(event);
    if (conversationId) this.#startRename(conversationId);
  };

  #startRename(conversationId: string): void {
    this.openMenuId = null;
    this.renameId = conversationId;
    void this.updateComplete.then(() => {
      const input = this.#row(conversationId)?.querySelector('input');
      input?.focus();
      input?.select();
    });
  }

  #commitRename(conversation: ConversationSummary, input: HTMLInputElement): void {
    if (this.renameId !== conversation.conversationId) return;
    this.renameId = null;
    const title = input.value.trim();
    if (!title || title === (conversation.title ?? '').trim()) return;
    raise(this, 'dl-conversation-rename', {
      conversationId: conversation.conversationId,
      title,
    });
  }

  #finishKeyboardRename(
    conversation: ConversationSummary,
    input: HTMLInputElement,
    commit: boolean,
  ): void {
    if (commit) this.#commitRename(conversation, input);
    else this.renameId = null;
    void this.focusActions(conversation.conversationId);
  }

  #renderStatus(
    message: string,
    retryLabel: string,
    kind: ConversationRetryDetail['kind'],
  ): TemplateResult {
    return html`
      <div class="conversation-list-status" role="status">
        <span>${message}</span>
        <button type="button" @click=${() => {
          raise(this, 'dl-conversation-retry', {kind});
        }}>${retryLabel}</button>
      </div>
    `;
  }

  #renderRenameInput(conversation: ConversationSummary): TemplateResult {
    return html`
      <input
        class="dl-input"
        type="text"
        aria-label=${msg('Conversation title', {id: 'conversationList.conversationTitle'})}
        maxlength="120"
        .value=${conversation.title ?? ''}
        @keydown=${(event: KeyboardEvent) => {
          // The Enter or Escape that ends an IME composition is the composition's, not the rename's.
          if (isImeKey(event)) return;
          if (event.key === 'Enter') {
            event.preventDefault();
            this.#finishKeyboardRename(
              conversation,
              event.currentTarget as HTMLInputElement,
              true,
            );
          } else if (event.key === 'Escape') {
            event.preventDefault();
            event.stopPropagation();
            this.#finishKeyboardRename(
              conversation,
              event.currentTarget as HTMLInputElement,
              false,
            );
          }
        }}
        @blur=${(event: FocusEvent) => {
          this.#commitRename(conversation, event.currentTarget as HTMLInputElement);
        }}
      >
    `;
  }

  /** What names a row's actions button and the menu it opens: the conversation they act on, so a list of
   *  rows is not the same name read out again and again. */
  #actionsName(conversation: ConversationSummary): string {
    return conversation.title
      ? msg(str`Actions for ${conversation.title}`, {id: 'conversationList.actionsFor'})
      : msg('Conversation actions', {id: 'conversationList.conversationActions'});
  }

  #renderMenu(conversation: ConversationSummary): TemplateResult {
    const conversationId = conversation.conversationId;
    return html`
      <dl-menu
        id=${actionsMenuId(conversationId)}
        class="conversation-actions-menu dl-anchored dl-anchored--end"
        aria-label=${this.#actionsName(conversation)}
        @dl-menu-dismiss=${(event: CustomEvent<MenuDismissDetail>) => {
          this.closeMenu(event.detail.restoreFocus);
        }}
      >
        <button
          type="button"
          role="menuitem"
          tabindex="-1"
          @click=${() => { this.#startRename(conversationId); }}
        >${msg('Rename', {id: 'conversationList.rename'})}</button>
        <button
          type="button"
          role="menuitem"
          tabindex="-1"
          class="conversation-delete-action"
          aria-disabled=${this.busy ? 'true' : nothing}
          @click=${() => {
            this.openMenuId = null;
            raise(this, 'dl-conversation-delete', {conversationId});
          }}
        >${msg('Delete', {id: 'conversationList.delete'})}</button>
      </dl-menu>
    `;
  }

  /** A row's run markers: a dot while one of its Runs is still going, and one while its settled
   *  answer has not been opened. The label is the mark's copy; the dot is what a reader sees. */
  #renderRunMarkers(conversationId: string): TemplateResult | typeof nothing {
    const activity = this.handles.runActivity;
    const running = activity.activeConversationIds.has(conversationId);
    const unread = activity.unreadConversationIds.has(conversationId);
    if (!running && !unread) return nothing;
    return html`<span class="conversation-row-status">
      ${running ? html`
        <span
          class="conversation-run-dot conversation-run-dot--running"
          role="img"
          aria-label=${msg('Running', {id: 'conversationList.running'})}
        ></span>
      ` : nothing}
      ${unread ? html`
        <span
          class="conversation-run-dot conversation-run-dot--unread"
          role="img"
          aria-label=${msg('Finished, unread', {id: 'conversationList.unreadFinished'})}
        ></span>
      ` : nothing}
    </span>`;
  }

  /** The clock before the title of a conversation a Schedule wrote; the Schedule is its tooltip and its name. */
  #renderScheduleMark(conversation: ConversationSummary): TemplateResult | typeof nothing {
    const schedule = conversation.schedule;
    if (schedule === null) return nothing;
    return html`<span
      class="conversation-schedule-mark"
      role="img"
      title=${schedule.name}
      aria-label=${msg(str`Scheduled: ${schedule.name}`, {id: 'conversationList.scheduledBy'})}
    >${icon('clock', {size: 'xs'})}</span>`;
  }

  #goalPhaseText(phase: ConversationGoalPhase): string {
    switch (phase) {
      case 'active': return msg('Active goal', {id: 'conversationList.goal.active'});
      case 'paused': return msg('Paused goal', {id: 'conversationList.goal.paused'});
      case 'blocked': return msg('Blocked goal', {id: 'conversationList.goal.blocked'});
      case 'failed': return msg('Failed goal', {id: 'conversationList.goal.failed'});
      default: return '';
    }
  }

  #renderGoalIndicator(conversation: ConversationSummary): TemplateResult | typeof nothing {
    const phase = conversation.goalPhase;
    if (!phase || !isAttentionGoalPhase(phase)) return nothing;
    const label = this.#goalPhaseText(phase);
    const objective = conversation.goalObjective?.trim() ?? '';
    return html`
      <span
        class="conversation-goal-indicator"
        data-goal-phase=${phase}
        title=${objective ? `${label}: ${objective}` : label}
      >
        <span class="conversation-goal-dot" aria-hidden="true"></span>
        <span class="conversation-goal-label">${label}</span>
        ${objective ? html`<span class="conversation-goal-objective">${objective}</span>` : nothing}
      </span>
    `;
  }

  #renderForkCount(count: number): TemplateResult | typeof nothing {
    if (count <= 0) return nothing;
    const label = count === 1
      ? msg('1 fork', {id: 'conversationList.oneFork'})
      : msg(str`${count} forks`, {id: 'conversationList.manyForks'});
    return html`<span class="dl-tag conversation-fork-badge" data-fork-count=${count}>${label}</span>`;
  }

  #renderLineage(conversation: ConversationSummary, interactive: boolean): TemplateResult | typeof nothing {
    if (!conversation.forkedFromTitle) return nothing;
    const text = msg(str`Forked from ${conversation.forkedFromTitle}`, {id: 'conversationList.forkedFrom'});
    const parentId = conversation.forkedFromConversationId;
    if (interactive && parentId) {
      return html`
        <button
          type="button"
          class="dl-note conversation-lineage conversation-lineage--link"
          data-fork-parent=${parentId}
          ?disabled=${this.busy}
          title=${msg('Open parent conversation', {id: 'conversationList.openParentTitle'})}
          @click=${(event: MouseEvent) => {
            event.stopPropagation();
            if (this.busy) return;
            raise(this, 'dl-conversation-select', {conversationId: parentId});
          }}
        >${text}</button>
      `;
    }
    return html`
      <span
        class="dl-note conversation-lineage"
        title=${msg('Forked from another conversation', {id: 'conversationList.forkedFromTitle'})}
      >${text}</span>
    `;
  }

  #renderRow(conversation: ConversationSummary, forkCount: number): TemplateResult {
    const conversationId = conversation.conversationId;
    const active = conversationId === this.handles.conversations.activeConversationId;
    if (this.selectMode) {
      return html`
        <div
          class="conversation-row conversation-row--selecting"
          role="listitem"
          data-conversation-id=${conversationId}
          aria-current=${active ? 'page' : nothing}
        >
          <label class="conversation-select-label">
            <input
              type="checkbox"
              class="dl-checkbox"
              .checked=${this.selectedIds.has(conversationId)}
              ?disabled=${this.busy}
              @change=${(event: Event) => {
                raise(this, 'dl-conversation-toggle-select', {
                  conversationId,
                  selected: (event.currentTarget as HTMLInputElement).checked,
                });
              }}
            >
            <span class="conversation-select-text">
              <span class="conversation-select-title">
                ${this.#renderScheduleMark(conversation)}${conversation.title || msg('New chat', {id: 'conversationList.newChat'})}
              </span>
              ${this.#renderGoalIndicator(conversation)}
              ${this.#renderLineage(conversation, false)}
            </span>
          </label>
          ${this.#renderRunMarkers(conversationId)}
        </div>
      `;
    }
    const renaming = this.renameId === conversationId;
    const expanded = this.openMenuId === conversationId;
    return html`
      <div
        class="conversation-row"
        role="listitem"
        data-conversation-id=${conversationId}
        aria-current=${active ? 'page' : nothing}
      >
        <div class="conversation-row-main">
          ${renaming ? this.#renderRenameInput(conversation) : html`
            <button
              type="button"
              class="conversation-select"
              ?disabled=${this.busy}
              aria-label=${conversation.title
                ? nothing
                : msg('Open untitled conversation', {id: 'conversationList.openUntitled'})}
            >${this.#renderScheduleMark(conversation)}${conversation.title || msg('New chat', {id: 'conversationList.newChat'})}</button>
          `}
          ${this.#renderGoalIndicator(conversation)}
          ${forkCount > 0 || conversation.forkedFromTitle ? html`
            <div class="conversation-meta-row">
              ${this.#renderLineage(conversation, true)}
              ${this.#renderForkCount(forkCount)}
            </div>
          ` : nothing}
        </div>
        ${this.#renderRunMarkers(conversationId)}
        <button
          type="button"
          class="dl-icon-button conversation-actions-button"
          aria-label=${this.#actionsName(conversation)}
          aria-haspopup="menu"
          aria-controls=${expanded ? actionsMenuId(conversationId) : nothing}
          aria-expanded=${expanded ? 'true' : 'false'}
          @click=${(event: MouseEvent) => {
            event.stopPropagation();
            if (expanded) this.closeMenu();
            else this.#openMenu(conversationId);
          }}
          @keydown=${(event: KeyboardEvent) => {
            const focus = menuButtonFocus(event);
            if (!focus) return;
            event.preventDefault();
            this.#openMenu(conversationId, focus);
          }}
        >${icon('more', {size: 'sm'})}</button>
        ${expanded ? this.#renderMenu(conversation) : nothing}
      </div>
    `;
  }

  protected override render(): TemplateResult | TemplateResult[] {
    const conversations = this.handles.conversations.conversations;
    const listState = this.handles.conversations.listState;
    if (listState === 'loading' && conversations.length === 0) {
      return html`
        ${Array.from({length: SKELETON_COUNT}, () => html`
          <div class="conversation-skeleton" aria-hidden="true"></div>
        `)}
        <span class="dl-sr-only">${msg('Loading conversations', {id: 'conversationList.loadingConversations'})}</span>
      `;
    }
    const forkCounts = new Map<string, number>();
    for (const conversation of conversations) {
      const parentId = conversation.forkedFromConversationId;
      if (parentId) forkCounts.set(parentId, (forkCounts.get(parentId) ?? 0) + 1);
    }
    const needle = this.filterQuery.trim().toLowerCase();
    const visible = conversations.filter((conversation) => {
      if (this.goalsOnly && !isAttentionGoalPhase(conversation.goalPhase)) return false;
      if (needle === '') return true;
      return (
        (conversation.title ?? '').toLowerCase().includes(needle)
        || (conversation.goalObjective ?? '').toLowerCase().includes(needle)
      );
    });
    return html`
      ${listState === 'error'
        ? this.#renderStatus(
            msg('Could not load conversations.', {id: 'conversationList.couldNotLoad'}),
            msg('Retry', {id: 'conversationList.retry'}),
            'reload',
          )
        : nothing}
      ${listState === 'empty-error'
        ? this.#renderStatus(
            msg('No conversation is open.', {id: 'conversationList.noConversationOpen'}),
            msg('Retry New chat', {id: 'conversationList.retryNewChat'}),
            'new',
          )
        : nothing}
      ${(needle !== '' || this.goalsOnly) && visible.length === 0
        ? html`
          <div class="conversation-list-status" role="status" data-search-empty>
            <span>${msg('No matching conversations.', {id: 'conversationList.noSearchMatch'})}</span>
          </div>
        `
        : html`
          <div class="conversation-items" role="list"
               @click=${this.#selectFromPointer}
               @dblclick=${this.#renameFromPointer}>
            ${repeat(
              visible,
              (conversation) => conversation.conversationId,
              (conversation) => this.#renderRow(conversation, forkCounts.get(conversation.conversationId) ?? 0),
            )}
          </div>
        `}
      ${loadOlderControl({
        list: 'conversations',
        pages: this.handles.conversations.olderConversations,
        label: msg('Load older conversations', {id: 'conversationList.loadOlder'}),
        retryLabel: msg('Retry loading older conversations', {id: 'conversationList.retryLoadOlder'}),
        loading: msg('Loading older conversations…', {id: 'conversationList.olderLoading'}),
        loaded: msg('Loaded older conversations.', {id: 'conversationList.olderLoaded'}),
        failed: msg('Could not load older conversations.', {id: 'conversationList.couldNotLoadOlder'}),
        onLoad: () => { void this.handles.conversations.loadOlder(); },
        rowClass: 'conversation-load-older-row',
        buttonClass: 'conversation-load-older',
      })}
    `;
  }
}

customElements.define('dl-conversation-list', DlConversationList);

declare global {
  interface HTMLElementTagNameMap {
    'dl-conversation-list': DlConversationList;
  }

  interface HTMLElementEventMap {
    'dl-conversation-select': CustomEvent<ConversationIntentDetail>;
    'dl-conversation-delete': CustomEvent<ConversationIntentDetail>;
    'dl-conversation-rename': CustomEvent<ConversationRenameDetail>;
    'dl-conversation-retry': CustomEvent<ConversationRetryDetail>;
    'dl-conversation-toggle-select': CustomEvent<ConversationToggleSelectDetail>;
  }
}
