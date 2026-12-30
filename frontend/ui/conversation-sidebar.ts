// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {msg, str} from '@lit/localize';
import {html, nothing, type TemplateResult} from 'lit';
import {clearMemory} from '../api/memory.ts';
import {icon, isImeKey, rovingFocusKeydown} from '../design-system/index.ts';
import {DESKTOP_SHELL_MEDIA} from '../lib/breakpoints.ts';
import {raise, tabbables, wrapTabFocus} from '../lib/dom.ts';
import {FocusReturn} from '../lib/focus-return.ts';
import {LightElement, MediaController, StoreController} from '../lib/lit-host.ts';
import {conversationRoute, newChatRoute, type WebRoute} from '../lib/router.ts';
import {type AppHandles, productionHandles } from '../stores/app-handles.ts';
import type {
  ConversationMutationResult,
} from '../stores/conversation-store.ts';
import conversationStyles from '../styles/conversations.module.css';
import type {ConversationRouteController} from './conversation-route-controller.ts';
import {
  isAttentionGoalPhase,
  type ConversationIntentDetail,
  type ConversationRenameDetail,
  type ConversationRetryDetail,
  type ConversationToggleSelectDetail,
  type DlConversationList,
} from './conversation-list.ts';
import type {DlNoticesDialog} from './notices-dialog.ts';
import type {NoticesIntentDetail} from './notices-section.ts';
import type {DlScheduleDialogs} from './schedule-dialogs.ts';
import type {ScheduleIntentDetail} from './schedule-section.ts';
import {requestToast} from './toast-request.ts';
import './conversation-list.ts';
import './notices-dialog.ts';
import './notices-section.ts';
import './schedule-dialogs.ts';
import './schedule-section.ts';
import {type FocusRestorer, modalResult } from './modal.ts';
import {webRouter} from './router.ts';
import {readStored, writeStored} from '../lib/storage.ts';

const COLLAPSED_KEY = 'dlightrag.conversation_sidebar_collapsed';

export interface ConversationSidebarStateDetail {
  expanded: boolean;
  compact: boolean;
}

/** The conversation list and its drawer, the commands that change the list, and the sidebar's accessibility.
 *  Where the page is, and what the Chat is told of it, is the route controller's; the sidebar asks it. */
export class DlConversationSidebar extends LightElement {
  static properties = {
    handles: {attribute: false},
    enabled: {attribute: false},
    routes: {attribute: false},
    drawerOpen: {state: true},
    desktopCollapsed: {state: true},
    pendingLifecycleAction: {state: true},
    shellInert: {state: true},
    selectMode: {state: true},
    selectedConversationIds: {state: true},
    bulkDeleteConfirm: {state: true},
    searchQuery: {state: true},
    goalsOnly: {state: true},
  };

  declare handles: AppHandles;
  declare enabled: boolean;
  /** Where the page is and what leaving it costs; null where nothing joins the sidebar to a Chat. */
  declare routes: ConversationRouteController | null;
  declare drawerOpen: boolean;
  declare desktopCollapsed: boolean;
  declare pendingLifecycleAction: boolean;
  declare shellInert: boolean;
  declare selectMode: boolean;
  declare selectedConversationIds: ReadonlySet<string>;
  declare bulkDeleteConfirm: {count: number; discardsDraft: boolean} | null;
  declare searchQuery: string;
  declare goalsOnly: boolean;

  readonly #drawerReturnFocus = new FocusReturn();
  readonly #desktop = new MediaController(this, DESKTOP_SHELL_MEDIA, () => { this.#breakpointCrossed(); });
  #stateSignature = '';

  constructor() {
    super();
    this.handles = productionHandles();
    this.enabled = false;
    this.routes = null;
    this.drawerOpen = false;
    this.desktopCollapsed = this.#collapsedPreference();
    this.pendingLifecycleAction = false;
    this.shellInert = false;
    this.selectMode = false;
    this.selectedConversationIds = new Set();
    this.bulkDeleteConfirm = null;
    this.searchQuery = '';
    this.goalsOnly = false;
    /** Store reads: conversations, activeConversationId, fallbackConversationId, mutationPending. */
    new StoreController(this, () => [this.handles.conversations]);
  }

  override connectedCallback(): void {
    super.connectedCallback();
    document.addEventListener('keydown', this.#documentKeydown, {signal: this.lifetime});
  }

  override disconnectedCallback(): void {
    this.#drawerReturnFocus.discard();
    super.disconnectedCallback();
    this.#stateSignature = '';
  }

  protected override updated(): void {
    this.classList.toggle('open', this.#expanded && this.#desktop.matches);
    this.#publishSidebarState();
  }

  /** Opens the sidebar and moves focus to its primary action. */
  async open(trigger: HTMLElement | null = null): Promise<boolean> {
    if (!this.enabled) return false;
    if (this.#desktop.matches) {
      this.desktopCollapsed = false;
      this.#setCollapsedPreference(false);
      await this.updateComplete;
      this.#newButton()?.focus();
      return true;
    }

    const opening = new CustomEvent('dl-conversation-sidebar-opening', {
      bubbles: true,
      composed: true,
      cancelable: true,
    });
    if (!this.dispatchEvent(opening)) return false;
    this.#drawerReturnFocus.remember(trigger);
    this.drawerOpen = true;
    await this.updateComplete;
    this.#newButton()?.focus();
    return true;
  }

  /** Closes only the compact drawer; desktop collapse is an explicit user action. */
  async close(restoreFocus = false): Promise<void> {
    if (this.#desktop.matches || !this.drawerOpen) return;
    this.drawerOpen = false;
    await this.updateComplete;
    if (restoreFocus) this.#drawerReturnFocus.restoreNow(() => this.drawerOpen);
    else this.#drawerReturnFocus.discard();
  }

  /** Settings delegates its destructive command to the navigation owner. */
  async deleteAll(returnFocus?: HTMLElement | null): Promise<boolean> {
    if (this.#busy || this.#lifecycleBlocked()) return false;
    const discardsDraft = this.#hasUnsavedDraft();
    const dialog = this.#dialog('delete-all-conversations-dialog');
    const warning = this.querySelector<HTMLElement>(
      '#delete-all-conversations-draft-warning',
    );
    if (warning) warning.hidden = !discardsDraft;
    if (dialog) {
      if (discardsDraft) {
        dialog.setAttribute('aria-describedby', 'delete-all-conversations-draft-warning');
      } else {
        dialog.removeAttribute('aria-describedby');
      }
    }
    if (!dialog || await modalResult(
      this,
      dialog,
      () => {
        if (returnFocus?.isConnected && !returnFocus.inert) returnFocus.focus();
        else void this.#focusSurvivingConversation();
      },
      this.lifetime,
    ) !== 'delete-all') {
      return false;
    }
    if (this.#lifecycleBlocked()) return false;

    const signal = this.lifetime;
    if (signal.aborted) return false;
    const alsoClearMemory = this.querySelector<HTMLInputElement>(
      '#delete-all-also-clear-memory',
    )?.checked;
    let result: ConversationMutationResult = 'error';

    this.#holdNavigation(true);
    try {
      this.routes?.beforeDeleting();
      result = await this.handles.conversations.deleteAll(signal);
      if (signal.aborted) return false;
      if (result === 'error') {
        requestToast(this, {
          tone: 'error',
          message: msg('Could not delete conversations.', {id: 'conversationSidebar.deleteAllFailed'}),
        });
      } else {
        this.routes?.afterDeleting();
        this.handles.notices.onTargetDeleted('conversation');
        if (alsoClearMemory) {
          try {
            await clearMemory(signal);
          } catch {
            if (!signal.aborted) {
              requestToast(this, {
                tone: 'error',
                message: msg('Conversations deleted; could not clear Profile memory.', {
                  id: 'conversationSidebar.memoryClearFailed',
                }),
              });
            }
          }
        }
        if (signal.aborted) return false;
        // The store has already closed the conversation that was open, so the move to a new chat below
        // may find nothing to leave: what belonged to it is told to go here, whichever way the route moves.
        this.routes?.conversationsGone();
        await webRouter.navigate(newChatRoute(), {replace: true, bypassGuard: true});
      }
    } finally {
      this.#holdNavigation(false);
    }
    if (signal.aborted) return false;
    await this.updateComplete;
    if (result === 'error') await this.#focusSurvivingConversation();
    else await this.#focusNewConversation();
    return result !== 'error';
  }

  /** The page does not move while a deletion is under way, and the controls that start another wait. */
  #holdNavigation(held: boolean): void {
    this.pendingLifecycleAction = held;
    if (this.routes) this.routes.lifecycleInFlight = held;
  }

  /** Ask the reader whether the unsent message may go before the page moves to `next`. The dialog is the
   *  sidebar's; the route controller asks for it when its guard meets a draft. */
  async confirmDiscardDraft(next: WebRoute): Promise<boolean> {
    const dialog = this.#dialog('discard-draft-dialog');
    if (!dialog) return false;
    return await modalResult(this, dialog, this.#routeFocusTarget(next), this.lifetime) === 'discard';
  }

  get #busy(): boolean {
    return this.pendingLifecycleAction || this.handles.conversations.mutationPending;
  }

  #collapsedPreference(): boolean {
    return readStored(COLLAPSED_KEY) === 'true';
  }

  #setCollapsedPreference(value: boolean): void {
    writeStored(COLLAPSED_KEY, value ? 'true' : 'false');
  }

  #list(): DlConversationList | null {
    return this.querySelector<DlConversationList>('dl-conversation-list');
  }

  #newButton(): HTMLButtonElement | null {
    return this.querySelector<HTMLButtonElement>('#new-conversation-btn');
  }

  #openButton(): HTMLButtonElement | null {
    return document.querySelector<HTMLButtonElement>('#conversation-sidebar-open');
  }

  #dialog(id: string): HTMLDialogElement | null {
    return this.querySelector<HTMLDialogElement>(`#${id}`);
  }

  async #focusNewConversation(): Promise<void> {
    await this.updateComplete;
    this.#newButton()?.focus();
  }

  async #focusSurvivingConversation(): Promise<void> {
    const active = this.handles.conversations.activeConversationId;
    if (active && await this.#list()?.focusConversation(active)) return;
    await this.#focusNewConversation();
  }

  async #focusConversationActions(conversationId: string): Promise<void> {
    if (await this.#list()?.focusActions(conversationId)) return;
    await this.#focusSurvivingConversation();
  }

  #routeFocusTarget(route: WebRoute): FocusRestorer {
    if (route.kind === 'conversation') {
      return async () => {
        if (!await this.#list()?.focusConversation(route.conversationId)) {
          await this.#focusNewConversation();
        }
      };
    }
    return () => this.#focusNewConversation();
  }

  #hasUnsavedDraft(): boolean {
    return this.routes?.hasDraft ?? false;
  }

  #lifecycleBlocked(): boolean {
    return this.routes?.blocksLeaving() ?? false;
  }

  /** Having chosen where to be, close the drawer and let the reader type. */
  async #backToComposer(): Promise<void> {
    await this.close(true);
    window.requestAnimationFrame(() => { raise(this, 'dl-conversation-chosen'); });
  }

  async #requestSelectConversation(conversationId: string): Promise<void> {
    if (conversationId === this.handles.conversations.activeConversationId
      || await webRouter.navigate(conversationRoute(conversationId))) {
      await this.#backToComposer();
    }
  }

  async #requestNewConversation(): Promise<void> {
    if (webRouter.current.kind === 'new' || await webRouter.navigate(newChatRoute())) {
      await this.#backToComposer();
    }
  }

  async #commitRename(conversationId: string, title: string): Promise<void> {
    const signal = this.lifetime;
    if (signal.aborted) return;
    const result = await this.handles.conversations.rename(conversationId, title, signal);
    if (signal.aborted || result === 'ok') return;
    if (result === 'missing') {
      requestToast(this, {
        tone: 'error',
        message: msg('Conversation unavailable.', {id: 'conversationSidebar.renameMissing'}),
      });
      return;
    }
    requestToast(this, {
      tone: 'error',
      message: title.trim().length > 120
        ? msg('Conversation titles must be 1 to 120 characters.', {
            id: 'conversationSidebar.renameTooLong',
          })
        : msg('Could not rename the conversation.', {id: 'conversationSidebar.renameFailed'}),
    });
  }

  async #requestDelete(conversationId: string): Promise<void> {
    if (this.#busy || this.#lifecycleBlocked()) return;
    const wasActive = this.handles.conversations.activeConversationId === conversationId;
    const discardsDraft = wasActive && this.#hasUnsavedDraft();
    const dialog = this.#dialog('delete-conversation-dialog');
    const warning = this.querySelector<HTMLElement>('#delete-conversation-draft-warning');
    if (warning) warning.hidden = !discardsDraft;
    if (dialog) {
      dialog.setAttribute(
        'aria-describedby',
        discardsDraft
          ? 'delete-conversation-message delete-conversation-draft-warning'
          : 'delete-conversation-message',
      );
    }
    if (!dialog || await modalResult(
      this,
      dialog,
      () => this.#focusConversationActions(conversationId),
      this.lifetime,
    ) !== 'delete') return;
    if (this.#lifecycleBlocked()) return;

    const signal = this.lifetime;
    if (signal.aborted) return;
    let result: ConversationMutationResult = 'error';
    this.#holdNavigation(true);
    try {
      if (wasActive) this.routes?.beforeDeleting();
      result = await this.handles.conversations.delete(conversationId, signal);
      if (signal.aborted) return;
      if (result === 'error') {
        requestToast(this, {
          tone: 'error',
          message: msg('Could not delete the conversation.', {
            id: 'conversationSidebar.deleteFailed',
          }),
        });
      } else {
        this.handles.notices.onTargetDeleted('conversation', [conversationId]);
        if (wasActive) {
          this.routes?.afterDeleting();
          const fallback = this.handles.conversations.fallbackConversationId;
          await webRouter.navigate(
            fallback ? conversationRoute(fallback) : newChatRoute(),
            {replace: true, bypassGuard: true},
          );
        }
      }
    } finally {
      this.#holdNavigation(false);
    }
    if (signal.aborted) return;
    await this.updateComplete;
    if (result === 'error') await this.#focusConversationActions(conversationId);
    else await this.#focusSurvivingConversation();
  }


  #enterSelectMode = (): void => {
    if (this.#busy || this.handles.conversations.conversations.length <= 1) return;
    this.#list()?.closeMenu();
    this.selectMode = true;
    this.selectedConversationIds = new Set();
  };

  #exitSelectMode = (): void => {
    this.selectMode = false;
    this.selectedConversationIds = new Set();
  };

  #toggleSelectConversation = (event: CustomEvent<ConversationToggleSelectDetail>): void => {
    event.stopPropagation();
    const {conversationId, selected} = event.detail;
    const next = new Set(this.selectedConversationIds);
    if (selected) next.add(conversationId);
    else next.delete(conversationId);
    this.selectedConversationIds = next;
  };

  #attentionGoalCount(): number {
    return this.handles.conversations.conversations.filter(
      (conversation) => isAttentionGoalPhase(conversation.goalPhase),
    ).length;
  }

  #filteredConversations(): readonly import('../api/conversations.ts').ConversationSummary[] {
    const conversations = this.handles.conversations.conversations;
    const goalsOnly = this.goalsOnly && this.#attentionGoalCount() > 0;
    const needle = this.searchQuery.trim().toLowerCase();
    return conversations.filter((conversation) => {
      if (goalsOnly && !isAttentionGoalPhase(conversation.goalPhase)) return false;
      if (needle === '') return true;
      return (
        (conversation.title ?? '').toLowerCase().includes(needle)
        || (conversation.goalObjective ?? '').toLowerCase().includes(needle)
      );
    });
  }

  #toggleSelectAll = (): void => {
    const conversations = this.#filteredConversations();
    const availableIds = conversations.map((conversation) => conversation.conversationId);
    const allSelected = availableIds.length > 0
      && availableIds.every((id) => this.selectedConversationIds.has(id));
    this.selectedConversationIds = allSelected ? new Set() : new Set(availableIds);
  };

  #clearSearch = (): void => {
    this.searchQuery = '';
    void this.updateComplete.then(() => {
      this.querySelector<HTMLInputElement>('.conversation-search-input')?.focus();
    });
  };

  #requestBulkDelete = async (): Promise<void> => {
    if (this.#busy || this.#lifecycleBlocked()) return;
    const conversations = this.handles.conversations.conversations;
    const ids = conversations
      .map((conversation) => conversation.conversationId)
      .filter((conversationId) => this.selectedConversationIds.has(conversationId));
    if (ids.length === 0) return;

    const activeId = this.handles.conversations.activeConversationId;
    const includesActive = activeId !== null && ids.includes(activeId);
    const discardsDraft = includesActive && this.#hasUnsavedDraft();
    this.bulkDeleteConfirm = {count: ids.length, discardsDraft};
    await this.updateComplete;
    const dialog = this.#dialog('delete-selected-conversations-dialog');
    const answer = dialog
      ? await modalResult(
        this,
        dialog,
        () => {
          this.querySelector<HTMLElement>('[data-delete-selected-conversations]')?.focus();
        },
        this.lifetime,
      )
      : '';
    this.bulkDeleteConfirm = null;
    if (answer !== 'delete') return;
    if (this.#lifecycleBlocked()) return;

    const signal = this.lifetime;
    if (signal.aborted) return;

    let deletedCount = 0;
    let failedCount = 0;
    let activeDeleted = false;
    this.#holdNavigation(true);
    try {
      const currentActiveId = this.handles.conversations.activeConversationId;
      if (currentActiveId !== null && ids.includes(currentActiveId)) {
        this.routes?.beforeDeleting();
      }
      const {deletedIds, failedIds} = await this.handles.conversations.deleteMany(ids, signal);
      if (signal.aborted) return;
      deletedCount = deletedIds.length;
      failedCount = failedIds.length;
      if (deletedCount > 0) this.handles.notices.onTargetDeleted('conversation', deletedIds);
      activeDeleted = currentActiveId !== null && deletedIds.includes(currentActiveId);
      if (activeDeleted) {
        this.routes?.afterDeleting();
        const fallback = this.handles.conversations.fallbackConversationId;
        await webRouter.navigate(
          fallback ? conversationRoute(fallback) : newChatRoute(),
          {replace: true, bypassGuard: true},
        );
      }
      if (signal.aborted) return;
      this.#exitSelectMode();
      if (failedCount === 0) {
        requestToast(this, {
          message: deletedCount === 1
            ? msg('Deleted 1 conversation.', {id: 'conversationSidebar.deletedOne'})
            : msg(str`Deleted ${deletedCount} conversations.`, {id: 'conversationSidebar.deletedMany'}),
        });
      } else if (deletedCount > 0) {
        requestToast(this, {
          tone: 'error',
          message: msg(str`Deleted ${deletedCount} conversations; ${failedCount} could not be deleted.`, {
            id: 'conversationSidebar.deletedPartial',
          }),
        });
      } else {
        requestToast(this, {
          tone: 'error',
          message: msg('Could not delete the selected conversations.', {
            id: 'conversationSidebar.deleteSelectedFailed',
          }),
        });
      }
    } finally {
      this.#holdNavigation(false);
    }
    if (signal.aborted) return;
    await this.updateComplete;
    await this.#focusSurvivingConversation();
  };

  /**
   * Puts the sidebar away: where it is drawn beside the chat it collapses to its rail, and where it
   * covers the chat it closes. What its own control does, and what a drag that takes its width away
   * asks for — the panel decides what its state means, the split only reports the width.
   */
  collapse(restoreFocus = true): void {
    if (this.#desktop.matches) {
      this.desktopCollapsed = true;
      this.#setCollapsedPreference(true);
      void this.updateComplete.then(() => { if (restoreFocus) this.#openButton()?.focus(); });
      return;
    }
    void this.close(restoreFocus);
  }

  #goalsTabsKeydown = (event: KeyboardEvent): void => {
    const tabs = [...this.querySelectorAll<HTMLElement>('.conversation-goals-tabs [role="tab"]')];
    rovingFocusKeydown(event, tabs, {orientation: 'horizontal'});
  };

  #toggleSidebar = (): void => {
    this.collapse(true);
  };

  #focusTrap = (event: KeyboardEvent): void => {
    if (this.#desktop.matches || !this.drawerOpen || event.key !== 'Tab') return;
    const nav = this.querySelector('nav');
    if (nav) wrapTabFocus(tabbables(nav), event);
  };

  #documentKeydown = (event: KeyboardEvent): void => {
    // An Escape that cancels an IME composition belongs to the composition, not to the drawer.
    if (isImeKey(event) || event.key !== 'Escape') return;
    if (document.querySelector('dialog[open]') || this.#list()?.menuOpen) return;
    if (this.selectMode && this.#expanded) {
      event.preventDefault();
      this.#exitSelectMode();
      return;
    }
    if (this.#desktop.matches || !this.drawerOpen) return;
    event.preventDefault();
    void this.close(true);
  };

  /** Crossing the breakpoint: the drawer is only for the compact layout, and focus must not be stranded in it. */
  #breakpointCrossed(): void {
    const navigation = this.querySelector<HTMLElement>('#chat-sidebar');
    const focusWasInNavigation = Boolean(
      document.activeElement instanceof Node && navigation?.contains(document.activeElement),
    );
    this.drawerOpen = false;
    this.#drawerReturnFocus.discard();
    if (focusWasInNavigation) {
      void this.updateComplete.then(() => {
        if (navigation?.inert) this.#openButton()?.focus();
      });
    }
  }

  /** Whether the conversation list shows: the column on desktop unless collapsed, the drawer when compact. */
  get #expanded(): boolean {
    return this.enabled && (this.#desktop.matches ? !this.desktopCollapsed : this.drawerOpen);
  }

  #publishSidebarState(): void {
    const expanded = this.#expanded;
    const compact = !this.#desktop.matches;
    const signature = `${expanded}:${compact}`;
    if (signature === this.#stateSignature) return;
    this.#stateSignature = signature;
    raise(this, 'dl-conversation-sidebar-state-change', {expanded, compact});
  }

  /** Navigate to a conversation from any feature (sidebar, notices, schedules, settings, chat). */
  async selectConversation(conversationId: string): Promise<void> {
    await this.#requestSelectConversation(conversationId);
  }

  /** Carry out a schedule navigation/action intent raised anywhere in the shell. */
  async handleScheduleIntent(detail: ScheduleIntentDetail): Promise<void> {
    await this.querySelector<DlScheduleDialogs>('dl-schedule-dialogs')?.handle(detail);
  }

  #selectConversation = (event: CustomEvent<ConversationIntentDetail>): void => {
    event.stopPropagation();
    void this.selectConversation(event.detail.conversationId);
  };

  #deleteConversation = (event: CustomEvent<ConversationIntentDetail>): void => {
    event.stopPropagation();
    void this.#requestDelete(event.detail.conversationId);
  };

  #renameConversation = (event: CustomEvent<ConversationRenameDetail>): void => {
    event.stopPropagation();
    void this.#commitRename(event.detail.conversationId, event.detail.title);
  };

  #retryConversation = (event: CustomEvent<ConversationRetryDetail>): void => {
    event.stopPropagation();
    void (event.detail.kind === 'reload' ? this.routes?.reload() : this.#requestNewConversation());
  };

  /** What the reader asked of the Schedules (the Scheduled row asks for their list) is carried out by the dialogs, which stand outside the navigation. */
  #scheduleIntent = (event: CustomEvent<ScheduleIntentDetail>): void => {
    event.stopPropagation();
    void this.handleScheduleIntent(event.detail);
  };

  #noticesIntent = (event: CustomEvent<NoticesIntentDetail>): void => {
    event.stopPropagation();
    void this.openNotices(event.detail.noticeId, event.detail.trigger);
  };

  /** Open the Notices inbox dialog, optionally focusing a deep-linked Notice. */
  async openNotices(noticeId: string | null = null, trigger: HTMLElement | null = null): Promise<void> {
    await this.querySelector<DlNoticesDialog>('dl-notices-dialog')?.open(trigger, noticeId);
  }

  #requestSettings = (): void => {
    raise(this, 'dl-settings-request');
  };

  protected override render(): TemplateResult {
    const expanded = this.#expanded;
    const modal = this.enabled && !this.#desktop.matches && this.drawerOpen;
    const conversations = this.handles.conversations.conversations;
    const attentionGoalCount = this.#attentionGoalCount();
    const activeGoalsOnly = this.goalsOnly && attentionGoalCount > 0;
    const visibleConversations = this.#filteredConversations();
    const canSelect = conversations.length > 1;
    const selecting = this.selectMode && (canSelect || this.pendingLifecycleAction);
    const availableIds = new Set(conversations.map((conversation) => conversation.conversationId));
    const selectedIds = new Set(
      [...this.selectedConversationIds].filter((conversationId) => availableIds.has(conversationId)),
    );
    const selectedCount = selectedIds.size;
    const allSelected = visibleConversations.length > 0
      && visibleConversations.every((conversation) => selectedIds.has(conversation.conversationId));
    return html`
      <nav
        id="chat-sidebar"
        class=${conversationStyles.root}
        aria-label=${msg('Conversations', {id: 'conversationSidebar.conversations'})}
        aria-hidden=${expanded ? nothing : 'true'}
        role=${modal ? 'dialog' : nothing}
        aria-modal=${modal ? 'true' : nothing}
        .inert=${this.shellInert || !expanded}
        @keydown=${this.#focusTrap}
      >
        <div class="conversation-top-row">
          <button
            id="new-conversation-btn"
            class="dl-nav-item"
            type="button"
            ?disabled=${this.#busy}
            @click=${() => { void this.#requestNewConversation(); }}
          >
            <span class="dl-nav-item-icon">${icon('edit', {size: 'sm'})}</span>
            <span class="dl-nav-item-text">
              <span class="dl-nav-item-label">${msg('New chat', {id: 'conversationSidebar.newChat'})}</span>
            </span>
          </button>
          <button
            id="conversation-sidebar-toggle"
            class="dl-icon-button"
            type="button"
            aria-label=${this.#desktop.matches
              ? msg('Collapse conversations', {id: 'conversationSidebar.collapseConversations'})
              : msg('Close conversations', {id: 'conversationSidebar.closeConversations'})}
            aria-controls="chat-sidebar"
            @click=${this.#toggleSidebar}
          >
            ${icon('panel-collapse', {size: 'sm'})}
          </button>
        </div>
        <dl-notices-section
          .handles=${this.handles}
          .enabled=${this.enabled}
          @dl-notices-intent=${this.#noticesIntent}
        ></dl-notices-section>
        <dl-schedule-section
          .handles=${this.handles}
          .enabled=${this.enabled}
          @dl-schedule-intent=${this.#scheduleIntent}
        ></dl-schedule-section>
        ${this.#verticalSlot('nav')}
        <div class="conversation-recents-header">
          <p class="dl-nav-group-label">${msg('Recents', {id: 'conversationSidebar.recents'})}</p>
          ${!selecting && canSelect ? html`
            <button
              type="button"
              class="dl-text-action conversation-select-toggle"
              data-select-conversations
              ?disabled=${this.#busy}
              @click=${this.#enterSelectMode}
            >${msg('Select', {id: 'conversationSidebar.select'})}</button>
          ` : nothing}
        </div>
        <div class="conversation-search">
          <span class="conversation-search-icon" aria-hidden="true">${icon('search', {size: 'xs'})}</span>
          <input
            type="search"
            class="dl-input conversation-search-input"
            aria-label=${msg('Search conversations', {id: 'conversationSidebar.searchAria'})}
            placeholder=${msg('Search chats…', {id: 'conversationSidebar.searchPlaceholder'})}
            .value=${this.searchQuery}
            @input=${(event: Event) => {
              this.searchQuery = (event.currentTarget as HTMLInputElement).value;
            }}
            @keydown=${(event: KeyboardEvent) => {
              if (isImeKey(event)) return;
              if (event.key === 'Escape' && this.searchQuery !== '') {
                event.preventDefault();
                event.stopPropagation();
                this.searchQuery = '';
              }
            }}
          >
          ${this.searchQuery !== '' ? html`
            <button
              type="button"
              class="dl-icon-button conversation-search-clear"
              data-clear-conversation-search
              aria-label=${msg('Clear search', {id: 'conversationSidebar.clearSearch'})}
              @click=${this.#clearSearch}
            >${icon('close', {size: 'xs'})}</button>
          ` : nothing}
        </div>
        ${attentionGoalCount > 0 && !selecting ? html`
          <div class="dl-tabs conversation-goals-tabs" role="tablist"
               aria-label=${msg('Filter conversations by goal status', {id: 'conversationSidebar.goalsFilterAria'})}
               @keydown=${this.#goalsTabsKeydown}>
            <button
              type="button"
              class="dl-tab"
              role="tab"
              data-goals-filter="all"
              aria-selected=${activeGoalsOnly ? 'false' : 'true'}
              tabindex=${activeGoalsOnly ? '-1' : '0'}
              @click=${() => { this.goalsOnly = false; }}
            >${msg('All', {id: 'conversationSidebar.filterAll'})}</button>
            <button
              type="button"
              class="dl-tab"
              role="tab"
              data-goals-filter="goals"
              aria-selected=${activeGoalsOnly ? 'true' : 'false'}
              tabindex=${activeGoalsOnly ? '0' : '-1'}
              @click=${() => { this.goalsOnly = true; }}
            >${msg(str`Goals (${attentionGoalCount})`, {id: 'conversationSidebar.filterGoals'})}</button>
          </div>
        ` : nothing}
        ${selecting ? html`
          <div class="dl-bulk-bar conversation-bulk-bar">
            <button
              type="button"
              class="dl-text-action"
              data-select-all-conversations
              ?disabled=${this.#busy || conversations.length === 0}
              @click=${this.#toggleSelectAll}
            >${allSelected
              ? msg('Deselect all', {id: 'conversationSidebar.deselectAll'})
              : msg('Select all', {id: 'conversationSidebar.selectAll'})}</button>
            <span class="dl-bulk-count" data-selected-conversation-count>
              ${msg(str`${selectedCount} selected`, {id: 'conversationSidebar.nSelected'})}
            </span>
            <button
              type="button"
              class="dl-btn dl-btn-danger-text"
              data-delete-selected-conversations
              ?disabled=${this.#busy || selectedCount === 0}
              @click=${() => { void this.#requestBulkDelete(); }}
            >${msg('Delete', {id: 'conversationSidebar.delete'})}</button>
            <button
              type="button"
              class="dl-text-action"
              data-cancel-select-conversations
              ?disabled=${this.#busy}
              @click=${this.#exitSelectMode}
            >${msg('Cancel', {id: 'conversationSidebar.cancel'})}</button>
          </div>
        ` : nothing}
        <dl-conversation-list
          .handles=${this.handles}
          .busy=${this.#busy}
          .selectMode=${selecting}
          .selectedIds=${selectedIds}
          .filterQuery=${this.searchQuery}
          .goalsOnly=${activeGoalsOnly}
          @dl-conversation-select=${this.#selectConversation}
          @dl-conversation-delete=${this.#deleteConversation}
          @dl-conversation-rename=${this.#renameConversation}
          @dl-conversation-retry=${this.#retryConversation}
          @dl-conversation-toggle-select=${this.#toggleSelectConversation}
        ></dl-conversation-list>
        <button id="settings-btn" class="dl-nav-item" type="button"
                aria-label=${msg('Settings', {id: 'conversationSidebar.settings'})}
                aria-controls="settings-dialog"
                @click=${this.#requestSettings}>
          <span class="dl-nav-item-icon">${icon('settings', {size: 'sm'})}</span>
          <span class="dl-nav-item-text">
            <span class="dl-nav-item-label">${msg('Settings', {id: 'conversationSidebar.settingsLabel'})}</span>
          </span>
        </button>
      </nav>
      <div
        id="conversation-sidebar-backdrop"
        ?hidden=${!modal}
        @click=${() => { void this.close(true); }}
      ></div>
      ${this.#conversationDialogs()}
    `;
  }

  #verticalSlot(slot: 'nav' | 'dialogs'): TemplateResult | typeof nothing {
    void slot;
    return nothing;
  }

  #conversationDialogs(): TemplateResult {
    return html`
      <dl-notices-dialog
        .handles=${this.handles}
        @dl-conversation-select=${this.#selectConversation}
        @dl-schedule-intent=${this.#scheduleIntent}
      ></dl-notices-dialog>
      <dl-schedule-dialogs
        .handles=${this.handles}
        @dl-conversation-select=${this.#selectConversation}
      ></dl-schedule-dialogs>
      ${this.#verticalSlot('dialogs')}
      <dialog id="delete-conversation-dialog" class="confirm-dialog"
              aria-labelledby="delete-conversation-title"
              aria-describedby="delete-conversation-message">
        <form method="dialog">
          <h2 id="delete-conversation-title">${msg('Delete conversation', {id: 'conversationSidebar.deleteConversationTitle'})}</h2>
          <p id="delete-conversation-message">
            ${msg('This conversation and its history will be permanently deleted.', {
              id: 'conversationSidebar.deleteConversationBody',
            })}
          </p>
          <p id="delete-conversation-draft-warning" hidden>
            ${msg('Your unsent draft and attachments will also be discarded.', {
              id: 'conversationSidebar.deleteConversationDraftWarning',
            })}
          </p>
          <div class="dl-dialog-actions">
            <button type="submit" value="cancel">${msg('Cancel', {id: 'conversationSidebar.cancel'})}</button>
            <button type="submit" value="delete" class="dl-dialog-danger">${msg('Delete', {id: 'conversationSidebar.delete'})}</button>
          </div>
        </form>
      </dialog>
      <dialog id="delete-selected-conversations-dialog" class="confirm-dialog"
              aria-labelledby="delete-selected-conversations-title"
              aria-describedby=${this.bulkDeleteConfirm?.discardsDraft
                ? 'delete-selected-conversations-message delete-selected-conversations-draft-warning'
                : 'delete-selected-conversations-message'}>
        <form method="dialog">
          <h2 id="delete-selected-conversations-title">
            ${(this.bulkDeleteConfirm?.count ?? 0) === 1
              ? msg('Delete 1 conversation?', {id: 'conversationSidebar.deleteSelectedOneTitle'})
              : msg(str`Delete ${this.bulkDeleteConfirm?.count ?? 0} conversations?`, {
                id: 'conversationSidebar.deleteSelectedTitle',
              })}
          </h2>
          <p id="delete-selected-conversations-message">
            ${(this.bulkDeleteConfirm?.count ?? 0) === 1
              ? msg('This conversation and its history will be permanently deleted.', {
                id: 'conversationSidebar.deleteConversationBody',
              })
              : msg(str`These ${this.bulkDeleteConfirm?.count ?? 0} conversations and their history will be permanently deleted.`, {
                id: 'conversationSidebar.deleteSelectedBody',
              })}
          </p>
          <p id="delete-selected-conversations-draft-warning" ?hidden=${!this.bulkDeleteConfirm?.discardsDraft}>
            ${msg('Your unsent draft and attachments will also be discarded.', {
              id: 'conversationSidebar.deleteConversationDraftWarning',
            })}
          </p>
          <div class="dl-dialog-actions">
            <button type="submit" value="cancel">${msg('Cancel', {id: 'conversationSidebar.cancel'})}</button>
            <button type="submit" value="delete" class="dl-dialog-danger">${msg('Delete', {id: 'conversationSidebar.delete'})}</button>
          </div>
        </form>
      </dialog>
      <dialog id="delete-all-conversations-dialog" class="confirm-dialog"
              aria-labelledby="delete-all-conversations-title">
        <form method="dialog">
          <h2 id="delete-all-conversations-title">${msg('Delete all conversations?', {id: 'conversationSidebar.deleteAllTitle'})}</h2>
          <p id="delete-all-conversations-draft-warning" hidden>
            ${msg('Draft and attachments will also be deleted.', {
              id: 'conversationSidebar.deleteAllDraftWarning',
            })}
          </p>
          <label class="dl-dialog-checkbox">
            <input type="checkbox" id="delete-all-also-clear-memory">
            ${msg('Also clear profile memories', {id: 'conversationSidebar.alsoClearMemories'})}
          </label>
          <div class="dl-dialog-actions">
            <button type="submit" value="cancel">${msg('Cancel', {id: 'conversationSidebar.cancelDeleteAll'})}</button>
            <button type="submit" value="delete-all" class="dl-dialog-danger">${msg('Delete all', {id: 'conversationSidebar.deleteAll'})}</button>
          </div>
        </form>
      </dialog>
      <dialog id="discard-draft-dialog" class="confirm-dialog"
              aria-labelledby="discard-draft-title">
        <form method="dialog">
          <h2 id="discard-draft-title">${msg('Discard draft?', {id: 'conversationSidebar.discardDraftTitle'})}</h2>
          <p>${msg('Your unsent message and attachments will not move to another conversation.', {
            id: 'conversationSidebar.discardDraftBody',
          })}</p>
          <div class="dl-dialog-actions">
            <button type="submit" value="cancel">${msg('Keep editing', {id: 'conversationSidebar.keepEditing'})}</button>
            <button type="submit" value="discard">${msg('Discard and continue', {id: 'conversationSidebar.discardAndContinue'})}</button>
          </div>
        </form>
      </dialog>
    `;
  }
}

customElements.define('dl-conversation-sidebar', DlConversationSidebar);

declare global {
  interface HTMLElementTagNameMap {
    'dl-conversation-sidebar': DlConversationSidebar;
  }

  interface HTMLElementEventMap {
    'dl-conversation-sidebar-opening': CustomEvent<void>;
    'dl-conversation-sidebar-state-change': CustomEvent<ConversationSidebarStateDetail>;
    /** The reader chose where to be and the drawer is put away: the Chat's box is theirs to type in. */
    'dl-conversation-chosen': CustomEvent<void>;
  }
}
