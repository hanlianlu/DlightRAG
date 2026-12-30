// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {msg, str} from '@lit/localize';
import {html, nothing, type TemplateResult} from 'lit';
import {getWebBootstrap, type WebBootstrap} from '../api/bootstrap.ts';
import type {AnswerArtifact} from '../api/conversations.ts';
import type {MemoryOperationEvent} from '../api/memory.ts';
import {onSignedOut} from '../api/wire.ts';
import {getWorkspacesPage} from '../api/workspaces.ts';
import {icon} from '../design-system/index.ts';
import {getLocale} from '../i18n/locale.ts';
import {focusedElement} from '../lib/dom.ts';
import {authRefusal} from '../lib/errors.ts';
import {LatestRequest} from '../lib/latest-request.ts';
import {LightElement, StoreController} from '../lib/lit-host.ts';
import {localizedText} from '../lib/localized-text.ts';
import '../styles/layout.css';
import type {AttachmentPolicy} from '../lib/attachment-policy.ts';
import {type AppHandles, productionHandles } from '../stores/app-handles.ts';
import type {RunActivityStore} from '../stores/run-activity-store.ts';
import type {
  ArtifactCanvasStateDetail,
  DlArtifactCanvas,
} from './artifact-canvas.ts';
import './artifact-canvas.ts';
import type {ConversationIntentDetail} from './conversation-list.ts';
import type {
  ConversationSidebarStateDetail,
  DlConversationSidebar,
} from './conversation-sidebar.ts';
import './conversation-sidebar.ts';
import type {AnswerSourceOpenDetail} from './answer-presentation.ts';
import type {ComposerWorkspaceDropDetail} from './chat-composer.ts';
import type {
  ChatContentChangeDetail,
  ChatIndependence,
  ChatIndependenceChangeDetail,
  ChatRunActivityDetail,
  ChatRunningChangeDetail,
  DlChatFeature,
} from './chat-feature.ts';
import './chat-feature.ts';
import type {ChatRunActionDetail, ChatViewActionDetail} from './chat-message-list.ts';
import {forgetStoredDraft} from './chat-composer.ts';
import {ConversationRouteController} from './conversation-route-controller.ts';
import type {DlImageLightbox, ImageLightboxStateDetail, ImageOpenDetail} from './image-lightbox.ts';
import './image-lightbox.ts';
import type {DlInspector, InspectorKind, InspectorStateDetail} from './inspector.ts';
import type {AgentspaceRunOpenDetail} from './inspector-agentspace.ts';
import type {LiveControlReleasedDetail} from './inspector-live.ts';
import type {HumanWaitHandBackDetail} from './human-wait-card.ts';
import './inspector.ts';
import {type ModalStateDetail, topOpenDialog} from './modal.ts';
import type {ScheduleIntentDetail} from './schedule-section.ts';
import type {DlSettingsDialog} from './settings.ts';
import type {SettingsRequestDetail} from './settings-summary.ts';
import './settings.ts';
import type {
  ContinuationResult,
  DlContinuationDialog,
} from './run-dialogs.ts';
import {IDLE_SHELL_SPLIT_STATE, syncPanelSplitState} from './split-panel.ts';
import './run-dialogs.ts';
import './notifications.ts';
import './run-notifications.ts';
import './theme.ts';
import {
  type DlToastRegion,
  shellToastRegionOf,
  type ToastRequestDetail,
  type ToastTone,
  toastRegionOf,
} from './toast.ts';
import './toast.ts';
import './workspace-scope.ts';

const EMPTY_BOOTSTRAP: WebBootstrap = {
  contractVersion: 7,
  workspaces: [],
  primaryWorkspace: '',
  activeWorkspaces: [],
  workspacesNextCursor: null,
  knownWorkspaces: null,
  defaultWorkspace: '',
  answerAttachments: {
    countLimit: 0,
    imageMaxBytes: 0,
    documentMaxBytes: 0,
    extensions: [],
    imageCapability: 'unknown',
    imageLimit: 0,
    accept: '',
  },
  activeHtmlPreviewEnabled: true,
  agentEffort: {levels: [], default: null},
  answerFeedbackEnabled: false,
  canManageModels: false,
  canManageRuntimePolicies: false,
  pushEnabled: false,
  pushVapidPublicKey: null,
  observability: null,
};

const PRODUCT_NAME = 'DlightRAG';

/** The classes the Shell keeps on <body> for the stylesheets, each on while the panel it names is open.
 *  They are written together and cleared together, and every one is read by a stylesheet: the splits are
 *  told what they need directly (`syncPanelSplitState`), so nothing reads these back. */
const SHELL_BODY_CLASSES = [
  'conversation-sidebar-open',
  'conversation-drawer-open',
  'files-panel-open',
  'sources-panel-open',
  'traces-panel-open',
  'artifact-canvas-open',
] as const;

/** Authenticated bootstrap, top-level capabilities, and Feature composition only. */
export class DlApp extends LightElement {
  static properties = {
    handles: {attribute: false},
    bootState: {state: true},
    signedOut: {state: true},
    hasMessages: {state: true},
    independence: {state: true},
    conversationExpanded: {state: true},
    conversationCompact: {state: true},
    inspectorOpen: {state: true},
    inspectorKind: {state: true},
    inspectorCompact: {state: true},
    canvasOpen: {state: true},
    canvasModal: {state: true},
    canvasOverlay: {state: true},
    canvasWide: {state: true},
    chatRunning: {state: true},
    lightboxOpen: {state: true},
    nativeModalOpen: {state: true},
  };

  declare handles: AppHandles;
  declare bootState: 'loading' | 'ready' | 'error';
  /** The server no longer accepts this page's sign-in; nothing else renders. */
  declare signedOut: boolean;
  declare hasMessages: boolean;
  /** What the open conversation says of its independence from the owner's others, which the Chat states and
   *  this bar draws beside the Agentspace button. */
  declare independence: ChatIndependence;
  declare conversationExpanded: boolean;
  declare conversationCompact: boolean;
  declare inspectorOpen: boolean;
  declare inspectorKind: InspectorKind | null;
  declare inspectorCompact: boolean;
  declare canvasOpen: boolean;
  declare canvasModal: boolean;
  declare canvasOverlay: boolean;
  declare canvasWide: boolean;
  declare chatRunning: boolean;
  declare lightboxOpen: boolean;
  declare nativeModalOpen: boolean;

  #bootstrap: WebBootstrap = EMPTY_BOOTSTRAP;
  #policy: {from: WebBootstrap['answerAttachments']; policy: AttachmentPolicy} | null = null;
  readonly #nativeModalOwners = new Set<HTMLElement>();
  readonly #boot = new LatestRequest();
  #stopHearingSignOut: (() => void) | null = null;
  /** What the page was called before the Shell named it for the conversation it shows. */
  #titleBefore: string | null = null;
  /** Which conversation is open and what the Chat is told of it. The Shell supplies what the controller
   *  cannot reach itself: the Features it asks the reader through, and the panels that go with a conversation. */
  readonly #routes = new ConversationRouteController(this, {
    handles: () => this.handles,
    chat: () => this.querySelector<DlChatFeature>('dl-chat-feature'),
    ui: {
      confirmDiscardDraft: async (next) => await this.#conversationSidebar()?.confirmDiscardDraft(next) ?? false,
      waitForAcceptedQuestion: () => {
        this.#toast('error')?.show({
          message: msg('Wait for the current question to be accepted.', {
            id: 'conversationSidebar.waitForAcceptedQuestion',
          }),
        });
      },
      conversationLeft: () => {
        this.#inspector()?.closeConversationContent();
        this.#canvas()?.close(false);
      },
      closeDrawer: async () => { await this.#conversationSidebar()?.close(false); },
      openNotice: (noticeId: string | null) => {
        void this.#conversationSidebar()?.openNotices(noticeId);
      },
    },
  });
  #pendingFork: string | null = null;
  readonly #ready: Promise<WebBootstrap>;
  #resolveReady!: (bootstrap: WebBootstrap) => void;
  #readyResolved = false;
  /** The Run activity store this shell follows and has started, and the way to stop following it. */
  #activityStore: RunActivityStore | null = null;
  #stopFollowingRunActivity: (() => void) | null = null;
  /** The conversation whose settled runs were last marked seen; a change of it is the reader's look. */
  #seenConversationId: string | null | undefined = undefined;

  constructor() {
    super();
    this.handles = productionHandles();
    this.bootState = 'loading';
    this.signedOut = false;
    this.hasMessages = false;
    this.independence = {kind: 'hidden'};
    this.conversationExpanded = false;
    this.conversationCompact = false;
    this.inspectorOpen = false;
    this.inspectorKind = null;
    this.inspectorCompact = false;
    this.canvasOpen = false;
    this.canvasModal = false;
    this.canvasOverlay = false;
    this.canvasWide = false;
    this.chatRunning = false;
    this.lightboxOpen = false;
    this.nativeModalOpen = false;
    this.#ready = new Promise((resolve) => { this.#resolveReady = resolve; });
    // The open conversation's title, the Chat's view, and the compact drawer opener's notice count
    // follow the conversation and notice stores.
    new StoreController(this, () => [this.handles.conversations, this.handles.notices]);
  }

  get ready(): Promise<WebBootstrap> {
    return this.#ready;
  }

  override connectedCallback(): void {
    super.connectedCallback();
    this.#titleBefore = document.title;
    this.#stopHearingSignOut ??= onSignedOut(() => {
      // What this reader sent, rated, and read goes with the sign-in; the unsent message is the composer's.
      this.handles.reset();
      forgetStoredDraft();
      this.#routes.stop();
      this.signedOut = true;
    });
    this.#followRunActivity();
    if (!this.#boot.busy && this.bootState !== 'ready') void this.#load();
  }

  override disconnectedCallback(): void {
    super.disconnectedCallback();
    this.#stopHearingSignOut?.();
    this.#stopHearingSignOut = null;
    this.#stopFollowingRunActivity?.();
    this.#stopFollowingRunActivity = null;
    this.#activityStore?.stop();
    this.#activityStore = null;
    this.#seenConversationId = null;
    this.handles.notices.setActiveConversation(null);
    this.#boot.cancel();
    this.#nativeModalOwners.clear();
    this.nativeModalOpen = false;
    document.body.classList.remove(...SHELL_BODY_CLASSES);
    syncPanelSplitState(IDLE_SHELL_SPLIT_STATE);
    if (this.#titleBefore !== null) document.title = this.#titleBefore;
    this.#titleBefore = null;
  }

  protected override updated(): void {
    const live = this.bootState === 'ready' && !this.signedOut;
    if (live) {
      this.#followRunActivity();
      this.#startRunActivity();
      this.#routes.start();
    } else {
      this.#activityStore?.stop();
    }
    this.#syncSeenConversation();
    this.#syncTitle();
  }

  /** Follow the bag's Run activity: a Run that settles in the conversation the reader has open is
   *  read, so it gets no unread marker. A bag handed in after construction is followed instead. */
  #followRunActivity(): void {
    const store = this.handles.runActivity;
    if (store === this.#activityStore) return;
    this.#stopFollowingRunActivity?.();
    this.#activityStore?.stop();
    this.#activityStore = store;
    this.#stopFollowingRunActivity = store.subscribe(() => {
      const active = this.handles.conversations.activeConversationId;
      if (active !== null) store.markConversationSeen(active);
    });
  }

  /** Start the store once, and only for the bag currently followed. */
  #startRunActivity(): void {
    if (this.#activityStore === null) return;
    if (this.#activityStore !== this.handles.runActivity) return;
    this.#activityStore.start();
  }

  /** Opening a conversation is reading its settled answers and notices: take their unread markers away. */
  #syncSeenConversation(): void {
    const conversations = this.handles.conversations;
    const active = this.signedOut ? null : conversations.activeConversationId;
    if (active !== this.#seenConversationId) {
      this.#seenConversationId = active;
      if (active !== null) this.handles.runActivity.markConversationSeen(active);
    }
    // Only mark conversation Notices read once the conversation actually rendered, so a failed or
    // unavailable load never resolves `ends_when_read` Notices the reader never saw.
    const viewed = !this.signedOut && conversations.viewState === 'ready' ? active : null;
    this.handles.notices.setActiveConversation(viewed);
  }

  async #load(): Promise<void> {
    const signal = this.#boot.start();
    this.bootState = 'loading';
    try {
      const bootstrap = await getWebBootstrap(signal);
      if (!this.#boot.isCurrent(signal)) return;
      this.#bootstrap = bootstrap;
      this.handles.workspaces.init(
        bootstrap.workspaces,
        bootstrap.activeWorkspaces,
        bootstrap.primaryWorkspace,
        (cursor, signal) => getWorkspacesPage(cursor, signal),
        bootstrap.workspacesNextCursor ?? null,
        bootstrap.knownWorkspaces ?? null,
        bootstrap.defaultWorkspace,
      );
      this.bootState = 'ready';
      void this.handles.notices.configurePush(
        bootstrap.pushEnabled,
        bootstrap.pushVapidPublicKey,
        getLocale(),
      );
      await this.updateComplete;
      const callbackReturn = new URL(window.location.href);
      if (callbackReturn.searchParams.get('settings') === 'connections') {
        const settings = this.querySelector<DlSettingsDialog>('dl-settings-dialog');
        if (settings) await settings.open(null, 'connections');
        callbackReturn.searchParams.delete('settings');
        callbackReturn.searchParams.delete('authorization');
        window.history.replaceState(null, '', callbackReturn);
      }
      if (!this.#readyResolved) {
        this.#readyResolved = true;
        this.#resolveReady(bootstrap);
      }
    } catch {
      if (!this.#boot.isCurrent(signal)) return;
      this.bootState = 'error';
    } finally {
      this.#boot.finish(signal);
    }
  }

  /** The open conversation's title, if it has one: what the reader would call the page. */
  #conversationTitle(): string | null {
    const {conversations} = this.handles;
    const id = conversations.activeConversationId;
    if (id === null) return null;
    const summary = conversations.conversations.find((candidate) => candidate.conversationId === id);
    return summary?.title?.trim() || null;
  }

  /** Name the page for the conversation it shows, as the browser's tab and history should read it. */
  #syncTitle(): void {
    const title = this.signedOut ? null : this.#conversationTitle();
    document.title = title === null ? PRODUCT_NAME : `${title} · ${PRODUCT_NAME}`;
  }

  protected override render(): TemplateResult {
    if (this.signedOut) return this.#signedOutStatus();
    const bootstrap = this.#bootstrap;
    const attachments = bootstrap.answerAttachments;
    const ready = this.bootState === 'ready';
    const conversationModal = this.conversationExpanded && this.conversationCompact;
    const inspectorModal = this.inspectorOpen && this.inspectorCompact;
    const panelInteractionLocked = inspectorModal || this.canvasModal;
    const blockingShellModal = conversationModal || this.nativeModalOpen;
    const shellModal = blockingShellModal || panelInteractionLocked;
    return html`
      <div class="app${this.hasMessages ? ' has-messages' : ''}" id="app"
        @dl-artifact-open=${this.#openArtifact}
        @dl-answer-source-open=${this.#openAnswerSource}
        @dl-image-open=${this.#openImage}
        @dl-chat-view-action=${this.#chatViewAction}
        @dl-chat-memory-operation=${this.#memoryOperation}
        @dl-profile-memory-change=${this.#profileMemoryChanged}
        @dl-chat-running-change=${this.#runningChanged}
        @dl-settings-request=${this.#settingsRequested}
        @dl-toast-request=${this.#toastRequested}
        @dl-answer-feedback-off=${this.#answerFeedbackOff}
        @dl-modal-state-change=${this.#modalStateChanged}
        @dl-conversation-sidebar-opening=${this.#conversationSidebarOpening}
        @dl-conversation-sidebar-state-change=${this.#conversationSidebarStateChanged}
        @dl-conversation-select=${this.#conversationSelected}
        @dl-schedule-intent=${this.#scheduleIntent}
        @dl-conversation-chosen=${this.#focusComposer}
        @dl-toast-focus-lost=${this.#focusComposer}
        @dl-inspector-opening=${this.#inspectorOpening}
        @dl-inspector-state-change=${this.#inspectorStateChanged}
        @dl-inspector-close-request=${this.#inspectorCloseRequested}
        @dl-artifact-canvas-state-change=${this.#canvasStateChanged}
        @dl-composer-workspace-drop=${this.#workspaceDrop}
        @dl-agentspace-open-run=${this.#openAgentspaceRun}
        @dl-human-wait-hand-back=${this.#humanWaitHandBack}
        @dl-live-control-released=${this.#liveControlReleased}
        aria-busy=${ready ? 'false' : 'true'}
        ?inert=${!ready || this.lightboxOpen}
      >
        <dl-split-layout class="panel-split" id="conversation-split" primary="start"
                         orientation="horizontal" size="0" min="240"
                         label=${msg('Resize conversations', {id: 'app.resizeConversations'})}>
          <dl-conversation-sidebar id="conversation-sidebar" slot="start"
            .handles=${this.handles} .enabled=${ready} .routes=${this.#routes}
            .shellInert=${this.canvasModal}></dl-conversation-sidebar>
          <dl-split-layout class="panel-split" id="panel-split" slot="end" primary="end"
                           orientation="horizontal" size="0" min="320"
                           label=${msg('Resize side panel', {id: 'app.resizeInspector'})}>
          <dl-split-layout class="panel-split" id="artifact-canvas-split" slot="start"
                           primary="end" orientation="horizontal" size="0" min="320"
                           label=${msg('Resize file preview', {id: 'app.resizeArtifactCanvas'})}>
            <div class="primary-shell" slot="start">
              <div class="app-shell">
                <h1 class="dl-sr-only">${this.#conversationTitle() ?? PRODUCT_NAME}</h1>
                <header class="topbar" ?inert=${inspectorModal || this.canvasModal}>
                  <button
                    id="conversation-sidebar-open"
                    class="dl-icon-button"
                    type="button"
                    aria-label=${this.handles.notices.waitingCount > 0
                      ? msg(str`Open conversations, ${this.handles.notices.waitingCount} notices waiting`, {
                        id: 'conversationSidebar.openConversationsWithNotices',
                      })
                      : msg('Open conversations', {id: 'conversationSidebar.openConversations'})}
                    aria-controls="chat-sidebar"
                    aria-expanded=${this.conversationExpanded ? 'true' : 'false'}
                    aria-hidden=${conversationModal ? 'true' : nothing}
                    ?inert=${shellModal}
                    @click=${(event: MouseEvent) => {
                      void this.#conversationSidebar()?.open(event.currentTarget as HTMLElement);
                    }}
                  >
                    ${icon('panel-expand', {size: 'md'})}
                    ${this.handles.notices.waitingCount > 0
                      ? html`<span class="dl-nav-item-status dl-nav-item-status--count" data-count
                          data-tone=${this.handles.notices.hasAlert ? 'alert' : nothing}
                          aria-hidden="true">${this.handles.notices.waitingCount}</span>`
                      : nothing}
                  </button>
                  <span class="topbar-scope-label" ?inert=${shellModal}>${msg('Search in:', {id: 'app.searchIn'})}</span>
                  <dl-workspace-scope class="workspace-selector" id="workspace-selector"
                    .handles=${this.handles} ?inert=${shellModal}></dl-workspace-scope>
                  <div class="topbar-spacer" ?inert=${shellModal}></div>
                  ${this.#independenceControl(shellModal)}
                  <button class="dl-btn dl-btn-quiet" id="agentspace-btn" type="button"
                          aria-label=${msg('Agentspace', {id: 'app.agentspace'})}
                          ?inert=${shellModal} @click=${this.#openAgentspace}>
                    ${icon('agentspace', {size: 'sm', className: 'files-button-icon'})}
                    <span class="files-button-label">${msg('Agentspace', {id: 'app.agentspace'})}</span>
                  </button>
                  <button class="dl-btn dl-btn-quiet" id="files-btn" type="button"
                          aria-label=${msg('Files', {id: 'app.files'})}
                          ?inert=${shellModal} @click=${this.#openFiles}>
                    ${icon('files', {size: 'sm', className: 'files-button-icon'})}
                    <span class="files-button-label">${msg('Files', {id: 'app.files'})}</span>
                  </button>
                  <dl-theme-control id="theme-control" ?inert=${shellModal}></dl-theme-control>
                </header>

                <dl-chat-feature .handles=${this.handles} .view=${this.#routes.view}
                  .attachmentPolicy=${this.#attachmentPolicy()}
                  .attachmentAccept=${attachments.accept}
                  .agentEffortOffer=${bootstrap.agentEffort}
                  .answerFeedbackEnabled=${bootstrap.answerFeedbackEnabled}
                  .interactionLocked=${panelInteractionLocked}
                  ?inert=${blockingShellModal || this.canvasWide}
                  @dl-chat-content-change=${this.#chatContentChanged}
                  @dl-chat-independence-change=${this.#chatIndependenceChanged}
                  @dl-chat-background-click=${this.#chatBackgroundClick}
                  @dl-chat-run-action=${this.#chatRunAction}
                  @dl-run-activity=${this.#runActivity}
                  @dl-run-settled=${this.#runSettled}></dl-chat-feature>
              </div>
            </div>
            <dl-artifact-canvas id="artifact-canvas" class="panel" slot="end"
              aria-label=${msg('File preview', {id: 'app.artifactCanvasLabel'})} aria-hidden="true"
              .activePreviewEnabled=${bootstrap.activeHtmlPreviewEnabled}
            ></dl-artifact-canvas>
          </dl-split-layout>
          <dl-inspector id="inspector" slot="end"
            .handles=${this.handles} .shellInert=${this.canvasModal}
            .answerFeedbackEnabled=${bootstrap.answerFeedbackEnabled}></dl-inspector>
          </dl-split-layout>
        </dl-split-layout>

        <dl-toast-region class="toast"
          .shellInert=${shellModal || this.lightboxOpen}></dl-toast-region>
        <dl-toast-region class="toast" tone="error"
          .shellInert=${shellModal || this.lightboxOpen}></dl-toast-region>
        <dl-notification-offer class="notify-offer" id="notify-offer" role="group"
          aria-label=${msg('Answer notifications', {id: 'app.answerNotificationsLabel'})} .running=${this.chatRunning}
          ?inert=${shellModal}
          @dl-notifications-granted=${() => {
            void this.handles.notices.configurePush(
              bootstrap.pushEnabled,
              bootstrap.pushVapidPublicKey,
              getLocale(),
            );
          }}></dl-notification-offer>
        <dl-run-notifications .handles=${this.handles} ?enabled=${ready}></dl-run-notifications>
        <dl-settings-dialog
          .handles=${this.handles}
          .canManageModels=${bootstrap.canManageModels}
          .canManagePolicies=${bootstrap.canManageRuntimePolicies}
          .deleteAllConversations=${this.#requestDeleteAllConversations}
        ></dl-settings-dialog>
        ${this.#dialogs()}
      </div>
      <dl-image-lightbox id="image-lightbox"
        @dl-image-lightbox-state-change=${this.#lightboxStateChanged}></dl-image-lightbox>
      ${this.#bootstrapStatus()}
    `;
  }

  #conversationSidebar(): DlConversationSidebar | null {
    return this.querySelector<DlConversationSidebar>('dl-conversation-sidebar');
  }

  #chatViewAction(event: CustomEvent<ChatViewActionDetail>): void {
    this.#routes.chatViewAction(event.detail.action);
  }

  /** The reader chose where to be and the drawer is put away, or dismissed a notice that held focus and has
   *  nowhere to give it back: the Chat's box is theirs to type in. */
  #focusComposer(): void {
    this.querySelector<DlChatFeature>('dl-chat-feature')?.focusComposer();
  }

  #settingsRequested(event: CustomEvent<SettingsRequestDetail | undefined>): void {
    const settings = this.querySelector<DlSettingsDialog>('dl-settings-dialog');
    void settings?.open(focusedElement(), event.detail?.page);
  }

  #requestDeleteAllConversations = async (
    returnFocus?: HTMLElement | null,
  ): Promise<boolean> => {
    return await this.#conversationSidebar()?.deleteAll(returnFocus) ?? false;
  };

  /** The owner changed their Profile Memory in Settings: the notices under their answers read it again. */
  #profileMemoryChanged(): void {
    this.handles.memoryNotices.refresh();
  }

  #memoryOperation(event: CustomEvent<MemoryOperationEvent>): void {
    this.querySelector<DlSettingsDialog>('dl-settings-dialog')
      ?.handleMemoryOperation(event.detail);
  }

  #conversationSelected(event: CustomEvent<ConversationIntentDetail>): void {
    event.stopPropagation();
    void this.#conversationSidebar()?.selectConversation(event.detail.conversationId);
  }

  #scheduleIntent(event: CustomEvent<ScheduleIntentDetail>): void {
    event.stopPropagation();
    void this.#conversationSidebar()?.handleScheduleIntent(event.detail);
  }

  /** The region that shows a notice of this tone. While any modal dialog with its own toast regions
   *  holds the top layer, the shell's regions lie under its scrim, so a notice from anywhere shows
   *  in the topmost open dialog's own region. When no modal is open, only the shell's own regions
   *  are eligible so a closing dialog's carryover toast never bounces back into its unmounting DOM. */
  #toast(tone: ToastTone = 'receipt'): DlToastRegion | undefined {
    const dialog = topOpenDialog(this, (candidate) => toastRegionOf(candidate, tone) !== undefined);
    return dialog ? toastRegionOf(dialog, tone) : shellToastRegionOf(this, tone);
  }

  #toastRequested(event: CustomEvent<ToastRequestDetail>): void {
    this.#toast(event.detail.tone)?.show(event.detail);
  }

  /** A rating was refused because the operator has turned feedback off since this page loaded: the thumbs go
   *  everywhere, for as long as the page lives. */
  #answerFeedbackOff(): void {
    if (!this.#bootstrap.answerFeedbackEnabled) return;
    this.#bootstrap = {...this.#bootstrap, answerFeedbackEnabled: false};
    this.requestUpdate();
  }

  #runningChanged(event: CustomEvent<ChatRunningChangeDetail>): void {
    this.chatRunning = event.detail.active;
    // A submission started running: the activity store may be asleep, and this is its attention
    // signal. It reads once, and watches again only if it finds the Run under way.
    if (event.detail.active) this.handles.runActivity.wake();
  }

  #modalStateChanged(event: CustomEvent<ModalStateDetail>): void {
    const owner = event.target;
    if (!(owner instanceof HTMLElement)) return;
    if (event.detail.open) this.#nativeModalOwners.add(owner);
    else this.#nativeModalOwners.delete(owner);
    this.nativeModalOpen = this.#nativeModalOwners.size > 0;
  }

  #inspector(): DlInspector | null {
    return this.querySelector<DlInspector>('dl-inspector');
  }

  #canvas(): DlArtifactCanvas | null {
    return this.querySelector<DlArtifactCanvas>('dl-artifact-canvas');
  }

  #conversationSidebarOpening(event: Event): void {
    const inspector = this.#inspector();
    if (!inspector?.open) return;
    if (inspector.hasActiveFileMutation) {
      event.preventDefault();
      this.#toast('error')?.show({
        message: msg('Wait for the file change to finish before opening conversations.', {
          id: 'app.waitForFileChange',
        }),
      });
      return;
    }
    inspector.close();
    this.#canvas()?.close(false);
  }

  #inspectorOpening(): void {
    void this.#conversationSidebar()?.close(false);
  }

  /** A trace asked the Inspector to give the page back: below the wide shell the answer it points
   *  at is behind the dialog, and the reader asked for the answer. */
  #inspectorCloseRequested(): void {
    this.#inspector()?.close(false);
  }

  #conversationSidebarStateChanged(
    event: CustomEvent<ConversationSidebarStateDetail>,
  ): void {
    this.conversationExpanded = event.detail.expanded;
    this.conversationCompact = event.detail.compact;
    this.#syncShellState();
  }

  #inspectorStateChanged(event: CustomEvent<InspectorStateDetail>): void {
    this.inspectorOpen = event.detail.open;
    this.inspectorKind = event.detail.kind;
    this.inspectorCompact = event.detail.compact;
    this.#syncShellState();
  }

  #canvasStateChanged(event: CustomEvent<ArtifactCanvasStateDetail>): void {
    this.canvasOpen = event.detail.open;
    this.canvasModal = event.detail.modal;
    this.canvasOverlay = event.detail.overlay;
    this.canvasWide = event.detail.wide;
    this.#syncShellState();
  }

  #lightboxStateChanged(event: CustomEvent<ImageLightboxStateDetail>): void {
    this.lightboxOpen = event.detail.open;
  }

  #syncShellState(): void {
    const on: Record<(typeof SHELL_BODY_CLASSES)[number], boolean> = {
      'conversation-sidebar-open': this.conversationExpanded,
      'conversation-drawer-open': this.conversationExpanded && this.conversationCompact,
      'files-panel-open': this.inspectorKind === 'files',
      'sources-panel-open': this.inspectorKind === 'sources',
      'traces-panel-open': this.inspectorKind === 'traces',
      'artifact-canvas-open': this.canvasOpen,
    };
    for (const name of SHELL_BODY_CLASSES) document.body.classList.toggle(name, on[name]);
    syncPanelSplitState({
      conversationOpen: this.conversationExpanded,
      canvasOverlay: this.canvasOverlay,
      canvasWide: this.canvasWide,
      inspectorKind: this.inspectorKind,
    });
  }

  #chatBackgroundClick = (): void => {
    if (document.body.hasAttribute('data-resizing')) return;
    if (!this.inspectorOpen && !this.canvasOpen) return;
    // Child agents are watched beside the chat, so a click in the chat leaves them open. A compact shell
    // shows them as a modal drawer over the chat, where the click is on the scrim and closes them as it
    // closes Files and Sources.
    const monitoring = this.inspectorKind === 'traces' || this.inspectorKind === 'live';
    if (!monitoring || this.inspectorCompact) this.#inspector()?.close();
    this.#canvas()?.close(false);
  };

  #openAgentspace = (event: Event): void => {
    event.preventDefault();
    this.#canvas()?.close(false);
    const trigger = event.currentTarget instanceof HTMLElement ? event.currentTarget : null;
    void this.#inspector()?.openAgentspace(trigger);
  };

  #openFiles = (event: Event): void => {
    event.preventDefault();
    this.#canvas()?.close(false);
    const trigger = event.currentTarget instanceof HTMLElement ? event.currentTarget : null;
    void this.#inspector()?.openFiles(trigger);
  };

  #workspaceDrop(event: CustomEvent<ComposerWorkspaceDropDetail>): void {
    void this.#inspector()?.uploadFiles(event.detail.files, event.detail.folderName, focusedElement());
  }

  #openArtifact(event: CustomEvent<{artifact: AnswerArtifact; returnFocus: HTMLElement}>): void {
    const canvas = this.#canvas();
    if (canvas) void canvas.open(event.detail.artifact, event.detail.returnFocus);
  }

  #openAnswerSource(event: CustomEvent<AnswerSourceOpenDetail>): void {
    const canvas = this.#canvas();
    const sourceWasInCanvas = Boolean(canvas?.contains(event.detail.returnFocus));
    const canvasReturnFocus = canvas?.prepareForInspector() ?? null;
    void this.#inspector()?.openSources(
      event.detail.presentation,
      event.detail.referenceId,
      event.detail.chunkId,
      sourceWasInCanvas ? canvasReturnFocus : event.detail.returnFocus,
    );
  }

  #openImage(event: CustomEvent<ImageOpenDetail>): void {
    const lightbox = this.querySelector<DlImageLightbox>('dl-image-lightbox');
    void lightbox?.open(event.detail.src, event.detail.returnFocus, event.detail.gallery);
  }

  #chatContentChanged(event: CustomEvent<ChatContentChangeDetail>): void {
    this.hasMessages = event.detail.hasMessages;
  }

  #chatIndependenceChanged(event: CustomEvent<ChatIndependenceChangeDetail>): void {
    this.independence = event.detail.independence;
  }

  /** The conversation's independence from the owner's others, as the bar says it: a toggle while the
   *  conversation has no turn (read-only while the page's first message waits for Retry, showing what that
   *  message asked), a quiet mark where one began independent, nothing otherwise. The words are the same in
   *  each, and the name of the toggle does not change with its state. What each says beyond its name is a
   *  description the assistive technology reads, not only a tooltip. */
  #independenceControl(shellModal: boolean): TemplateResult | typeof nothing {
    const name = msg('Independent run', {id: 'app.independent'});
    const hint = msg('Reads and contacts none of my other conversations', {id: 'app.independentHint'});
    const independence = this.independence;
    if (independence.kind === 'choice') {
      const locked = msg('Fixed by the message waiting to be sent again; edit that message to change it', {
        id: 'app.independentLocked',
      });
      return html`
        <button class="dl-btn dl-btn-quiet" id="independent-btn" type="button"
                aria-label=${name} aria-pressed=${String(independence.chosen)}
                aria-describedby=${independence.locked ? 'independent-hint independent-locked' : 'independent-hint'}
                title=${independence.locked ? locked : hint}
                ?disabled=${independence.locked}
                ?inert=${shellModal} @click=${this.#toggleIndependent}>
          ${icon('independent', {size: 'sm', className: 'files-button-icon'})}
          <span class="files-button-label">${name}</span>
        </button>
        <span class="dl-sr-only" id="independent-hint">${hint}</span>
        ${independence.locked ? html`<span class="dl-sr-only" id="independent-locked">${locked}</span>` : nothing}`;
    }
    if (independence.kind === 'mark') {
      return html`
        <span class="dl-tag topbar-independent-mark" id="independent-mark" data-independent-mark
              role="img" aria-label=${name} aria-describedby="independent-mark-hint" title=${hint}>
          ${icon('independent', {size: 'sm', className: 'files-button-icon'})}
          <span class="files-button-label" aria-hidden="true">${name}</span>
        </span>
        <span class="dl-sr-only" id="independent-mark-hint">${hint}</span>`;
    }
    return nothing;
  }

  #toggleIndependent(): void {
    this.querySelector<DlChatFeature>('dl-chat-feature')?.toggleIndependent();
  }

  /** The policy the bootstrap states, built once for it: the Shell draws again for every change of the
   *  conversation store, and a policy made anew each time would draw the Chat and its composer again too. */
  #attachmentPolicy(): AttachmentPolicy {
    const attachments = this.#bootstrap.answerAttachments;
    if (this.#policy?.from !== attachments) {
      this.#policy = {
        from: attachments,
        policy: {
          countLimit: attachments.countLimit,
          imageMaxBytes: attachments.imageMaxBytes,
          documentMaxBytes: attachments.documentMaxBytes,
          extensions: new Set(attachments.extensions),
          imageCapability: attachments.imageCapability,
          imageLimit: attachments.imageLimit,
        },
      };
    }
    return this.#policy.policy;
  }

  /** A saved copy names its Run: open that Run in the traces dock, where what it changed is read. */
  #openAgentspaceRun = (event: CustomEvent<AgentspaceRunOpenDetail>): void => {
    const chat = this.querySelector<DlChatFeature>('dl-chat-feature');
    if (!chat) return;
    const runId = event.detail.runId;
    const trigger = focusedElement();
    this.#canvas()?.close(false);
    void this.#inspector()?.openTraces(
      this.handles.traces.sourceFor(runId, () => chat.tracesSource(runId)),
      trigger,
    );
  };

  #chatRunAction(event: CustomEvent<ChatRunActionDetail>): void {
    const chat = this.querySelector<DlChatFeature>('dl-chat-feature');
    if (!chat) return;
    if (event.detail.action === 'live') {
      // Watching a Run's browser is a monitor, not a lookup: the chat stays where it is.
      const trigger = focusedElement();
      this.#canvas()?.close(false);
      void this.#inspector()?.openLive(event.detail.runId, trigger);
      return;
    }
    if (event.detail.action === 'traces') {
      const runId = event.detail.runId;
      const trigger = focusedElement();
      this.#canvas()?.close(false);
      void this.#inspector()?.openTraces(
        this.handles.traces.sourceFor(runId, () => chat.tracesSource(runId)),
        trigger,
      );
      return;
    }
    this.#pendingFork = event.detail.runId;
    this.querySelector<DlContinuationDialog>('dl-continuation-dialog')?.open();
  }

  #runActivity(event: CustomEvent<ChatRunActivityDetail>): void {
    this.#inspector()?.applyTracesEvents(event.detail.runId, event.detail.events);
  }

  #runSettled(): void {
    this.#inspector()?.refreshAgentspace();
  }

  #humanWaitHandBack = (event: CustomEvent<HumanWaitHandBackDetail>): void => {
    const releasing = this.#inspector()?.releaseLiveControl(event.detail.runId) ?? null;
    if (releasing !== null) event.detail.waitUntil(releasing);
  };

  #liveControlReleased = (event: CustomEvent<LiveControlReleasedDetail>): void => {
    const chat = this.querySelector<DlChatFeature>('dl-chat-feature');
    if (chat) void chat.handleLiveControlReleased(event.detail.runId);
  };

  #continuationResult(event: CustomEvent<ContinuationResult>): void {
    const runId = this.#pendingFork;
    this.#pendingFork = null;
    if (!runId || !event.detail.query) return;
    const chat = this.querySelector<DlChatFeature>('dl-chat-feature');
    if (chat) void chat.forkRun(runId, event.detail.query);
  }

  #bootstrapStatus(): TemplateResult {
    if (this.bootState === 'ready') return html``;
    if (this.bootState === 'loading') {
      return html`<div class="bootstrap-status" role="status">
        ${msg('Loading DlightRAG…', {id: 'bootstrap.loading'})}
      </div>`;
    }
    return html`<div class="bootstrap-status bootstrap-status--error" role="alert">
      <span>${msg('DlightRAG could not load.', {id: 'bootstrap.error'})}</span>
      <button type="button" @click=${() => { void this.#load(); }}>
        ${msg('Retry', {id: 'bootstrap.retry'})}
      </button>
    </div>`;
  }

  /** The way back in once the server stops accepting this page's sign-in.

   * No Feature can do anything without it, so the shell stops rendering them:
   * a request that failed with the same 401 has nowhere left to report a
   * failure of its own. Signing in returns the reader to this page.
   */
  #signedOutStatus(): TemplateResult {
    const here = `${window.location.pathname}${window.location.search}${window.location.hash}`;
    return html`<div class="bootstrap-status" role="alert">
      <span>${localizedText(authRefusal(401))}</span>
      <a class="dl-btn" href=${`/web/login?next=${encodeURIComponent(here)}`}>
        ${msg('Sign in', {id: 'app.signIn'})}
      </a>
    </div>`;
  }

  #dialogs(): TemplateResult {
    return html`
      <dl-continuation-dialog
        @dl-continuation-result=${this.#continuationResult}></dl-continuation-dialog>
    `;
  }
}

customElements.define('dl-app', DlApp);

declare global {
  interface HTMLElementTagNameMap {
    'dl-app': DlApp;
  }
}
