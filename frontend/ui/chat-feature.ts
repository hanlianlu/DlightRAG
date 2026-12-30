// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {msg} from '@lit/localize';
import {html, type PropertyValues, type TemplateResult} from 'lit';
import {waitFor} from 'xstate';
import type {AgentEffort} from '../api/agent-effort.ts';
import type {AnswerDelivery} from '../api/answer-request.ts';
import {BrowserAnswerSubmissionAdapter} from '../api/answer-submission.ts';
import {
  type ConversationAttachmentReference,
  type ConversationTurn,
  createConversation,
  fetchConversationAttachmentBlob,
  forkAnswerRun,
  postConversationCommand,
} from '../api/conversations.ts';
import {submitHumanResponse} from '../api/human-wait.ts';
import type {MemoryOperationEvent} from '../api/memory.ts';
import {runActive} from '../api/run-activity.ts';
import {AnswerSubmissionError} from '../api/web-command-error.ts';
import {ApiError} from '../api/wire.ts';
import type {AgentEffortOffer} from '../lib/agent-effort.ts';
import {EMPTY_AGENT_EFFORT_OFFER} from '../lib/agent-effort.ts';
import type {AttachmentPolicy} from '../lib/attachment-policy.ts';
import {browserConnectivity} from '../lib/connectivity.ts';
import {raise} from '../lib/dom.ts';
import {goalWasWritten} from '../lib/goal-activity.ts';
import {findWebCommand, type CommandInvocation} from '../lib/web-commands.ts';
import {LatestRequest} from '../lib/latest-request.ts';
import {LightElement, StoreController} from '../lib/lit-host.ts';
import {catalogText, type LocalizedText, localizedText, serverText } from '../lib/localized-text.ts';
import {conversationRoute} from '../lib/router.ts';
import {
  type AnswerRunEvent,
  type FollowResult,
  RunController,
  statesSomething,
} from '../lib/run-controller.ts';
import {errorKindText} from '../lib/run-errors.ts';
import {applyAnswerEvent} from '../lib/turn-projection.ts';
import {
  type AnswerSubmissionActor,
  answerSubmissionSnapshot,
} from '../stores/answer-submission-machine.ts';
import {type AppHandles, productionHandles } from '../stores/app-handles.ts';
import type {AttachmentLease, PendingAttachment} from '../stores/attachment-store.ts';
import type {RunActivityStore} from '../stores/run-activity-store.ts';
import {safeSameOriginHref} from '../lib/urls.ts';
import {runTracesSource, type TracesSource} from '../stores/traces-source.ts';
import type {
  ComposerSubmitDetail,
  DlChatComposer,
} from './chat-composer.ts';
import './chat-composer.ts';
import './goal-bar.ts';
import type {DlGoalBar} from './goal-bar.ts';
import './human-wait-card.ts';
import type {HumanWaitResolvedDetail} from './human-wait-card.ts';
import './queue-strip.ts';
import type {DlQueueStrip} from './queue-strip.ts';
import {
  ANSWER_RECONNECT_COPY,
  answerReconnectState,
  type ChatReconnectDetail,
  type ChatRetryTurnDetail,
  type ChatView,
  MAX_STEERING_MESSAGES,
  storedTurnView,
} from './chat-message-list.ts';
import './chat-message-list.ts';
import {
  type ChatCommandView,
  type ChatMessageView,
  chatCommandView,
  chatMessageView,
  type ChatTurnView,
  isTerminalTurnState,
} from '../lib/chat-views.ts';
import {webRouter} from './router.ts';
import {requestToast} from './toast-request.ts';

/** Why a command failed: kind copy, the server's reason, or the fallback, kept as
 *  the source a view can hold so a language change redraws it. */
function commandError(error: unknown, fallback: LocalizedText): LocalizedText {
  if (!(error instanceof AnswerSubmissionError)) return fallback;
  return errorKindText(error.errorKind)
    ?? (error.message ? serverText(error.message) : fallback);
}

/** The words one submission carried, from the actor's own intent. */
function queryOf(actor: AnswerSubmissionActor): string {
  return actor.getSnapshot().context.intent.query;
}

function submissionError(error: AnswerSubmissionError | null): LocalizedText {
  return commandError(
    error,
    catalogText('The answer could not be submitted.', 'chatFeature.submissionFailed'),
  );
}

/** The submission states that wait on the reader: the banner offers Retry, Edit, and Discard. */
const SUBMISSION_BANNER_STATUSES: readonly string[] = ['editable', 'retryable', 'conflict'];

/** A message the feature took: the submission to watch, and the turn that shows it meanwhile. */
interface AcceptedSubmission {
  actor: AnswerSubmissionActor;
  turnId: string;
  conversationId: string | null;
}

export interface ChatRunningChangeDetail {
  active: boolean;
}

export interface ChatContentChangeDetail {
  hasMessages: boolean;
}

/** What the open conversation lets the reader decide about its independence from the owner's other
 *  conversations, and what it says: a conversation with no turn yet is theirs to begin independent (`choice`),
 *  one that began independent says so and cannot change (`mark`), and any other says nothing (`hidden`).
 *  A choice is `locked` while the page holds a first message that was not taken and waits for Retry, Edit or
 *  Discard: what Retry sends is what that message asked, so the choice shows it and cannot move until Edit
 *  gives it back or Discard drops it. */
export type ChatIndependence =
  | {kind: 'hidden'}
  | {kind: 'choice'; chosen: boolean; locked: boolean}
  | {kind: 'mark'};

export interface ChatIndependenceChangeDetail {
  independence: ChatIndependence;
}

export interface ChatRunActivityDetail {
  runId: string;
  /** The Run's own events, as the batch they arrived in: an open dock reads its pages for these. */
  events: readonly AnswerRunEvent[];
}

export interface ChatRunSettledDetail {
  runId: string;
}

/** A turn as history states it again. While neither has it finished, what its Run has shown on this page,
 *  and the position it was read to, stay: history holds only the turn's identity and metadata.
 *  Authoritative history clears any expired/remote-resolved humanWait (when absent/null), while locally
 *  resolved `waitId`s are suppressed so an in-flight stale history read cannot resurrect an answered card. */
function restatedTurn(
  stored: ChatTurnView,
  shown: ChatTurnView | undefined,
  resolvedWaitIds: ReadonlySet<string>,
): ChatTurnView {
  const authoritativeWait = stored.humanWait && resolvedWaitIds.has(stored.humanWait.waitId)
    ? null
    : (stored.humanWait ?? null);
  const cleanStored = authoritativeWait === (stored.humanWait ?? null)
    ? stored
    : {...stored, humanWait: authoritativeWait};
  if (!shown || isTerminalTurnState(shown.state) || isTerminalTurnState(cleanStored.state)) {
    return cleanStored;
  }
  const {
    lastEventSequence, state, streamText, processEntries, presentation, usage, error, activity,
    cancelRequested, steeringMessages, toolRows,
  } = shown;
  return {
    ...cleanStored,
    lastEventSequence, state, streamText, processEntries, presentation, usage, error, activity,
    cancelRequested, steeringMessages, toolRows,
    humanWait: authoritativeWait,
  };
}

/** The turn as the reader sees it the moment they send it, before the server has accepted anything. */
function optimisticTurn(
  submissionId: string,
  query: string,
  attachments: readonly PendingAttachment[],
): ChatTurnView {
  return {
    id: `local-${submissionId}`,
    userText: query,
    userAttachments: attachments.map((item, index) => ({
      attachmentId: item.id,
      ordinal: index + 1,
      kind: item.kind,
      filename: item.file.name,
      mimeType: item.file.type,
      byteSize: item.file.size,
      url: item.objectUrl,
      thumbnailUrl: item.objectUrl,
      label: item.file.name,
    })),
    runId: '',
    lastEventSequence: 0,
    state: 'pending',
    streamText: '',
    processEntries: [],
    presentation: null,
    usage: {},
    error: null,
    activity: null,
    cancelRequested: false,
    steeringMessages: [],
    toolRows: [],
    answerSequence: null,
    feedback: null,
  };
}

/** Which conversation a view shows, so that what the reader decided for one is not carried to another. */
function conversationKey(view: ChatView): string {
  return view.kind === 'ready' ? `ready:${view.conversationId}` : view.kind;
}

/** Chat composition root: owns submission, following, replay, and run intent. */
export class DlChatFeature extends LightElement {
  static properties = {
    handles: {attribute: false},
    view: {attribute: false},
    attachmentPolicy: {attribute: false},
    attachmentAccept: {type: String},
    agentEffortOffer: {attribute: false},
    answerFeedbackEnabled: {attribute: false},
    interactionLocked: {attribute: false},
    turns: {state: true},
    commands: {state: true},
    messages: {state: true},
    runRevision: {state: true},
    independentChoice: {state: true},
  };

  declare handles: AppHandles;
  declare view: ChatView;
  declare attachmentPolicy: AttachmentPolicy | null;
  declare attachmentAccept: string;
  declare agentEffortOffer: AgentEffortOffer;
  /** Whether the reader is offered the thumbs under a settled answer. */
  declare answerFeedbackEnabled: boolean;
  declare interactionLocked: boolean;
  declare turns: readonly ChatTurnView[];
  /** The server-executed commands of the conversation on show, which the message list interleaves
   *  with the turns by sequence. */
  declare commands: readonly ChatCommandView[];
  /** The messages between the owner's conversations that this conversation's record holds, which
   *  the message list interleaves with the turns and the commands. */
  declare messages: readonly ChatMessageView[];
  declare runRevision: number;
  /** The reader's choice to begin the conversation on show independent of the owner's others. It is the
   *  first turn's to carry: it is asked of a conversation with no turn, and forgotten with that conversation. */
  declare independentChoice: boolean;

  readonly #runController: RunController;
  readonly #submissionAdapter = new BrowserAnswerSubmissionAdapter();
  #submissionActor: AnswerSubmissionActor | null = null;
  #followedSubmissionActor: AnswerSubmissionActor | null = null;
  #stopSubmissionActor: {unsubscribe(): void} | null = null;
  #submissionTurnId: string | null = null;
  readonly #continuation = new LatestRequest();
  #pendingResume: {conversationId: string; stored: ConversationTurn} | null = null;
  /** Turns on show that history has since stated as ended, held until `updated()` announces each end. */
  readonly #settledByHistory: {shown: ChatTurnView; stored: ChatTurnView}[] = [];
  #scrollRequest = 0;
  #announcedActive = false;
  #announcedHasMessages: boolean | null = null;
  #announcedIndependence = '';
  /** The conversation this page's first turn made independent of the owner's others, until the page is shown its
   *  history, which says so itself. */
  #acceptedIndependent: string | null = null;
  /** Whether the conversation has a live Run the server knows about, followed here or not. */
  #conversationLive = false;
  #activityStore: RunActivityStore | null = null;
  #stopRunActivity: (() => void) | null = null;
  #stopConnectivity: (() => void) | null = null;
  #attachRequested = false;
  /** Per-turn skill and effort recorded at submission time so retrying a failed turn preserves them. */
  readonly #turnMeta = new Map<string, {requestedSkill: string | null; effort: AgentEffort | null}>();
  /** Locally resolved human-wait ids so stale in-flight history refreshes or SSE replays never
   *  resurrect an already-answered wait card. */
  readonly #resolvedWaitIds = new Set<string>();

  constructor() {
    super();
    this.handles = productionHandles();
    this.view = {kind: 'new'};
    this.attachmentPolicy = null;
    this.attachmentAccept = '';
    this.agentEffortOffer = EMPTY_AGENT_EFFORT_OFFER;
    this.answerFeedbackEnabled = false;
    this.interactionLocked = false;
    this.turns = [];
    this.commands = [];
    this.messages = [];
    this.runRevision = 0;
    this.independentChoice = false;
    this.#runController = new RunController({onStateChange: () => this.#runStateChanged()});
    // Submissions: list(), actor(), start().
    new StoreController(this, () => [this.handles.submissions]);
  }

  get submissionPending(): boolean {
    return this.handles.submissions.list().some(
      ({status}) => status === 'submitting' || status === 'reconciling',
    );
  }

  get hasUnresolvedSubmission(): boolean {
    return this.handles.submissions.list().length > 0;
  }

  get hasDraft(): boolean {
    return this.#composer()?.hasDraft ?? this.handles.attachments.size > 0;
  }

  /** Files the reader staged, which live in memory alone; a typed draft outlives a reload. */
  get hasStagedAttachments(): boolean {
    return this.handles.attachments.size > 0;
  }

  override connectedCallback(): void {
    super.connectedCallback();
    // The server knows when a Run is live, including a goal round this page did not start: it is
    // the one fact the composer's queue/steer choice and the attach path both read.
    this.#followRunActivity();
    this.#followSubmissionActor(this.#submissionActor);
    this.#stopConnectivity = browserConnectivity.onReturn(() => this.#reconnectLost());
  }

  override disconnectedCallback(): void {
    super.disconnectedCallback();
    this.#continuation.cancel();
    this.#runController.disconnect();
    this.#stopSubmissionActor?.unsubscribe();
    this.#stopSubmissionActor = null;
    this.#followedSubmissionActor = null;
    this.#stopRunActivity?.();
    this.#stopRunActivity = null;
    this.#activityStore = null;
    this.#stopConnectivity?.();
    this.#stopConnectivity = null;
  }

  #followSubmissionActor(actor: AnswerSubmissionActor | null): void {
    this.#submissionActor = actor;
    const target = this.isConnected ? actor : null;
    if (target === this.#followedSubmissionActor) return;
    this.#stopSubmissionActor?.unsubscribe();
    this.#followedSubmissionActor = target;
    this.#stopSubmissionActor = target?.subscribe(() => {
      this.requestUpdate();
      const status = answerSubmissionSnapshot(target).status;
      if (status !== 'accepted' && status !== 'delivered') this.#runStateChanged();
    }) ?? null;
  }

  #followRunActivity(): void {
    const store = this.handles.runActivity;
    if (store === this.#activityStore) return;
    this.#stopRunActivity?.();
    this.#activityStore = store;
    this.#stopRunActivity = store.subscribe(() => this.#activityChanged());
    this.#activityChanged();
  }

  detachRun(): void {
    this.#continuation.cancel();
    this.#runController.detach();
  }

  clearDraft(): void {
    this.#composer()?.clearDraft();
    if (!this.#composer()) this.handles.attachments.clear();
  }

  focusComposer(): void {
    this.#composer()?.focusInput();
  }

  /** Begin the conversation on show independent of the owner's others, or take that back; only a conversation
   *  with no turn has the choice. */
  toggleIndependent(): void {
    const independence = this.#independence();
    if (independence.kind === 'choice' && !independence.locked) {
      this.independentChoice = !this.independentChoice;
    }
  }

  /** The turn on show that a Run answers. */
  #turnOfRun(runId: string): ChatTurnView | undefined {
    return this.turns.find((turn) => turn.runId === runId);
  }

  /** The commands the message list draws: the store's for the conversation on show, and none while
   *  the view names no loaded conversation. */
  #commandsForView(): readonly ChatCommandView[] {
    const conversationId = this.view.kind === 'ready' ? this.view.conversationId : null;
    if (conversationId === null
      || this.handles.conversations.activeConversationId !== conversationId) {
      return [];
    }
    return this.handles.conversations.commands.map(chatCommandView);
  }

  /** Whether the conversation on show has a turn the server holds, so that what it began as is no longer
   *  the reader's to choose. The page's own message does not count while it is refused or waiting for
   *  Retry, Edit or Discard: nothing of the conversation exists yet, and Edit gives the choice back. */
  #conversationStarted(): boolean {
    const own = this.#submissionTurnId;
    const untaken = this.#untakenSubmission() !== null;
    return this.turns.some((turn) => !(untaken && turn.id === own));
  }

  /** The page's own message while it was refused or waits for Retry, Edit or Discard, or `null`: the
   *  server holds nothing of it, and what Retry would send is what it asked. */
  #untakenSubmission(): {independent: boolean} | null {
    const actor = this.#submissionActor;
    if (actor === null || this.#submissionTurnId === null) return null;
    const status = answerSubmissionSnapshot(actor).status;
    if (status !== 'editable' && status !== 'retryable' && status !== 'conflict') return null;
    return {independent: actor.getSnapshot().context.intent.independent === true};
  }

  /** Whether the conversation on show began independent of the owner's others: what its history says,
   *  or, while its first turn is still on its way and the history is not read yet, what that turn asked. */
  #conversationIndependent(): boolean {
    if (this.view.kind === 'ready' && this.view.independent === true) return true;
    const active = this.handles.conversations.activeConversationId;
    if (this.#acceptedIndependent !== null && active === this.#acceptedIndependent) return true;
    return this.#submissionActor !== null
      && this.#submissionActor.getSnapshot().context.intent.independent === true;
  }

  /** What the conversation on show says of its independence; nothing while it is not one the reader can write to. */
  #independence(): ChatIndependence {
    if (this.view.kind !== 'new' && this.view.kind !== 'ready') return {kind: 'hidden'};
    if (!this.#conversationStarted()) {
      const held = this.#untakenSubmission();
      return held === null
        ? {kind: 'choice', chosen: this.independentChoice, locked: false}
        : {kind: 'choice', chosen: held.independent, locked: true};
    }
    return this.#conversationIndependent() ? {kind: 'mark'} : {kind: 'hidden'};
  }

  /** The messages the message list draws, held for the conversation on show as its commands are. */
  #messagesForView(): readonly ChatMessageView[] {
    const conversationId = this.view.kind === 'ready' ? this.view.conversationId : null;
    if (conversationId === null
      || this.handles.conversations.activeConversationId !== conversationId) {
      return [];
    }
    return this.handles.conversations.messages.map(chatMessageView);
  }

  /** What the Inspector's Run traces dock reads for a Run this chat shows. The dock's reads go
   *  straight to the server; the chat adds the turn the Run answers. */
  tracesSource(runId: string): TracesSource {
    return runTracesSource(runId, {turn: () => this.#turnOfRun(runId)});
  }

  async forkRun(
    runId: string,
    query: string,
  ): Promise<void> {
    const signal = this.#continuation.start();
    try {
      const descriptor = await forkAnswerRun(runId, query, crypto.randomUUID(), signal);
      if (!this.#continuation.isCurrent(signal)) return;
      this.handles.conversations.upsertSummary(descriptor.conversation);
      await webRouter.navigate(conversationRoute(descriptor.conversation.conversationId));
    } catch (error) {
      if (this.#continuation.isCurrent(signal)) {
        requestToast(this, {
          tone: 'error',
          message: localizedText(commandError(
            error,
            catalogText(
              'The continuation could not be started.',
              'chatFeature.continuationFailed',
            ),
          )),
        });
      }
    } finally {
      this.#continuation.finish(signal);
    }
  }

  protected override willUpdate(changed: PropertyValues<this>): void {
    if (changed.has('handles')) {
      if (this.isConnected) this.#followRunActivity();
      if (!changed.has('view')) {
        const routeConversationId = this.view.kind === 'ready' ? this.view.conversationId : null;
        const actor = this.handles.submissions.actor(routeConversationId);
        this.#followSubmissionActor(actor);
        this.#submissionTurnId = actor
          ? `local-${answerSubmissionSnapshot(actor).submissionId}`
          : null;
      }
    }
    if (!changed.has('view')) return;
    const previous = changed.get('view') as ChatView | undefined;
    // Sidebar list mutations (e.g. renaming/deleting/loading forks) can update `lineage` or
    // `childForks` on the active view without changing the loaded history; skip turn reset so
    // live streaming state and memoized turn DOM stay untouched.
    if (
      !changed.has('handles')
      && previous?.kind === 'ready'
      && this.view.kind === 'ready'
      && previous.conversationId === this.view.conversationId
      && previous.history === this.view.history
      && previous.independent === this.view.independent
      && previous.olderMessages === this.view.olderMessages
    ) {
      return;
    }
    if (previous !== undefined && conversationKey(previous) !== conversationKey(this.view)) {
      this.independentChoice = false;
      this.#resolvedWaitIds.clear();
    }
    this.#pendingResume = null;
    const routeConversationId = this.view.kind === 'ready' ? this.view.conversationId : null;
    const actor = this.handles.submissions.actor(routeConversationId);
    this.#followSubmissionActor(actor);
    this.#submissionTurnId = actor
      ? `local-${answerSubmissionSnapshot(actor).submissionId}`
      : null;
    if (this.view.kind === 'ready') {
      const history = this.view.history.map(storedTurnView);
      // A Run that history says has ended is followed no further. The follow ends before the turns are
      // assigned, so what it still holds goes into the turn they replace.
      for (const stored of history) {
        const shown = this.#turnOfRun(stored.runId);
        if (!shown || isTerminalTurnState(shown.state) || !isTerminalTurnState(stored.state)) continue;
        this.#settledByHistory.push({shown, stored});
        this.#runController.finish(stored.runId);
      }
      // By Run, whichever view drew the turn: the first answer of a new conversation is on show before the
      // conversation has a view of its own.
      const shown = new Map(this.turns.map((turn) => [turn.runId, turn]));
      const stored = history.map((turn) => restatedTurn(turn, shown.get(turn.runId), this.#resolvedWaitIds));
      const previousView = changed.get('view') as ChatView | undefined;
      if (
        previousView?.kind === 'ready'
        && previousView.conversationId === this.view.conversationId
      ) {
        const storedRunIds = new Set(stored.map((turn) => turn.runId));
        const live = this.turns.filter((turn) => (
          !isTerminalTurnState(turn.state) && !storedRunIds.has(turn.runId)
        ));
        this.turns = [...stored, ...live];
      } else {
        this.turns = stored;
      }
      const pending = [...this.view.history].reverse().find(
        (turn) => turn.status === 'queued' || turn.status === 'running',
      );
      if (pending) {
        this.#pendingResume = {
          conversationId: this.view.conversationId,
          stored: pending,
        };
      }
    } else {
      // No turn is left to follow a Run for: the view that draws it again follows it from its start.
      this.#runController.detach();
      this.turns = [];
    }
    // Commands belong to the conversation the store holds, not to the route alone: the store keeps
    // them beside the turns and republishes a view whenever one is appended, so the list stays in step.
    this.commands = this.#commandsForView();
    this.messages = this.#messagesForView();
    const submissionTurn = this.#submissionTurnForRoute();
    if (submissionTurn && !this.turns.some((turn) => turn.id === submissionTurn.id)) {
      this.turns = [...this.turns, submissionTurn];
    }
  }

  protected override updated(changed: PropertyValues<this>): void {
    const hasMessages = this.turns.length > 0 || this.commands.length > 0
      || this.messages.length > 0;
    if (hasMessages !== this.#announcedHasMessages) {
      this.#announcedHasMessages = hasMessages;
      raise(this, 'dl-chat-content-change', {hasMessages});
    }
    const independence = this.#independence();
    const stated = JSON.stringify(independence);
    if (stated !== this.#announcedIndependence) {
      this.#announcedIndependence = stated;
      raise(this, 'dl-chat-independence-change', {independence});
    }
    for (const {shown, stored} of this.#settledByHistory.splice(0)) this.#noteRunActivity(shown, stored, []);
    if (!changed.has('view') || !this.#pendingResume) return;
    const pending = this.#pendingResume;
    this.#pendingResume = null;
    queueMicrotask(() => {
      if (!this.isConnected || this.view.kind !== 'ready'
          || this.view.conversationId !== pending.conversationId) return;
      this.#resumeStoredTurn(pending.stored);
    });
  }

  protected override render(): TemplateResult {
    void this.runRevision;
    return html`
      <dl-chat-message-list .handles=${this.handles} .view=${this.view} .turns=${this.turns}
        .commands=${this.commands}
        .messages=${this.messages}
        .scrollRequest=${this.#scrollRequest}
        .answerFeedbackEnabled=${this.answerFeedbackEnabled}
        .interactionLocked=${this.interactionLocked}
        @dl-chat-reconnect=${this.#reconnect}
        @dl-chat-retry-turn=${this.#retryTurn}
        @dl-chat-load-older=${this.#loadOlderMessages}></dl-chat-message-list>
      ${this.#submissionFailureControls()}
      <dl-goal-bar .conversationId=${this.handles.conversations.activeConversationId}
        .workspaces=${this.handles.workspaces.active}
        @dl-goal-resumed=${this.#goalResumed}></dl-goal-bar>
      <dl-queue-strip
        .conversationId=${this.handles.conversations.activeConversationId}></dl-queue-strip>
      ${this.#humanWaitCard()}
      <dl-chat-composer
        .handles=${this.handles}
        .conversationId=${this.view.kind === 'ready'
          ? this.view.conversationId
          : this.handles.conversations.activeConversationId}
        .agentEffortOffer=${this.agentEffortOffer}
        ?inert=${this.interactionLocked}
        .running=${this.#runController.active}
        .live=${this.#conversationLive || this.#runController.active}
        .submissionPending=${this.submissionPending}
        .stopping=${this.#runController.stopping}
        .attachmentPolicy=${this.attachmentPolicy}
        .attachmentAccept=${this.attachmentAccept}
        @dl-composer-submit=${this.#submit}
        @dl-composer-cancel=${this.#cancel}
      ></dl-chat-composer>
    `;
  }

  #humanWaitCard(): TemplateResult {
    const waitingTurn = [...this.turns].reverse().find(
      (turn) => !isTerminalTurnState(turn.state) && turn.humanWait != null,
    );
    if (!waitingTurn?.humanWait) return html``;
    return html`
      <dl-human-wait-card
        .runId=${waitingTurn.runId}
        .wait=${waitingTurn.humanWait}
        @dl-human-wait-resolved=${this.#humanWaitResolved}
        @dl-human-wait-stale=${this.#humanWaitStale}
      ></dl-human-wait-card>
    `;
  }

  #humanWaitResolved = (event: CustomEvent<HumanWaitResolvedDetail>): void => {
    event.stopPropagation();
    const {runId, waitId} = event.detail;
    this.#markWaitResolvedAndResume(runId, waitId);
  };

  #humanWaitStale = (event: CustomEvent<HumanWaitResolvedDetail>): void => {
    event.stopPropagation();
    const {runId, waitId} = event.detail;
    this.#resolvedWaitIds.add(waitId);
    const turn = this.#turnOfRun(runId);
    if (turn && (!turn.humanWait || turn.humanWait.waitId === waitId)) {
      this.#setTurn(turn.id, {humanWait: null});
    }
    void this.handles.conversations.refreshActive();
  };

  #markWaitResolvedAndResume(runId: string, waitId: string): void {
    this.#resolvedWaitIds.add(waitId);
    const turn = this.#turnOfRun(runId);
    if (!turn) return;
    if (!turn.humanWait || turn.humanWait.waitId === waitId) {
      this.#setTurn(turn.id, {humanWait: null});
    }
    if (
      !isTerminalTurnState(turn.state)
      && (!this.#runController.active || this.#runController.runId !== runId)
    ) {
      const updated = this.#turnOfRun(runId);
      if (updated) this.#resume(updated, updated.cancelRequested);
    }
  }

  /** Coordinate a Live Browser dock hand-back with any pending `browser_takeover` human wait on
   *  the same Run so handing back from the dock always resumes the paused agent cleanly. */
  async handleLiveControlReleased(runId: string): Promise<void> {
    const turn = this.#turnOfRun(runId);
    const wait = turn && !isTerminalTurnState(turn.state) ? turn.humanWait : null;
    if (!turn || !wait || wait.waitKind !== 'browser_takeover') return;
    const waitId = wait.waitId;
    try {
      await submitHumanResponse(runId, {waitId, action: 'hand_back'}, this.lifetime);
    } catch (error) {
      if (this.lifetime.aborted) return;
      // 409 means the live-control hand-back already resolved the wait server-side.
      if (!(error instanceof ApiError && error.status === 409)) return;
    }
    if (!this.isConnected) return;
    this.#markWaitResolvedAndResume(runId, waitId);
  }

  #submissionFailureControls(): TemplateResult {
    if (!this.#submissionActor) return html``;
    const snapshot = answerSubmissionSnapshot(this.#submissionActor);
    if (!SUBMISSION_BANNER_STATUSES.includes(snapshot.status)) return html``;
    return html`
      <div role="alert" class="submission-failure" tabindex="-1">
        <span>${localizedText(submissionError(snapshot.error))}</span>
        ${snapshot.status === 'retryable' ? html`
          <button class="dl-btn" type="button" @click=${this.#retrySubmission}>
            ${msg('Retry', {id: 'chatFeature.submissionRetry'})}
          </button>
        ` : null}
        <button class="dl-btn" type="button" @click=${this.#editSubmission}>
          ${msg('Edit', {id: 'chatFeature.submissionEdit'})}
        </button>
        <button class="dl-btn" type="button" @click=${this.#discardSubmission}>
          ${msg('Discard', {id: 'chatFeature.submissionDiscard'})}
        </button>
      </div>
    `;
  }

  #loadOlderMessages = (event: Event): void => {
    event.stopPropagation();
    void this.handles.conversations.loadOlderMessages();
  };

  #submissionTurnForRoute(): ChatTurnView | null {
    const actor = this.#submissionActor;
    if (!actor) return null;
    const snapshot = answerSubmissionSnapshot(actor);
    if (['accepted', 'delivered', 'handedOff', 'edited', 'discarded'].includes(snapshot.status)) {
      return null;
    }
    const {intent, lease} = actor.getSnapshot().context;
    const turn = optimisticTurn(intent.submissionId, intent.query, lease.items);
    if (snapshot.status === 'submitting' || snapshot.status === 'reconciling') return turn;
    return {
      ...turn,
      state: 'failed',
      error: submissionError(snapshot.error),
    };
  }

  #runStateChanged(): void {
    this.runRevision += 1;
    const active = this.#runController.active || this.submissionPending;
    if (active === this.#announcedActive) return;
    this.#announcedActive = active;
    raise(this, 'dl-chat-running-change', {active});
  }

  #composer(): DlChatComposer | null {
    return this.querySelector<DlChatComposer>('dl-chat-composer');
  }


  #submit = (event: CustomEvent<ComposerSubmitDetail>): void => {
    event.stopPropagation();
    const {query, requestedSkill, effort, delivery} = event.detail;
    const command = findWebCommand(query);
    if (command !== null) {
      void this.#runWebCommand(command);
      return;
    }
    let accepted: AcceptedSubmission | null = null;
    try {
      // The choice is the first turn's to carry: a conversation that has a turn does not ask again.
      const independent = this.independentChoice && !this.#conversationStarted();
      accepted = this.#acceptSubmission(query, requestedSkill, effort, delivery, independent);
    } finally {
      // The composer clears its box only for words that were taken: a refusal cancels the event, and so
      // does a throw, which would otherwise leave the box emptied for a message nobody has.
      if (accepted === null) event.preventDefault();
    }
    if (accepted) void this.#observeSubmission(accepted.actor, accepted.turnId, accepted.conversationId);
  };

  /** A standalone attachment lease that never touches `this.handles.attachments` (used for retrying
   *  failed turns without stealing unrelated staged files from the composer). */
  #standaloneLease(items: readonly PendingAttachment[] = []): AttachmentLease {
    let settled = false;
    const revokeAll = (): void => {
      if (settled) return;
      settled = true;
      for (const item of items) URL.revokeObjectURL(item.objectUrl);
    };
    return {
      items: [...items],
      get settled() {
        return settled;
      },
      accept: revokeAll,
      restore: revokeAll,
      discard: revokeAll,
    };
  }

  /** Rehydrate a failed turn's previously uploaded attachments into an isolated lease. */
  async #rehydrateTurnAttachments(
    references: readonly ConversationAttachmentReference[],
  ): Promise<PendingAttachment[] | null> {
    const items: PendingAttachment[] = [];
    try {
      for (const ref of references) {
        const href = safeSameOriginHref(ref.url);
        if (!href) throw new Error('unsafe attachment url');
        const blob = await fetchConversationAttachmentBlob(href, this.lifetime);
        const file = new File([blob], ref.filename, {type: ref.mimeType || blob.type});
        items.push({
          id: crypto.randomUUID(),
          file,
          kind: ref.kind === 'image' ? 'image' : 'document',
          objectUrl: URL.createObjectURL(file),
        });
      }
      return items;
    } catch {
      for (const item of items) URL.revokeObjectURL(item.objectUrl);
      return null;
    }
  }

  /** A failed turn's words (plus its own original attachments and recorded effort/skill, if any)
   *  are sent again without touching unrelated staged files in the composer. */
  #retryTurn = (event: CustomEvent<ChatRetryTurnDetail>): void => {
    event.stopPropagation();
    const {query, turnId, runId, attachments} = event.detail;
    const meta = (runId ? this.#turnMeta.get(runId) : undefined)
      ?? (turnId ? this.#turnMeta.get(turnId) : undefined);
    const requestedSkill = meta?.requestedSkill ?? null;
    const effort = meta?.effort ?? null;
    const delivery = this.#conversationLive || this.#runController.active ? 'queue' : undefined;

    if (!attachments || attachments.length === 0) {
      let accepted: AcceptedSubmission | null = null;
      try {
        accepted = this.#acceptSubmission(
          query,
          requestedSkill,
          effort,
          delivery,
          false,
          this.#standaloneLease(),
        );
      } finally {
        if (accepted !== null) {
          void this.#observeSubmission(accepted.actor, accepted.turnId, accepted.conversationId);
        }
      }
      return;
    }

    void this.#retryTurnWithAttachments(query, requestedSkill, effort, attachments);
  };

  async #retryTurnWithAttachments(
    query: string,
    requestedSkill: string | null,
    effort: AgentEffort | null,
    references: readonly ConversationAttachmentReference[],
  ): Promise<void> {
    const items = await this.#rehydrateTurnAttachments(references);
    if (!this.isConnected) {
      if (items) for (const item of items) URL.revokeObjectURL(item.objectUrl);
      return;
    }
    if (items === null) {
      requestToast(this, {
        tone: 'error',
        message: msg('Could not reload the original attachments to retry this turn.', {
          id: 'chatFeature.retryAttachmentsFailed',
        }),
      });
      return;
    }
    const delivery = this.#conversationLive || this.#runController.active ? 'queue' : undefined;
    const lease = this.#standaloneLease(items);
    const accepted = this.#acceptSubmission(query, requestedSkill, effort, delivery, false, lease);
    if (accepted !== null) {
      void this.#observeSubmission(accepted.actor, accepted.turnId, accepted.conversationId);
    }
  }

  /** A resume may start the goal's next round server-side: re-read so that turn joins the view. */
  #goalResumed = (): void => {
    void this.handles.conversations.refreshActive();
  };

  #goalBar(): DlGoalBar | null {
    return this.querySelector<DlGoalBar>('dl-goal-bar');
  }

  #queueStrip(): DlQueueStrip | null {
    return this.querySelector<DlQueueStrip>('dl-queue-strip');
  }

  /** A server-started Run (a goal round, another tab) is followed by reading the conversation
   *  again: its running turn joins the view and the normal resume path attaches the stream. */
  #activityChanged(): void {
    const conversationId = this.handles.conversations.activeConversationId;
    const live = conversationId !== null
      && this.handles.runActivity.runs.some(
        (run) => run.conversationId === conversationId && runActive(run.status),
      );
    if (live !== this.#conversationLive) {
      this.#conversationLive = live;
      this.requestUpdate();
      // A goal round this page did not start increments the bar's round counter before its own
      // turn settles here; the bar reads the Goal when such a Run becomes live.
      if (live && !this.#runController.active) this.#goalBar()?.refresh();
    }
    if (!live) {
      this.#attachRequested = false;
      return;
    }
    if (this.#runController.active || this.#attachRequested) return;
    this.#attachRequested = true;
    void this.handles.conversations.refreshActive();
  }

  /** Run one registered command where it belongs: on the server, which owns the execution and keeps
   *  the command and its result in the conversation's history. The browser only names the command and
   *  the words its catalog matched, then draws the command the server kept. */
  async #runWebCommand(invocation: CommandInvocation): Promise<void> {
    const conversations = this.handles.conversations;
    // The choice is the reader's for a conversation with no turn, and moving to the conversation the
    // command creates clears it: it is read first, and goes with the command that starts the goal.
    const independent = invocation.command.name === 'goal'
      && this.independentChoice && !this.#conversationStarted();
    let conversationId =
      conversations.answerConversationId ?? conversations.activeConversationId;
    let created = false;
    if (conversationId === null) {
      // A bare `/goal` is the read-only status form: it must not create (or leave) a conversation
      // just to say there is no goal. Anything with arguments is a command that does work.
      if (invocation.command.name === 'goal' && invocation.args.trim() === '') {
        requestToast(this, {
          tone: 'receipt',
          message: msg('No goal in this conversation. /goal <objective> creates one.', {
            id: 'goalCommand.none',
          }),
        });
        return;
      }
      try {
        const summary = await createConversation();
        // The new conversation becomes the active one before the command runs: `/goal <objective>`
        // must start round 1 immediately, and the round's turn has to land in a conversation the
        // page is showing rather than behind a list row.
        conversations.adoptCreatedConversation(summary);
        conversationId = summary.conversationId;
        created = true;
        await webRouter.navigate(conversationRoute(conversationId));
      } catch (error) {
        requestToast(this, {
          tone: 'error',
          message: localizedText(commandError(
            error,
            catalogText('The command failed.', 'chatFeature.commandFailed'),
          )),
        });
        return;
      }
    }
    try {
      // A goal command may start round 1, which continues the reader's current workspace
      // selection; the other commands carry it too (the server ignores it where it does not apply).
      const command = await postConversationCommand(conversationId, {
        name: invocation.command.name,
        input: invocation.args,
        workspaces: [...this.handles.workspaces.active],
        ...(independent ? {independent} : {}),
      });
      conversations.appendCommand(conversationId, command);
      this.commands = this.#commandsForView();
      const view = chatCommandView(command);
      // A successful command is control-plane work, not conversation content: confirm it with a
      // receipt and let the goal bar carry the state. Only a failure leaves a transcript notice.
      if (view.tone !== 'error') {
        requestToast(this, {tone: 'receipt', message: view.result()});
      }
      this.#goalBar()?.refresh();
      if (command.name === 'goal') {
        // A `/goal` command may have started a round server-side (create, or a resume that leaves
        // the Session idle). Wake Run activity first so the live round is followed at once, then
        // read the conversation so its new turn appears without a reload. Neither is awaited: the
        // command is already kept, and a read that fails costs a refresh, never the receipt.
        this.handles.runActivity.wake();
      }
      if (command.name === 'goal' || created) {
        void conversations.refreshActive().catch(() => {
          // The command is persisted; the view catches up on the next read.
        });
      }
    } catch (error) {
      requestToast(this, {
        tone: 'error',
        message: localizedText(commandError(
          error,
          catalogText('The command failed.', 'chatFeature.commandFailed'),
        )),
      });
    }
  }

  #cancel = (event: Event): void => {
    event.stopPropagation();
    void this.#runController.cancel().then((stopped) => {
      if (stopped) return;
      requestToast(this, {
        tone: 'error',
        message: msg('The Run was not stopped. Try again.', {id: 'chatFeature.stopFailed'}),
      });
    });
  };

  #reconnect = (event: CustomEvent<ChatReconnectDetail>): void => {
    event.stopPropagation();
    const turn = this.#turnOfRun(event.detail.runId);
    if (turn) this.#resume(turn, turn.cancelRequested);
  };

  /** The network is back or the page is looked at again: follow the Run whose connection was given up. */
  #reconnectLost(): void {
    const turn = [...this.turns].reverse().find((candidate) => candidate.state === 'retryable');
    if (turn) this.#resume(turn, turn.cancelRequested);
  }

  /** Follow the Run of a turn on show, from where its view stands, unless this tab is already following one. */
  #resume(turn: ChatTurnView, cancelRequested: boolean): void {
    if (!this.#runController.beginFollow(turn.runId, cancelRequested)) return;
    if (turn.state === 'retryable') {
      this.#setTurn(turn.id, {
        state: 'pending',
        error: null,
        activity: cancelRequested
          ? {kind: 'copy', source: 'Stopping...', id: 'chatFeature.stopping'}
          : {kind: 'copy', source: 'Answer in progress...', id: 'chatFeature.answerInProgress'},
      });
    }
    void this.#followTurn(turn.runId);
  }

  /** Take the reader's message if it can be sent now, and say why when it cannot. This is the part of a
   *  submission that needs no await, so the composer hears the answer inside its own event and clears its
   *  box only for words that were taken. A refusal changes nothing: the words are still where the reader
   *  wrote them. */
  #acceptSubmission(
    query: string,
    requestedSkill: string | null,
    effort: AgentEffort | null,
    delivery?: AnswerDelivery,
    independent = false,
    leaseOverride?: AttachmentLease,
  ): AcceptedSubmission | null {
    // A send while a Run is live is delivered to it, not admitted as a competing Run; the composer
    // only offers that with a delivery. A send with none while a Run is active is a command or a
    // programmatic offer, and stays refused.
    if (this.#runController.active && delivery === undefined) return null;
    if (this.#submissionActor) {
      this.#askForEarlierSubmission(this.#submissionActor);
      return null;
    }
    const {conversations} = this.handles;
    if (!conversations.canAnswer) {
      requestToast(this, {
        tone: 'error',
        message: conversations.viewState === 'loading'
          ? msg('This conversation is still loading. Your message is still in the box.', {
            id: 'chatFeature.conversationLoading',
          })
          : msg('Conversation service is unavailable. Please retry loading the conversation.', {
            id: 'chatFeature.conversationUnavailable',
          }),
      });
      return null;
    }
    const conversationId = conversations.answerConversationId;
    const lease = leaseOverride ?? this.handles.attachments.leaseAll();
    const submissionId = crypto.randomUUID();
    const turn = optimisticTurn(submissionId, query, lease.items);
    const actor = this.handles.submissions.start({
      query,
      conversationId,
      submissionId,
      workspaces: [...this.handles.workspaces.active],
      ...(requestedSkill ? {requestedSkill} : {}),
      effort,
      ...(independent ? {independent} : {}),
      ...(delivery ? {delivery} : {}),
    }, lease, this.#submissionAdapter);
    if (!actor) {
      lease.restore();
      // The registry keeps one submission per conversation. One this page has not drawn yet is still the
      // earlier message to settle first.
      const earlier = this.handles.submissions.actor(conversationId);
      if (earlier) this.#askForEarlierSubmission(earlier);
      return null;
    }
    this.#followSubmissionActor(actor);
    this.#submissionTurnId = turn.id;
    this.#scrollRequest += 1;
    this.turns = [...this.turns, turn];
    this.#runStateChanged();
    return {actor, turnId: turn.id, conversationId};
  }

  /** A message that failed is still waiting on the reader, and a new one cannot go until they settle it:
   *  say so, in the choices its banner offers, and take them to the banner itself. Not to one of its buttons:
   *  the reader pressed Enter to send, and a second Enter must not choose Retry, Edit, or Discard for them.
   *  A message still on its way needs no words, since the composer says Submitting. */
  #askForEarlierSubmission(earlier: AnswerSubmissionActor): void {
    const {status} = answerSubmissionSnapshot(earlier);
    if (!SUBMISSION_BANNER_STATUSES.includes(status)) return;
    requestToast(this, {
      tone: 'error',
      message: status === 'retryable'
        ? msg('Retry, edit or discard your earlier message first.', {
          id: 'chatFeature.earlierSubmissionRetryable',
        })
        : msg('Edit or discard your earlier message first.', {
          id: 'chatFeature.earlierSubmissionEditable',
        }),
    });
    void this.updateComplete.then(() => {
      this.querySelector<HTMLElement>('.submission-failure')?.focus();
    });
  }

  async #observeSubmission(
    actor: AnswerSubmissionActor,
    turnId: string,
    expectedConversationId: string | null,
  ): Promise<void> {
    try {
      await waitFor(actor, (snapshot) => (
        !snapshot.matches('submitting') && !snapshot.matches('reconciling')
      ));
    } catch {
      return;
    }
    if (this.#submissionActor !== actor) return;
    const snapshot = answerSubmissionSnapshot(actor);
    const outcome = snapshot.outcome;
    if (snapshot.status === 'delivered' && outcome !== null && outcome.kind !== 'accepted') {
      this.#followSubmissionActor(null);
      this.#submissionTurnId = null;
      this.turns = this.turns.filter((turn) => turn.id !== turnId);
      if (outcome.kind === 'queue') {
        this.#queueStrip()?.refresh();
        requestToast(this, {
          tone: 'receipt',
          message: msg('Queued — it will be sent after this answer.', {
            id: 'chatFeature.queued',
          }),
        });
      } else {
        const turn = this.#turnOfRun(outcome.runId);
        if (turn) {
          this.#setTurn(turn.id, {
            steeringMessages: [...turn.steeringMessages, queryOf(actor)].slice(-MAX_STEERING_MESSAGES),
          });
        }
        requestToast(this, {
          tone: 'receipt',
          message: msg('Sent to the Run that is working.', {id: 'chatFeature.steered'}),
        });
      }
      this.#runStateChanged();
      return;
    }
    if (snapshot.status !== 'accepted' || snapshot.outcome?.kind !== 'accepted') {
      this.#setTurnError(turnId, submissionError(snapshot.error));
      this.#runStateChanged();
      return;
    }
    const accepted = snapshot.outcome;
    const acceptedConversationId = accepted.conversation.conversationId;
    if (expectedConversationId && acceptedConversationId !== expectedConversationId) {
      this.#setTurnError(turnId, catalogText(
        'The answer was accepted for an unexpected conversation.',
        'chatFeature.unexpectedConversation',
      ));
      actor.send({type: 'HANDOFF'});
      this.#followSubmissionActor(null);
      this.#runStateChanged();
      return;
    }
    if (actor.getSnapshot().context.intent.independent === true) {
      this.#acceptedIndependent = acceptedConversationId;
    }
    this.#followSubmissionActor(null);
    this.#submissionTurnId = null;
    if (!expectedConversationId) {
      this.handles.conversations.adoptCreatedConversation(accepted.conversation);
      await webRouter.navigate(conversationRoute(acceptedConversationId), {
        replace: true,
        notify: false,
        bypassGuard: true,
      });
    } else {
      this.handles.conversations.upsertSummary(accepted.conversation);
    }
    const stored = accepted.turn;
    const intent = actor.getSnapshot().context.intent;
    const meta = {
      requestedSkill: intent.requestedSkill ?? null,
      effort: intent.effort ?? null,
    };
    if (meta.requestedSkill !== null || meta.effort !== null) {
      this.#turnMeta.set(stored.answerRunId, meta);
      if (stored.turnId) this.#turnMeta.set(stored.turnId, meta);
      this.#turnMeta.set(turnId, meta);
    }
    this.#replaceStoredTurn(turnId, stored);
    const following = this.#runController.beginFollow(
      stored.answerRunId,
      stored.cancelRequested,
    );
    actor.send({type: 'HANDOFF'});
    if (!following) {
      this.#runStateChanged();
      return;
    }
    this.#runStateChanged();
    await this.#followTurn(stored.answerRunId);
  }

  #retrySubmission = (): void => {
    const actor = this.#submissionActor;
    const turnId = this.#submissionTurnId;
    if (!actor || !turnId) return;
    actor.send({type: 'RETRY'});
    this.#setTurn(turnId, {state: 'pending', error: null});
    void this.#observeSubmission(
      actor,
      turnId,
      answerSubmissionSnapshot(actor).conversationId,
    );
  };

  #editSubmission = (): void => this.#finishFailedSubmission('EDIT');
  #discardSubmission = (): void => this.#finishFailedSubmission('DISCARD');

  #finishFailedSubmission(type: 'EDIT' | 'DISCARD'): void {
    const actor = this.#submissionActor;
    if (!actor) return;
    const intent = actor.getSnapshot().context.intent;
    actor.send({type});
    // Edit gives back what the message asked, and Discard drops it with the rest.
    this.independentChoice = type === 'EDIT' && intent.independent === true;
    if (type === 'EDIT') {
      this.handles.workspaces.restoreActive(intent.workspaces);
      this.querySelector<DlChatComposer>('dl-chat-composer')
        ?.restoreSubmission(
          intent.query,
          intent.requestedSkill ?? null,
          intent.effort ?? null,
        );
    }
    if (this.#submissionTurnId) {
      this.turns = this.turns.filter((turn) => turn.id !== this.#submissionTurnId);
    }
    this.#followSubmissionActor(null);
    this.#submissionTurnId = null;
    this.#runStateChanged();
    if (type === 'EDIT') this.focusComposer();
  }

  #resumeStoredTurn(stored: ConversationTurn): void {
    const turn = this.#turnOfRun(stored.answerRunId);
    if (turn) this.#resume(turn, stored.cancelRequested);
  }

  async #followTurn(runId: string): Promise<void> {
    let result: FollowResult;
    try {
      result = await this.#runController.follow(
        runId,
        this.#turnOfRun(runId)?.lastEventSequence ?? 0,
        (events, lastSequence) => this.#handleRunBatch(runId, events, lastSequence),
      );
    } catch {
      // Only the server says a Run failed: anything else that stops the following is a lost connection.
      result = {kind: 'retryable', cancelRequested: this.#runController.stopping};
    }
    if (this.#runController.runId !== runId) return;

    // Looked up by Run: history read meanwhile gives the turn its stored id.
    const turnId = this.#turnOfRun(runId)?.id ?? '';
    let finished = false;
    if (result.kind === 'terminal') {
      if (result.stored) this.#replaceStoredTurn(turnId, result.stored);
      finished = true;
    } else if (result.kind === 'retryable') {
      const {cancelRequested} = result;
      const reconnectState = answerReconnectState(cancelRequested);
      this.#setTurn(turnId, {
        state: 'retryable',
        error: catalogText(
          ANSWER_RECONNECT_COPY[reconnectState].status,
          `chatMessageList.reconnect.${reconnectState}.status`,
        ),
        activity: null,
        cancelRequested,
      });
    } else if (result.kind === 'error') {
      this.#setTurnError(turnId, result.message);
      finished = true;
    }
    this.#runController.finish(runId);
    if (finished) this.#queueStrip()?.refresh();
    if (!finished) return;
    void this.handles.conversations.refreshActive();
  }

  #handleRunBatch(runId: string, events: readonly AnswerRunEvent[], lastSequence: number): void {
    // A Goal the Agent created or moved mid-Run is durable when its Tool settles, so the bar
    // reads it now instead of waiting for the turn to end: a reader watching the Run sees the
    // goal appear without a reload.
    if (goalWasWritten(events)) this.#goalBar()?.refresh();
    const turnIndex = this.turns.findIndex((candidate) => candidate.runId === runId);
    const turn = this.turns[turnIndex];
    if (!turn) return;
    // A send can be accepted with its Run already ended (a lost reply recovered), and is followed from the
    // start all the same. A finished answer is not written again, so there is nothing to follow it for.
    if (isTerminalTurnState(turn.state)) {
      this.#runController.detach();
      return;
    }
    for (const event of events) {
      // A stream read again from its start says what it said before; the page announces it once.
      if (event.kind === 'memory'
          && this.handles.memoryNotices.noteOperation(turn.runId, event.operation)) {
        raise(this, 'dl-chat-memory-operation', event.operation);
      }
      if (event.kind === 'human_wait_resolved') {
        this.#resolvedWaitIds.add(event.resolved.waitId);
      }
    }
    // One observation time per batch: every row this batch starts is stamped from
    // the same instant, and the view owns the ticking that follows.
    const now = performance.now();
    let projected = events.reduce(
      (view, event) => applyAnswerEvent(view, event, now),
      turn,
    );
    if (projected.humanWait && this.#resolvedWaitIds.has(projected.humanWait.waitId)) {
      projected = {...projected, humanWait: null};
    }
    // The position moves in the same update that projects the batch, so it never runs ahead of the view.
    const nextTurns = [...this.turns];
    nextTurns[turnIndex] = {...projected, lastEventSequence: lastSequence};
    this.turns = nextTurns;
    // Tokens stream every frame, but a tool event is something an open dock may show.
    if (projected !== turn) this.#noteRunActivity(turn, projected, events);
  }

  /** Hand an open Agent traces dock what its Run just stated: the events themselves, and always the
   *  moment the Run settled however that became known. A dock reads its pages for these, so nothing
   *  it shows waits for a clock — and a stream of tokens never reaches it at all. */
  #noteRunActivity(
    previous: ChatTurnView,
    next: ChatTurnView,
    events: readonly AnswerRunEvent[],
  ): void {
    const runId = next.runId || previous.runId;
    if (!runId) return;
    const ended = !isTerminalTurnState(previous.state) && isTerminalTurnState(next.state);
    // An answer that has just been given is looked at for what the Run left in memory, which the pass
    // is still working out; the notice under it appears when there is something to say.
    if (ended && next.state === 'succeeded') this.handles.memoryNotices.watch(runId);
    if (ended) {
      this.#goalBar()?.refresh();
      this.#queueStrip()?.refresh();
      raise(this, 'dl-run-settled', {runId});
    }
    // Tokens are the chat's own words and draw here; what an open dock reads is what they state.
    if (!statesSomething(events) && !ended) return;
    raise(this, 'dl-run-activity', {runId, events});
  }

  #replaceStoredTurn(turnId: string, stored: ConversationTurn): void {
    this.#updateTurn(turnId, () => ({...storedTurnView(stored), id: turnId}));
  }

  #setTurnError(turnId: string, error: LocalizedText): void {
    this.#setTurn(turnId, {state: 'failed', error, activity: null});
  }

  #setTurn(turnId: string, patch: Partial<ChatTurnView>): void {
    this.#updateTurn(turnId, (turn) => ({...turn, ...patch}));
  }

  #updateTurn(turnId: string, change: (turn: ChatTurnView) => ChatTurnView): void {
    const index = this.turns.findIndex((turn) => turn.id === turnId);
    const previous = this.turns[index];
    if (previous === undefined) return;
    const next = change(previous);
    const turns = [...this.turns];
    turns[index] = next;
    this.turns = turns;
    this.#noteRunActivity(previous, next, []);
  }
}

customElements.define('dl-chat-feature', DlChatFeature);

declare global {
  interface HTMLElementTagNameMap {
    'dl-chat-feature': DlChatFeature;
  }

  interface HTMLElementEventMap {
    'dl-chat-content-change': CustomEvent<ChatContentChangeDetail>;
    'dl-chat-independence-change': CustomEvent<ChatIndependenceChangeDetail>;
    'dl-chat-running-change': CustomEvent<ChatRunningChangeDetail>;
    'dl-chat-memory-operation': CustomEvent<MemoryOperationEvent>;
    'dl-run-activity': CustomEvent<ChatRunActivityDetail>;
    'dl-run-settled': CustomEvent<ChatRunSettledDetail>;
  }
}
