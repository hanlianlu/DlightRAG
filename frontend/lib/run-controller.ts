// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {assign, createActor, fromPromise, setup, type ActorRefFrom} from 'xstate';
import {
  cancelRun,
  getRun,
  type ConversationTurn,
} from '../api/conversations.ts';
import {
  parseHumanWait,
  parseHumanWaitResolved,
  type HumanWait,
  type HumanWaitResolved,
} from '../api/human-wait.ts';
import {
  parseMemoryOperationEvent,
  type MemoryOperationEvent,
} from '../api/memory.ts';
import {createSSEParser, parseData} from '../api/sse.ts';
import {ApiError, noteRefusal} from '../api/wire.ts';
import {browserConnectivity, type PageConnectivity} from './connectivity.ts';
import type {LocalizedText} from './localized-text.ts';
import {SERVICE_ERROR_TEXT} from './run-errors.ts';

/** A lost stream is tried again after a pause that doubles up to the cap, for about a minute without a new
 *  event; then it waits for the reader, the network, or the page to be shown again. */
const FIRST_RETRY_MS = 500;
const MAX_RETRY_MS = 15_000;
const RETRY_WINDOW_MS = 60_000;

/** Whether a batch states something a trace can read: a tool step, a phase, the end.
 *
 *  A token or a reasoning delta is the Run still writing, and the words are the chat's to draw;
 *  everything else is a fact some page holds. One rule, because both the surface that forwards a
 *  batch and the surface that reads pages for it have to agree on which is which.
 */
export function statesSomething(events: readonly AnswerRunEvent[]): boolean {
  return events.some((event) => event.kind !== 'token' && event.kind !== 'reasoning');
}

export type AnswerRunEvent =
  | {kind: 'token'; text: string}
  | {kind: 'reasoning'; text: string}
  | {kind: 'reset'}
  | {kind: 'progress'; payload: unknown}
  | {
      kind: 'tool';
      eventType: 'tool_start' | 'tool_progress' | 'tool_end';
      payload: unknown;
    }
  | {kind: 'memory'; operation: MemoryOperationEvent}
  | {kind: 'human_wait'; wait: HumanWait}
  | {kind: 'human_wait_resolved'; resolved: HumanWaitResolved}
  | {kind: 'error'; payload: unknown}
  | {kind: 'done'; payload: unknown};

type PendingAnswerRunEvent =
  | Exclude<AnswerRunEvent, {kind: 'token'} | {kind: 'reasoning'}>
  | {kind: 'token'; parts: string[]}
  | {kind: 'reasoning'; parts: string[]};

interface FrameTicket {
  handle: unknown;
}

/** Receives what the stream said since the last delivery, and the sequence of the last Run event in it:
 *  the position a view that folded the events in may resume after. */
type AnswerRunBatchSink = (events: readonly AnswerRunEvent[], lastSequence: number) => void;

interface AnswerRunBatch {
  readonly onBatch: AnswerRunBatchSink;
  pending: PendingAnswerRunEvent[];
  frame: FrameTicket | null;
  /** The sequence of the last Run event read off the stream, which a reconnect resumes after. */
  lastSequence: number;
  closed: boolean;
}

interface DeferredBatchDelivery {
  readonly onBatch: AnswerRunBatchSink;
  readonly events: readonly AnswerRunEvent[];
  readonly lastSequence: number;
}

interface DeferredFollowSettlement {
  readonly resolve: (result: FollowResult) => void;
  readonly result: FollowResult;
}

type RunFrameScheduler = (callback: () => void) => unknown;
type RunFrameCanceller = (handle: unknown) => void;

interface DefaultFrameHandle {
  kind: 'animation' | 'timeout';
  handle: number | ReturnType<typeof setTimeout>;
}

function scheduleDefaultFrame(callback: () => void): DefaultFrameHandle {
  if (typeof globalThis.requestAnimationFrame === 'function') {
    return {kind: 'animation', handle: globalThis.requestAnimationFrame(callback)};
  }
  return {kind: 'timeout', handle: setTimeout(callback, 16)};
}

function cancelDefaultFrame(value: unknown): void {
  const frame = value as DefaultFrameHandle;
  if (frame.kind === 'animation' && typeof globalThis.cancelAnimationFrame === 'function') {
    globalThis.cancelAnimationFrame(frame.handle as number);
  } else if (frame.kind === 'timeout') {
    clearTimeout(frame.handle as ReturnType<typeof setTimeout>);
  }
}

/** How a follow ended. `error` is only for a Run the server no longer holds; a stream that could not be
 *  read, whatever became of the Run, is `retryable`. */
export type FollowResult =
  | {kind: 'aborted'}
  | {kind: 'terminal'; stored?: ConversationTurn}
  | {kind: 'retryable'; cancelRequested: boolean}
  | {kind: 'error'; message: LocalizedText};

/** How one reading of the event stream ended: the Run ended, the server holds no such stream, it refused
 *  this reader, or the connection was lost. */
type StreamOutcome = 'terminal' | 'gone' | 'refused' | 'lost';

function sleepFor(ms: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted) return Promise.resolve();
  return new Promise((resolve) => {
    const done = (): void => {
      clearTimeout(timer);
      signal.removeEventListener('abort', done);
      resolve();
    };
    const timer = setTimeout(done, ms);
    signal.addEventListener('abort', done, {once: true});
  });
}

function waitForNetworkReturn(connectivity: PageConnectivity, signal: AbortSignal): Promise<void> {
  if (signal.aborted) return Promise.resolve();
  return new Promise((resolve) => {
    let settled = false;
    let stop: (() => void) | undefined;
    const done = (): void => {
      if (settled) return;
      settled = true;
      stop?.();
      signal.removeEventListener('abort', done);
      resolve();
    };
    stop = connectivity.onReturn(done);
    if (settled) {
      stop();
      return;
    }
    signal.addEventListener('abort', done, {once: true});
  });
}

function interpretEvent(eventType: string, data: string): AnswerRunEvent | null {
  if (eventType === 'token' || eventType === 'reasoning') {
    const parsed = parseData(data);
    const text = typeof parsed === 'string' ? parsed : String(parsed);
    return eventType === 'token' ? {kind: 'token', text} : {kind: 'reasoning', text};
  }
  if (eventType === 'reset') return {kind: 'reset'};
  if (eventType === 'progress') return {kind: 'progress', payload: parseData(data)};
  if (eventType === 'tool_start' || eventType === 'tool_progress' || eventType === 'tool_end') {
    return {kind: 'tool', eventType, payload: parseData(data)};
  }
  if (eventType === 'memory_operation_settled') {
    const operation = parseMemoryOperationEvent(parseData(data));
    return operation === null ? null : {kind: 'memory', operation};
  }
  if (eventType === 'human_wait') {
    const wait = parseHumanWait(parseData(data));
    return wait === null ? null : {kind: 'human_wait', wait};
  }
  if (eventType === 'human_wait_resolved') {
    const resolved = parseHumanWaitResolved(parseData(data));
    return resolved === null ? null : {kind: 'human_wait_resolved', resolved};
  }
  if (eventType === 'error') return {kind: 'error', payload: parseData(data)};
  if (eventType === 'done') return {kind: 'done', payload: parseData(data)};
  return null;
}

interface RunMachineContext {
  runId: string | null;
  stopping: boolean;
  lifecycleController: AbortController | null;
  batch: AnswerRunBatch | null;
  beforeSequence: number;
  pauseMs: number;
  waitedMs: number;
  followResult: FollowResult | null;
  followResolve: ((result: FollowResult) => void) | null;
}

type RunMachineEvent =
  | {type: 'BEGIN_FOLLOW'; runId: string; cancelRequested: boolean}
  | {
      type: 'START_FOLLOW';
      runId: string;
      after: number;
      onBatch: AnswerRunBatchSink;
      resolve: (result: FollowResult) => void;
    }
  | {type: 'REQUEST_CANCEL'}
  | {type: 'CANCEL_FAILED'; runId: string}
  | {type: 'DETACH'}
  | {type: 'FINISH'; runId?: string};

interface RunMachineServices {
  readonly readStream: (runId: string, batch: AnswerRunBatch, signal: AbortSignal) => Promise<StreamOutcome>;
  readonly readStoredRun: (runId: string, signal: AbortSignal) => Promise<FollowResult>;
  readonly sleep: (ms: number, signal: AbortSignal) => Promise<void>;
  readonly connectivity: PageConnectivity;
  /** Close `batch`, cancel its frame, and queue any buffered events for post-transition delivery. */
  readonly stageBatchRelease: (batch: AnswerRunBatch | null) => void;
  /** Queue a follow promise settlement for execution right after any staged batch delivery. */
  readonly stageSettlement: (resolve: ((result: FollowResult) => void) | null, result: FollowResult) => void;
  readonly cancelReaders: () => void;
}

function createRunLifecycleMachine(services: RunMachineServices) {
  return setup({
    types: {
      context: {} as RunMachineContext,
      events: {} as RunMachineEvent,
    },
    actors: {
      readStream: fromPromise(
        ({
          input,
          signal,
        }: {
          input: {runId: string | null; batch: AnswerRunBatch | null};
          signal: AbortSignal;
        }): Promise<StreamOutcome> => {
          if (input.runId === null || input.batch === null) return Promise.resolve('lost');
          return services.readStream(input.runId, input.batch, signal);
        },
      ),
      waitForNetwork: fromPromise(({signal}: {signal: AbortSignal}) =>
        waitForNetworkReturn(services.connectivity, signal),
      ),
      sleep: fromPromise(({input, signal}: {input: {pauseMs: number}; signal: AbortSignal}) =>
        services.sleep(input.pauseMs, signal),
      ),
      readStoredRun: fromPromise(
        ({input, signal}: {input: {runId: string | null}; signal: AbortSignal}): Promise<FollowResult> => {
          if (input.runId === null) return Promise.resolve({kind: 'aborted'});
          return services.readStoredRun(input.runId, signal);
        },
      ),
    },
    guards: {
      isStopping: ({context}) => context.stopping,
      matchesRunId: ({context, event}) =>
        'runId' in event && (event.runId === undefined || context.runId === event.runId),
      sameRunId: ({context, event}) => 'runId' in event && context.runId === event.runId,
      streamTerminal: (_, params: {outcome: StreamOutcome}) => params.outcome === 'terminal',
      streamRefused: (_, params: {outcome: StreamOutcome}) => params.outcome === 'refused',
      streamGone: (_, params: {outcome: StreamOutcome}) => params.outcome === 'gone',
      isOffline: () => !services.connectivity.online(),
      hasProgressed: ({context}) => (context.batch?.lastSequence ?? 0) > context.beforeSequence,
      retryWindowExhausted: ({context}) => context.waitedMs >= RETRY_WINDOW_MS,
    },
    actions: {
      attachRun: assign({
        runId: ({event}) => (event.type === 'BEGIN_FOLLOW' ? event.runId : null),
        stopping: ({event}) => (event.type === 'BEGIN_FOLLOW' ? event.cancelRequested : false),
        lifecycleController: () => new AbortController(),
        batch: () => null,
        beforeSequence: () => 0,
        pauseMs: () => FIRST_RETRY_MS,
        waitedMs: () => 0,
        followResult: () => null,
        followResolve: () => null,
      }),
      prepareFollow: assign(({event}) => {
        if (event.type !== 'START_FOLLOW') return {};
        return {
          batch: {
            onBatch: event.onBatch,
            pending: [],
            frame: null,
            lastSequence: event.after,
            closed: false,
          } satisfies AnswerRunBatch,
          beforeSequence: event.after,
          pauseMs: FIRST_RETRY_MS,
          waitedMs: 0,
          followResult: null,
          followResolve: event.resolve,
        };
      }),
      abortRejectedFollow: ({event}) => {
        if (event.type === 'START_FOLLOW') {
          services.stageSettlement(event.resolve, {kind: 'aborted'});
        }
      },
      recordBeforeSequence: assign({
        beforeSequence: ({context}) => context.batch?.lastSequence ?? 0,
      }),
      resetBackoff: assign({
        pauseMs: () => FIRST_RETRY_MS,
        waitedMs: () => 0,
      }),
      advanceBackoff: assign({
        waitedMs: ({context}) => context.waitedMs + context.pauseMs,
        pauseMs: ({context}) => Math.min(context.pauseMs * 2, MAX_RETRY_MS),
      }),
      setTerminalResult: assign({
        followResult: (): FollowResult => ({kind: 'terminal'}),
      }),
      setRefusedResult: assign({
        followResult: ({context}): FollowResult => ({kind: 'retryable', cancelRequested: context.stopping}),
      }),
      setReconciledResult: assign({
        followResult: ({context}, params: {result: FollowResult}): FollowResult =>
          params.result.kind === 'retryable'
            ? {kind: 'retryable', cancelRequested: params.result.cancelRequested || context.stopping}
            : params.result,
      }),
      stageFollowSettlement: ({context}) => {
        services.stageBatchRelease(context.batch);
        services.stageSettlement(context.followResolve, context.followResult ?? {kind: 'aborted'});
      },
      clearFollowHandles: assign({
        batch: () => null,
        followResolve: () => null,
      }),
      teardownAttachedResources: ({context}) => {
        services.stageBatchRelease(context.batch);
        context.lifecycleController?.abort();
        services.cancelReaders();
        services.stageSettlement(context.followResolve, {kind: 'aborted'});
      },
      resetAttachedContext: assign({
        runId: () => null,
        stopping: () => false,
        lifecycleController: () => null,
        batch: () => null,
        beforeSequence: () => 0,
        pauseMs: () => FIRST_RETRY_MS,
        waitedMs: () => 0,
        followResult: () => null,
        followResolve: () => null,
      }),
    },
  }).createMachine({
    id: 'runLifecycle',
    initial: 'idle',
    context: {
      runId: null,
      stopping: false,
      lifecycleController: null,
      batch: null,
      beforeSequence: 0,
      pauseMs: FIRST_RETRY_MS,
      waitedMs: 0,
      followResult: null,
      followResolve: null,
    },
    states: {
      idle: {
        on: {
          BEGIN_FOLLOW: {
            target: 'attached',
            actions: 'attachRun',
          },
          START_FOLLOW: {
            actions: 'abortRejectedFollow',
          },
        },
      },
      attached: {
        type: 'parallel',
        exit: ['teardownAttachedResources', 'resetAttachedContext'],
        on: {
          DETACH: 'idle',
          FINISH: {
            guard: 'matchesRunId',
            target: 'idle',
          },
        },
        states: {
          control: {
            initial: 'deciding',
            states: {
              deciding: {
                always: [
                  {guard: 'isStopping', target: 'stopping'},
                  {target: 'running'},
                ],
              },
              running: {
                entry: assign({stopping: false}),
                on: {REQUEST_CANCEL: 'stopping'},
              },
              stopping: {
                entry: assign({stopping: true}),
                on: {
                  CANCEL_FAILED: {
                    guard: 'sameRunId',
                    target: 'running',
                  },
                },
              },
            },
          },
          stream: {
            initial: 'ready',
            // Reject any concurrent `follow()` call while a follow is already active so its
            // promise settles immediately with `{kind: 'aborted'}` instead of hanging forever.
            on: {
              START_FOLLOW: {
                actions: 'abortRejectedFollow',
              },
            },
            states: {
              ready: {
                on: {
                  START_FOLLOW: [
                    {guard: 'sameRunId', target: 'streaming', actions: 'prepareFollow'},
                    {actions: 'abortRejectedFollow'},
                  ],
                },
              },
              streaming: {
                entry: 'recordBeforeSequence',
                invoke: {
                  id: 'readStream',
                  src: 'readStream',
                  input: ({context}) => ({runId: context.runId, batch: context.batch}),
                  onDone: [
                    {
                      guard: {type: 'streamTerminal', params: ({event}) => ({outcome: event.output})},
                      target: 'settled',
                      actions: 'setTerminalResult',
                    },
                    {
                      guard: {type: 'streamRefused', params: ({event}) => ({outcome: event.output})},
                      target: 'settled',
                      actions: 'setRefusedResult',
                    },
                    {
                      guard: {type: 'streamGone', params: ({event}) => ({outcome: event.output})},
                      target: 'reconciling',
                    },
                    {
                      guard: 'isOffline',
                      target: 'waitingForNetwork',
                      actions: 'resetBackoff',
                    },
                    {
                      guard: 'hasProgressed',
                      target: 'backingOff',
                      actions: 'resetBackoff',
                    },
                    {
                      guard: 'retryWindowExhausted',
                      target: 'reconciling',
                    },
                    {
                      target: 'backingOff',
                    },
                  ],
                  onError: 'reconciling',
                },
              },
              waitingForNetwork: {
                invoke: {
                  id: 'waitForNetwork',
                  src: 'waitForNetwork',
                  onDone: 'streaming',
                  onError: 'reconciling',
                },
              },
              backingOff: {
                invoke: {
                  id: 'sleep',
                  src: 'sleep',
                  input: ({context}) => ({pauseMs: context.pauseMs}),
                  onDone: {
                    target: 'streaming',
                    actions: 'advanceBackoff',
                  },
                  onError: 'reconciling',
                },
              },
              reconciling: {
                invoke: {
                  id: 'readStoredRun',
                  src: 'readStoredRun',
                  input: ({context}) => ({runId: context.runId}),
                  onDone: {
                    target: 'settled',
                    actions: {
                      type: 'setReconciledResult',
                      params: ({event}) => ({result: event.output}),
                    },
                  },
                  onError: {
                    target: 'settled',
                    actions: 'setRefusedResult',
                  },
                },
              },
              settled: {
                entry: ['stageFollowSettlement', 'clearFollowHandles'],
                on: {
                  START_FOLLOW: [
                    {guard: 'sameRunId', target: 'streaming', actions: 'prepareFollow'},
                    {actions: 'abortRejectedFollow'},
                  ],
                },
              },
            },
          },
        },
      },
    },
  });
}

type RunLifecycleActor = ActorRefFrom<ReturnType<typeof createRunLifecycleMachine>>;

interface RunControllerOptions {
  fetch?: typeof fetch;
  getRun?: typeof getRun;
  cancelRun?: typeof cancelRun;
  /** The pause between tries, which ends early when the signal aborts. */
  sleep?: (ms: number, signal: AbortSignal) => Promise<void>;
  connectivity?: PageConnectivity;
  onStateChange?: () => void;
  scheduleFrame?: RunFrameScheduler;
  cancelFrame?: RunFrameCanceller;
}

/** Owns the transport and XState lifecycle actor for this tab's one followed run. */
export class RunController {
  readonly #fetch: typeof fetch;
  readonly #getRun: typeof getRun;
  readonly #cancelRun: typeof cancelRun;
  readonly #onStateChange: () => void;
  readonly #scheduleFrame: RunFrameScheduler;
  readonly #cancelFrame: RunFrameCanceller;

  readonly #cancelControllers = new Map<string, AbortController>();
  readonly #readers = new Set<ReadableStreamDefaultReader<Uint8Array>>();
  readonly #actor: RunLifecycleActor;
  readonly #pendingDeliveries: DeferredBatchDelivery[] = [];
  readonly #pendingSettlements: DeferredFollowSettlement[] = [];
  #sendDepth = 0;
  #lastActive = false;
  #lastStopping = false;
  #lastRunId: string | null = null;

  constructor(options: RunControllerOptions = {}) {
    this.#fetch = options.fetch ?? globalThis.fetch.bind(globalThis);
    this.#getRun = options.getRun ?? getRun;
    this.#cancelRun = options.cancelRun ?? cancelRun;
    this.#onStateChange = options.onStateChange ?? (() => {});
    if ((options.scheduleFrame === undefined) !== (options.cancelFrame === undefined)) {
      throw new Error('scheduleFrame and cancelFrame must be provided together');
    }
    this.#scheduleFrame = options.scheduleFrame ?? scheduleDefaultFrame;
    this.#cancelFrame = options.cancelFrame ?? cancelDefaultFrame;

    const machine = createRunLifecycleMachine({
      readStream: (runId, batch, signal) => this.#readStream(runId, batch, signal),
      readStoredRun: (runId, signal) => this.#readStoredRun(runId, signal),
      sleep: options.sleep ?? sleepFor,
      connectivity: options.connectivity ?? browserConnectivity,
      stageBatchRelease: (batch) => { this.#stageBatchRelease(batch); },
      stageSettlement: (resolve, result) => {
        if (resolve) this.#pendingSettlements.push({resolve, result});
      },
      cancelReaders: () => { this.#cancelReaders(); },
    });

    this.#actor = createActor(machine);
    this.#actor.subscribe(() => {
      // Defer user callbacks (`onBatch`, `follow` settlement, `onStateChange`) until `#send()`
      // exits XState's mailbox so re-entrant `beginFollow()`/`detach()` run synchronously and an
      // exception in user code can never fault the root actor.
      if (this.#sendDepth === 0) this.#flushPostTransition();
    });
    this.#actor.start();
  }

  get active(): boolean {
    return this.#actor.getSnapshot().matches('attached');
  }

  get stopping(): boolean {
    return this.#actor.getSnapshot().matches({attached: {control: 'stopping'}});
  }

  get runId(): string | null {
    return this.#actor.getSnapshot().context.runId;
  }

  /** Return the current run lifecycle signal only while that run remains attached. */
  signalFor(runId: string): AbortSignal | null {
    const {runId: activeRunId, lifecycleController} = this.#actor.getSnapshot().context;
    const signal = lifecycleController?.signal;
    return activeRunId === runId && signal && !signal.aborted ? signal : null;
  }

  /** Begin following a durable run discovered from conversation history. */
  beginFollow(runId: string, cancelRequested: boolean): AbortSignal | null {
    if (this.active) return null;
    this.#send({
      type: 'BEGIN_FOLLOW',
      runId,
      cancelRequested: cancelRequested || this.#cancelControllers.has(runId),
    });
    return this.signalFor(runId);
  }

  /** Stop this tab's reader and timers without asking the server to cancel. */
  detach(): void {
    this.#send({type: 'DETACH'});
  }

  /** Release a completed or failed local lifecycle if it is still current. */
  finish(runId?: string): void {
    this.#send({type: 'FINISH', runId});
  }

  /** Ask the server to stop the durable run; disconnecting alone never does this. False when the request
   *  failed, so the Run was not stopped. */
  async cancel(): Promise<boolean> {
    const runId = this.runId;
    if (!runId || this.stopping || this.#cancelControllers.has(runId)) return true;
    this.#send({type: 'REQUEST_CANCEL'});
    const controller = new AbortController();
    this.#cancelControllers.set(runId, controller);
    try {
      await this.#cancelRun(runId, controller.signal);
      return true;
    } catch {
      if (controller.signal.aborted) return true;
      this.#send({type: 'CANCEL_FAILED', runId});
      return false;
    } finally {
      if (this.#cancelControllers.get(runId) === controller) {
        this.#cancelControllers.delete(runId);
      }
    }
  }

  /** Abort every owned request when the Feature itself leaves the document. */
  disconnect(): void {
    this.detach();
    for (const controller of this.#cancelControllers.values()) controller.abort();
    this.#cancelControllers.clear();
  }

  /** Follow and replay one durable event stream, resuming after `after` (0 reads it from its start). */
  follow(
    runId: string,
    after: number,
    onBatch: AnswerRunBatchSink,
  ): Promise<FollowResult> {
    return new Promise<FollowResult>((resolve) => {
      this.#send({type: 'START_FOLLOW', runId, after, onBatch, resolve});
    });
  }

  #send(event: RunMachineEvent): void {
    this.#sendDepth += 1;
    try {
      this.#actor.send(event);
    } finally {
      this.#sendDepth -= 1;
    }
    if (this.#sendDepth === 0) this.#flushPostTransition();
  }

  #flushPostTransition(): void {
    let firstError: unknown;
    let hasError = false;
    try {
      while (this.#pendingDeliveries.length > 0) {
        const delivery = this.#pendingDeliveries.shift();
        if (!delivery) continue;
        try {
          delivery.onBatch(delivery.events, delivery.lastSequence);
        } catch (error) {
          if (!hasError) {
            firstError = error;
            hasError = true;
          }
        }
      }
    } finally {
      while (this.#pendingSettlements.length > 0) {
        const settlement = this.#pendingSettlements.shift();
        settlement?.resolve(settlement.result);
      }
      this.#notifyIfChanged();
    }
    if (hasError) throw firstError;
  }

  #notifyIfChanged(): void {
    const snapshot = this.#actor.getSnapshot();
    const nextActive = snapshot.matches('attached');
    const nextStopping = snapshot.matches({attached: {control: 'stopping'}});
    const nextRunId = snapshot.context.runId;
    if (
      nextActive !== this.#lastActive
      || nextStopping !== this.#lastStopping
      || nextRunId !== this.#lastRunId
    ) {
      this.#lastActive = nextActive;
      this.#lastStopping = nextStopping;
      this.#lastRunId = nextRunId;
      this.#onStateChange();
    }
  }

  /** Read the event stream once, from the last event of this follow, until it ends or breaks. */
  async #readStream(runId: string, batch: AnswerRunBatch, signal: AbortSignal): Promise<StreamOutcome> {
    try {
      const response = await this.#fetch(`/web/api/runs/${encodeURIComponent(runId)}/events`, {
        signal,
        headers: batch.lastSequence > 0 ? {'Last-Event-ID': String(batch.lastSequence)} : undefined,
      });
      if (response.status === 404 || response.status === 410) return 'gone';
      if (response.status === 401 || response.status === 403) {
        noteRefusal(response.status);
        return 'refused';
      }
      if (!response.ok) return 'lost';
      return await this.#readEvents(response, signal, batch) ? 'terminal' : 'lost';
    } catch {
      return 'lost';
    } finally {
      if (!batch.closed) this.#flushBatch(batch);
    }
  }

  /** What the stored Run says when the stream cannot be read to its end. */
  async #readStoredRun(runId: string, signal: AbortSignal): Promise<FollowResult> {
    try {
      const stored = await this.#getRun(runId, signal);
      return stored.status === 'queued' || stored.status === 'running'
        ? {kind: 'retryable', cancelRequested: stored.cancelRequested}
        : {kind: 'terminal', stored};
    } catch (error) {
      if (signal.aborted) return {kind: 'aborted'};
      if (error instanceof ApiError && (error.status === 404 || error.status === 410)) {
        return {kind: 'error', message: SERVICE_ERROR_TEXT};
      }
      return {kind: 'retryable', cancelRequested: false};
    }
  }

  #drainBatchEvents(batch: AnswerRunBatch): AnswerRunEvent[] {
    this.#cancelBatchFrame(batch);
    if (batch.pending.length === 0) return [];
    const pending = batch.pending;
    batch.pending = [];
    return pending.map((event) => {
      if (event.kind === 'token') return {kind: 'token', text: event.parts.join('')};
      if (event.kind === 'reasoning') return {kind: 'reasoning', text: event.parts.join('')};
      return event;
    });
  }

  #stageBatchRelease(batch: AnswerRunBatch | null): void {
    if (!batch || batch.closed) return;
    batch.closed = true;
    const events = this.#drainBatchEvents(batch);
    if (events.length > 0) {
      this.#pendingDeliveries.push({
        onBatch: batch.onBatch,
        events,
        lastSequence: batch.lastSequence,
      });
    }
  }

  #scheduleBatch(batch: AnswerRunBatch): void {
    if (batch.closed || batch.frame || batch.pending.length === 0) return;
    const ticket: FrameTicket = {handle: undefined};
    batch.frame = ticket;
    ticket.handle = this.#scheduleFrame(() => {
      if (batch.frame !== ticket || batch.closed) return;
      batch.frame = null;
      this.#flushBatch(batch);
    });
  }

  #cancelBatchFrame(batch: AnswerRunBatch): void {
    const ticket = batch.frame;
    if (!ticket) return;
    batch.frame = null;
    this.#cancelFrame(ticket.handle);
  }

  #flushBatch(batch: AnswerRunBatch): void {
    const events = this.#drainBatchEvents(batch);
    if (events.length === 0) return;
    batch.onBatch(events, batch.lastSequence);
  }

  #queueEvent(batch: AnswerRunBatch, event: AnswerRunEvent, sequence: number): void {
    if (batch.closed) return;
    if (
      event.kind === 'reset'
      || event.kind === 'human_wait'
      || event.kind === 'human_wait_resolved'
      || event.kind === 'error'
      || event.kind === 'done'
    ) {
      // What came before is delivered at its own position, so it is flushed before this event's is taken.
      this.#flushBatch(batch);
      if (batch.closed) return;
      batch.lastSequence = sequence;
      batch.pending.push(event);
      this.#flushBatch(batch);
      return;
    }
    batch.lastSequence = sequence;
    if (event.kind === 'token') {
      const previous = batch.pending.at(-1);
      if (previous?.kind === 'token') previous.parts.push(event.text);
      else batch.pending.push({kind: 'token', parts: [event.text]});
    } else if (event.kind === 'reasoning') {
      const previous = batch.pending.at(-1);
      if (previous?.kind === 'reasoning') previous.parts.push(event.text);
      else batch.pending.push({kind: 'reasoning', parts: [event.text]});
    } else {
      batch.pending.push(event);
    }
    this.#scheduleBatch(batch);
  }

  #cancelReaders(): void {
    for (const reader of this.#readers) void reader.cancel().catch(() => {});
    this.#readers.clear();
  }

  async #readEvents(
    response: Response,
    signal: AbortSignal,
    batch: AnswerRunBatch,
  ): Promise<boolean> {
    if (!response.body) throw new Error('Response body is not streamable');
    let terminal = false;
    const parser = createSSEParser((eventType, data, id) => {
      if (signal.aborted || batch.closed) return;
      const stated = Number(id);
      const numbered = Number.isFinite(stated) && stated > 0;
      if (numbered && stated <= batch.lastSequence) return;
      const sequence = numbered ? stated : batch.lastSequence;
      const event = interpretEvent(eventType, data);
      if (!event) {
        batch.lastSequence = sequence;
        return;
      }
      this.#queueEvent(batch, event, sequence);
      if (event.kind === 'done' || event.kind === 'error') terminal = true;
    });
    const reader = response.body.getReader();
    this.#readers.add(reader);
    const decoder = new TextDecoder();
    try {
      while (!signal.aborted && !batch.closed) {
        const result = await reader.read();
        if (result.done) break;
        parser.push(decoder.decode(result.value, {stream: true}));
      }
      if (!signal.aborted && !batch.closed) {
        parser.push(decoder.decode());
        parser.flush();
      }
    } finally {
      this.#readers.delete(reader);
      void reader.cancel().catch(() => {});
    }
    return terminal;
  }
}
