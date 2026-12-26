// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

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
import {ApiError, noteRefusal} from '../api/wire.ts';
import {createSSEParser, parseData} from '../api/sse.ts';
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

/** Owns the transport and lifecycle resources for this tab's one followed run. */
export class RunController {
  readonly #fetch: typeof fetch;
  readonly #getRun: typeof getRun;
  readonly #cancelRun: typeof cancelRun;
  readonly #sleep: (ms: number, signal: AbortSignal) => Promise<void>;
  readonly #connectivity: PageConnectivity;
  readonly #onStateChange: () => void;
  readonly #scheduleFrame: RunFrameScheduler;
  readonly #cancelFrame: RunFrameCanceller;

  #lifecycleController: AbortController | null = null;
  readonly #cancelControllers = new Map<string, AbortController>();
  readonly #readers = new Set<ReadableStreamDefaultReader<Uint8Array>>();
  #batch: AnswerRunBatch | null = null;
  #active = false;
  #stopping = false;
  #runId: string | null = null;

  constructor(options: RunControllerOptions = {}) {
    this.#fetch = options.fetch ?? globalThis.fetch.bind(globalThis);
    this.#getRun = options.getRun ?? getRun;
    this.#cancelRun = options.cancelRun ?? cancelRun;
    this.#sleep = options.sleep ?? sleepFor;
    this.#connectivity = options.connectivity ?? browserConnectivity;
    this.#onStateChange = options.onStateChange ?? (() => {});
    if ((options.scheduleFrame === undefined) !== (options.cancelFrame === undefined)) {
      throw new Error('scheduleFrame and cancelFrame must be provided together');
    }
    this.#scheduleFrame = options.scheduleFrame ?? scheduleDefaultFrame;
    this.#cancelFrame = options.cancelFrame ?? cancelDefaultFrame;
  }

  get active(): boolean {
    return this.#active;
  }

  get stopping(): boolean {
    return this.#stopping;
  }

  get runId(): string | null {
    return this.#runId;
  }

  /** Return the current run lifecycle signal only while that run remains attached. */
  signalFor(runId: string): AbortSignal | null {
    const signal = this.#lifecycleController?.signal;
    return this.#runId === runId && signal && !signal.aborted ? signal : null;
  }

  /** Begin following a durable run discovered from conversation history. */
  beginFollow(runId: string, cancelRequested: boolean): AbortSignal | null {
    if (this.#active) return null;
    this.#startLifecycle();
    this.#active = true;
    this.#runId = runId;
    this.#stopping = cancelRequested || this.#cancelControllers.has(runId);
    this.#notify();
    return this.#lifecycleController?.signal ?? null;
  }

  /** Stop this tab's reader and timers without asking the server to cancel. */
  detach(): void {
    this.#releaseBatch();
    this.#lifecycleController?.abort();
    this.#lifecycleController = null;
    this.#cancelReaders();
    this.#resetState();
  }

  /** Release a completed or failed local lifecycle if it is still current. */
  finish(runId?: string): void {
    if (runId === undefined || this.#runId === runId) this.detach();
  }

  /** Ask the server to stop the durable run; disconnecting alone never does this. False when the request
   *  failed, so the Run was not stopped. */
  async cancel(): Promise<boolean> {
    const runId = this.#runId;
    if (!runId || this.#stopping || this.#cancelControllers.has(runId)) return true;
    this.#stopping = true;
    this.#notify();
    const controller = new AbortController();
    this.#cancelControllers.set(runId, controller);
    try {
      await this.#cancelRun(runId, controller.signal);
      return true;
    } catch {
      if (controller.signal.aborted) return true;
      if (this.#runId === runId) {
        this.#stopping = false;
        this.#notify();
      }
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
  async follow(
    runId: string,
    after: number,
    onBatch: AnswerRunBatchSink,
  ): Promise<FollowResult> {
    const signal = this.#lifecycleController?.signal;
    if (!signal || signal.aborted || this.#runId !== runId) return {kind: 'aborted'};
    const batch: AnswerRunBatch = {onBatch, pending: [], frame: null, lastSequence: after};
    this.#batch = batch;
    let pause = FIRST_RETRY_MS;
    let waited = 0;

    try {
      while (!signal.aborted) {
        const before = batch.lastSequence;
        const outcome = await this.#readStream(runId, signal, batch);
        if (signal.aborted) return {kind: 'aborted'};
        if (outcome === 'terminal') return {kind: 'terminal'};
        if (outcome === 'refused') return this.#retryable();
        if (outcome === 'gone') break;
        const offline = !this.#connectivity.online();
        // A new event, or the network coming back, starts the tries again.
        if (offline || batch.lastSequence > before) {
          pause = FIRST_RETRY_MS;
          waited = 0;
        }
        if (offline) {
          await this.#networkReturn(signal);
          continue;
        }
        if (waited >= RETRY_WINDOW_MS) break;
        await this.#sleep(pause, signal);
        waited += pause;
        pause = Math.min(pause * 2, MAX_RETRY_MS);
      }
      if (signal.aborted) return {kind: 'aborted'};
      return await this.#readStoredRun(runId, signal);
    } finally {
      if (this.#batch === batch) this.#batch = null;
    }
  }

  /** Read the event stream once, from the last event of this follow, until it ends or breaks. */
  async #readStream(runId: string, signal: AbortSignal, batch: AnswerRunBatch): Promise<StreamOutcome> {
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
      this.#flushBatch(batch);
    }
  }

  /** What the stored Run says when the stream cannot be read to its end. */
  async #readStoredRun(runId: string, signal: AbortSignal): Promise<FollowResult> {
    try {
      const stored = await this.#getRun(runId, signal);
      return stored.status === 'queued' || stored.status === 'running'
        ? this.#retryable(stored.cancelRequested)
        : {kind: 'terminal', stored};
    } catch (error) {
      if (signal.aborted) return {kind: 'aborted'};
      if (error instanceof ApiError && (error.status === 404 || error.status === 410)) {
        return {kind: 'error', message: SERVICE_ERROR_TEXT};
      }
      return this.#retryable();
    }
  }

  #retryable(cancelRequested = false): FollowResult {
    return {kind: 'retryable', cancelRequested: cancelRequested || this.#stopping};
  }

  #networkReturn(signal: AbortSignal): Promise<void> {
    return new Promise((resolve) => {
      const done = (): void => {
        stop();
        signal.removeEventListener('abort', done);
        resolve();
      };
      const stop = this.#connectivity.onReturn(done);
      signal.addEventListener('abort', done, {once: true});
    });
  }

  #startLifecycle(): void {
    this.#releaseBatch();
    this.#lifecycleController?.abort();
    this.#cancelReaders();
    this.#lifecycleController = new AbortController();
    this.#runId = null;
    this.#stopping = false;
  }

  #resetState(): void {
    const changed = this.#active || this.#stopping || this.#runId !== null;
    this.#active = false;
    this.#stopping = false;
    this.#runId = null;
    if (changed) this.#notify();
  }

  #notify(): void {
    this.#onStateChange();
  }

  #releaseBatch(): void {
    const batch = this.#batch;
    if (!batch) return;
    this.#flushBatch(batch);
    if (this.#batch === batch) this.#batch = null;
  }

  #scheduleBatch(batch: AnswerRunBatch): void {
    if (batch.frame || batch.pending.length === 0) return;
    const ticket: FrameTicket = {handle: undefined};
    batch.frame = ticket;
    ticket.handle = this.#scheduleFrame(() => {
      if (batch.frame !== ticket) return;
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
    this.#cancelBatchFrame(batch);
    if (batch.pending.length === 0) return;
    const pending = batch.pending;
    batch.pending = [];
    const events: AnswerRunEvent[] = pending.map((event) => {
      if (event.kind === 'token') return {kind: 'token', text: event.parts.join('')};
      if (event.kind === 'reasoning') return {kind: 'reasoning', text: event.parts.join('')};
      return event;
    });
    batch.onBatch(events, batch.lastSequence);
  }

  #queueEvent(batch: AnswerRunBatch, event: AnswerRunEvent, sequence: number): void {
    if (
      event.kind === 'reset'
      || event.kind === 'human_wait'
      || event.kind === 'human_wait_resolved'
      || event.kind === 'error'
      || event.kind === 'done'
    ) {
      // What came before is delivered at its own position, so it is flushed before this event's is taken.
      this.#flushBatch(batch);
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

  #interpretEvent(eventType: string, data: string): AnswerRunEvent | null {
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
      if (signal.aborted || this.#batch !== batch) return;
      const stated = Number(id);
      const numbered = Number.isFinite(stated) && stated > 0;
      if (numbered && stated <= batch.lastSequence) return;
      const sequence = numbered ? stated : batch.lastSequence;
      const event = this.#interpretEvent(eventType, data);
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
      while (!signal.aborted) {
        const result = await reader.read();
        if (result.done) break;
        parser.push(decoder.decode(result.value, {stream: true}));
      }
      if (!signal.aborted) {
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
