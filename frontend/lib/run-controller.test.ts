// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import {test} from 'node:test';
import type {ConversationTurn} from '../api/conversations.ts';
import {ApiError, onSignedOut} from '../api/wire.ts';
import {RunController, statesSomething, type AnswerRunEvent} from './run-controller.ts';
import {SERVICE_ERROR_TEXT} from './run-errors.ts';

function eventResponse(body: string): Response {
  return new Response(body, {
    status: 200,
    headers: {'Content-Type': 'text/event-stream'},
  });
}

function stored(status: ConversationTurn['status']): ConversationTurn {
  return {
    turnId: 'turn-1',
    turnNumber: 1,
    answerRunId: 'run-1',
    submissionId: 'submission-1',
    status,
    cancelRequested: false,
    userText: 'Question',
    assistantText: '',
    userAttachments: [],
    steeringMessages: [],
    presentation: null,
    usage: {},
    errorKind: null,
    errorMessage: null,
    answerSequence: null,
    feedback: null,
    createdAt: '2026-01-01T00:00:00Z',
  };
}

const instantly = async (): Promise<void> => {};

/** A network the test takes down and brings back. */
function network() {
  const handlers = new Set<() => void>();
  let online = true;
  return {
    online: () => online,
    onReturn: (handler: () => void) => {
      handlers.add(handler);
      return () => { handlers.delete(handler); };
    },
    drop(): void { online = false; },
    restore(): void { online = true; for (const handler of [...handlers]) handler(); },
    get waiting(): number { return handlers.size; },
  };
}

class TestFrames {
  readonly callbacks = new Map<number, () => void>();
  #nextId = 1;

  readonly schedule = (callback: () => void): number => {
    const id = this.#nextId;
    this.#nextId += 1;
    this.callbacks.set(id, callback);
    return id;
  };

  readonly cancel = (handle: unknown): void => {
    this.callbacks.delete(handle as number);
  };

  runAll(): void {
    const callbacks = [...this.callbacks.values()];
    this.callbacks.clear();
    callbacks.forEach((callback) => { callback(); });
  }
}

function chunkedEventResponse(
  chunks: readonly string[],
  beforeChunk?: (index: number) => void,
): Response {
  const encoder = new TextEncoder();
  let index = 0;
  return new Response(new ReadableStream<Uint8Array>({
    pull(controller): void {
      if (index === chunks.length) {
        controller.close();
        return;
      }
      beforeChunk?.(index);
      controller.enqueue(encoder.encode(chunks[index]));
      index += 1;
    },
  }), {
    status: 200,
    headers: {'Content-Type': 'text/event-stream'},
  });
}

test('RunController resumes SSE from the last durable sequence without replaying events', async () => {
  const runId = 'run-replay';
  const headers: string[] = [];
  const responses = [
    eventResponse('id: 1\nevent: token\ndata: "Hello"\n\n'),
    eventResponse([
      'id: 1\nevent: token\ndata: "duplicate"\n\n',
      'id: 2\nevent: done\ndata: {"status":"cancelled","presentation":null}\n\n',
    ].join('')),
  ];
  const controller = new RunController({
    sleep: instantly,
    fetch: (async (_input, init) => {
      headers.push(new Headers(init?.headers).get('Last-Event-ID') ?? '');
      return responses.shift()!;
    }) as typeof fetch,
  });
  assert.ok(controller.beginFollow(runId, false));
  const events: AnswerRunEvent[] = [];

  const result = await controller.follow(runId, 0, (batch) => {
    events.push(...batch);
  });

  assert.equal(result.kind, 'terminal');
  assert.deepEqual(headers, ['', '1']);
  assert.deepEqual(events, [
    {kind: 'token', text: 'Hello'},
    {kind: 'done', payload: {status: 'cancelled', presentation: null}},
  ]);
  controller.finish(runId);
});

test('RunController resumes after the position it is given, and reports the one each batch reaches', async () => {
  const requestedWith: string[] = [];
  const controller = new RunController({
    sleep: instantly,
    fetch: (async (_input, init) => {
      requestedWith.push(new Headers(init?.headers).get('Last-Event-ID') ?? '');
      return eventResponse([
        'id: 7\nevent: token\ndata: "Hello"\n\n',
        'id: 8\nevent: done\ndata: {"status":"cancelled","presentation":null}\n\n',
      ].join(''));
    }) as typeof fetch,
  });
  assert.ok(controller.beginFollow('run-resume', false));
  const positions: number[] = [];

  const result = await controller.follow('run-resume', 6, (_batch, lastSequence) => {
    positions.push(lastSequence);
  });

  assert.equal(result.kind, 'terminal');
  assert.deepEqual(requestedWith, ['6']);
  assert.deepEqual(positions, [7, 8]);
  controller.finish('run-resume');
});

test('RunController frame-batches 2,000 streamed tokens without losing order or durability', async () => {
  const runId = 'run-batching';
  const frames = new TestFrames();
  const expected = Array.from(
    {length: 2_000},
    (_, index) => String.fromCharCode(97 + (index % 26)),
  ).join('');
  const chunks = Array.from({length: 2_000}, (_, index) => (
    `id: ${index + 1}\nevent: token\ndata: ${JSON.stringify(expected[index])}\n\n`
  ));
  chunks.push(
    'id: 2001\nevent: done\ndata: {"status":"cancelled","presentation":null}\n\n',
  );
  const controller = new RunController({
    scheduleFrame: frames.schedule,
    cancelFrame: frames.cancel,
    fetch: (async () => chunkedEventResponse(chunks, (index) => {
      if (index > 0 && index % 500 === 0) frames.runAll();
    })) as typeof fetch,
  });
  controller.beginFollow(runId, false);
  const batches: Array<readonly AnswerRunEvent[]> = [];
  const positions: number[] = [];
  let terminalDelivered = false;

  const result = await controller.follow(runId, 0, (batch, lastSequence) => {
    batches.push(batch);
    positions.push(lastSequence);
    if (batch.some((event) => event.kind === 'done')) terminalDelivered = true;
  });

  const events = batches.flat();
  const text = events
    .filter((event): event is Extract<AnswerRunEvent, {kind: 'token'}> => event.kind === 'token')
    .map((event) => event.text)
    .join('');
  assert.equal(result.kind, 'terminal');
  assert.equal(terminalDelivered, true, 'terminal delivery must happen before follow resolves');
  assert.equal(text, expected);
  assert.equal(positions.at(-1), 2_001);
  assert.equal(batches.length, 6, 'four controlled frames plus token and terminal flushes');
  assert.ok(
    events.filter((event) => event.kind === 'token').length <= 7,
    'contiguous token parts should be joined once per delivered frame',
  );
  assert.deepEqual(events.at(-1), {
    kind: 'done',
    payload: {status: 'cancelled', presentation: null},
  });
  assert.equal(frames.callbacks.size, 0);
  controller.finish(runId);
});

test('RunController preserves token-reset-token and progress/tool boundaries', async () => {
  const runId = 'run-order';
  const frames = new TestFrames();
  const controller = new RunController({
    scheduleFrame: frames.schedule,
    cancelFrame: frames.cancel,
    fetch: (async () => eventResponse([
      'id: 1\nevent: token\ndata: "before"\n\n',
      'id: 2\nevent: reset\ndata: {}\n\n',
      'id: 3\nevent: token\ndata: "after"\n\n',
      'id: 4\nevent: progress\ndata: {"phase":"preparing"}\n\n',
      'id: 5\nevent: token\ndata: " tail"\n\n',
      'id: 6\nevent: tool_start\ndata: {"tool_name":"spawn_agent"}\n\n',
      'id: 7\nevent: done\ndata: {"status":"cancelled","presentation":null}\n\n',
    ].join(''))) as typeof fetch,
  });
  controller.beginFollow(runId, false);
  const events: AnswerRunEvent[] = [];

  await controller.follow(runId, 0, (batch) => events.push(...batch));

  assert.deepEqual(events, [
    {kind: 'token', text: 'before'},
    {kind: 'reset'},
    {kind: 'token', text: 'after'},
    {kind: 'progress', payload: {phase: 'preparing'}},
    {kind: 'token', text: ' tail'},
    {kind: 'tool', eventType: 'tool_start', payload: {tool_name: 'spawn_agent'}},
    {kind: 'done', payload: {status: 'cancelled', presentation: null}},
  ]);
  assert.equal(frames.callbacks.size, 0);
  controller.finish(runId);
});

test('RunController ignores unknown wire events after durably advancing their sequence', async () => {
  const runId = 'run-unknown';
  const headers: string[] = [];
  const responses = [
    eventResponse('id: 1\nevent: future_event\ndata: {"value":1}\n\n'),
    eventResponse('id: 2\nevent: done\ndata: {"status":"cancelled","presentation":null}\n\n'),
  ];
  const controller = new RunController({
    sleep: instantly,
    fetch: (async (_input, init) => {
      headers.push(new Headers(init?.headers).get('Last-Event-ID') ?? '');
      return responses.shift()!;
    }) as typeof fetch,
  });
  controller.beginFollow(runId, false);
  const events: AnswerRunEvent[] = [];

  await controller.follow(runId, 0, (batch) => events.push(...batch));

  assert.deepEqual(headers, ['', '1']);
  assert.deepEqual(events, [
    {kind: 'done', payload: {status: 'cancelled', presentation: null}},
  ]);
  controller.finish(runId);
});

test('RunController settles an exhausted stream from the authoritative run row', async () => {
  const runId = 'run-settle';
  const controller = new RunController({
    sleep: instantly,
    fetch: (async () => eventResponse('')) as typeof fetch,
    getRun: async () => ({...stored('running'), answer_run_id: runId}),
  });
  controller.beginFollow(runId, false);

  const result = await controller.follow(runId, 0, () => {});

  assert.deepEqual(result, {kind: 'retryable', cancelRequested: false});
  controller.finish(runId);
});

test('RunController signs the page out when the event stream refuses its sign-in, and leaves the Run', async () => {
  const runId = 'run-signed-out';
  let signedOut = 0;
  const stop = onSignedOut(() => { signedOut += 1; });
  const controller = new RunController({
    fetch: (async () => Response.json(
      {detail: 'Token expired', error_type: 'auth'},
      {status: 401},
    )) as typeof fetch,
    getRun: async () => { throw new Error('a refused stream is not reconciled'); },
  });
  controller.beginFollow(runId, false);

  try {
    const result = await controller.follow(runId, 0, () => {});
    assert.deepEqual(result, {kind: 'retryable', cancelRequested: false});
    assert.equal(signedOut, 1);
  } finally {
    stop();
    controller.finish(runId);
  }
});

test('RunController flushes a pending frame at stream end and stream failure', async () => {
  for (const mode of ['end', 'failure'] as const) {
    const runId = `run-flush-${mode}`;
    const frames = new TestFrames();
    const encoder = new TextEncoder();
    let pulled = false;
    const response = mode === 'end'
      ? eventResponse('id: 1\nevent: token\ndata: "delivered"\n\n')
      : new Response(new ReadableStream<Uint8Array>({
          pull(controller): void {
            if (!pulled) {
              pulled = true;
              controller.enqueue(encoder.encode(
                'id: 1\nevent: token\ndata: "delivered"\n\n',
              ));
              return;
            }
            controller.error(new Error('stream failed'));
          },
        }), {status: 200, headers: {'Content-Type': 'text/event-stream'}});
    const controller = new RunController({
      sleep: instantly,
      scheduleFrame: frames.schedule,
      cancelFrame: frames.cancel,
      fetch: (async () => response) as typeof fetch,
      getRun: async () => ({...stored('running'), answer_run_id: runId}),
    });
    controller.beginFollow(runId, false);
    const events: AnswerRunEvent[] = [];

    let reached = 0;

    const result = await controller.follow(runId, 0, (batch, lastSequence) => {
      events.push(...batch);
      reached = lastSequence;
    });

    assert.equal(result.kind, 'retryable');
    assert.deepEqual(events, [{kind: 'token', text: 'delivered'}]);
    assert.equal(reached, 1);
    assert.equal(frames.callbacks.size, 0);
    controller.finish(runId);
  }
});

test('RunController detach synchronously flushes accepted events and cancels its reader frame', async () => {
  const runId = 'run-detach-flush';
  const frames = new TestFrames();
  const encoder = new TextEncoder();
  const controller = new RunController({
    scheduleFrame: frames.schedule,
    cancelFrame: frames.cancel,
    fetch: (async () => new Response(new ReadableStream<Uint8Array>({
      start(stream): void {
        stream.enqueue(encoder.encode('id: 1\nevent: token\ndata: "accepted"\n\n'));
      },
    }), {status: 200, headers: {'Content-Type': 'text/event-stream'}})) as typeof fetch,
  });
  controller.beginFollow(runId, false);
  const events: AnswerRunEvent[] = [];
  const following = controller.follow(runId, 0, (batch) => events.push(...batch));
  while (frames.callbacks.size === 0) {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  assert.equal(frames.callbacks.size, 1);

  controller.detach();

  assert.deepEqual(events, [{kind: 'token', text: 'accepted'}]);
  assert.equal(frames.callbacks.size, 0);
  assert.equal((await following).kind, 'aborted');
});

test('RunController aborts run-owned commands when its lifecycle finishes', () => {
  const controller = new RunController();
  controller.beginFollow('run-command', false);
  const signal = controller.signalFor('run-command');

  assert.ok(signal);
  assert.equal(controller.signalFor('another-run'), null);
  controller.finish('run-command');

  assert.equal(signal.aborted, true);
  assert.equal(controller.signalFor('run-command'), null);
});

test('RunController preserves a durable cancellation request when reattaching', () => {
  const controller = new RunController();

  controller.beginFollow('run-stopping', true);

  assert.equal(controller.active, true);
  assert.equal(controller.stopping, true);
  controller.detach();
});

test('RunController distinguishes explicit cancel from detach and owns both aborts', async () => {
  let cancelCalls = 0;
  let cancelAborted = false;
  let releaseCancel!: () => void;
  const controller = new RunController({
    cancelRun: async (_runId, signal) => {
      cancelCalls += 1;
      await new Promise<void>((resolve) => {
        releaseCancel = resolve;
        signal?.addEventListener('abort', () => {
          cancelAborted = true;
          resolve();
        }, {once: true});
      });
      return stored('cancelled');
    },
  });
  controller.beginFollow('run-1', false);
  const cancel = controller.cancel();
  assert.equal(controller.stopping, true);
  assert.equal(cancelCalls, 1);

  controller.detach();
  assert.equal(controller.active, false);
  assert.equal(cancelAborted, false, 'detaching the reader must not undo the durable cancel request');
  controller.disconnect();
  assert.equal(cancelAborted, true);
  releaseCancel();
  await cancel;
});

test('RunController keeps an earlier durable cancellation independent from a later Stop', async () => {
  const requests = new Map<string, {
    signal: AbortSignal;
    reject: (reason: Error) => void;
  }>();
  const controller = new RunController({
    cancelRun: (runId, signal) => new Promise<ConversationTurn>((_resolve, reject) => {
      assert.ok(signal);
      requests.set(runId, {signal, reject});
      signal.addEventListener(
        'abort',
        () => reject(new DOMException('Aborted', 'AbortError')),
        {once: true},
      );
    }),
  });

  controller.beginFollow('run-a', false);
  const cancelA = controller.cancel();
  controller.detach();
  controller.beginFollow('run-b', false);
  const cancelB = controller.cancel();

  assert.equal(requests.get('run-a')?.signal.aborted, false);
  assert.equal(requests.get('run-b')?.signal.aborted, false);
  requests.get('run-a')?.reject(new Error('temporary failure'));
  await cancelA;
  assert.equal(controller.stopping, true, 'run A failure must not clear run B stopping state');

  controller.disconnect();
  assert.equal(requests.get('run-b')?.signal.aborted, true);
  await cancelB;
});

test('RunController reads reasoning frames and coalesces them like tokens, in wire order', async () => {
  const runId = 'run-reasoning';
  const frames = new TestFrames();
  const controller = new RunController({
    scheduleFrame: frames.schedule,
    cancelFrame: frames.cancel,
    fetch: (async () => eventResponse([
      'id: 1\nevent: reasoning\ndata: "Let me "\n\n',
      'id: 2\nevent: reasoning\ndata: "check the filing."\n\n',
      'id: 3\nevent: token\ndata: "The fee "\n\n',
      'id: 4\nevent: reasoning\ndata: "One more thought."\n\n',
      'id: 5\nevent: done\ndata: {"status":"cancelled","presentation":null}\n\n',
    ].join(''))) as typeof fetch,
  });
  controller.beginFollow(runId, false);
  const events: AnswerRunEvent[] = [];

  const result = await controller.follow(runId, 0, (batch) => events.push(...batch));

  assert.equal(result.kind, 'terminal');
  // The frame data is a JSON string like a token's, and a run of reasoning deltas is one event.
  // A switch between the two channels keeps the order a reader saw, and never merges across it.
  assert.deepEqual(events, [
    {kind: 'reasoning', text: 'Let me check the filing.'},
    {kind: 'token', text: 'The fee '},
    {kind: 'reasoning', text: 'One more thought.'},
    {kind: 'done', payload: {status: 'cancelled', presentation: null}},
  ]);
  assert.equal(frames.callbacks.size, 0);
  controller.finish(runId);
});

test('only a page fact states something: streamed words and reasoning do not', () => {
  assert.equal(statesSomething([{kind: 'token', text: 'words'}]), false);
  assert.equal(statesSomething([{kind: 'reasoning', text: 'thought'}]), false);
  assert.equal(
    statesSomething([
      {kind: 'reasoning', text: 'thought'},
      {kind: 'token', text: 'words'},
    ]),
    false,
  );
  assert.equal(
    statesSomething([
      {kind: 'reasoning', text: 'thought'},
      {kind: 'progress', payload: {phase: 'preparing'}},
    ]),
    true,
  );
  assert.equal(statesSomething([{kind: 'reset'}]), true);
});

test('RunController backs off a lost stream for about a minute, and leaves an unreadable Run to be reconnected', async () => {
  const pauses: number[] = [];
  let attempts = 0;
  const controller = new RunController({
    sleep: async (ms) => { pauses.push(ms); },
    fetch: (async () => {
      attempts += 1;
      // A rejected fetch and the statuses a failing server or a busy one answers are all lost connections.
      if (attempts % 3 === 0) throw new TypeError('Failed to fetch');
      return new Response('', {status: attempts % 3 === 1 ? 503 : 429});
    }) as typeof fetch,
    getRun: async () => { throw new TypeError('Failed to fetch'); },
  });
  controller.beginFollow('run-lost', false);

  const result = await controller.follow('run-lost', 0, () => {});

  assert.deepEqual(result, {kind: 'retryable', cancelRequested: false});
  assert.deepEqual(pauses, [500, 1000, 2000, 4000, 8000, 15_000, 15_000, 15_000]);
  assert.equal(attempts, pauses.length + 1);
  controller.finish('run-lost');
});

test('RunController starts its backoff again after any new event', async () => {
  const pauses: number[] = [];
  const responses = [
    new Response('', {status: 503}),
    new Response('', {status: 503}),
    eventResponse('id: 1\nevent: token\ndata: "Hello"\n\n'),
    eventResponse('id: 2\nevent: done\ndata: {"status":"cancelled","presentation":null}\n\n'),
  ];
  const controller = new RunController({
    sleep: async (ms) => { pauses.push(ms); },
    fetch: (async () => responses.shift()!) as typeof fetch,
  });
  controller.beginFollow('run-progress', false);

  assert.equal((await controller.follow('run-progress', 0, () => {})).kind, 'terminal');

  assert.deepEqual(pauses, [500, 1000, 500]);
  controller.finish('run-progress');
});

test('RunController waits while the browser is offline without spending tries, then goes on', async () => {
  const connectivity = network();
  const pauses: number[] = [];
  const headers: string[] = [];
  const responses = [
    eventResponse('id: 1\nevent: token\ndata: "Hello"\n\n'),
    eventResponse('id: 2\nevent: done\ndata: {"status":"cancelled","presentation":null}\n\n'),
  ];
  const controller = new RunController({
    connectivity,
    sleep: async (ms) => { pauses.push(ms); },
    fetch: (async (_input, init) => {
      headers.push(new Headers(init?.headers).get('Last-Event-ID') ?? '');
      const response = responses.shift()!;
      connectivity.drop();
      return response;
    }) as typeof fetch,
  });
  controller.beginFollow('run-offline', false);
  const following = controller.follow('run-offline', 0, () => {});
  while (connectivity.waiting === 0) await new Promise((resolve) => setTimeout(resolve, 0));
  assert.deepEqual(headers, [''], 'nothing is tried while the browser says it is offline');

  connectivity.restore();

  assert.equal((await following).kind, 'terminal');
  assert.deepEqual(headers, ['', '1']);
  assert.deepEqual(pauses, []);
  assert.equal(connectivity.waiting, 0);
  controller.finish('run-offline');
});

test('only a Run the server no longer holds is an error; an expired stream of a live one is retryable', async () => {
  const follow = async (getRun: () => Promise<ConversationTurn>): Promise<unknown> => {
    const controller = new RunController({
      fetch: (async () => new Response('', {status: 410})) as typeof fetch,
      getRun,
    });
    controller.beginFollow('run-gone', false);
    const result = await controller.follow('run-gone', 0, () => {});
    controller.finish('run-gone');
    return result;
  };

  assert.deepEqual(
    await follow(async () => { throw new ApiError(404, {detail: null, errorType: 'not_found', errorKind: null}); }),
    {kind: 'error', message: SERVICE_ERROR_TEXT},
  );
  assert.deepEqual(
    await follow(async () => ({...stored('running'), cancelRequested: true})),
    {kind: 'retryable', cancelRequested: true},
  );
  assert.deepEqual(
    await follow(async () => { throw new ApiError(500, {detail: null, errorType: 'internal', errorKind: null}); }),
    {kind: 'retryable', cancelRequested: false},
  );
});

test('RunController says when a stop request did not get through, and can be asked again', async () => {
  const controller = new RunController({
    cancelRun: async () => { throw new TypeError('Failed to fetch'); },
  });
  controller.beginFollow('run-unstopped', false);

  assert.equal(await controller.cancel(), false);
  assert.equal(controller.stopping, false);
  controller.detach();
});

test('RunController parses and delivers human_wait and human_wait_resolved SSE events in order', async () => {
  const runId = 'run-human-wait';
  const controller = new RunController({
    sleep: instantly,
    fetch: (async () => eventResponse([
      'id: 1\nevent: human_wait\ndata: {"wait_id":"w-1","wait_kind":"ask_user","prompt":{"question":"Proceed?","options":["Yes","No"],"allow_free_text":true},"expires_at":"2026-12-27T00:00:00Z"}\n\n',
      'id: 2\nevent: human_wait_resolved\ndata: {"wait_id":"w-1","wait_kind":"ask_user"}\n\n',
      'id: 3\nevent: done\ndata: {"status":"cancelled","presentation":null}\n\n',
    ].join(''))) as typeof fetch,
  });
  controller.beginFollow(runId, false);
  const events: AnswerRunEvent[] = [];

  const result = await controller.follow(runId, 0, (batch) => events.push(...batch));

  assert.equal(result.kind, 'terminal');
  assert.deepEqual(events, [
    {
      kind: 'human_wait',
      wait: {
        waitId: 'w-1',
        waitKind: 'ask_user',
        prompt: {
          question: 'Proceed?',
          options: ['Yes', 'No'],
          allowFreeText: true,
          url: null,
          reason: null,
        },
        expiresAt: '2026-12-27T00:00:00Z',
      },
    },
    {
      kind: 'human_wait_resolved',
      resolved: {waitId: 'w-1', waitKind: 'ask_user'},
    },
    {kind: 'done', payload: {status: 'cancelled', presentation: null}},
  ]);
  controller.finish(runId);
});

test('RunController rejects concurrent follow() calls immediately instead of hanging', async () => {
  const controller = new RunController({
    fetch: (async (_input, init) => new Response(new ReadableStream<Uint8Array>({
      start(stream): void {
        init?.signal?.addEventListener('abort', () => {
          try { stream.close(); } catch { /* already closed */ }
        }, {once: true});
      },
    }), {status: 200, headers: {'Content-Type': 'text/event-stream'}})) as typeof fetch,
  });
  controller.beginFollow('run-1', false);
  const first = controller.follow('run-1', 0, () => {});
  const duplicateSame = await controller.follow('run-1', 0, () => {});
  const duplicateOther = await controller.follow('run-2', 0, () => {});

  assert.deepEqual(duplicateSame, {kind: 'aborted'});
  assert.deepEqual(duplicateOther, {kind: 'aborted'});

  controller.detach();
  assert.deepEqual(await first, {kind: 'aborted'});
});

test('RunController stops delivering boundary events after re-entrant detach() inside onBatch', async () => {
  const frames = new TestFrames();
  const controller = new RunController({
    scheduleFrame: frames.schedule,
    cancelFrame: frames.cancel,
    fetch: (async () => eventResponse([
      'id: 1\nevent: token\ndata: "before"\n\n',
      'id: 2\nevent: done\ndata: {"status":"succeeded","presentation":null}\n\n',
    ].join(''))) as typeof fetch,
  });
  controller.beginFollow('run-reentrant-detach', false);
  const batches: Array<readonly AnswerRunEvent[]> = [];

  const result = await controller.follow('run-reentrant-detach', 0, (batch) => {
    batches.push(batch);
    controller.detach();
  });

  assert.deepEqual(result, {kind: 'aborted'});
  assert.deepEqual(batches, [[{kind: 'token', text: 'before'}]]);
});

test('RunController supports re-entrant beginFollow() inside onStateChange and survives throwing onBatch', async () => {
  const reattached: {signal: AbortSignal | null} = {signal: null};
  let detachCount = 0;
  const controller = new RunController({
    onStateChange: () => {
      if (!controller.active && detachCount === 0) {
        detachCount += 1;
        reattached.signal = controller.beginFollow('run-2', false);
      }
    },
  });

  controller.beginFollow('run-1', false);
  controller.detach();

  assert.ok(reattached.signal !== null && !reattached.signal.aborted);
  assert.equal(controller.active, true);
  assert.equal(controller.runId, 'run-2');
  controller.detach();

  // A throwing onBatch during detach still aborts, resolves follow(), and keeps the controller usable.
  const frames = new TestFrames();
  const encoder = new TextEncoder();
  const faulty = new RunController({
    scheduleFrame: frames.schedule,
    cancelFrame: frames.cancel,
    fetch: (async () => new Response(new ReadableStream<Uint8Array>({
      start(stream): void {
        stream.enqueue(encoder.encode('id: 1\nevent: token\ndata: "boom"\n\n'));
      },
    }), {status: 200, headers: {'Content-Type': 'text/event-stream'}})) as typeof fetch,
  });
  const sig = faulty.beginFollow('run-throw', false);
  assert.ok(sig);
  const following = faulty.follow('run-throw', 0, () => { throw new Error('sink failed'); });
  while (frames.callbacks.size === 0) await new Promise((resolve) => setTimeout(resolve, 0));

  assert.throws(() => faulty.detach(), /sink failed/);
  assert.equal(sig.aborted, true);
  assert.deepEqual(await following, {kind: 'aborted'});
  assert.equal(faulty.active, false);
  assert.ok(faulty.beginFollow('run-recovered', false));
  faulty.detach();
});
