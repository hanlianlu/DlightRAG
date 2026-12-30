// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import test from 'node:test';
import type {
  ConversationHistory,
  ConversationPage,
  ConversationSummary,
} from '../api/conversations.ts';
import {ApiError} from '../api/wire.ts';
import {ConversationStore, type ConversationApi} from './conversation-store.ts';

function summary(id: string, updated = '2026-08-20T00:00:00Z'): ConversationSummary {
  return {
    conversationId: id,
    title: id,
    createdAt: '2026-08-19T00:00:00Z',
    updatedAt: updated,
    forkedFromConversationId: null,
    forkedFromTitle: null,
    schedule: null,
    goalPhase: null,
    goalObjective: null,
  };
}

function history(id: string): ConversationHistory {
  return {conversation: summary(id), turns: [], commands: [], messages: [], independent: false, nextCursor: null};
}

function page(items: ConversationSummary[], nextCursor: string | null = null): ConversationPage {
  return {items, nextCursor: nextCursor};
}

function turn(number: number) {
  return {
    turnId: `turn-${number}`,
    turnNumber: number,
    answerRunId: `run-${number}`,
    submissionId: `submission-${number}`,
    status: 'succeeded' as const,
    cancelRequested: false,
    userText: `Question ${number}`,
    assistantText: `Answer ${number}`,
    userAttachments: [],
    steeringMessages: [],
    presentation: null,
    usage: {},
    errorKind: null,
    errorMessage: null,
    answerSequence: null,
    feedback: null,
    createdAt: '2026-08-20T00:00:00Z',
  };
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return {promise, resolve, reject};
}

function api(overrides: Partial<ConversationApi> = {}): ConversationApi {
  return {
    list: async () => page([]),
    history: async (id) => history(id),
    rename: async (id, title) => ({...summary(id), title}),
    delete: async () => {},
    deleteAll: async () => {},
    ...overrides,
  };
}

test('new chat is answerable without inventing or restoring a conversation id', () => {
  const store = new ConversationStore(api());

  store.openNew();

  assert.equal(store.viewState, 'new');
  assert.equal(store.canAnswer, true);
  assert.equal(store.answerConversationId, null);
  assert.equal(store.activeConversationId, null);
});

test('list loading is server-owned, sorted, and observable', async () => {
  const store = new ConversationStore(api({
    list: async () => page([
      summary('older'),
      summary('newer', '2026-08-21T00:00:00Z'),
    ]),
  }));
  let changes = 0;
  store.subscribe(() => { changes += 1; });

  await store.loadList();

  assert.deepEqual(store.conversations.map((item) => item.conversationId), ['newer', 'older']);
  assert.equal(store.listState, 'ready');
  assert.ok(changes >= 2);
});

test('load older coalesces overlap and appends deduped deterministic pages', async () => {
  const older = deferred<ConversationPage>();
  const cursors: Array<string | null> = [];
  const store = new ConversationStore(api({
    list: async (cursor) => {
      cursors.push(cursor);
      if (cursor === null) {
        return page([
          summary('00000000-0000-0000-0000-000000000002'),
          summary('00000000-0000-0000-0000-000000000001'),
        ], 'older-cursor');
      }
      return older.promise;
    },
  }));
  await store.loadList();

  const firstFlight = store.loadOlder();
  const overlappingFlight = store.loadOlder();
  assert.equal(firstFlight, overlappingFlight);
  assert.equal(store.olderConversations.state, 'loading');
  older.resolve(page([
    summary('00000000-0000-0000-0000-000000000001'),
    summary('00000000-0000-0000-0000-000000000003', '2026-08-19T00:00:00Z'),
  ]));
  await firstFlight;

  assert.deepEqual(cursors, [null, 'older-cursor']);
  assert.deepEqual(store.conversations.map((item) => item.conversationId), [
    '00000000-0000-0000-0000-000000000002',
    '00000000-0000-0000-0000-000000000001',
    '00000000-0000-0000-0000-000000000003',
  ]);
  assert.equal(store.olderConversations.hasOlder, false);
  assert.equal(store.olderConversations.state, 'idle');
});

test('load older errors preserve loaded rows and remain retryable', async () => {
  let olderAttempts = 0;
  const store = new ConversationStore(api({
    list: async (cursor) => {
      if (cursor === null) return page([summary('new')], 'older-cursor');
      olderAttempts += 1;
      if (olderAttempts === 1) throw new ApiError(503, {detail: 'down'});
      return page([summary('old', '2026-08-19T00:00:00Z')]);
    },
  }));
  await store.loadList();

  await store.loadOlder();
  assert.deepEqual(store.conversations.map((item) => item.conversationId), ['new']);
  assert.equal(store.olderConversations.state, 'error');
  await store.loadOlder();

  assert.deepEqual(store.conversations.map((item) => item.conversationId), ['new', 'old']);
  assert.equal(store.olderConversations.state, 'idle');
});

test('reload cancels an older-page request and replaces it with a fresh first page', async () => {
  let firstPages = 0;
  let olderAborted = false;
  const store = new ConversationStore(api({
    list: async (cursor, signal) => {
      if (cursor === null) {
        firstPages += 1;
        return firstPages === 1
          ? page([summary('first')], 'older-cursor')
          : page([summary('reloaded')]);
      }
      return await new Promise<ConversationPage>((_resolve, reject) => {
        signal?.addEventListener('abort', () => {
          olderAborted = true;
          reject(new DOMException('Aborted', 'AbortError'));
        }, {once: true});
      });
    },
  }));
  await store.loadList();
  const older = store.loadOlder();

  await store.loadList();
  await older;

  assert.equal(olderAborted, true);
  assert.deepEqual(store.conversations.map((item) => item.conversationId), ['reloaded']);
  assert.equal(store.olderConversations.state, 'idle');
});

test('dispose aborts a pending page without applying late state', async () => {
  let aborted = false;
  const store = new ConversationStore(api({
    list: async (cursor, signal) => {
      if (cursor === null) return page([summary('first')], 'older-cursor');
      return await new Promise<ConversationPage>((_resolve, reject) => {
        signal?.addEventListener('abort', () => {
          aborted = true;
          reject(new DOMException('Aborted', 'AbortError'));
        }, {once: true});
      });
    },
  }));
  await store.loadList();
  const older = store.loadOlder();

  store.dispose();
  await older;

  assert.equal(aborted, true);
  assert.deepEqual(store.conversations.map((item) => item.conversationId), ['first']);
});

test('microsecond timestamps and UUID ties retain exact newest-first order', async () => {
  const store = new ConversationStore(api({
    list: async () => page([
      summary('00000000-0000-0000-0000-000000000001', '2026-08-20T00:00:00Z'),
      summary('00000000-0000-0000-0000-000000000002', '2026-08-20T00:00:00.000001Z'),
      summary('00000000-0000-0000-0000-000000000003', '2026-08-20T00:00:00.000001Z'),
    ]),
  }));

  await store.loadList();

  assert.deepEqual(store.conversations.map((item) => item.conversationId), [
    '00000000-0000-0000-0000-000000000003',
    '00000000-0000-0000-0000-000000000002',
    '00000000-0000-0000-0000-000000000001',
  ]);
});

test('opening a route drops a superseded history response', async () => {
  const first = deferred<ConversationHistory>();
  const second = deferred<ConversationHistory>();
  const store = new ConversationStore(api({
    history: async (id) => id === 'first' ? first.promise : second.promise,
  }));

  const openingFirst = store.open('first');
  const openingSecond = store.open('second');
  first.resolve(history('first'));
  second.resolve(history('second'));

  assert.equal(await openingFirst, 'stale');
  assert.equal(await openingSecond, 'ready');
  assert.equal(store.activeConversationId, 'second');
  assert.equal(store.history?.conversation.conversationId, 'second');
});

test('reopening a previously loaded conversation renders cached history immediately while revalidating', async () => {
  let firstRevalidate: ReturnType<typeof deferred<ConversationHistory>> | null = null;
  let firstCalls = 0;
  const store = new ConversationStore(api({
    history: async (id) => {
      if (id === 'one') {
        firstCalls += 1;
        if (firstCalls === 1) {
          return {...history('one'), turns: [turn(1)]};
        }
        firstRevalidate = deferred<ConversationHistory>();
        return firstRevalidate.promise;
      }
      return {...history('two'), turns: [turn(1)]};
    },
  }));

  await store.open('one');
  await store.open('two');

  const reopen = store.open('one');
  // Cached view is immediately ready without flashing a loading state while the network refreshes.
  assert.equal(store.viewState, 'ready');
  assert.equal(store.activeConversationId, 'one');
  assert.deepEqual(store.history?.turns.map((item) => item.turnNumber), [1]);

  firstRevalidate!.resolve({...history('one'), turns: [turn(1), turn(2)]});
  assert.equal(await reopen, 'ready');
  assert.deepEqual(store.history?.turns.map((item) => item.turnNumber), [1, 2]);
});

test('message history traverses 205 turns by prepend with coalescing and overlap dedup', async () => {
  const calls: Array<string | null> = [];
  const store = new ConversationStore(api({
    history: async (id, cursor) => {
      calls.push(cursor ?? null);
      const pages: Record<string, {start: number; end: number; next: string | null}> = {
        recent: {start: 166, end: 205, next: 'before-166'},
        'before-166': {start: 126, end: 166, next: 'before-126'},
        'before-126': {start: 86, end: 125, next: 'before-86'},
        'before-86': {start: 46, end: 85, next: 'before-46'},
        'before-46': {start: 1, end: 45, next: null},
      };
      const page = pages[cursor ?? 'recent']!;
      return {
        conversation: summary(id),
        turns: Array.from(
          {length: page.end - page.start + 1},
          (_, index) => turn(page.start + index),
        ),
        commands: [], messages: [], independent: false,
        nextCursor: page.next,
      };
    },
  }));
  await store.open('one');

  const first = store.loadOlderMessages();
  const coalesced = store.loadOlderMessages();
  assert.equal(first, coalesced);
  await first;
  while (store.olderMessages.hasOlder) await store.loadOlderMessages();

  assert.equal(store.history?.turns.length, 205);
  assert.deepEqual(store.history?.turns.map((item) => item.turnNumber),
    Array.from({length: 205}, (_, index) => index + 1));
  assert.deepEqual(calls, [null, 'before-166', 'before-126', 'before-86', 'before-46']);
});

test('a recent refresh replaces a disconnected loaded range and restores its older cursor', async () => {
  let request = 0;
  const store = new ConversationStore(api({
    history: async (id) => {
      request += 1;
      return {
        conversation: summary(id),
        turns: request === 1
          ? Array.from({length: 40}, (_, index) => turn(index + 1))
          : Array.from({length: 40}, (_, index) => turn(index + 51)),
        commands: [], messages: [], independent: false,
        nextCursor: request === 1 ? null : 'before-51',
      };
    },
  }));
  await store.open('one');

  await store.refreshActive();

  assert.deepEqual(
    store.history?.turns.map((item) => item.turnNumber),
    Array.from({length: 40}, (_, index) => index + 51),
  );
  assert.equal(store.olderMessages.hasOlder, true);
  assert.equal(store.history?.nextCursor, 'before-51');
});

for (const asked of ['before', 'during'] as const) {
  for (const landing of ['refresh first', 'older page first'] as const) {
    test(`a background refresh keeps an older page asked for ${asked} it (${landing})`, async () => {
      let recentRequests = 0;
      const refresh = deferred<ConversationHistory>();
      const older = deferred<ConversationHistory>();
      let olderSignal: AbortSignal | undefined;
      const store = new ConversationStore(api({
        history: async (id, cursor, _limit, signal) => {
          if (cursor === null) {
            recentRequests += 1;
            if (recentRequests === 1) {
              return {conversation: summary(id), turns: [turn(41), turn(42)], commands: [], messages: [], independent: false, nextCursor: 'before-41'};
            }
            return refresh.promise;
          }
          olderSignal = signal;
          return older.promise;
        },
      }));
      await store.open('one');

      let olderLoad: Promise<void>;
      let refreshing: Promise<unknown>;
      if (asked === 'before') {
        olderLoad = store.loadOlderMessages();
        refreshing = store.refreshActive();
      } else {
        refreshing = store.refreshActive();
        olderLoad = store.loadOlderMessages();
      }
      const landRefresh = async (): Promise<void> => {
        refresh.resolve({conversation: summary('one'), turns: [turn(42), turn(43)], commands: [], messages: [], independent: false, nextCursor: 'before-42'});
        assert.equal(await refreshing, 'ready');
      };
      const landOlder = async (): Promise<void> => {
        older.resolve({conversation: summary('one'), turns: [turn(40)], commands: [], messages: [], independent: false, nextCursor: null});
        await olderLoad;
      };
      if (landing === 'refresh first') {
        await landRefresh();
        assert.equal(store.olderMessages.state, 'loading', 'the older page is still on its way');
        await landOlder();
      } else {
        await landOlder();
        await landRefresh();
      }

      assert.equal(olderSignal?.aborted, false);
      assert.deepEqual(store.history?.turns.map((item) => item.turnNumber), [40, 41, 42, 43]);
      assert.equal(store.history?.nextCursor, null);
      assert.equal(store.olderMessages.hasOlder, false);
      assert.equal(store.olderMessages.outcome, 'loaded');
    });
  }
}

test('a refresh that cannot join the loaded range drops the older page it was extending', async () => {
  let recentRequests = 0;
  const refresh = deferred<ConversationHistory>();
  const older = deferred<ConversationHistory>();
  let olderSignal: AbortSignal | undefined;
  const store = new ConversationStore(api({
    history: async (id, cursor, _limit, signal) => {
      if (cursor === null) {
        recentRequests += 1;
        if (recentRequests === 1) {
          return {conversation: summary(id), turns: [turn(41), turn(42)], commands: [], messages: [], independent: false, nextCursor: 'before-41'};
        }
        return refresh.promise;
      }
      olderSignal = signal;
      return older.promise;
    },
  }));
  await store.open('one');

  const refreshing = store.refreshActive();
  const olderLoad = store.loadOlderMessages();
  refresh.resolve({conversation: summary('one'), turns: [turn(90), turn(91)], commands: [], messages: [], independent: false, nextCursor: 'before-90'});
  await refreshing;
  older.resolve({conversation: summary('one'), turns: [turn(40)], commands: [], messages: [], independent: false, nextCursor: null});
  await olderLoad;

  assert.equal(olderSignal?.aborted, true);
  assert.deepEqual(store.history?.turns.map((item) => item.turnNumber), [90, 91]);
  assert.equal(store.olderMessages.state, 'idle');
  assert.equal(store.olderMessages.hasOlder, true);
  assert.equal(store.history?.nextCursor, 'before-90');
});

test('missing and malformed route ids share one unavailable state', async () => {
  for (const status of [404, 422]) {
    const store = new ConversationStore(api({
      history: async () => { throw new ApiError(status, {detail: 'hidden'}); },
    }));

    assert.equal(await store.open('opaque'), 'unavailable');
    assert.equal(store.viewState, 'unavailable');
    assert.equal(store.canAnswer, false);
    assert.equal(store.activeConversationId, 'opaque');
  }
});

test('adopting an atomically created conversation updates routing state without viewport revision', () => {
  const store = new ConversationStore(api());
  store.openNew();
  const before = store.viewRevision;

  store.adoptCreatedConversation(summary('created'));

  assert.equal(store.activeConversationId, 'created');
  assert.equal(store.answerConversationId, 'created');
  assert.equal(store.viewRevision, before);
  assert.deepEqual(store.conversations.map((item) => item.conversationId), ['created']);
});

for (const onScreen of ['loaded history', 'live answer of an adopted conversation'] as const) {
  test(`background refresh preserves the visible view on transient failure (${onScreen})`, async () => {
    let fail = false;
    const store = new ConversationStore(api({
      history: async (id) => {
        if (fail) throw new ApiError(503, {detail: 'down'});
        return history(id);
      },
    }));
    if (onScreen === 'loaded history') {
      await store.open('one');
    } else {
      store.adoptCreatedConversation(summary('one'));
    }
    const before = store.viewRevision;
    fail = true;

    assert.equal(await store.refreshActive(), 'error');
    assert.equal(store.viewState, 'ready');
    assert.equal(store.answerConversationId, 'one');
    assert.equal(store.history?.conversation.conversationId, onScreen === 'loaded history' ? 'one' : undefined);
    assert.equal(store.viewRevision, before);
  });
}

test('rename updates and reorders an already loaded summary', async () => {
  const store = new ConversationStore(api({
    list: async () => page([
      summary('one', '2026-08-19T00:00:00Z'),
      summary('two', '2026-08-20T00:00:00Z'),
    ]),
    rename: async (id, title) => ({
      ...summary(id, '2026-08-21T00:00:00Z'),
      title,
    }),
  }));
  await store.loadList();

  assert.equal(await store.rename('one', 'renamed'), 'ok');
  assert.deepEqual(store.conversations.map((item) => item.conversationId), ['one', 'two']);
  assert.equal(store.conversations[0]?.title, 'renamed');
});

test('opening a conversation keeps what its list row said of the Schedule that wrote it and where it was forked from', async () => {
  const written = {...summary('one'), schedule: {scheduleId: 'schedule-1', name: 'Weekly review'}, forkedFromTitle: 'Parent'};
  const store = new ConversationStore(api({
    list: async () => page([written]),
    // A history page names its conversation as a head, which knows neither.
    history: async (id) => ({...history(id), conversation: {...summary(id, '2026-08-22T00:00:00Z'), title: 'Retitled'}}),
  }));
  await store.loadList();

  await store.open('one');

  const row = store.conversations[0];
  assert.equal(row?.title, 'Retitled');
  assert.deepEqual(row?.schedule, {scheduleId: 'schedule-1', name: 'Weekly review'});
  assert.equal(row?.forkedFromTitle, 'Parent');
});

test('refreshing a conversation after clearing its goal overwrites stale goalPhase and goalObjective with null', async () => {
  const withGoal: ConversationSummary = {
    ...summary('one'),
    goalPhase: 'active',
    goalObjective: 'Track quarterly filing updates',
    forkedFromTitle: 'Parent',
  };
  const clearedHead: ConversationSummary = {
    ...summary('one', '2026-08-22T00:00:00Z'),
    goalPhase: null,
    goalObjective: null,
  };
  const store = new ConversationStore(api({
    list: async () => page([withGoal]),
    history: async (id) => ({...history(id), conversation: clearedHead}),
  }));
  await store.loadList();
  assert.equal(store.conversations[0]?.goalPhase, 'active');
  assert.equal(store.conversations[0]?.goalObjective, 'Track quarterly filing updates');

  await store.open('one');

  const updated = store.conversations[0];
  assert.equal(updated?.goalPhase, null);
  assert.equal(updated?.goalObjective, null);
  assert.equal(updated?.forkedFromTitle, 'Parent', 'lineage still preserved from list row');
});

test('rename validation errors do not masquerade as missing conversations', async () => {
  const store = new ConversationStore(api({
    list: async () => page([summary('one')]),
    rename: async () => { throw new ApiError(422, {detail: 'invalid title'}); },
  }));
  await store.loadList();

  assert.equal(await store.rename('one', ''), 'error');
  assert.deepEqual(store.conversations.map((item) => item.conversationId), ['one']);
});

test('an aborted mutation settles pending state without applying local changes', async () => {
  let receivedSignal: AbortSignal | undefined;
  const store = new ConversationStore(api({
    list: async () => page([summary('one')]),
    deleteAll: async (signal) => {
      receivedSignal = signal;
      await new Promise<void>((_resolve, reject) => {
        signal?.addEventListener('abort', () => {
          reject(new DOMException('Aborted', 'AbortError'));
        }, {once: true});
      });
    },
  }));
  await store.loadList();
  const controller = new AbortController();

  const deletion = store.deleteAll(controller.signal);
  assert.equal(store.mutationPending, true);
  controller.abort();

  assert.equal(await deletion, 'error');
  assert.equal(receivedSignal, controller.signal);
  assert.equal(store.mutationPending, false);
  assert.deepEqual(store.conversations.map((item) => item.conversationId), ['one']);
});

test('delete mutates the server before removing the local summary', async () => {
  const calls: string[] = [];
  const store = new ConversationStore(api({
    list: async () => page([summary('one')]),
    delete: async (id) => { calls.push(id); },
  }));
  await store.loadList();

  assert.equal(await store.delete('one'), 'ok');
  assert.deepEqual(calls, ['one']);
  assert.deepEqual(store.conversations, []);
  assert.equal(store.mutationPending, false);
});

test('a deletion refused because another change is under way leaves the conversation still loading to finish', async () => {
  const reading = deferred<ConversationHistory>();
  const renamed = deferred<ConversationSummary>();
  const sent: string[] = [];
  const store = new ConversationStore(api({
    history: () => reading.promise,
    rename: () => renamed.promise,
    delete: async (id) => { sent.push(`delete ${id}`); },
    deleteAll: async () => { sent.push('delete all'); },
  }));
  const opening = store.open('one');
  const renaming = store.rename('one', 'Another title');
  assert.equal(store.mutationPending, true);

  assert.equal(await store.delete('one'), 'error');
  assert.equal(await store.deleteAll(), 'error');
  assert.deepEqual(sent, [], 'a refused deletion was sent');

  // The read that fills the view was not ended by the refusals, so it still lands: the view is not left
  // saying it is loading with nothing to say it stopped.
  reading.resolve(history('one'));
  assert.equal(await opening, 'ready');
  assert.equal(store.viewState, 'ready');
  renamed.resolve({...summary('one'), title: 'Another title'});
  assert.equal(await renaming, 'ok');
});

test('a deletion that goes ahead ends the read filling the view for the conversation it deletes', async () => {
  const reading = deferred<ConversationHistory>();
  const store = new ConversationStore(api({history: () => reading.promise}));
  const opening = store.open('one');

  assert.equal(await store.delete('one'), 'ok');
  reading.resolve(history('one'));

  assert.equal(await opening, 'stale', 'the read of a conversation just deleted was drawn');
  assert.equal(store.viewState, 'unavailable');
});

test('a read that fails after the view has moved on is as stale as one that succeeds', async () => {
  const slow = deferred<ConversationHistory>();
  const later = deferred<ConversationHistory>();
  const reads = [slow, later];
  const store = new ConversationStore(api({history: () => reads.shift()!.promise}));

  const failing = store.open('one');
  const replacing = store.open('two');
  later.resolve(history('two'));
  assert.equal(await replacing, 'ready');
  slow.reject(new ApiError(500));

  assert.equal(await failing, 'stale');
  assert.equal(store.viewState, 'ready');
  assert.equal(store.activeConversationId, 'two');
});

function message(id: string, sequence: number, direction: 'received' | 'sent' = 'received') {
  return {
    messageId: id,
    sequence,
    direction,
    otherConversationId: 'other',
    otherTitle: 'Other',
    text: `Text of ${id}`,
    wake: false,
    createdAt: '2026-08-20T00:00:00Z',
  };
}

test('messages between conversations join the loaded range once and in order across pages', async () => {
  const pages = new Map<string | null, ConversationHistory>([
    [null, {
      ...history('one'), turns: [turn(10)], nextCursor: 'before-10',
      messages: [message('m-9', 9), message('m-12', 12, 'sent')],
    }],
    ['before-10', {
      ...history('one'), turns: [turn(5)], nextCursor: null,
      // The page that holds the older turns holds the older messages, and one of them again.
      messages: [message('m-3', 3), message('m-9', 9)],
    }],
  ]);
  const store = new ConversationStore(api({
    history: async (_id, cursor) => pages.get(cursor ?? null) ?? history('one'),
  }));

  await store.open('one');
  assert.deepEqual(store.messages.map((item) => item.messageId), ['m-9', 'm-12']);
  await store.loadOlderMessages();
  assert.deepEqual(store.messages.map((item) => item.messageId), ['m-3', 'm-9', 'm-12']);

  // A refresh that joins the loaded range keeps what was read and adds what arrived.
  pages.set(null, {
    ...history('one'), turns: [turn(10)], nextCursor: 'before-10',
    messages: [message('m-9', 9), message('m-12', 12, 'sent'), message('m-14', 14)],
  });
  await store.refreshActive();
  assert.deepEqual(store.messages.map((item) => item.messageId), ['m-3', 'm-9', 'm-12', 'm-14']);
});

test('an in-flight rename resolving after reset() never repopulates cleared conversations', async () => {
  const pending = deferred<ConversationSummary>();
  const store = new ConversationStore(api({
    rename: () => pending.promise,
  }));
  store.upsertSummary(summary('c1', '2026-08-20T00:00:00Z'));

  const renaming = store.rename('c1', 'New title');
  assert.equal(store.mutationPending, true);

  store.reset();
  assert.equal(store.conversations.length, 0);
  assert.equal(store.mutationPending, false);

  pending.resolve({...summary('c1', '2026-08-20T00:01:00Z'), title: 'New title'});
  assert.equal(await renaming, 'error');
  assert.equal(store.conversations.length, 0, 'pre-sign-out rename must not repopulate store');
  assert.equal(store.mutationPending, false);
});
