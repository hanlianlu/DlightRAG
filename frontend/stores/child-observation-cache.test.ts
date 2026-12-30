// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import {test} from 'node:test';

import type {ActivityPage, ChildObservation} from '../api/conversations.ts';
import {KeptTraces} from './child-observation-cache.ts';
import type {TracesSource} from './traces-source.ts';

function observation(childSessionId: string, status: string, words = 10): ChildObservation {
  return {
    run_id: 'run-1',
    child: {childSessionId, status},
    transcript: [{role: 'assistant', content: 'x'.repeat(words)}],
    controls: [],
    questions: [],
    result: null,
  } as unknown as ChildObservation;
}

function countingSource(reads: Record<string, number>, status = 'succeeded'): TracesSource {
  return {
    runId: 'run-1',
    mainAgent: () => ({childSessionId: 'main'}),
    presentation: () => null,
    page: async () => ({children: [], next_cursor: null}),
    observe: async (childSessionId: string) => {
      reads[childSessionId] = (reads[childSessionId] ?? 0) + 1;
      return observation(childSessionId, status);
    },
    activity: async (agent: string | null) => {
      reads[`page:${agent ?? 'main'}`] = (reads[`page:${agent ?? 'main'}`] ?? 0) + 1;
      return {messages: [{role: 'assistant', content: 'y'.repeat(10)}], next_before: null, running: false} as unknown as ActivityPage;
    },
    control: async () => ({}) as never,
    reply: async () => ({}) as never,
  } as unknown as TracesSource;
}

const signal = new AbortController().signal;

/** A Run's source as the page keeps it, with room for as much as `budgetBytes` of pages. */
function cachedSource(source: TracesSource, budgetBytes?: number) {
  return new KeptTraces().sourceFor('run-1', () => source, budgetBytes);
}

test('a settled child is read once, however often the reader returns to it', async () => {
  const reads: Record<string, number> = {};
  const source = cachedSource(countingSource(reads));

  await source.observe('child-a', signal);
  await source.observe('child-a', signal);
  await source.observe('child-a', signal);

  assert.equal(reads['child-a'], 1);
});

test('a child still running is never kept: every look reads it again', async () => {
  const reads: Record<string, number> = {};
  const source = cachedSource(countingSource(reads, 'running'));

  await source.observe('child-a', signal);
  await source.observe('child-a', signal);

  assert.equal(reads['child-a'], 2);
});

test('two readers asking at once share one read', async () => {
  const reads: Record<string, number> = {};
  const source = cachedSource(countingSource(reads));

  await Promise.all([source.observe('child-a', signal), source.observe('child-a', signal)]);

  assert.equal(reads['child-a'], 1);
});

test('warming a child reads it before anyone asks', async () => {
  const reads: Record<string, number> = {};
  const source = cachedSource(countingSource(reads));

  source.warm('child-b');
  await new Promise((resolve) => setTimeout(resolve, 0));
  await source.observe('child-b', signal);

  assert.equal(reads['child-b'], 1);
});

test('the budget evicts the least recently read child, never the one just read', async () => {
  const reads: Record<string, number> = {};
  const source = cachedSource(countingSource(reads), 900);

  await source.observe('child-a', signal);
  await source.observe('child-b', signal);
  await source.observe('child-c', signal); // over budget: child-a goes
  await source.observe('child-a', signal);

  assert.equal(reads['child-a'], 2, 'the evicted child is read again');
  assert.equal(reads['child-c'], 1, 'the child read last is still kept');
});

test('a transcript page is kept too: the heavy read is what a reader comes back for', async () => {
  const reads: Record<string, number> = {};
  const source = cachedSource(countingSource(reads));

  await source.activity('child-a', null, signal);
  await source.activity('child-a', null, signal);

  assert.equal(reads['page:child-a'], 1);
});

test('any transcript page with running === true is never cached, while settled pages are kept', async () => {
  let running = true;
  let headReads = 0;
  let olderReads = 0;
  const liveSource = {
    ...countingSource({}, 'running'),
    activity: async (_agent: string | null, cursor: string | null) => {
      if (cursor === null) {
        headReads += 1;
        return {
          messages: headReads === 1
            ? [{sequence: 1, role: 'user', content: 'first prompt'}]
            : [
                {sequence: 1, role: 'user', content: 'first prompt'},
                {sequence: 2, role: 'assistant', content: 'now with tools'},
              ],
          nextCursor: null,
          running,
        } as unknown as ActivityPage;
      }
      olderReads += 1;
      return {
        messages: [{sequence: 1, role: 'user', content: 'older'}],
        nextCursor: null,
        running,
      } as unknown as ActivityPage;
    },
  } as unknown as TracesSource;
  const source = cachedSource(liveSource);

  const first = await source.activity(null, null, signal);
  const second = await source.activity(null, null, signal);
  assert.equal(headReads, 2, 'live head page is re-read while running');
  assert.equal(first.messages.length, 1);
  assert.equal(second.messages.length, 2);

  // Pages with running === true are never cached even with a non-null cursor (live counts/running stay fresh).
  await source.activity(null, '10', signal);
  await source.activity(null, '10', signal);
  assert.equal(olderReads, 2, 'older page with running === true is not cached');

  // Once settled (running === false), both head and older cursor pages are cached cleanly.
  running = false;
  await source.activity(null, null, signal);
  await source.activity(null, null, signal);
  assert.equal(headReads, 3);
  await source.activity(null, '10', signal);
  await source.activity(null, '10', signal);
  assert.equal(olderReads, 3);
});

test('the page on screen survives a budget a prefetch of another child blows', async () => {
  const reads: Record<string, number> = {};
  const source = cachedSource(countingSource(reads), 1200);

  await source.observe('child-a', signal); // the reader is looking at a
  source.warm('child-b'); // the pointer visits b, which does not become what is on screen
  await new Promise((resolve) => setTimeout(resolve, 0));
  await source.observe('child-b', signal);
  await source.observe('child-a', signal); // back to what was on screen

  assert.equal(reads['child-a'], 1, 'the child on screen was kept');
});

test('signing out reaches the pages a dock still holds, and the read it still had coming', async () => {
  const reads: Record<string, number> = {};
  const kept = new KeptTraces();
  const held = kept.sourceFor('run-1', () => countingSource(reads));

  await held.observe('child-a', signal);
  await held.activity('child-a', null, signal);
  await held.observe('child-a', signal);
  await held.activity('child-a', null, signal);
  assert.deepEqual(
    {child: reads['child-a'], page: reads['page:child-a']},
    {child: 1, page: 1},
    'a held source answers from what it kept',
  );

  kept.forget();

  await held.observe('child-a', signal);
  await held.activity('child-a', null, signal);
  assert.deepEqual(
    {child: reads['child-a'], page: reads['page:child-a']},
    {child: 2, page: 2},
    'a source that predates the sign-out served the last reader its pages',
  );

  // A read still in the air when the sign-out lands belongs to the reader who left.
  const land: Array<() => void> = [];
  const slow = kept.sourceFor('run-slow', () => ({
    ...countingSource(reads),
    observe: (childSessionId: string) =>
      new Promise((resolve) => {
        reads[childSessionId] = (reads[childSessionId] ?? 0) + 1;
        land.push(() => resolve(observation(childSessionId, 'succeeded')));
      }),
  } as unknown as TracesSource));

  const leftBehind = slow.observe('child-b', signal);
  kept.forget();
  land.shift()!();
  await leftBehind;

  const next = slow.observe('child-b', signal);
  assert.equal(reads['child-b'], 2, 'the read in flight when the sign-out landed stayed with the reader who left');
  land.shift()!();
  await next;
});

test('a Run keeps one source however often its dock opens, and only the last few Runs keep any', () => {
  const kept = new KeptTraces();
  let built = 0;
  const build = (): TracesSource => { built += 1; return countingSource({}); };

  const first = kept.sourceFor('run-1', build);
  assert.equal(kept.sourceFor('run-1', build), first, 'reopening the dock built another source');
  assert.equal(built, 1);

  kept.sourceFor('run-2', build);
  kept.sourceFor('run-3', build);
  kept.sourceFor('run-4', build); // the fourth Run pushes out the one read longest ago: run-1
  assert.equal(built, 4);
  assert.notEqual(kept.sourceFor('run-1', build), first, 'the oldest Run still held its source');
  assert.equal(built, 5);
});

test('activity forwards filter to the underlying source and caches each filter separately', async () => {
  const calls: Array<{agent: string | null; cursor: string | null; filter: string | undefined}> = [];
  const filteredSource = {
    ...countingSource({}, 'succeeded'),
    activity: async (agent: string | null, cursor: string | null, _signal: AbortSignal, filter?: string) => {
      calls.push({agent, cursor, filter});
      const label = filter && filter !== 'all' ? filter : 'all';
      return {
        messages: [{sequence: 1, role: 'assistant', content: `slice:${label}:${cursor ?? 'head'}`}],
        nextCursor: null,
        running: false,
      } as unknown as ActivityPage;
    },
  } as unknown as TracesSource;
  const source = cachedSource(filteredSource);

  const allHead = await source.activity(null, null, signal);
  const allExplicit = await source.activity(null, null, signal, 'all');
  const failedHead = await source.activity(null, null, signal, 'failed');
  const failedHeadAgain = await source.activity(null, null, signal, 'failed');
  const toolsOlder = await source.activity(null, '40', signal, 'tools');
  const failedOlder = await source.activity(null, '40', signal, 'failed');

  assert.equal(allHead.messages[0]?.content, 'slice:all:head');
  assert.equal(allExplicit.messages[0]?.content, 'slice:all:head');
  assert.equal(failedHead.messages[0]?.content, 'slice:failed:head');
  assert.equal(failedHeadAgain.messages[0]?.content, 'slice:failed:head');
  assert.equal(toolsOlder.messages[0]?.content, 'slice:tools:40');
  assert.equal(failedOlder.messages[0]?.content, 'slice:failed:40');

  assert.deepEqual(calls, [
    {agent: null, cursor: null, filter: undefined},
    {agent: null, cursor: null, filter: 'failed'},
    {agent: null, cursor: '40', filter: 'tools'},
    {agent: null, cursor: '40', filter: 'failed'},
  ]);
});

test('roster page showing a child running or with a changed operationId invalidates cached observation and pages', async () => {
  const reads: Record<string, number> = {};
  let childStatus = 'succeeded';
  let childOp = 'op-1';
  const base = {
    ...countingSource(reads, 'succeeded'),
    page: async () => ({
      runId: 'run-1',
      run: {status: 'running', startedAt: null, finishedAt: null},
      children: [{childSessionId: 'child-a', status: childStatus, operationId: childOp}],
      nextCursor: null,
    }),
    observe: async (childSessionId: string) => {
      reads[childSessionId] = (reads[childSessionId] ?? 0) + 1;
      return {
        runId: 'run-1',
        child: {childSessionId, status: 'succeeded', operationId: childOp},
        controls: [],
        questions: [],
        result: null,
      } as unknown as ChildObservation;
    },
    activity: async (agent: string | null) => {
      const key = `page:${agent ?? 'main'}`;
      reads[key] = (reads[key] ?? 0) + 1;
      return {
        messages: [{sequence: 1, role: 'assistant', content: `op:${childOp}`}],
        nextCursor: null,
        running: false,
      } as unknown as ActivityPage;
    },
  } as unknown as TracesSource;
  const source = cachedSource(base);

  // Initial settled reads populate both observation and activity page caches.
  await source.page(null, signal);
  await source.observe('child-a', signal);
  await source.activity('child-a', null, signal);
  await source.observe('child-a', signal);
  await source.activity('child-a', null, signal);
  assert.equal(reads['child-a'], 1);
  assert.equal(reads['page:child-a'], 1);

  // Roster now reports child-a is running -> invalidates both observation and transcript page caches.
  childStatus = 'running';
  await source.page(null, signal);
  await source.observe('child-a', signal);
  await source.activity('child-a', null, signal);
  assert.equal(reads['child-a'], 2);
  assert.equal(reads['page:child-a'], 2);

  // Child settles under a new operationId -> roster detects operationId change and invalidates again.
  childStatus = 'succeeded';
  childOp = 'op-2';
  await source.page(null, signal);
  const refreshed = await source.activity('child-a', null, signal);
  await source.observe('child-a', signal);
  assert.equal(reads['child-a'], 3);
  assert.equal(reads['page:child-a'], 3);
  assert.equal(refreshed.messages[0]?.content, 'op:op-2');
});

test('KeptTraces caches entryDetail, overview, roster page, and live SWR activity snapshots across panel reopens and clears all on sign-out', async () => {
  let detailReads = 0;
  let overviewReads = 0;
  const kept = new KeptTraces();
  const source = kept.sourceFor('run-swr', () => ({
    ...countingSource({}, 'running'),
    page: async () => ({
      run: {status: 'running', startedAt: null, finishedAt: null},
      children: [],
      nextCursor: null,
    }),
    overview: async () => {
      overviewReads += 1;
      return {
        runId: 'run-swr',
        totals: {steps: overviewReads, kinds: {}, decisions: 0, marks: {failed: 0, degraded: 0, repeated: 0, redirect: 0, review: 0}, toolTimeMs: 0},
        agents: [],
        findings: [],
        findingsTotal: 0,
        usage: null,
      };
    },
    activity: async () => ({
      messages: [{sequence: 1, role: 'assistant', content: 'step 1'}],
      nextCursor: null,
      running: true,
    }) as unknown as ActivityPage,
    since: async (_agent: string | null, sequence: number) => ({
      messages: sequence === 1 ? [{sequence: 2, role: 'assistant', content: 'step 2'}] : [],
      nextCursor: null,
      running: true,
    }) as unknown as ActivityPage,
    entryDetail: async (_agent: string | null, sequence: number) => {
      detailReads += 1;
      return {
        sequence,
        role: 'assistant',
        content: '',
        at: null,
        reasoning: null,
        stopReason: null,
        toolCalls: [{id: 'c1', name: 'bash', arguments: {command: 'ls'}, argumentError: null}],
        usage: null,
      };
    },
  } as unknown as TracesSource));

  assert.equal(source.peekOverview?.(), null);
  assert.equal(source.peekPage?.(), null);
  assert.equal(source.peekActivity?.(null), null);
  assert.equal(source.peekEntryDetail?.(null, 1), null);

  await source.overview(signal);
  await source.page(null, signal);
  await source.activity(null, null, signal);
  await source.since?.(null, 1, signal);

  assert.equal(source.peekOverview?.()?.totals.steps, 1);
  assert.equal(source.peekPage?.()?.run?.status, 'running');
  assert.equal(source.peekActivity?.(null)?.messages.length, 2, 'live SWR snapshot merges since() deltas');

  const d1 = await source.entryDetail?.(null, 1, signal);
  const d2 = await source.entryDetail?.(null, 1, signal);
  assert.equal(detailReads, 1, 'immutable entry detail is cached across clicks and panel reopens');
  assert.deepEqual(d1, d2);
  assert.equal(source.peekEntryDetail?.(null, 1)?.sequence, 1);

  kept.forget();
  assert.equal(source.peekOverview?.(), null);
  assert.equal(source.peekPage?.(), null);
  assert.equal(source.peekActivity?.(null), null);
  assert.equal(source.peekEntryDetail?.(null, 1), null);
});
