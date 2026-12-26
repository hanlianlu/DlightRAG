// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import test from 'node:test';
import type {ReactiveController, ReactiveControllerHost} from 'lit';
import type {ActivityMessage, ActivityPage} from '../api/conversations.ts';
import {RUN_AGENT} from './agent-id.ts';
import {
  formatCompactTokens,
  formatToolArgs,
  TrajectoryController,
  usagePills,
  type ActivityReader,
} from './trajectory-controller.ts';

function fakeHost(): ReactiveControllerHost & {updates: number; connect(): void; disconnect(): void} {
  const controllers: ReactiveController[] = [];
  return {
    updates: 0,
    updateComplete: Promise.resolve(true),
    addController(controller) { controllers.push(controller); },
    removeController(controller) {
      const idx = controllers.indexOf(controller);
      if (idx >= 0) controllers.splice(idx, 1);
    },
    requestUpdate() { this.updates += 1; },
    connect() { for (const c of controllers) c.hostConnected?.(); },
    disconnect() { for (const c of controllers) c.hostDisconnected?.(); },
  };
}

function makeMessage(sequence: number, text = `step ${sequence}`): ActivityMessage {
  return {
    sequence,
    role: 'assistant',
    content: text,
    agent: RUN_AGENT,
    agentLabel: null,
    snippet: '',
    toolCalls: [],
    toolCallId: '',
    name: '',
    isError: false,
    at: '2026-10-05T12:00:00Z',
    reasoning: '',
  };
}

test('token and argument formatting helpers produce compact human-readable strings', () => {
  assert.equal(formatCompactTokens(950), '950');
  assert.equal(formatCompactTokens(4200), '4.2k');
  assert.equal(formatCompactTokens(1_500_000), '1.5M');
  assert.equal(formatCompactTokens(-1), null);
  assert.deepEqual(usagePills({input_tokens: 4200, cached_tokens: 2100, output_tokens: 310}), [
    '4.2k in',
    '2.1k cached',
    '310 out',
  ]);
  assert.equal(formatToolArgs('{"a":1}'), '{\n  "a": 1\n}');
});

test('TrajectoryController jumps directly to a deep historical sequence via anchored cursor in 1 request', async () => {
  const host = fakeHost();
  host.connect();
  const cursors: Array<string | null> = [];
  const source: ActivityReader = {
    runId: 'run-deep',
    activity: async (_agent, cursor): Promise<ActivityPage> => {
      cursors.push(cursor);
      if (cursor === null) {
        return {
          messages: Array.from({length: 20}, (_, i) => makeMessage(981 + i)),
          nextCursor: '981',
          running: false,
        };
      }
      const before = Number(cursor);
      const start = Math.max(1, before - 20);
      return {
        messages: Array.from({length: before - start}, (_, i) => makeMessage(start + i)),
        nextCursor: start > 1 ? String(start) : null,
        running: false,
      };
    },
  };

  const controller = new TrajectoryController(host);
  await controller.load(source, null);
  assert.equal(controller.messages[0]?.sequence, 981);

  // Jump straight from sequence 981..1000 to sequence 12 (previously failed after 5-page cap).
  const started = controller.ensureSequenceLoaded(12);
  assert.equal(started, true);
  await new Promise((resolve) => setTimeout(resolve, 10));

  assert.equal(cursors.length, 2, 'only initial head read + one anchored jump read');
  assert.equal(cursors[1], '27', 'anchored fetch asks for before = wanted + 15');
  assert.equal(controller.messages.some((m) => m.sequence === 12), true);
  assert.equal(controller.hasNewer, true, 'discarding newer tail messages sets hasNewer');
  host.disconnect();
});

test('TrajectoryController disables local-only filtering, suppresses since() polls, supports forward re-anchor/head reload, and jumpToLatest when hasNewer is true', async () => {
  const host = fakeHost();
  host.connect();
  const activityCalls: Array<{cursor: string | null; filter: string | undefined}> = [];
  let sinceCalls = 0;
  const source: ActivityReader = {
    runId: 'run-anchored',
    activity: async (_agent, cursor, _signal, filter): Promise<ActivityPage> => {
      activityCalls.push({cursor, filter});
      if (cursor === null) {
        return {
          messages: Array.from({length: 20}, (_, i) => makeMessage(981 + i)),
          nextCursor: '981',
          running: true,
        };
      }
      const before = Number(cursor);
      const start = Math.max(1, before - 20);
      return {
        messages: Array.from({length: before - start}, (_, i) => makeMessage(start + i)),
        nextCursor: start > 1 ? String(start) : null,
        running: true,
      };
    },
    since: async () => {
      sinceCalls += 1;
      return {messages: [], nextCursor: null, running: true};
    },
  };

  const controller = new TrajectoryController(host, {followIntervalMs: 25});
  await controller.load(source, null);
  assert.equal(controller.hasNewer, false);

  // Jump far back to sequence 5 -> lands on [1..19] with nextCursor=null (no older pages) and hasNewer=true!
  assert.equal(controller.ensureSequenceLoaded(5), true);
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(controller.hasNewer, true);
  assert.equal(controller.pager.hasOlder, false);

  // Refresh / live follow while hasNewer === true must NEVER call since(olderMax).
  controller.refresh(false);
  await new Promise((resolve) => setTimeout(resolve, 60));
  assert.equal(sinceCalls, 0, 'never polls since(olderMax) while anchored in earlier window');

  // Forward jump to a middle sequence (500 > newest=19, far below head=1000) re-anchors cleanly.
  assert.equal(controller.ensureSequenceLoaded(500), true);
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(controller.messages.some((m) => m.sequence === 500), true);
  assert.equal(controller.hasNewer, true);

  // Forward jump near the head (995 > newest) reloads from head and clears hasNewer!
  assert.equal(controller.ensureSequenceLoaded(995), true);
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(controller.messages.some((m) => m.sequence === 995), true);
  assert.equal(controller.hasNewer, false);

  // Jump back to 5 again (hasOlder=false, hasNewer=true), then selectFilter('failed'):
  // must fetch from server instead of local-only filtering because newer steps were discarded!
  assert.equal(controller.ensureSequenceLoaded(5), true);
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(controller.hasNewer, true);
  assert.equal(controller.pager.hasOlder, false);

  const beforeFilterCalls = activityCalls.length;
  controller.selectFilter('failed');
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(activityCalls.length, beforeFilterCalls + 1, 'selectFilter fetches from server when hasNewer is true');
  assert.equal(activityCalls.at(-1)?.filter, 'failed');
  assert.equal(controller.hasNewer, false);

  // Anchor again and verify jumpToLatest() reloads head and clears hasNewer.
  controller.selectFilter('all');
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(controller.ensureSequenceLoaded(5), true);
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(controller.hasNewer, true);
  await controller.jumpToLatest();
  assert.equal(controller.hasNewer, false);
  assert.equal(controller.messages.some((m) => m.sequence === 1000), true);
  host.disconnect();
});

test('TrajectoryController memoizes projections across unchanged inputs and invalidates when locale changes', () => {
  const host = fakeHost();
  const controller = new TrajectoryController(host);
  const messages = [makeMessage(1, 'hello'), makeMessage(2, 'world')];
  const controls: readonly [] = [];

  const first = controller.project({
    messages,
    objective: '',
    running: false,
    controls,
    brief: '',
    locale: 'en',
  });
  const second = controller.project({
    messages,
    objective: '',
    running: false,
    controls,
    brief: '',
    locale: 'en',
  });
  assert.equal(first, second, 'identical inputs and locale return the exact same memoized projection');

  const localized = controller.project({
    messages,
    objective: '',
    running: false,
    controls,
    brief: '',
    locale: 'zh',
  });
  assert.notEqual(localized, first, 'changing locale invalidates memoized projection');

  const third = controller.project({
    messages: [...messages, makeMessage(3, 'new')],
    objective: '',
    running: false,
    controls,
    brief: '',
    locale: 'zh',
  });
  assert.notEqual(third, localized);
  assert.equal(third.steps.length, 3);
});
