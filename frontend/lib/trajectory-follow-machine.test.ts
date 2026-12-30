// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import test from 'node:test';
import {TrajectoryFollowController} from './trajectory-follow-machine.ts';

test('TrajectoryFollowController schedules ticks, debounces recent pokes, and transitions to idle when inactive', async () => {
  let clock = 1_000;
  let active = true;
  const polls: boolean[] = [];

  const follow = new TrajectoryFollowController({
    followMs: 30,
    now: () => clock,
    shouldFollow: (forceActive) => active || forceActive,
    canPoll: () => true,
    poll: async (forceTranscript) => {
      polls.push(forceTranscript);
      active = false;
    },
  });

  assert.equal(follow.state, 'idle');
  follow.markFresh();
  follow.schedule();
  assert.equal(follow.state, 'scheduled');

  // While clock has not advanced by followMs / 2, firing timer re-arms without polling.
  await new Promise((resolve) => setTimeout(resolve, 45));
  assert.equal(polls.length, 0);
  assert.equal(follow.state, 'scheduled');

  // Once the debounce window passes, the next timer tick executes one scheduled poll and returns to idle.
  clock += 50;
  await new Promise((resolve) => setTimeout(resolve, 50));
  assert.deepEqual(polls, [false]);
  assert.equal(follow.state, 'idle');
  follow.stop();
});

test('TrajectoryFollowController queues mid-poll pokes without aborting the in-flight poll', async () => {
  const releases: Array<() => void> = [];
  const calls: Array<{forceTranscript: boolean; aborted: boolean}> = [];

  const follow = new TrajectoryFollowController({
    followMs: 5_000,
    shouldFollow: () => false,
    canPoll: () => true,
    poll: (forceTranscript, signal) => new Promise<void>((resolve) => {
      const record = {forceTranscript, aborted: false};
      calls.push(record);
      signal.addEventListener('abort', () => {
        record.aborted = true;
        resolve();
      }, {once: true});
      releases.push(resolve);
    }),
  });

  const first = follow.pollNow(false);
  assert.equal(follow.state, 'polling');
  assert.equal(calls.length, 1);

  const second = follow.pollNow(true);
  assert.equal(follow.state, 'pollingQueued');
  assert.equal(calls[0]?.aborted, false, 'mid-poll poke must never cancel the in-flight read');

  // Finishing the first poll immediately triggers the queued follow-up without waiting for a timer.
  releases.shift()?.();
  await first;
  assert.equal(calls.length, 2);
  assert.equal(calls[1]?.forceTranscript, true);
  assert.equal(follow.state, 'polling');

  releases.shift()?.();
  await second;
  assert.equal(follow.state, 'idle');
});

test('TrajectoryFollowController stop atomically aborts in-flight poll, clears queued follow-up, and resolves waiters', async () => {
  let aborted = false;
  let calls = 0;

  const follow = new TrajectoryFollowController({
    followMs: 5_000,
    shouldFollow: () => true,
    canPoll: () => true,
    poll: (_forceTranscript, signal) => new Promise<void>((resolve) => {
      calls += 1;
      signal.addEventListener('abort', () => {
        aborted = true;
        resolve();
      }, {once: true});
    }),
  });

  const first = follow.pollNow(true);
  const queued = follow.pollNow(true);
  assert.equal(follow.state, 'pollingQueued');

  follow.stop();

  assert.equal(follow.state, 'idle');
  assert.equal(aborted, true);
  await Promise.all([first, queued]);
  assert.equal(calls, 1, 'queued follow-up must never start after stop');
});

test('TrajectoryFollowController treats schedule(true) as strictly one-shot and stops on rejected polls or closed views', async () => {
  let clock = 1_000;
  let polls = 0;
  let followAllowed = true;

  const follow = new TrajectoryFollowController({
    followMs: 25,
    now: () => clock,
    shouldFollow: (forceActive) => followAllowed && forceActive,
    canPoll: () => true,
    canFollow: () => followAllowed,
    poll: async () => {
      polls += 1;
      throw new Error('transient poll failure');
    },
  });

  // schedule(true) triggers exactly one poll, then returns to idle (never looping infinitely).
  follow.schedule(true);
  clock += 50;
  await new Promise((resolve) => setTimeout(resolve, 80));
  assert.equal(polls, 1);
  assert.equal(follow.state, 'idle');

  // After returning to idle, an explicit pollNow does not inherit stale forceActive=true.
  await follow.pollNow(true);
  clock += 50;
  await new Promise((resolve) => setTimeout(resolve, 60));
  assert.equal(polls, 2);
  assert.equal(follow.state, 'idle');

  // Closing the view (`canFollow() === false`) rejects queued pokes immediately.
  followAllowed = false;
  follow.schedule(true);
  assert.equal(follow.state, 'idle');
  follow.stop();
});
