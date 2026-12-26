// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {test} from 'node:test';
import assert from 'node:assert/strict';

import {
  isTurnMounted,
  sameTurnWindow,
  TURN_PLACEHOLDER_MIN_PX,
  TURN_WINDOW_PAD,
  visibleTurnWindow,
} from './turn-window.ts';

test('short conversations stay fully mounted', () => {
  const window = visibleTurnWindow({
    count: 5,
    heights: [100, 100, 100, 100, 100],
    scrollTop: 0,
    viewportHeight: 400,
    alwaysOn: new Set(),
  });
  assert.equal(window.start, 0);
  assert.equal(window.end, 4);
  assert.deepEqual(window.extra, []);
  assert.deepEqual([...window.mounted], [0, 1, 2, 3, 4]);
});

test('keeps live turns mounted without collapsing virtualization across the gap', () => {
  const count = TURN_WINDOW_PAD * 2 + 80;
  const heights = Array.from({length: count}, () => 100);
  const window = visibleTurnWindow({
    count,
    heights,
    scrollTop: 0,
    viewportHeight: 200,
    alwaysOn: new Set([count - 1]),
  });
  assert.equal(window.start, 0);
  assert.ok(window.end >= TURN_WINDOW_PAD);
  assert.ok(window.end < count - 1, 'visible window must not stretch all the way to the live tail');
  assert.deepEqual(window.extra, [count - 1]);
  assert.equal(isTurnMounted(window, 0), true);
  assert.equal(isTurnMounted(window, window.end), true);
  assert.equal(isTurnMounted(window, window.end + 1), false, 'turns in the gap stay virtualized');
  assert.equal(isTurnMounted(window, count - 2), false, 'turns just before the live tail stay virtualized');
  assert.equal(isTurnMounted(window, count - 1), true, 'the live turn stays mounted');
});

test('uses placeholder height when a turn has not been measured', () => {
  const window = visibleTurnWindow({
    count: 80,
    heights: [],
    scrollTop: TURN_PLACEHOLDER_MIN_PX * 40,
    viewportHeight: TURN_PLACEHOLDER_MIN_PX * 2,
    alwaysOn: new Set(),
  });
  assert.ok(window.start >= 40 - TURN_WINDOW_PAD - 2);
  assert.ok(window.start <= 40);
  assert.ok(window.end >= 42);
});

test('sameTurnWindow compares range and extra indices accurately', () => {
  const a = visibleTurnWindow({
    count: 100,
    heights: Array.from({length: 100}, () => 100),
    scrollTop: 0,
    viewportHeight: 200,
    alwaysOn: new Set([99]),
  });
  const b = visibleTurnWindow({
    count: 100,
    heights: Array.from({length: 100}, () => 100),
    scrollTop: 0,
    viewportHeight: 200,
    alwaysOn: new Set([99]),
  });
  const c = visibleTurnWindow({
    count: 100,
    heights: Array.from({length: 100}, () => 100),
    scrollTop: 0,
    viewportHeight: 200,
    alwaysOn: new Set([98]),
  });
  assert.equal(sameTurnWindow(a, b), true);
  assert.equal(sameTurnWindow(a, c), false);
});
