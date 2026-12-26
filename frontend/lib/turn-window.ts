// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Visible index window for conversation turns.
 *
 *  Returns the padded viewport range `[start, end]` plus any out-of-range `alwaysOn` indices
 *  (e.g. a live streaming turn) without stretching `[start, end]` across the gap — so scrolling
 *  to the top of a long conversation during a live Run stays virtualized.
 */

export const TURN_WINDOW_PAD = 20;
export const TURN_PLACEHOLDER_MIN_PX = 96;

interface TurnWindowInput {
  readonly count: number;
  readonly heights: readonly number[];
  readonly scrollTop: number;
  readonly viewportHeight: number;
  readonly alwaysOn: ReadonlySet<number>;
}

export interface TurnWindow {
  readonly start: number;
  readonly end: number;
  /** Out-of-range `alwaysOn` indices, sorted ascending. */
  readonly extra: readonly number[];
  /** Complete set of mounted indices: `[start, end] ∪ extra`. */
  readonly mounted: ReadonlySet<number>;
}

export const EMPTY_TURN_WINDOW: TurnWindow = {
  start: 0,
  end: -1,
  extra: [],
  mounted: new Set(),
};

export function isTurnMounted(window: TurnWindow, index: number): boolean {
  return (index >= window.start && index <= window.end) || window.mounted.has(index);
}

export function sameTurnWindow(left: TurnWindow, right: TurnWindow): boolean {
  if (left.start !== right.start || left.end !== right.end) return false;
  if (left.extra.length !== right.extra.length) return false;
  for (let i = 0; i < left.extra.length; i += 1) {
    if (left.extra[i] !== right.extra[i]) return false;
  }
  return true;
}

function heightAt(heights: readonly number[], index: number): number {
  const value = heights[index];
  return value > 0 ? value : TURN_PLACEHOLDER_MIN_PX;
}

function makeWindow(start: number, end: number, extra: readonly number[]): TurnWindow {
  const mounted = new Set<number>();
  for (let index = start; index <= end; index += 1) mounted.add(index);
  for (const index of extra) mounted.add(index);
  return {start, end, extra, mounted};
}

export function visibleTurnWindow(input: TurnWindowInput): TurnWindow {
  const {count, heights, scrollTop, viewportHeight, alwaysOn} = input;
  if (count <= 0) return EMPTY_TURN_WINDOW;
  if (count <= TURN_WINDOW_PAD * 2 + alwaysOn.size) {
    return makeWindow(0, count - 1, []);
  }
  const viewTop = Math.max(0, scrollTop);
  const viewBottom = viewTop + Math.max(1, viewportHeight);
  let acc = 0;
  let first = 0;
  let last = count - 1;
  let sawFirst = false;
  for (let index = 0; index < count; index += 1) {
    const top = acc;
    acc += heightAt(heights, index);
    if (!sawFirst && acc > viewTop) {
      first = index;
      sawFirst = true;
    }
    if (top < viewBottom) last = index;
  }
  const start = Math.max(0, first - TURN_WINDOW_PAD);
  const end = Math.min(count - 1, last + TURN_WINDOW_PAD);
  const extra: number[] = [];
  for (const index of alwaysOn) {
    if (index < 0 || index >= count) continue;
    if (index < start || index > end) extra.push(index);
  }
  extra.sort((a, b) => a - b);
  return makeWindow(start, end, extra);
}
