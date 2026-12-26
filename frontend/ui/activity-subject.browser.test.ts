// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** A historical trace step carries the bounded subject the call reported, as plain text beside its verb. */

import {expect} from '@esm-bundle/chai';
import {waitFor} from '../testing/dom.ts';
import {activityPage, answeredTurn, roster, row, serve, sourceFor} from '../testing/traces.ts';
import {mount, restoreDockFixtures, rowFor, rows, session} from '../testing/traces-dock.ts';
import './inspector-traces.ts';

restoreDockFixtures();

it('draws the bounded tool subject beside the verb, escaped, and still shows the result excerpt', async () => {
  serve({
    page: () => roster([row('a', 'succeeded')], null, 'succeeded'),
    transcript: async () => activityPage([
      {
        role: 'assistant',
        content: '',
        tool_calls: [
          {id: 't1', name: 'search_web', subject: 'volvo <b>2026</b> tariff exposure'},
        ],
      },
      {role: 'tool', tool_call_id: 't1', name: 'search_web', content: '3 results', is_error: false},
    ]),
  });
  const dock = await mount(sourceFor('run-1', answeredTurn({state: 'succeeded'})).source as never, 900);
  await waitFor(() => rows(dock).length === 1);
  rowFor(dock, 'a').click();
  await waitFor(() => (session(dock)?.textContent ?? '').includes('volvo'));

  const step = session(dock)!.querySelector('dl-activity li')!;
  const subject = step.querySelector('[class*="subject"]');
  expect(subject?.textContent, 'the Tool-reported subject is on the step').to.equal(
    'volvo <b>2026</b> tariff exposure',
  );
  expect((session(dock)?.textContent ?? '').includes('3 results'), 'the result excerpt is unchanged').to.equal(true);
  expect(subject?.querySelector('b') === null, 'the subject is plain text, never HTML').to.equal(true);
});

it('shows earlier-steps banner and Jump to latest in dl-activity when anchored far back in history', async () => {
  serve({
    page: () => roster([], null, 'succeeded'),
    transcript: async (_agent, before) => {
      if (before === null) {
        return activityPage(
          Array.from({length: 20}, (_, i) => ({sequence: 981 + i, role: 'assistant', content: `head ${981 + i}`})),
          {nextBefore: 981, running: false, counts: {all: 1000, tools: 0, thinking: 0, failed: 0, compaction: 0}},
        );
      }
      const boundary = Number(before);
      const start = Math.max(1, boundary - 20);
      return activityPage(
        Array.from({length: boundary - start}, (_, i) => ({sequence: start + i, role: 'assistant', content: `early ${start + i}`})),
        {nextBefore: start > 1 ? start : null, running: false, counts: {all: 1000, tools: 0, thinking: 0, failed: 0, compaction: 0}},
      );
    },
  });
  const dock = await mount(sourceFor('run-1', answeredTurn({state: 'succeeded'})).source as never, 900);
  await waitFor(() => (dock.textContent ?? '').includes('head 1000'));

  const activity = dock.querySelector('dl-activity') as HTMLElement & {focusSequence: number | null; focusNonce: number};
  activity.focusSequence = 12;
  activity.focusNonce = 1;
  await waitFor(() => dock.querySelector('[data-activity-anchored="true"]') !== null);

  const scope = dock.querySelector('[data-activity-scope]')?.textContent ?? '';
  expect(scope).to.include('Showing earlier steps');
  expect(scope).to.not.include('Showing latest');

  dock.querySelector<HTMLButtonElement>('[data-jump-latest]')!.click();
  await waitFor(() => dock.querySelector('[data-activity-anchored="true"]') === null);
  await waitFor(() => (dock.textContent ?? '').includes('head 1000'));
  expect(dock.querySelector('[data-activity-scope]')?.textContent ?? '').to.include('Showing latest');
});
