// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {expect} from '@esm-bundle/chai';
import {sendKeys} from '@web/test-runner-commands';
import type {AnswerPresentation} from '../api/conversations.ts';
import type {ChatCommandView, ChatTurnView} from '../lib/chat-views.ts';
import {setLanguagePreference} from '../i18n/locale.ts';
import {catalogText} from '../lib/localized-text.ts';
import type {DlChatMessageList} from './chat-message-list.ts';
import './chat-message-list.ts';

afterEach(() => { document.body.replaceChildren(); });

function presentation(answerText: string): AnswerPresentation {
  return {
    answerText,
    parts: [],
    sources: [],
    evidenceImages: [],
    linkCards: [],
    artifacts: [],
    artifactOutcome: {status: 'complete', issues: []},
  };
}

/** One settled turn of a Schedule that watches something. */
function check(
  number: number,
  answer: string,
  overrides: Partial<ChatTurnView> = {},
): ChatTurnView {
  return {
    id: `turn-${number}`,
    userText: `[Scheduled: "Watch", 2026-12-0${number} 09:00 UTC]\n\nCheck the company.`,
    userAttachments: [],
    runId: `run-${number}`,
    state: 'succeeded',
    streamText: '',
    lastEventSequence: 0,
    processEntries: [],
    presentation: presentation(answer),
    usage: {},
    error: null,
    activity: null,
    cancelRequested: false,
    steeringMessages: [],
    toolRows: [],
    sequence: number,
    answerSequence: null,
    feedback: null,
    quiet: true,
    createdAt: `2026-12-0${number}T09:00:00Z`,
    ...overrides,
  };
}

async function mount(
  turns: readonly ChatTurnView[],
  commands: readonly ChatCommandView[] = [],
): Promise<DlChatMessageList> {
  const list = document.createElement('dl-chat-message-list') as DlChatMessageList;
  list.turns = turns;
  list.commands = commands;
  document.body.append(list);
  await list.updateComplete;
  return list;
}

const runs = (list: DlChatMessageList) => [...list.querySelectorAll<HTMLElement>('[data-quiet-run]')];
const toggle = (scope: ParentNode, kind: 'run' | 'turn') =>
  scope.querySelector<HTMLButtonElement>(`[data-quiet-toggle="${kind}"]`)!;

const told = check(4, 'The results date moved to 15 Feb.', {quiet: undefined});

it('folds consecutive quiet turns into one line that counts them, shut until it is asked for', async () => {
  const list = await mount([
    check(1, 'No change since the last check.'),
    check(2, '**No change.** Same filings.'),
    check(3, 'Nothing new.'),
  ]);

  const [run] = runs(list);
  expect(runs(list)).to.have.length(1);
  const header = toggle(run!, 'run');
  expect(header.textContent!.replace(/\s+/g, ' ').trim()).to.equal('Checked 3 times, nothing for you');
  expect(header.getAttribute('aria-expanded')).to.equal('false');
  const body = run!.querySelector<HTMLElement>('[data-quiet-list]')!;
  expect(header.getAttribute('aria-controls')).to.equal(body.id);
  expect(body.hidden).to.equal(true);
  // The turns' own answers are not drawn at all while folded.
  expect(list.querySelector('dl-answer-presentation') === null).to.equal(true);
});

it('opens the run into one line per check: when it ran and the first sentence it said, without Markdown', async () => {
  const list = await mount([
    check(1, 'No change since the last check. More words follow.'),
    check(2, '**No change.** Same filings.'),
  ]);
  const [run] = runs(list);

  toggle(run!, 'run').click();
  await list.updateComplete;

  expect(toggle(run!, 'run').getAttribute('aria-expanded')).to.equal('true');
  expect(run!.querySelector<HTMLElement>('[data-quiet-list]')!.hidden).to.equal(false);
  const rows = [...run!.querySelectorAll<HTMLElement>('[data-quiet-turn]')];
  expect(rows.map((row) => row.querySelector('[data-quiet-sentence]')!.textContent)).to.deep.equal([
    'No change since the last check.',
    'No change.',
  ]);
  expect(rows[0]!.textContent).to.match(/2026|Dec/);
  // Opening the run still draws no answer: each check opens on its own.
  expect(list.querySelector('dl-answer-presentation') === null).to.equal(true);
});

it('opens one check on its whole turn, and shuts it again', async () => {
  const list = await mount([check(1, 'Nothing new.'), check(2, 'Still nothing.')]);
  const [run] = runs(list);
  toggle(run!, 'run').click();
  await list.updateComplete;
  const row = run!.querySelectorAll<HTMLElement>('[data-quiet-turn]')[1]!;

  toggle(row, 'turn').click();
  await list.updateComplete;

  expect(toggle(row, 'turn').getAttribute('aria-expanded')).to.equal('true');
  expect(row.querySelector('dl-answer-presentation') !== null).to.equal(true);
  expect(row.textContent).to.contain('Check the company.');
  toggle(row, 'turn').click();
  await list.updateComplete;
  expect(row.querySelector('dl-answer-presentation') === null).to.equal(true);
});

it('names which check each Show and Hide opens, so a reader of the buttons alone can tell them apart', async () => {
  const list = await mount([
    check(1, 'No change since the last check.'),
    check(2, 'The filing date is still 15 Feb.'),
  ]);
  const [run] = runs(list);
  toggle(run!, 'run').click();
  await list.updateComplete;
  const [first, second] = [...run!.querySelectorAll<HTMLElement>('[data-quiet-turn]')];

  const label = (row: HTMLElement) => toggle(row, 'turn').getAttribute('aria-label')!;
  expect(label(first!)).to.match(/^Show the check .*No change since the last check\.$/);
  expect(label(second!)).to.match(/^Show the check .*The filing date is still 15 Feb\.$/);
  expect(label(first!)).to.not.equal(label(second!));
  toggle(first!, 'turn').click();
  await list.updateComplete;
  expect(label(first!)).to.match(/^Hide the check /);
  // The visible word stays the short one.
  expect(toggle(first!, 'turn').textContent!.trim()).to.equal('Hide');
});

it('is reachable and operable from the keyboard alone', async () => {
  const list = await mount([check(1, 'Nothing new.'), check(2, 'Still nothing.')]);
  const header = toggle(runs(list)[0]!, 'run');

  // Tab reaches the header, and Enter opens the run.
  await sendKeys({press: 'Tab'});
  expect(document.activeElement === header).to.equal(true);
  await sendKeys({press: 'Enter'});
  await list.updateComplete;
  expect(header.getAttribute('aria-expanded')).to.equal('true');
  // Tab goes on into the opened run, and Space opens the first check.
  await sendKeys({press: 'Tab'});
  const first = document.activeElement as HTMLElement;
  expect(first.getAttribute('data-quiet-toggle')).to.equal('turn');
  await sendKeys({press: 'Space'});
  await list.updateComplete;
  expect(first.getAttribute('aria-expanded')).to.equal('true');
  expect(first.closest('[data-quiet-turn]')!.querySelector('dl-answer-presentation') !== null).to.equal(true);
});

it('shows a turn that told the owner something as any turn is, and ends a run with it', async () => {
  const list = await mount([
    check(1, 'Nothing new.'),
    check(2, 'Still nothing.'),
    told,
    check(5, 'Quiet again.'),
  ]);

  expect(runs(list)).to.have.length(2);
  expect(toggle(runs(list)[0]!, 'run').textContent).to.contain('Checked 2 times');
  // The second run is one check: its line, with no header to count it.
  expect(runs(list)[1]!.querySelector('[data-quiet-toggle="run"]') === null).to.equal(true);
  expect(runs(list)[1]!.querySelectorAll('[data-quiet-turn]').length).to.equal(1);
  const shown = list.querySelector<HTMLElement>('[data-turn-slot][data-turn-id="turn-4"]')!;
  expect(shown.querySelector('dl-answer-presentation') !== null).to.equal(true);
});

it('does not fold a turn that is running, failed, or is no Schedule\'s', async () => {
  const list = await mount([
    check(1, 'Nothing new.', {state: 'pending', presentation: null}),
    check(2, '', {state: 'failed', presentation: null, error: catalogText('Failed', 'x')}),
    check(3, 'A person asked.', {quiet: undefined}),
  ]);

  expect(runs(list)).to.have.length(0);
  expect(list.querySelectorAll('[data-turn-slot]').length).to.equal(3);
});

it('keeps a command the server kept between two runs, and does not join them across it', async () => {
  const command: ChatCommandView = {
    kind: 'command',
    id: 'c1',
    sequence: 2.5,
    name: 'goal',
    input: '',
    result: () => 'no goal',
    tone: 'error',
  };
  const list = await mount([check(1, 'a.'), check(2, 'b.'), check(3, 'c.'), check(4, 'd.')], [
    {...command, sequence: 2.5},
  ]);

  expect(runs(list)).to.have.length(2);
  expect(list.querySelector('[data-command-id="c1"]') !== null).to.equal(true);
});

it('says its words in the language the reader switches to', async () => {
  const list = await mount([check(1, 'a.'), check(2, 'b.')]);
  const header = toggle(runs(list)[0]!, 'run');
  expect(header.textContent!.replace(/\s+/g, ' ').trim()).to.equal('Checked 2 times, nothing for you');

  try {
    await setLanguagePreference('zh');
    await list.updateComplete;
    expect(toggle(runs(list)[0]!, 'run').textContent!.replace(/\s+/g, ' ').trim())
      .to.equal('检查了 2 次，没有需要你看的');
  } finally {
    await setLanguagePreference('en');
  }
});
