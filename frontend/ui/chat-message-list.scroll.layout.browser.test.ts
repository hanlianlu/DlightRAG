// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** A long answer with a file card, drawn by the shipped stylesheets in a column as short as the page's:
 *  the conversation area is the one scroller. The answer's own box is no scroller, though it ends with the
 *  delivery record's "Details" control, whose invisible hit target reaches past its box (that overflow once
 *  made the answer column a vertical scroller of its own); a table wider than the column scrolls in a box
 *  of its own and never the text around it; and the file card is reached whole by scrolling the one area. */

import {expect} from '@esm-bundle/chai';
import {setViewport} from '@web/test-runner-commands';
import type {AnswerArtifact} from '../api/conversations.ts';
import type {ChatTurnView} from '../lib/chat-views.ts';
import type {DlChatMessageList} from './chat-message-list.ts';
import './chat-message-list.ts';

const originalViewport = {width: window.innerWidth, height: window.innerHeight};

afterEach(async () => {
  document.body.replaceChildren();
  await setViewport(originalViewport);
});

const artifact: AnswerArtifact = {
  resourceId: 'artifact-report',
  mediaType: 'text/markdown',
  label: 'Report',
  filename: 'report.md',
  byteSize: 20,
  digest: 'a'.repeat(64),
  presentation: 'markdown',
  status: 'available',
  uri: 'dlightrag://answer/run-1/artifacts/artifact-report',
  width: null,
  height: null,
  dataUrl: '/web/api/answer/run-1/artifacts/artifact-report',
  downloadUrl: '/web/api/answer/run-1/artifacts/artifact-report?download=1',
  presentationUrl: '/web/api/answer/run-1/artifacts/artifact-report/presentation',
  issue: null,
  attestation: {
    status: 'attested',
    skill: 'sealed-research-brief',
    verifier: 'scripts/validate_model.py',
    reason: null,
    basis: 'named_in_a_recorded_command',
    requiredReadsMissing: null,
  },
};

function longAnswerHtml(): string {
  const paragraph = (index: number): string => (
    `<p>Case ${index}: the first result ($16.99 each, 55%) is above the baseline. ${'Words that fill a line. '.repeat(12)}</p>`
  );
  const rows = Array.from({length: 12}, (_, index) => `<tr><td>Row ${index}</td><td>${index * 5}%</td></tr>`).join('');
  return [
    '<h2>Findings</h2>',
    ...Array.from({length: 20}, (_, index) => paragraph(index)),
    `<table><thead><tr><th>Case</th><th>Weight</th></tr></thead><tbody>${rows}</tbody></table>`,
    ...Array.from({length: 20}, (_, index) => paragraph(index + 20)),
  ].join('');
}

function longAnswerTurn(): ChatTurnView {
  return {
    id: 'turn-long',
    userText: 'Summarize.',
    userAttachments: [],
    runId: 'run-long',
    state: 'succeeded',
    streamText: '',
    lastEventSequence: 0,
    processEntries: [],
    presentation: {
      answerText: 'Findings',
      parts: [
        {type: 'markdown', text: 'Findings', html: longAnswerHtml(), artifact: null, evidenceImage: null, inline: false},
        {type: 'artifact', text: '', html: '', artifact, evidenceImage: null, inline: false},
      ],
      sources: [],
      evidenceImages: [],
      linkCards: [],
      artifacts: [artifact],
      artifactOutcome: {status: 'complete', issues: []},
    },
    usage: {},
    error: null,
    activity: null,
    cancelRequested: false,
    steeringMessages: [],
    toolRows: [],
    answerSequence: null,
    feedback: null,
  };
}

/** The page's chat column: the conversation list in a flex column of the page's height. */
async function mountLongAnswer(): Promise<DlChatMessageList> {
  const column = document.createElement('div');
  column.style.cssText = 'display: flex; flex-direction: column; height: 100vh; min-height: 0';
  const list = document.createElement('dl-chat-message-list') as DlChatMessageList;
  list.turns = [longAnswerTurn()];
  column.append(list);
  document.body.append(column);
  await list.updateComplete;
  return list;
}

/** Every element that shows its own vertical scrollbar: it scrolls vertically and has more to show. */
function verticalScrollers(root: Element): Element[] {
  return [...root.querySelectorAll('*')].filter((element) => {
    const {overflowY} = getComputedStyle(element);
    return (overflowY === 'auto' || overflowY === 'scroll') && element.scrollHeight > element.clientHeight;
  });
}

for (const width of [390, 800, 1440]) {
  it(`scrolls a long answer in the conversation area alone, and reaches its file card whole, at ${width}px`, async () => {
    await setViewport({width, height: 700});
    const list = await mountLongAnswer();
    const area = list.querySelector<HTMLElement>('#chat-area')!;

    expect(area.scrollHeight, 'the answer is longer than the area').to.be.greaterThan(area.clientHeight * 2);
    expect(verticalScrollers(list), 'the conversation area is the only box that scrolls').to.deep.equal([area]);
    for (const body of list.querySelectorAll('[class*="aiMessageContent"], [data-answer-part]')) {
      expect(['visible', 'clip'], 'an answer box is not a scroll container').to.include(getComputedStyle(body).overflowY);
    }

    area.scrollTop = area.scrollHeight;
    const card = list.querySelector<HTMLElement>('.answer-artifact-card')!;
    const [cardBox, areaBox] = [card.getBoundingClientRect(), area.getBoundingClientRect()];
    expect(cardBox.top, 'the card starts inside the area').to.be.at.least(areaBox.top);
    expect(cardBox.bottom, 'the card ends inside the area').to.be.at.most(areaBox.bottom);
    expect(card.scrollHeight, 'the card shows all of itself').to.be.at.most(card.clientHeight);
    expect(card.querySelector('button')!.getBoundingClientRect().bottom).to.be.at.most(areaBox.bottom);
  });
}

it('scrolls a table wider than the column in a box of its own, and never the answer around it', async () => {
  await setViewport({width: 600, height: 700});
  const list = await mountLongAnswer();
  const area = list.querySelector<HTMLElement>('#chat-area')!;
  const part = list.querySelector<HTMLElement>('[data-answer-part]')!;
  const table = part.querySelector<HTMLTableElement>('table')!;
  for (const cell of table.querySelectorAll('td, th')) (cell as HTMLElement).style.whiteSpace = 'nowrap';
  const wide = Array.from({length: 12}, () => '<td style="white-space: nowrap">A cell that does not break across lines</td>').join('');
  table.tBodies[0]!.insertAdjacentHTML('beforeend', `<tr>${wide}</tr>`);

  const box = table.parentElement!;
  expect(box.classList.contains('dl-scroll-x'), 'the table stands in a scroll box').to.equal(true);
  expect(getComputedStyle(box).overflowX).to.equal('auto');
  expect(box.scrollWidth, 'the table is wider than its box').to.be.greaterThan(box.clientWidth + 100);
  expect(box.getBoundingClientRect().width, 'the box stays in the column').to.be.at.most(part.getBoundingClientRect().width);
  expect(getComputedStyle(part).overflowX, 'the answer does not scroll sideways').to.equal('visible');
  expect(area.scrollWidth, 'nor does the page').to.be.at.most(area.clientWidth);
  expect(part.querySelectorAll('.dl-scroll-x').length, 'only the wide block is boxed').to.equal(1);
});
