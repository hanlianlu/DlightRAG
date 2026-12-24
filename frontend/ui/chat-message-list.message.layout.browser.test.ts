// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** A message between two conversations of the owner as the shipped stylesheets draw it: a card of its
 *  own between the turns it fell between, attributed, never the reader's words or an answer, with the
 *  words as plain text, and readable in both themes. */

import {expect} from '@esm-bundle/chai';
import {setViewport} from '@web/test-runner-commands';
import type {ChatMessageView, ChatTurnView} from '../lib/chat-views.ts';
import {seriousViolations} from '../testing/axe.ts';
import type {DlChatMessageList} from './chat-message-list.ts';
import './chat-message-list.ts';

afterEach(() => {
  document.body.replaceChildren();
  document.documentElement.removeAttribute('data-theme');
  document.documentElement.removeAttribute('data-color-mode');
});

function turn(id: string, sequence: number): ChatTurnView {
  return {
    id,
    userText: `Question of ${id}`,
    userAttachments: [],
    runId: `run-${id}`,
    state: 'succeeded',
    streamText: '',
    lastEventSequence: 0,
    processEntries: [],
    presentation: null,
    usage: {},
    error: null,
    activity: {kind: 'tool'},
    cancelRequested: false,
    steeringMessages: [],
    toolRows: [],
    answerSequence: null,
    feedback: null,
    sequence,
  };
}

function message(overrides: Partial<ChatMessageView> = {}): ChatMessageView {
  return {
    kind: 'message',
    id: 'message-1',
    sequence: 3,
    direction: 'received',
    otherTitle: 'Gold research',
    text: 'The case is sealed.\nSee <b>previous/case.json</b>.',
    wake: false,
    createdAt: '2026-12-18T09:00:00Z',
    ...overrides,
  };
}

async function mount(messages: readonly ChatMessageView[]): Promise<DlChatMessageList> {
  const list = document.createElement('dl-chat-message-list') as DlChatMessageList;
  list.turns = [turn('first', 2), turn('second', 6)];
  list.messages = messages;
  document.body.append(list);
  await list.updateComplete;
  return list;
}

const nodeOf = (list: DlChatMessageList, id: string): HTMLElement => (
  list.querySelector<HTMLElement>(`[data-message-id="${id}"]`)!
);

it('draws a message where it fell between the turns, attributed, and as plain text', async () => {
  const list = await mount([message()]);
  const node = nodeOf(list, 'message-1');

  const order = [...new Set(
    [...list.querySelectorAll<HTMLElement>('[data-turn-id], [data-message-id]')]
      .map((element) => element.dataset.turnId ?? element.dataset.messageId),
  )];
  expect(order, 'between the turn before it and the turn after').to.deep.equal(['first', 'message-1', 'second']);
  expect(node.textContent).to.contain('From the conversation');
  expect(node.textContent).to.contain('Gold research');
  expect(node.querySelector('time')?.getAttribute('datetime')).to.equal('2026-12-18T09:00:00Z');
  // Its words are another conversation's Agent's: markup in them is text, never an element.
  expect(node.querySelector('b') === null, 'no markup from the words').to.equal(true);
  expect(node.querySelector('.dl-quote-card-text')?.textContent).to.contain('<b>previous/case.json</b>');
  expect(node.querySelector('.dl-quote-card-text')?.textContent).to.contain('sealed.\nSee');
  expect(node.getAttribute('aria-label')).to.equal('Message from the conversation Gold research');
});

it('says which way it went, and marks one that asked for a turn', async () => {
  const list = await mount([
    message({id: 'in', sequence: 3, wake: true}),
    message({id: 'out', sequence: 4, direction: 'sent', otherTitle: null, wake: true}),
  ]);

  const received = nodeOf(list, 'in');
  const sent = nodeOf(list, 'out');
  expect(received.dataset.direction).to.equal('received');
  expect(received.querySelector('.dl-tag')?.textContent).to.equal('Asked for a turn here');
  expect(sent.dataset.direction).to.equal('sent');
  expect(sent.textContent).to.contain('To the conversation');
  expect(sent.textContent).to.contain('Untitled conversation');
  expect(sent.querySelector('.dl-tag')?.textContent).to.equal('Asked it to start a turn');
  expect(
    getComputedStyle(received).borderInlineStartColor,
    'a message that came is told from one that went by its rule',
  ).to.not.equal(getComputedStyle(sent).borderInlineStartColor);
});

it('is a card of its own, not a message of the reader and not an answer', async () => {
  const list = await mount([message()]);
  const node = nodeOf(list, 'message-1');
  const style = getComputedStyle(node);

  expect(node.closest('[data-turn-id]') === null, 'it is no turn').to.equal(true);
  expect(Number.parseFloat(style.borderInlineStartWidth), 'a rule down its leading edge').to.be.greaterThan(0);
  expect(style.backgroundColor, 'its own surface').to.not.equal('rgba(0, 0, 0, 0)');
  expect(Number.parseFloat(style.paddingTop)).to.be.greaterThan(0);
});

for (const width of [1200, 360]) {
  it(`holds its words inside the column at ${width}px`, async () => {
    await setViewport({width, height: 800});
    const list = await mount([
      message({text: `${'unbroken'.repeat(40)} ${'and some words '.repeat(40)}`}),
    ]);
    const node = nodeOf(list, 'message-1');

    expect(node.scrollWidth, 'nothing runs past the card').to.be.at.most(node.clientWidth + 1);
    const column = list.querySelector<HTMLElement>('#chat-messages')!;
    expect(node.getBoundingClientRect().right).to.be.at.most(column.getBoundingClientRect().right + 1);
  });
}

for (const mode of ['light', 'dark'] as const) {
  it(`is readable in the ${mode} theme`, async () => {
    document.documentElement.setAttribute('data-theme', mode);
    document.documentElement.setAttribute('data-color-mode', mode);
    const list = await mount([
      message({wake: true}),
      message({id: 'out', sequence: 4, direction: 'sent'}),
    ]);

    expect(await seriousViolations(list)).to.deep.equal([]);
  });
}
