// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** The top bar's say of a conversation's independence from the owner's others, in the whole shell as the product
 *  styles draw it: a toggle beside the Agentspace button while the conversation has no turn, a mark where one
 *  began independent, and nothing where one did not. */

import {expect} from '@esm-bundle/chai';
import {sendKeys, setViewport} from '@web/test-runner-commands';
import {defineDesignSystemElements} from '../design-system/index.ts';
import {ICON_REGISTRY} from '../design-system/icons/registry.generated.ts';
import {newChatRoute} from '../lib/router.ts';
import {productionHandles} from '../stores/app-handles.ts';
import {bootstrapResponse} from '../testing/app.ts';
import {stopFollowingConversationViews} from '../testing/conversation-view.ts';
import {seriousViolations} from '../testing/axe.ts';
import {waitFor} from '../testing/dom.ts';
import type {DlApp} from './app.ts';
import './app.ts';
import type {DlChatFeature} from './chat-feature.ts';
import {webRouter} from './router.ts';

defineDesignSystemElements();

const originalFetch = window.fetch;
const NAME = 'Independent run';
const HINT = 'Reads and contacts none of my other conversations';

afterEach(async () => {
  stopFollowingConversationViews();
  document.body.replaceChildren();
  document.documentElement.removeAttribute('data-theme');
  document.documentElement.removeAttribute('data-color-mode');
  productionHandles().reset();
  productionHandles().conversations.openNew();
  window.fetch = originalFetch;
  await setViewport({width: 1440, height: 900});
  await webRouter.navigate(newChatRoute(), {replace: true, notify: false, bypassGuard: true});
});

const summary = {
  conversation_id: 'conv-x', title: 'X', created_at: '2026-01-01T00:00:00Z', updated_at: '2026-01-02T00:00:00Z',
};
const turn = {
  turn_id: 'turn-x', turn_number: 1, answer_run_id: 'run-x', submission_id: 'sub-x', status: 'running',
  cancel_requested: false, user_text: 'First question', assistant_text: '', user_attachments: [],
  steering_messages: [], presentation: null, usage: {}, error_kind: null, error_message: null,
  quiet: false, created_at: '2026-01-01T00:00:00Z',
};

/** The shell on a new chat, with a server that takes a first turn and lets its Run go on; every body POSTed to
 *  the answer route is kept. */
async function newChat(width = 1440): Promise<{app: DlApp; chat: DlChatFeature; bodies: Record<string, unknown>[]}> {
  await setViewport({width, height: 900});
  const bodies: Record<string, unknown>[] = [];
  window.fetch = async (input, init) => {
    const url = String(input);
    if (url === '/web/api/answer' && init?.method === 'POST') {
      const body = init.body;
      bodies.push(body instanceof FormData ? Object.fromEntries(body.entries()) : JSON.parse(String(body)));
      return Response.json({kind: 'accepted', conversation: summary, turn});
    }
    if (url.startsWith('/web/api/runs/run-x/events')) {
      return new Response(new ReadableStream({start() {}}), {headers: {'Content-Type': 'text/event-stream'}});
    }
    return bootstrapResponse(input);
  };
  await webRouter.navigate(newChatRoute(), {replace: true, notify: false, bypassGuard: true});
  const app = document.createElement('dl-app') as DlApp;
  app.style.display = 'block';
  app.style.width = `${width}px`;
  app.style.height = '900px';
  document.body.appendChild(app);
  await app.ready;
  const chat = app.querySelector<DlChatFeature>('dl-chat-feature')!;
  await waitFor(() => productionHandles().conversations.viewRevision > 0);
  await waitFor(() => toggleOf(app) !== null);
  return {app, chat, bodies};
}

const toggleOf = (app: DlApp): HTMLButtonElement | null => app.querySelector('#independent-btn');
const markOf = (app: DlApp): HTMLElement | null => app.querySelector('[data-independent-mark]');

/** Press the toggle and wait for the bar to say the state it was pressed into: the Chat decides, the bar draws. */
async function press(app: DlApp): Promise<void> {
  const before = toggleOf(app)!.getAttribute('aria-pressed');
  toggleOf(app)!.click();
  await waitFor(() => toggleOf(app)?.getAttribute('aria-pressed') !== before);
}

async function sendFirstTurn(app: DlApp, chat: DlChatFeature): Promise<void> {
  const input = app.querySelector<HTMLTextAreaElement>('[aria-label="Message"]')!;
  input.value = 'First question';
  input.dispatchEvent(new Event('input', {bubbles: true}));
  await app.querySelector('dl-chat-composer')?.updateComplete;
  app.querySelector<HTMLButtonElement>('[aria-label="Send"]')!.click();
  await waitFor(() => webRouter.current.kind === 'conversation');
  await waitFor(() => chat.turns.some((shown) => shown.runId === 'run-x'));
}

it('puts the toggle in the top bar just before the Agentspace button, named and described', async () => {
  const {app} = await newChat();
  const toggle = toggleOf(app)!;

  expect(toggle, 'a new conversation chooses').to.not.equal(null);
  expect(toggle.nextElementSibling?.id, 'the toggle is followed by its description').to.equal('independent-hint');
  expect(toggle.nextElementSibling?.nextElementSibling?.id).to.equal('agentspace-btn');
  expect(toggle.closest('header.topbar') !== null).to.equal(true);
  expect(toggle.getAttribute('aria-label')).to.equal(NAME);
  expect(toggle.getAttribute('aria-pressed')).to.equal('false');
  expect(toggle.getAttribute('aria-describedby')).to.equal('independent-hint');
  expect(app.querySelector('#independent-hint')?.textContent?.trim()).to.equal(HINT);
  expect(toggle.title).to.equal(HINT);
  expect(toggle.classList.contains('dl-btn') && toggle.classList.contains('dl-btn-quiet'), 'the design system\'s quiet button')
    .to.equal(true);
  expect(app.querySelector('dl-chat-composer [aria-label*="ndependent"], dl-chat-composer [data-independent]') === null, 'nothing of it is left in the composer').to.equal(true);
});

it('draws the unlinked chain, in the toggle and in the mark, not a shield', async () => {
  const {app, chat} = await newChat();
  const drawn = (host: Element): string => host.querySelector('svg path')!.getAttribute('d')!;
  const chain = String(ICON_REGISTRY.independent.nodes[0]![1].d);

  expect(drawn(toggleOf(app)!)).to.equal(chain);
  await press(app);
  await sendFirstTurn(app, chat);
  await waitFor(() => markOf(app) !== null);
  expect(drawn(markOf(app)!)).to.equal(chain);
});

it('switches on and off by pointer and by keyboard, and the name does not change with the state', async () => {
  const {app} = await newChat();

  await press(app);
  expect(toggleOf(app)!.getAttribute('aria-pressed')).to.equal('true');
  expect(toggleOf(app)!.getAttribute('aria-label')).to.equal(NAME);

  toggleOf(app)!.focus();
  await sendKeys({press: 'Space'});
  await waitFor(() => toggleOf(app)!.getAttribute('aria-pressed') === 'false');
  await sendKeys({press: 'Enter'});
  await waitFor(() => toggleOf(app)!.getAttribute('aria-pressed') === 'true');
  expect(toggleOf(app)!.getAttribute('aria-label')).to.equal(NAME);
});

it('carries the choice on the first turn, then becomes a mark that cannot be turned off', async () => {
  const {app, chat, bodies} = await newChat();
  await press(app);

  await sendFirstTurn(app, chat);
  await waitFor(() => markOf(app) !== null);

  expect(bodies).to.have.length(1);
  expect(bodies[0]!.independent === true || bodies[0]!.independent === 'true').to.equal(true);
  expect(toggleOf(app), 'a conversation that has begun no longer chooses').to.equal(null);
  const mark = markOf(app)!;
  expect(mark.classList.contains('dl-tag')).to.equal(true);
  expect(mark.getAttribute('aria-label')).to.equal(NAME);
  expect(mark.title).to.equal(HINT);
  expect(mark.getAttribute('aria-describedby'), 'what it says is read, not only shown on hover')
    .to.equal('independent-mark-hint');
  expect(app.querySelector('#independent-mark-hint')?.textContent?.trim()).to.equal(HINT);
  expect(app.querySelector('#independent-mark-hint')?.classList.contains('dl-sr-only')).to.equal(true);
  expect(mark.nextElementSibling?.nextElementSibling?.id, 'it stands where the toggle stood').to.equal('agentspace-btn');
  expect(mark.querySelector('button, input') === null).to.equal(true);
});

it('says nothing in the bar of a conversation that did not begin independent', async () => {
  const {app, chat, bodies} = await newChat();

  await sendFirstTurn(app, chat);

  expect(Object.keys(bodies[0]!)).to.not.include('independent');
  await waitFor(() => toggleOf(app) === null);
  expect(markOf(app)).to.equal(null);
  expect(app.querySelector('#independent-hint') === null).to.equal(true);
});

it('keeps the bar on one row at 360px, the toggle an icon like the buttons beside it', async () => {
  const {app} = await newChat(360);
  await press(app);
  const bar = app.querySelector<HTMLElement>('header.topbar')!;
  const toggle = toggleOf(app)!;

  const label = toggle.querySelector<HTMLElement>('.files-button-label')!;
  const icon = toggle.querySelector<SVGElement>('.files-button-icon')!;
  expect(getComputedStyle(label).display, 'the label gives way to the icon, as the Agentspace one does').to.equal('none');
  expect(getComputedStyle(icon).display).to.not.equal('none');
  expect(toggle.getBoundingClientRect().height).to.be.at.least(24);
  expect(toggle.getBoundingClientRect().width).to.be.at.least(24);
  const barBox = bar.getBoundingClientRect();
  for (const child of Array.from(bar.children) as HTMLElement[]) {
    if (getComputedStyle(child).display === 'none' || child.classList.contains('dl-sr-only')) continue;
    const box = child.getBoundingClientRect();
    expect(box.top, `${child.id || child.tagName} stays on the row`).to.be.at.least(barBox.top - 1);
    expect(box.bottom).to.be.at.most(barBox.bottom + 1);
    expect(box.right, `${child.id || child.tagName} stays inside the bar`).to.be.at.most(barBox.right + 1);
  }
  expect(bar.scrollWidth).to.be.at.most(bar.clientWidth + 1);
  expect(getComputedStyle(bar).flexWrap).to.not.equal('wrap');
});

it('keeps the mark on the same row at 360px, as an icon', async () => {
  const {app, chat} = await newChat(360);
  await press(app);
  await sendFirstTurn(app, chat);
  await waitFor(() => markOf(app) !== null);
  const bar = app.querySelector<HTMLElement>('header.topbar')!;
  const mark = markOf(app)!;

  expect(getComputedStyle(mark.querySelector('.files-button-label')!).display).to.equal('none');
  expect(mark.getBoundingClientRect().bottom).to.be.at.most(bar.getBoundingClientRect().bottom + 1);
  expect(mark.getBoundingClientRect().right).to.be.at.most(bar.getBoundingClientRect().right + 1);
  expect(bar.scrollWidth).to.be.at.most(bar.clientWidth + 1);
});

for (const mode of ['light', 'dark'] as const) {
  for (const width of [1440, 360]) {
    it(`is readable as toggle off, toggle on and mark in the ${mode} theme at ${width}px`, async () => {
      document.documentElement.setAttribute('data-theme', mode);
      document.documentElement.setAttribute('data-color-mode', mode);
      const {app, chat} = await newChat(width);
      const bar = app.querySelector<HTMLElement>('header.topbar')!;

      expect(await seriousViolations(bar), 'toggle off').to.deep.equal([]);
      await press(app);
      expect(await seriousViolations(bar), 'toggle on').to.deep.equal([]);
      await sendFirstTurn(app, chat);
      await waitFor(() => markOf(app) !== null);
      expect(await seriousViolations(bar), 'mark').to.deep.equal([]);
    });
  }
}
