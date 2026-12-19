// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** A new conversation can begin independent of the owner's others: what the Chat offers the top bar to say,
 *  what it puts on the first turn's request, and what a conversation that has begun states instead. */

import {expect} from '@esm-bundle/chai';
import {EVERY_CHANGE} from '../testing/workspaces.ts';
import {restoreChatFeatureFixtures, settle, storedTurn, workspaceStore} from '../testing/chat-feature.ts';
import {waitFor} from '../testing/dom.ts';
import './chat-composer.ts';
import './chat-feature.ts';
import type {DlChatComposer} from './chat-composer.ts';
import type {ChatIndependence, DlChatFeature} from './chat-feature.ts';

restoreChatFeatureFixtures();

/** Every body POSTed to the answer route, refused so that nothing is accepted and no Run follows. */
function refuseAnswers(): Record<string, unknown>[] {
  const bodies: Record<string, unknown>[] = [];
  window.fetch = async (input, init) => {
    if (init?.method === 'POST' && String(input) === '/web/api/answer') {
      const body = init.body;
      bodies.push(body instanceof FormData
        ? Object.fromEntries(body.entries())
        : JSON.parse(String(body)));
      return new Response(JSON.stringify({kind: 'invalid_request', message: 'Revise this request'}), {
        status: 422,
        headers: {'Content-Type': 'application/json'},
      });
    }
    return new Response(null, {status: 404});
  };
  return bodies;
}

interface Mounted {
  feature: DlChatFeature;
  composer: DlChatComposer;
  /** What the Chat said of independence, each time it said it. */
  said: ChatIndependence[];
}

async function mount(view: DlChatFeature['view']): Promise<Mounted> {
  workspaceStore.init([
    {workspace: 'alpha', displayName: 'Alpha', embeddingModel: '', changes: EVERY_CHANGE},
  ], ['alpha'], 'alpha');
  const feature = document.createElement('dl-chat-feature') as DlChatFeature;
  const said: ChatIndependence[] = [];
  feature.addEventListener('dl-chat-independence-change', (event) => said.push(event.detail.independence));
  feature.view = view;
  document.body.appendChild(feature);
  await settle(feature);
  return {feature, composer: feature.querySelector('dl-chat-composer') as DlChatComposer, said};
}

async function send(composer: DlChatComposer, text: string): Promise<void> {
  const input = composer.querySelector<HTMLTextAreaElement>('[aria-label="Message"]')!;
  input.value = text;
  input.dispatchEvent(new Event('input', {bubbles: true}));
  await composer.updateComplete;
  composer.querySelector<HTMLButtonElement>('[aria-label="Send"]')!.click();
}

const begun = (independent?: boolean): DlChatFeature['view'] => ({
  kind: 'ready', conversationId: 'begun', lineage: null, history: [storedTurn()],
  ...(independent === undefined ? {} : {independent}),
});

it('offers a new conversation the choice, unchosen, and says each change of it', async () => {
  const {feature, said} = await mount({kind: 'new'});

  expect(said).to.deep.equal([{kind: 'choice', chosen: false, locked: false}]);
  feature.toggleIndependent();
  await settle(feature);
  expect(said.at(-1)).to.deep.equal({kind: 'choice', chosen: true, locked: false});
  feature.toggleIndependent();
  await settle(feature);
  expect(said.at(-1)).to.deep.equal({kind: 'choice', chosen: false, locked: false});
});

it('puts independent: true on the first turn of a conversation the reader began independent', async () => {
  const bodies = refuseAnswers();
  const {feature, composer} = await mount({kind: 'new'});

  feature.toggleIndependent();
  await send(composer, 'Research ACME');

  await waitFor(() => bodies.length === 1);
  expect(bodies[0]!.independent === true || bodies[0]!.independent === 'true').to.equal(true);
  await waitFor(() => feature.turns.at(-1)?.state === 'failed');
});

it('says nothing of independence on a first turn the reader did not switch it on for', async () => {
  const bodies = refuseAnswers();
  const {composer} = await mount({kind: 'new'});

  await send(composer, 'Research ACME');

  await waitFor(() => bodies.length === 1);
  expect(Object.keys(bodies[0]!)).to.not.include('independent');
});

it('does not offer the choice to a conversation that has a turn, and sends nothing of it', async () => {
  const bodies = refuseAnswers();
  const {feature, composer, said} = await mount(begun());

  expect(said).to.deep.equal([{kind: 'hidden'}]);
  feature.toggleIndependent();
  await settle(feature);
  expect(said, 'there is nothing to toggle').to.deep.equal([{kind: 'hidden'}]);
  await send(composer, 'And then?');

  await waitFor(() => bodies.length === 1);
  expect(Object.keys(bodies[0]!)).to.not.include('independent');
});

it('says of a conversation that began independent that it did, and offers no way back', async () => {
  const {feature, said} = await mount(begun(true));

  expect(said).to.deep.equal([{kind: 'mark'}]);
  feature.toggleIndependent();
  await settle(feature);
  expect(said).to.deep.equal([{kind: 'mark'}]);
});

it('offers no choice while no conversation is on show to write to', async () => {
  const {said} = await mount({kind: 'loading'});
  expect(said).to.deep.equal([{kind: 'hidden'}]);
});

/** Press one of the buttons under a first message the server did not take. */
function press(feature: DlChatFeature, name: string): void {
  Array.from(feature.querySelectorAll<HTMLButtonElement>('.submission-failure button'))
    .find((button) => button.textContent?.trim() === name)!.click();
}

it('holds the choice of a first turn that failed to what it asked, gives it back with Edit, and drops it with Discard', async () => {
  refuseAnswers();
  const {feature, composer, said} = await mount({kind: 'new'});
  feature.toggleIndependent();
  await send(composer, 'Research ACME');
  await waitFor(() => feature.turns.at(-1)?.state === 'failed');
  await settle(feature);
  expect(said.at(-1), 'a turn that nobody took does not start the conversation, and its message holds the choice')
    .to.deep.equal({kind: 'choice', chosen: true, locked: true});
  feature.toggleIndependent();
  await settle(feature);
  expect(said.at(-1), 'it cannot be moved from what the message asked').to.deep.equal({
    kind: 'choice', chosen: true, locked: true,
  });

  press(feature, 'Edit');
  await settle(feature);
  expect(said.at(-1), 'Edit gives back what the message asked').to.deep.equal({
    kind: 'choice', chosen: true, locked: false,
  });
  feature.toggleIndependent();
  await settle(feature);
  expect(said.at(-1), 'and the choice is the reader\'s again').to.deep.equal({
    kind: 'choice', chosen: false, locked: false,
  });
  feature.toggleIndependent();
  await send(composer, 'Research ACME');
  await waitFor(() => feature.turns.at(-1)?.state === 'failed');
  await settle(feature);
  press(feature, 'Discard');
  await settle(feature);
  expect(said.at(-1), 'Discard drops the message and what it asked').to.deep.equal({
    kind: 'choice', chosen: false, locked: false,
  });
});

it('shows a first message waiting for Retry the value Retry sends, whatever was pressed meanwhile', async () => {
  const bodies: Record<string, unknown>[] = [];
  let reachable = false;
  window.fetch = async (input, init) => {
    if (init?.method === 'POST' && String(input) === '/web/api/answer') {
      bodies.push(init.body instanceof FormData
        ? Object.fromEntries(init.body.entries())
        : JSON.parse(String(init.body)));
      if (!reachable) throw new TypeError('Failed to fetch');
      return new Response(JSON.stringify({kind: 'invalid_request', message: 'Revise this request'}), {
        status: 422, headers: {'Content-Type': 'application/json'},
      });
    }
    return new Response(null, {status: 404});
  };
  const {feature, composer, said} = await mount({kind: 'new'});
  feature.toggleIndependent();
  await send(composer, 'Research ACME');
  await waitFor(() => feature.turns.at(-1)?.state === 'failed');
  await settle(feature);

  feature.toggleIndependent();
  await settle(feature);
  expect(said.at(-1), 'the switch still says what Retry will send').to.deep.equal({
    kind: 'choice', chosen: true, locked: true,
  });
  reachable = true;
  press(feature, 'Retry');
  await waitFor(() => bodies.length === 2);

  expect(bodies.map((body) => body.independent === true || body.independent === 'true'))
    .to.deep.equal([true, true]);
});

it('forgets the choice with the conversation it was made for', async () => {
  const {feature, said} = await mount({kind: 'new'});
  feature.toggleIndependent();
  await settle(feature);

  feature.view = begun();
  await settle(feature);
  feature.view = {kind: 'new'};
  await settle(feature);

  expect(said.at(-1)).to.deep.equal({kind: 'choice', chosen: false, locked: false});
});
