// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {expect} from '@esm-bundle/chai';
import type {HumanWait} from '../api/human-wait.ts';
import {seriousViolations} from '../testing/axe.ts';
import {waitFor} from '../testing/dom.ts';
import type {ChatRunActionDetail} from './chat-message-list.ts';
import './human-wait-card.ts';
import type {DlHumanWaitCard, HumanWaitResolvedDetail} from './human-wait-card.ts';

const originalFetch = window.fetch;

function askUserWait(overrides: Partial<HumanWait['prompt']> = {}): HumanWait {
  return {
    waitId: 'wait-ask-1',
    waitKind: 'ask_user',
    prompt: {
      question: 'Which fiscal period should the model cover?',
      options: ['FY2025', 'FY2026', 'Last 4 quarters'],
      allowFreeText: true,
      url: null,
      reason: null,
      ...overrides,
    },
    expiresAt: '2026-12-27T00:00:00Z',
  };
}

function browserTakeoverWait(overrides: Partial<HumanWait['prompt']> = {}): HumanWait {
  return {
    waitId: 'wait-browser-1',
    waitKind: 'browser_takeover',
    prompt: {
      question: null,
      options: [],
      allowFreeText: true,
      url: 'https://sso.example.test/challenge',
      reason: 'Complete SSO login so the agent can continue reading the portal.',
      ...overrides,
    },
    expiresAt: '2026-12-26T21:00:00Z',
  };
}

afterEach(() => {
  window.fetch = originalFetch;
  document.body.replaceChildren();
});

it('renders ask_user options + free text, handles optimistic pending & error recovery, and submits cleanly', async () => {
  let attempt = 0;
  const bodies: Record<string, unknown>[] = [];
  window.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
    attempt += 1;
    bodies.push(JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>);
    if (attempt === 1) {
      return Response.json({detail: 'Temporary server error', error_type: 'internal'}, {status: 503});
    }
    return Response.json({status: 'resumed', run_id: 'run-9', wait_id: 'wait-ask-1'});
  }) as typeof fetch;

  const card = document.createElement('dl-human-wait-card') as DlHumanWaitCard;
  card.runId = 'run-9';
  card.wait = askUserWait();
  const resolved: HumanWaitResolvedDetail[] = [];
  card.addEventListener('dl-human-wait-resolved', (event) => { resolved.push(event.detail); });
  document.body.append(card);
  await card.updateComplete;

  expect(card.querySelector('[data-human-wait-question]')?.textContent).to.contain('Which fiscal period');
  const submit = card.querySelector<HTMLButtonElement>('[data-human-wait-submit]')!;
  expect(submit.disabled).to.equal(true);

  // Select an option chip and add free-text context.
  const chip = card.querySelector<HTMLButtonElement>('[data-human-wait-option="FY2026"]')!;
  chip.click();
  await card.updateComplete;
  expect(chip.getAttribute('aria-pressed')).to.equal('true');
  expect(submit.disabled).to.equal(false);

  const input = card.querySelector<HTMLInputElement>('[data-human-wait-input]')!;
  input.value = 'Include guidance column';
  input.dispatchEvent(new Event('input', {bubbles: true}));
  await card.updateComplete;

  // First submit fails -> shows alert and keeps selection & text intact for retry.
  submit.click();
  await waitFor(() => card.querySelector('[data-human-wait-error]') !== null);
  expect(card.querySelector('[data-human-wait-error]')?.textContent).to.contain('Temporary server error');
  expect(resolved).to.deep.equal([]);
  expect(chip.getAttribute('aria-pressed')).to.equal('true');
  expect(input.value).to.equal('Include guidance column');

  // Second submit succeeds -> emits resolved event with exact wire payload.
  submit.click();
  await waitFor(() => resolved.length === 1);
  expect(resolved[0]).to.deep.equal({runId: 'run-9', waitId: 'wait-ask-1'});
  expect(bodies[1]).to.deep.equal({
    wait_id: 'wait-ask-1',
    action: 'reply',
    selected_option: 'FY2026',
    text: 'Include guidance column',
  });

  const violations = await seriousViolations(card);
  expect(violations).to.deep.equal([]);
});

it('hides free-text input when allowFreeText is false', async () => {
  const card = document.createElement('dl-human-wait-card') as DlHumanWaitCard;
  card.runId = 'run-9';
  card.wait = askUserWait({allowFreeText: false});
  document.body.append(card);
  await card.updateComplete;

  expect(card.querySelector('[data-human-wait-input]') === null).to.equal(true);
  expect(card.querySelectorAll('[data-human-wait-option]').length).to.equal(3);
});

it('renders browser_takeover with one-click Live Browser open and hand-back resume', async () => {
  const bodies: Record<string, unknown>[] = [];
  window.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
    bodies.push(JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>);
    return Response.json({status: 'resumed', run_id: 'run-b', wait_id: 'wait-browser-1'});
  }) as typeof fetch;

  const card = document.createElement('dl-human-wait-card') as DlHumanWaitCard;
  card.runId = 'run-b';
  card.wait = browserTakeoverWait();
  const actions: ChatRunActionDetail[] = [];
  const resolved: HumanWaitResolvedDetail[] = [];
  card.addEventListener('dl-chat-run-action', (event) => { actions.push(event.detail); });
  card.addEventListener('dl-human-wait-resolved', (event) => { resolved.push(event.detail); });
  document.body.append(card);
  await card.updateComplete;

  expect(card.querySelector('[data-human-wait-url]')?.textContent).to.contain('https://sso.example.test/challenge');

  card.querySelector<HTMLButtonElement>('[data-human-wait-open-live]')!.click();
  expect(actions).to.deep.equal([{action: 'live', runId: 'run-b'}]);

  card.querySelector<HTMLButtonElement>('[data-human-wait-hand-back]')!.click();
  await waitFor(() => resolved.length === 1);
  expect(bodies).to.deep.equal([{wait_id: 'wait-browser-1', action: 'hand_back'}]);
  expect(resolved[0]).to.deep.equal({runId: 'run-b', waitId: 'wait-browser-1'});

  const violations = await seriousViolations(card);
  expect(violations).to.deep.equal([]);
});

it('dispatches dl-human-wait-stale on HTTP 409 without showing raw server detail', async () => {
  window.fetch = (async () => Response.json(
    {detail: 'Run is not waiting on this wait_id'},
    {status: 409},
  )) as typeof fetch;

  const card = document.createElement('dl-human-wait-card') as DlHumanWaitCard;
  card.runId = 'run-409';
  card.wait = askUserWait();
  const stale: HumanWaitResolvedDetail[] = [];
  const resolved: HumanWaitResolvedDetail[] = [];
  card.addEventListener('dl-human-wait-stale', (event) => { stale.push(event.detail); });
  card.addEventListener('dl-human-wait-resolved', (event) => { resolved.push(event.detail); });
  document.body.append(card);
  await card.updateComplete;

  card.querySelector<HTMLButtonElement>('[data-human-wait-option="FY2026"]')!.click();
  await card.updateComplete;
  card.querySelector<HTMLButtonElement>('[data-human-wait-submit]')!.click();

  await waitFor(() => stale.length === 1);
  expect(stale[0]).to.deep.equal({runId: 'run-409', waitId: 'wait-ask-1'});
  expect(resolved).to.deep.equal([]);
  expect(card.querySelector('[data-human-wait-error]') === null).to.equal(true);
});

it('coordinates browser_takeover hand-back with Live Browser control release and treats 409 after live release as resolved', async () => {
  const order: string[] = [];
  window.fetch = (async () => {
    order.push('human-response');
    return Response.json({detail: 'Already resolved by live control hand-back'}, {status: 409});
  }) as typeof fetch;

  const card = document.createElement('dl-human-wait-card') as DlHumanWaitCard;
  card.runId = 'run-live-coord';
  card.wait = browserTakeoverWait();
  const resolved: HumanWaitResolvedDetail[] = [];
  const stale: HumanWaitResolvedDetail[] = [];
  card.addEventListener('dl-human-wait-hand-back', (event) => {
    event.detail.waitUntil(new Promise<boolean>((resolve) => {
      setTimeout(() => {
        order.push('live-control-release');
        resolve(true);
      }, 5);
    }));
  });
  card.addEventListener('dl-human-wait-resolved', (event) => { resolved.push(event.detail); });
  card.addEventListener('dl-human-wait-stale', (event) => { stale.push(event.detail); });
  document.body.append(card);
  await card.updateComplete;

  card.querySelector<HTMLButtonElement>('[data-human-wait-hand-back]')!.click();
  await waitFor(() => resolved.length === 1);
  expect(order).to.deep.equal(['live-control-release', 'human-response']);
  expect(resolved[0]).to.deep.equal({runId: 'run-live-coord', waitId: 'wait-browser-1'});
  expect(stale).to.deep.equal([]);
  expect(card.querySelector('[data-human-wait-error]') === null).to.equal(true);
});
