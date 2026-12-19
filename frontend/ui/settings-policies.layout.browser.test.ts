// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** The Runtime policies page as the shipped stylesheets lay it out (the product-styles page of the runner). */

import {expect} from '@esm-bundle/chai';
import {setViewport} from '@web/test-runner-commands';
import {pressArea} from '../testing/axe.ts';
import {waitFor} from '../testing/dom.ts';
import {feedbackPolicy, PolicyServer, standingPolicy} from '../testing/policies.ts';
import {mountSettings, openSettings, wire} from '../testing/settings.ts';
import {newRule} from '../lib/policy-draft.ts';
import type {DlSettingsPolicies} from './settings-policies.ts';

const originalFetch = window.fetch;
const originalViewport = {width: window.innerWidth, height: window.innerHeight};

afterEach(async () => {
  window.fetch = originalFetch;
  document.body.replaceChildren();
  document.body.className = '';
  await setViewport(originalViewport);
});

const LONG = 'someone.with.an.extraordinarily.long.address.that.has.no.place.to.break@a-very-long-domain-name.example.com';

/** The page with a targeted policy that holds two rules (one with a long value) and a plain one, both open. */
async function opened(): Promise<{page: DlSettingsPolicies; feedback: HTMLElement; standing: HTMLElement}> {
  const server = new PolicyServer([
    standingPolicy(),
    feedbackPolicy({policy: {default: true, rules: [newRule('email', LONG, false), newRule('groups', 'interns', false)]}}),
  ]);
  window.fetch = wire(server.routes()).fetch;
  const {settings} = mountSettings();
  settings.canManagePolicies = true;
  await openSettings(settings, 'policies');
  const page = settings.querySelector<DlSettingsPolicies>('dl-settings-policies')!;
  await waitFor(() => page.querySelector('[data-policy]') !== null);
  for (const key of ['standing', 'answer_feedback']) {
    page.querySelector<HTMLButtonElement>(`[data-policy="${key}"] [data-open]`)!.click();
    await waitFor(() => page.querySelector(`[data-policy="${key}"] form`) !== null);
  }
  return {
    page,
    feedback: page.querySelector<HTMLElement>('[data-policy="answer_feedback"]')!,
    standing: page.querySelector<HTMLElement>('[data-policy="standing"]')!,
  };
}

const box = (node: Element): DOMRect => node.getBoundingClientRect();

/** Nothing the page draws reaches past the pane that holds it, so no reader scrolls sideways to find a button. */
function overflowing(page: HTMLElement): string[] {
  const pane = page.closest<HTMLElement>('[data-page-body]')!;
  const edge = box(pane).right + 0.5;
  return [...page.querySelectorAll<HTMLElement>('*')]
    .filter((node) => node.getClientRects().length > 0 && box(node).right > edge)
    .map((node) => `${node.tagName.toLowerCase()}.${node.className}`);
}

describe('on a phone', () => {
  beforeEach(async () => {
    await setViewport({width: 360, height: 780});
  });

  it('stacks the claim, the value and what the rule gives in one column, with the rule\'s buttons at the end of the line they share', async () => {
    const {feedback} = await opened();
    const [claim, value] = [...feedback.querySelectorAll<HTMLElement>('ul[aria-label=Rules] .dl-field')];
    const then = feedback.querySelectorAll<HTMLElement>('ul[aria-label=Rules] .dl-field')[2]!;
    const actions = feedback.querySelector<HTMLElement>('.dl-field-row-actions')!;

    expect(box(value!).top).to.be.at.least(box(claim!).bottom - 1);
    expect(box(then).top).to.be.at.least(box(value!).bottom - 1);
    expect(box(claim!).width).to.be.closeTo(box(value!).width, 1);
    expect(box(actions).right, 'at the end of the line').to.be.closeTo(box(feedback.querySelector('ul[aria-label=Rules] li')!).right - 16, 4);
  });

  it('lets nothing, a refusal and a value with no place to break included, reach past the pane', async () => {
    const {page, feedback, standing} = await opened();
    feedback.querySelector<HTMLElement>('[data-save]')!.removeAttribute('disabled');
    const refusal = document.createElement('p');
    refusal.className = 'dl-callout';
    refusal.dataset.tone = 'alert';
    refusal.textContent = `rules.0.value: ${LONG}${LONG}`;
    standing.querySelector('form')!.append(refusal);

    expect(overflowing(page)).to.deep.equal([]);
  });

  it('presses every control at the size a finger needs', async () => {
    const {page} = await opened();
    const controls = [...page.querySelectorAll<HTMLElement>(
      'button:not([hidden]), input[type=number], input[type=text], dl-icon-button',
    )].filter((node) => node.getClientRects().length > 0);
    const small = controls
      .filter((node) => (node.tagName === 'DL-ICON-BUTTON' ? box(node.shadowRoot!.querySelector('button')!) : pressArea(node)).height < 43.5)
      .map((node) => node.getAttribute('aria-label') ?? node.textContent!.trim());

    expect(controls.length).to.be.greaterThan(10);
    expect(small).to.deep.equal([]);
  });
});

describe('in a wide pane', () => {
  beforeEach(async () => {
    await setViewport({width: 1280, height: 900});
  });

  it('puts the claim and the value of a rule on one line, and nothing reaches past the pane', async () => {
    const {page, feedback} = await opened();
    const [claim, value] = [...feedback.querySelectorAll<HTMLElement>('ul[aria-label=Rules] .dl-field')];

    expect(box(claim!).top).to.be.closeTo(box(value!).top, 1);
    expect(box(claim!).right).to.be.at.most(box(value!).left);
    expect(overflowing(page)).to.deep.equal([]);
  });

  it('keeps the page\'s disclosure buttons small and in the accent text, and turns the mark when an item opens', async () => {
    const {page} = await opened();
    const toggle = page.querySelector<HTMLElement>('[data-policy="standing"] [data-open]')!;

    expect(toggle.getAttribute('aria-expanded')).to.equal('true');
    const {b, c} = new DOMMatrix(getComputedStyle(toggle.querySelector('svg')!).transform);
    expect([Math.round(b), Math.round(c)], 'turned half way round when open').to.deep.equal([0, 0]);
    expect(new DOMMatrix(getComputedStyle(toggle.querySelector('svg')!).transform).a).to.be.closeTo(-1, 1e-6);
  });
});
