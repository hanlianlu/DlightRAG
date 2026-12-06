// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** The Models page as the shipped stylesheets lay it out (the product-styles page of the runner). */

import {expect} from '@esm-bundle/chai';
import {emulateMedia, setViewport} from '@web/test-runner-commands';
import type {DlPicker} from '../design-system/index.ts';
import {pressArea} from '../testing/axe.ts';
import {buttonNamed, waitFor} from '../testing/dom.ts';
import {modelsRoutes, REVISION, wireDocument, wireRevision} from '../testing/models.ts';
import {mountSettings, openSettings, wire} from '../testing/settings.ts';

const originalFetch = window.fetch;
const originalViewport = {width: window.innerWidth, height: window.innerHeight};

afterEach(async () => {
  window.fetch = originalFetch;
  document.body.replaceChildren();
  await setViewport(originalViewport);
  await emulateMedia({forcedColors: 'none'});
});

/** A field of the page by its key, whatever kind of control it holds. */
const field = (root: ParentNode, key: string): HTMLElement => root.querySelector<HTMLElement>(`[data-field="${key}"]`)!;

async function openModels() {
  window.fetch = wire({
    ...modelsRoutes(),
    [`GET /web/api/models/bindings/revisions/${encodeURIComponent(REVISION)}`]: () => Response.json({...wireRevision(REVISION), document: wireDocument()}),
  }).fetch;
  const {settings} = mountSettings();
  settings.canManageModels = true;
  const dialog = await openSettings(settings, 'models');
  const page = settings.querySelector('dl-settings-models')!;
  await waitFor(() => page.querySelector('[role="tablist"]') !== null);
  const show = async (pane: 'connections' | 'roles' | 'history') => {
    page.querySelector<HTMLElement>(`#models-tab-${pane}`)!.click();
    await page.updateComplete;
  };
  return {settings, dialog, page, show};
}

it('sets a model\'s fields side by side in a wide pane, and stacks them, and a Web chain entry, on a phone without scrolling sideways', async () => {
  await setViewport({width: 1280, height: 800});
  const {settings, page, show} = await openModels();
  await show('roles');
  const field = (key: string): DOMRect => page.querySelector(`[data-card="chat"] [data-field="${key}"]`)!.getBoundingClientRect();
  expect(field('connection').right).to.be.at.most(field('provider').left);
  expect(field('provider').right).to.be.at.most(field('model').left);

  await setViewport({width: 390, height: 844});
  await waitFor(() => field('model').top > field('provider').top);
  const body = settings.querySelector<HTMLElement>('[data-page-body]')!;
  expect(field('provider').top).to.be.at.least(field('connection').bottom);
  expect(body.scrollWidth).to.be.at.most(body.clientWidth);
  // A provider's name and its controls share one line, at any width, and its Connection is under them.
  const entry = page.querySelector('[data-entry="exa"]')!;
  const [name, remove, trigger] = [entry.querySelector('.dl-field')!.previousElementSibling!.firstElementChild!, entry.querySelector('[data-action="remove"]')!, entry.querySelector('[data-picker-trigger]')!]
    .map((part) => part.getBoundingClientRect());
  expect([Math.abs((name.top + name.bottom) / 2 - (remove.top + remove.bottom) / 2) < 8, remove.bottom <= trigger.top, remove.right <= body.getBoundingClientRect().right]).to.deep.equal([true, true, true]);
});

it('opens a picker whole inside the pane, cut by no card and scrolling none, and upward where the pane has no room below', async () => {
  await setViewport({width: 1280, height: 900});
  const {settings, page, show} = await openModels();
  await show('roles');
  const roles = page.querySelector('dl-settings-models-roles')!;
  const pane = settings.querySelector<HTMLElement>('[data-page-body]')!;
  roles.querySelector<HTMLInputElement>('input[name="models-rerank-enabled"][value="on"]')!.click();
  await roles.updateComplete;
  const opened = (card: string) => {
    const picker = roles.querySelector<DlPicker>(`[data-card="${card}"] [data-field="${card === 'rerank' ? 'strategy' : 'provider'}"] dl-picker`)!;
    picker.querySelector('[data-picker-trigger]')!.scrollIntoView({block: card === 'rerank' ? 'end' : 'center'});
    picker.show('last');
    const panel = picker.querySelector<HTMLElement>('[data-picker-panel]')!;
    const last = panel.querySelector<HTMLElement>('.dl-popover-item:last-of-type')!.getBoundingClientRect();
    const [at, within] = [panel.getBoundingClientRect(), pane.getBoundingClientRect()];
    const cards = [...roles.querySelectorAll<HTMLElement>('[data-card]')];
    return {
      picker, up: panel.classList.contains('dl-anchored--above'), inside: at.top >= within.top - 0.5 && at.bottom <= within.bottom + 0.5,
      cut: document.elementFromPoint((last.left + last.right) / 2, (last.top + last.bottom) / 2) !== panel.querySelector('.dl-popover-item:last-of-type'),
      scrolled: cards.map((each) => each.scrollTop).filter(Boolean),
    };
  };
  const middle = opened('embedding');
  expect([middle.inside, middle.cut, middle.scrolled], 'the Embedding card is not scrolled, and its list is whole').to.deep.equal([true, false, []]);
  middle.picker.close();
  const bottom = opened('rerank');
  expect([bottom.up, bottom.inside, bottom.cut, bottom.scrolled], 'near the foot of the pane the list opens upward').to.deep.equal([true, true, false, []]);
});

it('keeps a label on its control in a stretched row, a row of chips as wide as the Options, and nothing empty where nothing is', async () => {
  await setViewport({width: 1440, height: 900});
  const {page, show} = await openModels();
  await show('roles');
  const roles = page.querySelector('dl-settings-models-roles')!;
  roles.querySelector<HTMLElement>('[data-card="chat"] [aria-controls$="-options"]')!.click();
  await roles.updateComplete;
  const box = (element: Element) => element.getBoundingClientRect();
  const chat = roles.querySelector('[data-card="chat"]')!;
  const temperature = field(chat, 'temperature');
  expect(box(temperature.querySelector('input')!).top - box(temperature.querySelector('label')!).bottom, 'the input stands under its label, whatever its neighbours\' height')
    .to.be.lessThan(10);
  const grid = chat.querySelector('[id$="-options"] > div')!;
  expect(box(field(chat, 'structured_output')).width, 'a row of chips takes the row').to.be.closeTo(box(grid).width, 1);

  // A region that announces what it is given takes no room while it is empty, and the Publish card runs on its gap alone.
  const publish = roles.querySelector('[data-card="publish"]')!;
  const [list, actions] = [publish.querySelector('.dl-note')!, publish.querySelector('.dl-dialog-actions')!];
  expect(box(actions).top - box(list).bottom, 'no blank band above Publish').to.be.at.most(Number.parseFloat(getComputedStyle(publish.firstElementChild!).rowGap) + 1);

  // A chain's row is a name with its controls on one line, a note directly under it where there is no Connection.
  const browser = roles.querySelector('[data-entry="browser"]')!;
  const [head, note] = [browser.firstElementChild!, browser.querySelector('.dl-note')!];
  expect(box(note).top - box(head).bottom, 'the Agent Browser note sits under its name').to.be.at.most(Number.parseFloat(getComputedStyle(browser).rowGap) + 1);

  await show('connections');
  const connections = page.querySelector('dl-settings-models-connections')!;
  connections.querySelector<HTMLElement>('[data-add]')!.click();
  await connections.updateComplete;
  const form = connections.querySelector('form[data-form="add"]')!;
  expect([getComputedStyle(form).borderTopWidth, getComputedStyle(form).paddingTop], 'a form that opens its card wears no rule over nothing').to.deep.equal(['0px', '0px']);
});

describe('on a phone, with the forms open', () => {
  /** Everything a finger meets on the page that shows, at the size a finger is given. */
  const pressables = (root: ParentNode) => [...root.querySelectorAll<HTMLElement>(
    'button, dl-icon-button, .dl-chip, .dl-input, [role="tab"]',
  )].filter((control) => control.checkVisibility() && !control.closest('[hidden]')).map((control) => ({
    name: control.getAttribute('aria-label') ?? control.textContent?.trim() ?? control.getAttribute('name') ?? control.id,
    box: pressArea(control),
  }));

  async function target(dialog: HTMLElement): Promise<number> {
    const probe = document.createElement('div');
    probe.style.height = 'var(--control-hit-target)';
    dialog.append(probe);
    const height = probe.getBoundingClientRect().height;
    probe.remove();
    return height;
  }

  it('gives every control the hit target, and scrolls nothing sideways, in the three panes', async () => {
    await setViewport({width: 390, height: 844});
    const {settings, dialog, page, show} = await openModels();
    const body = settings.querySelector<HTMLElement>('[data-page-body]')!;
    const hit = await target(dialog);
    expect(hit, 'the dialog\'s hit target is known').to.be.greaterThan(40);
    const short = (root: ParentNode) => pressables(root).filter(({box}) => box.height < hit - 0.5 || box.width < hit - 0.5).map(({name, box}) => `${name}: ${box.width} by ${box.height}`);

    // Connections: the add form with a second key and a header, and a test form.
    const connections = page.querySelector('dl-settings-models-connections')!;
    connections.querySelector<HTMLElement>('[data-add]')!.click();
    await connections.updateComplete;
    connections.querySelector<HTMLElement>('[data-add-row="key"]')!.click();
    connections.querySelector<HTMLElement>('[data-add-row="header"]')!.click();
    await connections.updateComplete;
    buttonNamed(connections, 'Test OpenRouter')!.click();
    await connections.updateComplete;
    expect(short(page), 'connections').to.deep.equal([]);
    expect(body.scrollWidth, 'connections do not scroll sideways').to.be.at.most(body.clientWidth);

    // Roles: every card, the options open, a reranker on, and a chain with a provider added to each end.
    await show('roles');
    const roles = page.querySelector('dl-settings-models-roles')!;
    roles.querySelectorAll<HTMLElement>('[aria-controls$="-options"]').forEach((disclosure) => { disclosure.click(); });
    roles.querySelector<HTMLInputElement>('[data-role="extract"] input[value="own"]')!.click();
    roles.querySelector<HTMLInputElement>('input[name="models-rerank-enabled"][value="on"]')!.click();
    roles.querySelector<HTMLElement>('[data-card="web-search"] [data-add-adapter="tavily"]')!.click();
    await roles.updateComplete;
    roles.querySelectorAll<HTMLElement>('[aria-controls$="-options"]').forEach((disclosure) => { if (disclosure.getAttribute('aria-expanded') === 'false') disclosure.click(); });
    await roles.updateComplete;
    expect(short(page), 'roles').to.deep.equal([]);
    expect(body.scrollWidth, 'roles do not scroll sideways').to.be.at.most(body.clientWidth);

    // History: a revision that is open, with what it would restore.
    await show('history');
    const history = page.querySelector('dl-settings-models-history')!;
    await waitFor(() => history.querySelector('[data-view]') !== null);
    history.querySelector<HTMLElement>('[data-view]')!.click();
    await waitFor(() => history.querySelector('[data-changes], .dl-note') !== null);
    expect(short(page), 'history').to.deep.equal([]);
    expect(body.scrollWidth, 'history does not scroll sideways').to.be.at.most(body.clientWidth);
  });
});

it('shows the selected tab with the system highlight under forced colors, and no other tab', async function () {
  const {page, show} = await openModels();
  await emulateMedia({forcedColors: 'active'});
  // Safari has no forced-colors mode to emulate, so there is nothing for the tabs' rule to answer there.
  if (!matchMedia('(forced-colors: active)').matches) this.skip();
  const system = (color: string): string => {
    const probe = document.createElement('div');
    probe.style.backgroundColor = color;
    document.body.append(probe);
    const value = getComputedStyle(probe).backgroundColor;
    probe.remove();
    return value;
  };
  const tabs = [...page.querySelectorAll<HTMLElement>('[role="tab"]')];
  /** The tint changes over a transition, and a read mid-way is a blend of the two. */
  const settled = async () => { await Promise.all(tabs.flatMap((tab) => tab.getAnimations().map((animation) => animation.finished))); };
  await settled();
  expect(tabs.map((tab) => getComputedStyle(tab).backgroundColor === system('Highlight'))).to.deep.equal([true, false, false]);
  expect(getComputedStyle(tabs[0]!).color).to.equal(system('HighlightText'));
  await show('history');
  await settled();
  expect(tabs.map((tab) => getComputedStyle(tab).backgroundColor === system('Highlight'))).to.deep.equal([false, false, true]);
});
