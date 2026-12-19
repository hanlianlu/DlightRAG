// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** The top bar on a narrow screen, as the product styles draw it: one row with every control inside it, and the
 *  workspace selector never a label cut to a letter. Beside the bar's icon buttons its words fit down to a
 *  width, and under it the selector is its marks alone, with the words as its name and its tooltip. */

import {expect} from '@esm-bundle/chai';
import {setViewport} from '@web/test-runner-commands';
import {defineDesignSystemElements} from '../design-system/index.ts';
import {newChatRoute} from '../lib/router.ts';
import {productionHandles} from '../stores/app-handles.ts';
import {bootstrapResponse} from '../testing/app.ts';
import {seriousViolations} from '../testing/axe.ts';
import {stopFollowingConversationViews} from '../testing/conversation-view.ts';
import {waitFor} from '../testing/dom.ts';
import type {DlApp} from './app.ts';
import './app.ts';
import {webRouter} from './router.ts';

defineDesignSystemElements();

const originalFetch = window.fetch;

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

async function newChat(width: number): Promise<DlApp> {
  await setViewport({width, height: 900});
  window.fetch = async (input) => bootstrapResponse(input);
  await webRouter.navigate(newChatRoute(), {replace: true, notify: false, bypassGuard: true});
  const app = document.createElement('dl-app') as DlApp;
  app.style.display = 'block';
  app.style.width = `${width}px`;
  app.style.height = '900px';
  document.body.appendChild(app);
  await app.ready;
  await waitFor(() => app.querySelector('#independent-btn') !== null);
  await waitFor(() => (app.querySelector('#workspace-label')?.textContent ?? '').trim() !== '');
  return app;
}

/** Every control the bar shows, which is every child that is drawn. */
function controls(bar: HTMLElement): HTMLElement[] {
  return (Array.from(bar.children) as HTMLElement[]).filter((child) => (
    getComputedStyle(child).display !== 'none' && !child.classList.contains('dl-sr-only')
  ));
}

for (const width of [360, 400, 480]) {
  it(`draws the selector as its marks alone at ${width}px, named and described by its words`, async () => {
    const app = await newChat(width);
    const trigger = app.querySelector<HTMLButtonElement>('#workspace-trigger')!;
    const label = app.querySelector<HTMLElement>('#workspace-label')!;
    const words = label.textContent!.trim();

    expect(getComputedStyle(label).display, 'the words give way as a whole').to.equal('none');
    expect(trigger.getAttribute('aria-label')).to.contain(words);
    expect(trigger.title).to.equal(words);
    expect(trigger.querySelector('.workspace-dot') !== null, 'the marks stay').to.equal(true);
    expect(trigger.querySelector('.workspace-caret') !== null).to.equal(true);
    const box = trigger.getBoundingClientRect();
    expect(box.width, 'a pill of its marks, not a wide one').to.be.within(40, 96);
    expect(box.height).to.be.at.least(24);
  });
}

for (const width of [481, 520, 640]) {
  it(`draws the selector with its words whole at ${width}px`, async () => {
    const app = await newChat(width);
    const label = app.querySelector<HTMLElement>('#workspace-label')!;

    expect(getComputedStyle(label).display).to.not.equal('none');
    expect(label.textContent!.trim().length).to.be.greaterThan(3);
    expect(label.scrollWidth, 'the words are not cut').to.be.at.most(label.clientWidth + 1);
  });
}

for (const width of [360, 400, 480, 520, 640, 1440]) {
  it(`keeps the bar on one row with every control inside it at ${width}px`, async () => {
    const app = await newChat(width);
    const bar = app.querySelector<HTMLElement>('header.topbar')!;
    const barBox = bar.getBoundingClientRect();

    expect(bar.scrollWidth).to.be.at.most(bar.clientWidth + 1);
    for (const child of controls(bar)) {
      const box = child.getBoundingClientRect();
      const name = child.id || child.className || child.tagName;
      expect(box.top, `${name} is on the bar's row`).to.be.at.least(barBox.top - 1);
      expect(box.bottom).to.be.at.most(barBox.bottom + 1);
      expect(box.left, `${name} is inside the bar`).to.be.at.least(barBox.left - 1);
      expect(box.right).to.be.at.most(barBox.right + 1);
    }
  });
}

it('never shows a selector label of one character, at any width', async () => {
  for (const width of [320, 360, 400, 440, 480, 481, 500, 560, 640, 800]) {
    const app = await newChat(width);
    const label = app.querySelector<HTMLElement>('#workspace-label')!;
    const shown = getComputedStyle(label).display !== 'none';
    const text = label.textContent!.trim();

    expect(shown ? text.length : 'hidden', `at ${width}px`).to.not.equal(1);
    if (shown) expect(label.scrollWidth, `at ${width}px the words are not cut`).to.be.at.most(label.clientWidth + 1);
    app.remove();
  }
});

for (const mode of ['light', 'dark'] as const) {
  it(`is readable at 360px in the ${mode} theme`, async () => {
    document.documentElement.setAttribute('data-theme', mode);
    document.documentElement.setAttribute('data-color-mode', mode);
    const app = await newChat(360);

    expect(await seriousViolations(app.querySelector<HTMLElement>('header.topbar')!)).to.deep.equal([]);
  });
}
