// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** What Settings explains in passing is drawn by the design system's `.dl-aside` and `.dl-note`, and by nothing of
 *  the application's own: Profile Memory's note while it is off, Privacy's three statements, and the captions and hints
 *  under the switches and rows of every page, as the shipped stylesheets lay them out (the product-styles page of the
 *  runner), in both themes and on a phone. */

import {expect} from '@esm-bundle/chai';
import {setViewport} from '@web/test-runner-commands';
import {waitFor} from '../testing/dom.ts';
import {memorySettings, mountSettings, openSettings, privacySettings, wire} from '../testing/settings.ts';

const originalFetch = window.fetch;
const originalViewport = {width: window.innerWidth, height: window.innerHeight};

afterEach(async () => {
  window.fetch = originalFetch;
  document.body.replaceChildren();
  document.body.className = '';
  document.documentElement.dataset.colorMode = 'dark';
  await setViewport(originalViewport);
});

function tokenOf(property: string, token: string): string {
  const probe = document.createElement('div');
  probe.style.setProperty(property, `var(${token})`);
  document.body.append(probe);
  const value = getComputedStyle(probe).getPropertyValue(property);
  probe.remove();
  return value;
}

/** What the aside paints, read in the theme the page is in. */
function asidePaint(): {background: string; color: string; radius: string; padding: string} {
  return {
    background: tokenOf('background-color', '--color-bg-hover'),
    color: tokenOf('color', '--color-text-muted'),
    radius: tokenOf('border-radius', '--radius-card'),
    padding: tokenOf('padding-top', '--space-component'),
  };
}

function paintedAs(node: Element): {background: string; color: string; radius: string; padding: string} {
  const style = getComputedStyle(node);
  return {background: style.backgroundColor, color: style.color, radius: style.borderTopLeftRadius, padding: style.paddingTop};
}

for (const mode of ['dark', 'light'] as const) {
  describe(`in the ${mode} theme`, () => {
    beforeEach(() => { document.documentElement.dataset.colorMode = mode; });

    it('draws Profile Memory\'s note while it is off as an aside with its mark, and Privacy\'s statements as an aside of terms', async () => {
      window.fetch = wire({
        'GET /web/api/memory/settings': () => memorySettings(false),
        'GET /web/api/privacy/settings': () => privacySettings(false),
      }).fetch;
      const {settings} = mountSettings();
      await openSettings(settings, 'memory');
      await waitFor(() => settings.querySelector('dl-settings-memory .dl-aside') !== null);
      const note = settings.querySelector<HTMLElement>('dl-settings-memory .dl-aside')!;
      expect(paintedAs(note)).to.deep.equal(asidePaint());
      expect(note.querySelector('.dl-aside-icon svg') !== null, 'the mark leads the words').to.equal(true);

      await openSettings(settings, 'privacy');
      await waitFor(() => settings.querySelector('dl-settings-privacy .dl-aside--terms') !== null);
      const terms = settings.querySelector<HTMLElement>('dl-settings-privacy .dl-aside--terms')!;
      expect(paintedAs(terms)).to.deep.equal(asidePaint());
      expect([...terms.querySelectorAll('dt')].map((term) => term.textContent)).to.deep.equal(['May include', 'Never includes', 'How it works']);
    });

    it('draws a Settings caption and a hint as a note, in the type and ink of the design system\'s', async () => {
      window.fetch = wire({'GET /web/api/privacy/settings': () => privacySettings(false)}).fetch;
      const {settings} = mountSettings();
      await openSettings(settings, 'privacy');
      await waitFor(() => settings.querySelector('#privacy-contribute') !== null);
      const caption = document.getElementById(settings.querySelector('#privacy-contribute')!.getAttribute('aria-describedby')!)!;
      const style = getComputedStyle(caption);

      expect(caption.classList.contains('dl-note')).to.equal(true);
      expect([style.color, style.fontSize, style.lineHeight]).to.deep.equal([
        tokenOf('color', '--color-text-muted'),
        tokenOf('font-size', '--font-size-caption'),
        getComputedStyle(Object.assign(document.body.appendChild(document.createElement('div')), {className: 'dl-note'})).lineHeight,
      ]);
    });
  });
}

describe('on a phone', () => {
  it('sets Privacy\'s terms over their statements and keeps every statement inside the pane', async () => {
    await setViewport({width: 390, height: 844});
    window.fetch = wire({'GET /web/api/privacy/settings': () => privacySettings(false)}).fetch;
    const {settings} = mountSettings();
    await openSettings(settings, 'privacy');
    await waitFor(() => settings.querySelector('dl-settings-privacy .dl-aside--terms') !== null);
    const terms = settings.querySelector<HTMLElement>('dl-settings-privacy .dl-aside--terms')!;
    const [term] = [...terms.querySelectorAll('dt')];
    const [statement] = [...terms.querySelectorAll('dd')];
    const pane = terms.closest<HTMLElement>('[data-page-body]')!;

    expect(statement!.getBoundingClientRect().top, 'the statement is under its term').to.be.at.least(term!.getBoundingClientRect().bottom - 1);
    expect(terms.getBoundingClientRect().right, 'and nothing reaches past the pane').to.be.at.most(pane.getBoundingClientRect().right + 0.5);
  });
});
