// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** What the pages say that the reader must not miss is drawn by the design system's `.dl-callout` and by nothing
 *  of the application's own: these are the sites that used to paint their own box, as the shipped stylesheets lay
 *  them out (the product-styles page of the runner), in both themes. */

import {expect} from '@esm-bundle/chai';
import {setViewport} from '@web/test-runner-commands';
import type {ChatTurnView} from '../lib/chat-views.ts';
import {waitFor} from '../testing/dom.ts';
import {memorySettings, mountSettings, openSettings, wire} from '../testing/settings.ts';
import './chat-message-list.ts';
import type {DlChatMessageList} from './chat-message-list.ts';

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

/** What the primitive paints for a tone, read in the theme the page is in. */
function paintOf(tone: 'alert' | 'action' | null): {background: string; border: string} {
  return {
    background: tokenOf('background-color', tone === 'alert' ? '--color-danger-surface' : tone === 'action' ? '--color-action-bg-subtle' : '--color-bg-subtle'),
    border: tokenOf('color', tone === 'alert' ? '--color-danger' : tone === 'action' ? '--color-accent-border' : '--color-border-subtle'),
  };
}

function paintedAs(node: Element): {background: string; border: string} {
  const style = getComputedStyle(node);
  return {background: style.backgroundColor, border: style.borderTopColor};
}

for (const mode of ['dark', 'light'] as const) {
  describe(`in the ${mode} theme`, () => {
    beforeEach(() => { document.documentElement.dataset.colorMode = mode; });

    it('draws a Settings page\'s failed read as the refusal tone, which no page paints for itself', async () => {
      window.fetch = wire({
        'GET /web/api/memory/settings': () => memorySettings(false),
        'GET /web/api/privacy/settings': () => new Response('unavailable', {status: 503}),
      }).fetch;
      const {settings} = mountSettings();
      await openSettings(settings, 'privacy');
      await waitFor(() => settings.querySelector('dl-settings-privacy [role=alert]') !== null);

      expect(paintedAs(settings.querySelector('dl-settings-privacy [role=alert]')!)).to.deep.equal(paintOf('alert'));
    });

    it('draws the reconnect strip as a refusal while the connection is lost and as a consequence while a stop is under way, a row with its button', async () => {
      const list = document.createElement('dl-chat-message-list') as DlChatMessageList;
      const retryable = (cancelRequested: boolean): ChatTurnView => ({
        id: `turn-${cancelRequested}`, userText: 'Question', userAttachments: [], runId: `run-${cancelRequested}`, state: 'retryable',
        streamText: '', lastEventSequence: 0, processEntries: [], presentation: null, usage: {}, error: null, activity: null, cancelRequested,
        steeringMessages: [], answerSequence: null, feedback: null, toolRows: [],
      });
      list.turns = [retryable(false), retryable(true)];
      document.body.appendChild(list);
      await list.updateComplete;

      const running = list.querySelector('[data-reconnect-state="running"]')!;
      const stopping = list.querySelector('[data-reconnect-state="stopping"]')!;
      expect(paintedAs(running)).to.deep.equal(paintOf('alert'));
      expect(paintedAs(stopping)).to.deep.equal(paintOf('action'));
      const [status, button] = [running.querySelector('[role=status]')!, running.querySelector('button')!].map((node) => node.getBoundingClientRect());
      expect(Math.abs((status.top + status.bottom) / 2 - (button.top + button.bottom) / 2), 'the words and the button share a line').to.be.lessThan(4);
      expect(button.right).to.be.closeTo(running.getBoundingClientRect().right - Number.parseFloat(getComputedStyle(running).paddingRight) - 1, 3);
    });
  });
}
