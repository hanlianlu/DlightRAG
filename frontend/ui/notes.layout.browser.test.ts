// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** The quiet lines of the application are the design system's `.dl-note`, and nothing of the application's own
 *  restates its type and ink: Settings' meta lines and empty-state bodies, the status line under the memories, the
 *  Schedules' empty body and the summary of a cadence, the goal bar's cap prompt, and the note under the files an
 *  Agentspace copy removed, as the shipped stylesheets lay them out (the product-styles page of the runner), in both
 *  themes. Each keeps the layout its own stylesheet still states. */

import {expect} from '@esm-bundle/chai';
import {waitFor} from '../testing/dom.ts';
import {
  daysAgo,
  memoryPage,
  memorySettings,
  mountSettings,
  openSettings,
  ownerSkills,
  agentAccountsView,
  wire,
  wireAccount,
} from '../testing/settings.ts';
import {listOpen, mountSidebar, newFormOpen, serving} from '../testing/schedules.ts';
import type {DlGoalBar} from './goal-bar.ts';
import './goal-bar.ts';
import type {DlInspectorAgentspace} from './inspector-agentspace.ts';
import './inspector-agentspace.ts';

const originalFetch = window.fetch;

afterEach(() => {
  window.fetch = originalFetch;
  document.body.replaceChildren();
  document.body.className = '';
  document.documentElement.dataset.colorMode = 'dark';
});

function tokenOf(property: string, token: string): string {
  const probe = document.createElement('div');
  probe.style.setProperty(property, `var(${token})`);
  document.body.append(probe);
  const value = getComputedStyle(probe).getPropertyValue(property);
  probe.remove();
  return value;
}

/** What `.dl-note` draws, read in the theme the page is in. */
function noteFace(): {color: string; fontSize: string; lineHeight: string} {
  const probe = document.createElement('p');
  probe.className = 'dl-note';
  document.body.append(probe);
  const style = getComputedStyle(probe);
  const face = {color: style.color, fontSize: style.fontSize, lineHeight: style.lineHeight};
  probe.remove();
  return face;
}

/** The element wears the note and draws its type and ink, whatever else its own stylesheet adds. */
function expectNote(node: Element | null, site: string): void {
  expect(node !== null, `${site} is on the page`).to.equal(true);
  const style = getComputedStyle(node as Element);
  expect((node as Element).classList.contains('dl-note'), `${site} wears .dl-note`).to.equal(true);
  expect({color: style.color, fontSize: style.fontSize, lineHeight: style.lineHeight}, site).to.deep.equal(noteFace());
  expect(style.fontSize, `${site} is caption size`).to.equal(tokenOf('font-size', '--font-size-caption'));
  expect(style.color, `${site} is muted`).to.equal(tokenOf('color', '--color-text-muted'));
}

for (const mode of ['dark', 'light'] as const) {
  describe(`in the ${mode} theme`, () => {
    beforeEach(() => { document.documentElement.dataset.colorMode = mode; });

    it('draws Settings\' meta lines, empty-state bodies and the status under the memories as notes', async () => {
      window.fetch = wire({
        'GET /web/api/agent-accounts': () => Response.json(agentAccountsView([wireAccount('discourse.org', {last_used_at: daysAgo(3)})])),
        'GET /web/api/skills/mine': () => ownerSkills([]),
        'GET /web/api/memory/settings': () => memorySettings(true, 1),
        'GET /web/api/memory': () => memoryPage([{id: 'm-1', body: 'Prefers short answers.'}]),
      }).fetch;
      const {settings} = mountSettings();

      await openSettings(settings, 'agent-accounts');
      await waitFor(() => settings.querySelector('dl-settings-agent-accounts li') !== null);
      expectNote(settings.querySelector('dl-settings-agent-accounts li .dl-note'), 'an account\'s meta line');

      window.fetch = wire({'GET /web/api/agent-accounts': () => Response.json(agentAccountsView([]))}).fetch;
      await openSettings(settings, 'skills');
      await waitFor(() => settings.querySelector('dl-settings-skills #skills-empty-title') !== null);
      expectNote(settings.querySelector('dl-settings-skills #skills-empty-title + .dl-note'), 'the Skills empty body');

      await openSettings(settings, 'memory');
      await waitFor(() => settings.querySelector('dl-settings-memory [role=status]') !== null);
      expectNote(settings.querySelector('dl-settings-memory [role=status]'), 'the status under the memories');
    });

    it('draws the Schedules\' empty body and the summary of a cadence as notes', async () => {
      serving({}, []);
      const {sidebar} = await mountSidebar();
      const dialog = await listOpen(sidebar);
      await waitFor(() => dialog.textContent!.includes('Scheduled tasks run prompts or goals automatically'));
      expectNote([...dialog.querySelectorAll<HTMLElement>('p')].find((line) => line.textContent!.includes('Scheduled tasks run prompts')) ?? null, 'the empty body');

      const form = await newFormOpen(sidebar);
      expectNote(form.querySelector('[data-summary]'), 'the summary of a cadence');
    });

    it('draws the goal bar\'s cap prompt copy and hint as notes', async () => {
      window.fetch = async () => Response.json({
        conversation_id: 'c-1', goal_id: 'g-1', revision: 2, objective: 'finish the model', phase: 'blocked', max_rounds: 3,
        rounds_started: 3, blocked_reason: 'the goal reached its round cap',
      });
      const bar = document.createElement('dl-goal-bar') as DlGoalBar;
      document.body.append(bar);
      bar.conversationId = 'c-1';
      const resume = (): HTMLButtonElement | undefined => [...bar.querySelectorAll('button')].find(
        (button) => button.getAttribute('aria-label') === 'Resume' || button.textContent?.trim() === 'Resume',
      );
      await waitFor(() => resume() !== undefined);
      resume()!.click();
      await waitFor(() => bar.querySelector('#goal-cap-copy') !== null);

      expectNote(bar.querySelector('#goal-cap-copy'), 'the cap prompt\'s copy');
      expectNote(bar.querySelector('#goal-cap-input ~ .dl-note'), 'the cap prompt\'s hint');
    });

    it('draws the note under the files an Agentspace copy removed as a note without a margin of its own', async () => {
      const run = 'run-two-00000000000000000000000000';
      const snapshot = {
        run_id: run, parent_run_id: null, manifest_digest: 'b'.repeat(64), file_count: 1, created_at: '2026-08-02T10:00:00Z',
        changes: {added: 0, changed: 0, removed: 2},
      };
      window.fetch = async (input) => {
        const url = new URL(String(input), 'http://localhost');
        if (url.pathname.includes('/workspace/snapshots/')) {
          return Response.json({snapshot, files: [{relative_path: 'a.txt', content_digest: 'c'.repeat(64), size_bytes: 1, change: 'unchanged'}]});
        }
        return Response.json({
          heads: [{lane_id: 'main', head_run_id: run, manifest_digest: 'b'.repeat(64), revision: 1, committed_at: '2026-08-02T10:00:00Z'}],
          snapshots: [snapshot],
        });
      };
      const panel = document.createElement('dl-inspector-agentspace') as DlInspectorAgentspace;
      panel.handles = {conversations: {activeConversationId: 'c-1', subscribe: () => () => {}}} as unknown as DlInspectorAgentspace['handles'];
      panel.active = true;
      document.body.append(panel);
      await waitFor(() => panel.textContent?.includes('1 file') === true);
      [...panel.querySelectorAll('button')].find((button) => button.textContent?.includes('1 file'))!.click();
      await waitFor(() => panel.textContent?.includes('2 files were removed in this Run.') === true);

      const removed = [...panel.querySelectorAll<HTMLElement>('p')].find((line) => line.textContent!.includes('files were removed')) ?? null;
      expectNote(removed, 'the removed-files note');
      expect(getComputedStyle(removed as HTMLElement).marginTop, 'and keeps the margin its stylesheet states').to.equal('0px');
    });
  });
}
