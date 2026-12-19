// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {expect} from '@esm-bundle/chai';
import type {AnswerPresentation} from '../api/conversations.ts';
import {defineDesignSystemElements} from '../design-system/index.ts';
import {mainAgentStatus} from '../lib/main-agent.ts';
import {productionHandles} from '../stores/app-handles.ts';
import './inspector.ts';

defineDesignSystemElements();
import type {DlInspector, InspectorStateDetail} from './inspector.ts';
import type {TracesSource} from '../stores/traces-source.ts';
import {observation, roster, row, serve, sourceFor} from '../testing/traces.ts';
import {buttonNamed, waitFor} from '../testing/dom.ts';
import {DEFAULT_CHANGES, EVERY_CHANGE} from '../testing/workspaces.ts';

const {ingest: ingestStore, workspaces: workspaceStore} = productionHandles();

const originalFetch = window.fetch;
const originalMatchMedia = window.matchMedia;

function media(compact: boolean): (query: string) => MediaQueryList {
  return (query: string) => ({
    matches: compact ? query === '(width < 1200px)' : query === '(min-width: 1200px)',
    media: query,
    onchange: null,
    addListener() {},
    removeListener() {},
    addEventListener() {},
    removeEventListener() {},
    dispatchEvent: () => true,
  });
}

const presentation: AnswerPresentation = {
  answerText: 'See sources.',
  parts: [],
  sources: [
    {
      id: '1', title: 'First source', sourceUrl: null, downloadUrl: null,
      chunks: [{
        chunkIdx: 1, contentHtml: '<p>First evidence</p>', pageNumber: 2,
        imageUrl: null, thumbnailUrl: null,
      }],
    },
    {
      id: '2', title: 'Second source', sourceUrl: null, downloadUrl: null,
      chunks: [],
    },
  ],
  evidenceImages: [], linkCards: [],
  artifacts: [],
  artifactOutcome: {status: 'complete', issues: []},
};

beforeEach(() => {
  workspaceStore.init(
    [
      {workspace: 'default', displayName: 'Default', embeddingModel: 'embed', changes: DEFAULT_CHANGES},
      {workspace: 'secondary', displayName: 'Secondary', embeddingModel: 'embed', changes: EVERY_CHANGE},
    ],
    ['default'],
    'default',
  );
  ingestStore.resetToPrimary();
});

afterEach(() => {
  window.fetch = originalFetch;
  window.matchMedia = originalMatchMedia;
  document.body.replaceChildren();
});

it('owns Sources state, selection, commands, and focus restoration through its public seam', async () => {
  window.matchMedia = media(false);
  const returnFocus = document.createElement('button');
  returnFocus.textContent = 'Citation 1';
  const inspector = document.createElement('dl-inspector') as DlInspector;
  document.body.append(returnFocus, inspector);
  returnFocus.focus();

  await inspector.openSources(presentation, '1', '1', returnFocus);
  await inspector.updateComplete;
  const panel = inspector.querySelector<HTMLElement>('aside[aria-labelledby="panel-title"]')!;
  expect(inspector.open).to.equal(true);
  expect(inspector.kind).to.equal('sources');
  expect(inspector.querySelector('#panel-title')?.textContent).to.equal('Sources');
  expect(panel.hasAttribute('aria-label')).to.equal(false);
  expect(panel.hasAttribute('aria-modal')).to.equal(false);
  expect(panel.querySelector('[aria-expanded="true"]') !== null).to.equal(true);

  buttonNamed(inspector, 'Show all')?.click();
  await waitFor(() => buttonNamed(inspector, 'Collapse all') !== null);
  expect(inspector.sourcesExpanded).to.equal(true);

  buttonNamed(inspector, 'Close panel')?.click();
  await new Promise((resolve) => requestAnimationFrame(resolve));
  expect(inspector.open).to.equal(false);
  expect(document.activeElement === returnFocus).to.equal(true);
});

async function scrollableSources(): Promise<{
  inspector: DlInspector;
  content: HTMLElement;
  answer: AnswerPresentation;
}> {
  window.matchMedia = media(false);
  const inspector = document.createElement('dl-inspector');
  const style = document.createElement('style');
  style.textContent = `
    #panel-content { height: 160px; overflow-y: auto; overflow-anchor: none; }
    dl-inspector-sources { display: block; }
    [data-source-header] { height: 48px; }
    [data-chunk] { height: 240px; }
  `;
  document.body.append(style, inspector);
  const answer: AnswerPresentation = {
    ...presentation,
    sources: Array.from({length: 12}, (_, index) => ({
      ...presentation.sources[0], id: String(index + 1),
    })),
  };
  await inspector.openSources(answer);
  await inspector.querySelector('dl-inspector-sources')!.updateComplete;
  const content = inspector.querySelector<HTMLElement>('#panel-content')!;
  expect(content.scrollHeight).to.be.greaterThan(content.clientHeight);
  return {inspector, content, answer};
}

for (const chunkId of [undefined, '1']) {
  it(`reveals ${chunkId ? 'a chunk citation' : 'a Reference'} after rendering, including repeated selection`, async () => {
    const {inspector, content, answer} = await scrollableSources();
    const sources = inspector.querySelector('dl-inspector-sources')!;
    const selector = chunkId
      ? '[data-ref="12"][data-chunk="1"]'
      : '[data-ref="12"] > [data-source-header]';

    for (let attempt = 0; attempt < 2; attempt += 1) {
      content.scrollTop = 0;
      await inspector.openSources(answer, '12', chunkId);
      await sources.updateComplete;

      expect(sources.querySelector('[data-ref="12"][data-expanded]') !== null).to.equal(true);
      if (chunkId) expect(sources.activeChunk).to.equal(chunkId);
      const target = sources.querySelector<HTMLElement>(selector)!;
      const viewport = content.getBoundingClientRect();
      const bounds = target.getBoundingClientRect();
      expect(content.scrollTop).to.be.greaterThan(0);
      expect(bounds.top).to.be.at.least(viewport.top - 1);
      expect(bounds.top).to.be.lessThan(viewport.bottom);
    }

    content.scrollTop = 0;
    sources.requestUpdate();
    await sources.updateComplete;
    expect(content.scrollTop).to.equal(0);
  });
}

it('reveals only the latest selection and ignores a missing reference', async () => {
  const {inspector, content, answer} = await scrollableSources();
  const sources = inspector.querySelector('dl-inspector-sources')!;
  await Promise.all([
    inspector.openSources(answer, '12', '1'),
    inspector.openSources(answer, '1'),
  ]);
  await sources.updateComplete;
  expect(sources.expandedRef).to.equal('1');
  expect(content.scrollTop).to.equal(0);

  await inspector.openSources(answer, 'missing');
  await sources.updateComplete;
  expect(content.scrollTop).to.equal(0);
});

it('owns compact dialog semantics, entry focus, Escape, and typed state', async () => {
  window.matchMedia = media(true);
  const inspector = document.createElement('dl-inspector') as DlInspector;
  const states: InspectorStateDetail[] = [];
  inspector.addEventListener('dl-inspector-state-change', (event) => {
    states.push((event as CustomEvent<InspectorStateDetail>).detail);
  });
  document.body.appendChild(inspector);

  await inspector.openSources(presentation);
  const panel = inspector.querySelector<HTMLElement>('aside[aria-labelledby="panel-title"]')!;
  expect(panel.getAttribute('role')).to.equal('dialog');
  expect(panel.getAttribute('aria-modal')).to.equal('true');
  expect(document.activeElement === buttonNamed(inspector, 'Close panel')).to.equal(true);

  document.dispatchEvent(new KeyboardEvent('keydown', {
    key: 'Escape', bubbles: true, cancelable: true,
  }));
  await inspector.updateComplete;
  expect(inspector.open).to.equal(false);
  expect(states.some((state) => state.open && state.compact)).to.equal(true);
  expect(states.at(-1)?.open).to.equal(false);
});

it('keeps the compact Files drawer trap on its Workspace actions disclosure', async () => {
  window.matchMedia = media(true);
  window.fetch = async () => new Response(JSON.stringify({
    workspace: 'default', files: [], next_cursor: null,
  }), {status: 200, headers: {'Content-Type': 'application/json'}});
  const inspector = document.createElement('dl-inspector') as DlInspector;
  document.body.appendChild(inspector);
  await inspector.openFiles();
  const files = inspector.querySelector('dl-inspector-files')!;
  await waitFor(() => files.loading === false);
  const panel = inspector.querySelector<HTMLElement>('#panel')!;
  const summary = panel.querySelector<HTMLElement>('.workspace-actions summary')!;

  const first = inspector.querySelector<HTMLElement>('#ingest-target-trigger')!;
  const tab = (shiftKey: boolean) => panel.dispatchEvent(new KeyboardEvent('keydown', {
    key: 'Tab', shiftKey, bubbles: true, cancelable: true,
  }));

  // The collapsed disclosure is the drawer's last Tab stop: its hidden actions are not.
  summary.focus();
  tab(false);
  expect(document.activeElement === first).to.equal(true);
  tab(true);
  expect(document.activeElement === summary).to.equal(true);
});

it('activates and pauses Files content with the panel', async () => {
  window.matchMedia = media(false);
  window.fetch = async () => new Response(JSON.stringify({
    workspace: 'default',
    files: [],
    ingest: {
      busy: false, message: '', progress_percent: null, current_batch: null,
      total_batches: null, documents: null, pending_enqueues: 0,
    },
  }), {status: 200, headers: {'Content-Type': 'application/json'}});
  const inspector = document.createElement('dl-inspector') as DlInspector;
  document.body.appendChild(inspector);

  await inspector.openFiles();
  const files = inspector.querySelector('dl-inspector-files')!;
  await waitFor(() => files.loading === false);
  const panel = inspector.querySelector('aside')!;
  const title = inspector.querySelector<HTMLElement>('#panel-title')!;
  expect(title.textContent).to.equal('Files');
  expect(title.hidden).to.equal(false);
  expect(panel.getAttribute('aria-labelledby')).to.equal(title.id);
  expect(panel.hasAttribute('aria-label')).to.equal(false);
  expect(files.active).to.equal(true);
  expect(inspector.querySelector('[data-upload-file-action]') !== null).to.equal(true);

  ingestStore.set('secondary');
  await inspector.openFiles();
  expect(ingestStore.workspace).to.equal('default');

  inspector.close(false);
  await inspector.updateComplete;
  await files.updateComplete;
  expect(files.active).to.equal(false);
});

it('closes the Files workspace picker with the panel, so reopening Files does not show it open', async () => {
  window.matchMedia = media(false);
  window.fetch = async () => new Response(JSON.stringify({
    workspace: 'default', files: [], next_cursor: null,
  }), {status: 200, headers: {'Content-Type': 'application/json'}});
  const inspector = document.createElement('dl-inspector') as DlInspector;
  document.body.appendChild(inspector);
  await inspector.openFiles();
  const files = inspector.querySelector('dl-inspector-files')!;
  await waitFor(() => files.loading === false);

  const target = () => inspector.querySelector('dl-ingest-target')!;
  const trigger = () => target().querySelector<HTMLButtonElement>('#ingest-target-trigger')!;
  const popover = () => target().querySelector<HTMLElement>('#ingest-target-popover')!;
  trigger().click();
  await target().updateComplete;
  // The outside-click dismissal arms on the next task; the reader closes the panel after that.
  await new Promise((resolve) => setTimeout(resolve, 0));
  expect(trigger().getAttribute('aria-expanded')).to.equal('true');

  // The reader's way out: the header's Close button. The picker is part of the surface that
  // goes away, so it must not survive the click that closes it.
  buttonNamed(inspector, 'Close panel')!.click();
  await inspector.updateComplete;
  expect(inspector.open).to.equal(false);

  await inspector.openFiles();
  await waitFor(() => files.loading === false);
  expect(trigger().getAttribute('aria-expanded'), 'the picker is closed on the Files that comes back')
    .to.equal('false');
  expect(popover().hidden).to.equal(true);
});

/** One Run whose agents are not the subject here: the roster is empty and the main agent has done nothing. */
function childrenOf(runId: string): TracesSource {
  const unused = async (): Promise<never> => { throw new Error('no child is opened in this test'); };
  return {
    runId,
    mainAgent: () => mainAgentStatus(undefined),
    presentation: () => null,
    page: async () => ({children: [], nextCursor: null, run: {status: 'running', startedAt: null, finishedAt: null}}),
    observe: unused,
    overview: unused,
    searchSteps: unused,
    activity: async () => ({messages: [], nextCursor: null, running: false}),
  };
}

it('shows a Run\'s Agent traces beside Files and Sources and switches between the three cleanly', async () => {
  window.matchMedia = media(false);
  window.fetch = async () => new Response(JSON.stringify({workspace: 'default', files: [], next_cursor: null}), {
    status: 200, headers: {'Content-Type': 'application/json'},
  });
  const inspector = document.createElement('dl-inspector') as DlInspector;
  document.body.appendChild(inspector);
  const dock = () => inspector.querySelector('dl-inspector-traces')!;
  const title = () => inspector.querySelector('#panel-title')!.textContent;
  const first = childrenOf('run-1');

  await inspector.openTraces(first);
  expect(inspector.kind).to.equal('traces');
  expect(title()).to.equal('Agent traces');
  expect([dock().hidden, dock().active, dock().source]).to.deep.equal([false, true, first]);
  expect(inspector.querySelector<HTMLElement>('dl-inspector-sources')!.hidden).to.equal(true);
  expect(inspector.querySelector<HTMLElement>('dl-inspector-files')!.hidden).to.equal(true);
  expect(inspector.querySelector('aside')!.getAttribute('data-panel-kind')).to.equal('traces');

  await inspector.openSources(presentation);
  expect(title()).to.equal('Sources');
  expect([dock().hidden, dock().active]).to.deep.equal([true, false]);

  await inspector.openFiles();
  expect(title()).to.equal('Files');
  expect(dock().hidden).to.equal(true);

  // Another Run's children replace the first's.
  const second = childrenOf('run-2');
  await inspector.openTraces(second);
  expect(title()).to.equal('Agent traces');
  expect([dock().hidden, dock().active, dock().source]).to.deep.equal([false, true, second]);

  inspector.close(false);
  await inspector.updateComplete;
  expect(dock().source, 'a closed panel keeps no Run').to.equal(null);
  expect(dock().active).to.equal(false);
});

it('keeps what the reader has open when the Run on show has its Child agents opened again, and gives another Run a fresh dock', async () => {
  window.matchMedia = media(false);
  const requests = serve({
    page: () => roster([row('a', 'running')]),
    observe: (id) => observation(row(id, 'running')),
  });
  const inspector = document.createElement('dl-inspector') as DlInspector;
  document.body.appendChild(inspector);
  const dock = () => inspector.querySelector('dl-inspector-traces')!;
  const first = sourceFor().source;

  await inspector.openTraces(first);
  await waitFor(() => dock().querySelector('[data-agent-session="a"]') !== null);
  dock().querySelector<HTMLElement>('[data-agent-session="a"]')!.click();
  await waitFor(() => dock().querySelector('dl-agent-session')?.childSessionId === 'a');

  await inspector.openTraces(sourceFor().source);
  expect(dock().source, 'the Run on show keeps its source').to.equal(first);
  expect(dock().querySelector('[data-agent-session="a"]')!.getAttribute('aria-current'),
    'and the agent that was open stays the one on show').to.equal('true');
  expect(dock().querySelector('dl-agent-session')!.childSessionId, 'the child page is still the one open').to.equal('a');
  expect(requests.filter((request) => request.path === '/web/api/answer/run-1/children')).to.have.length(1);

  const second = childrenOf('run-2');
  await inspector.openTraces(second);
  expect(dock().source).to.equal(second);
  await waitFor(() => dock().textContent!.includes('Main agent'));
  await waitFor(() => dock().querySelector('[data-agent-session="main"]')?.getAttribute('aria-current') === 'true');
  expect(dock().querySelector('dl-agent-session textarea, dl-agent-session form') === null, 'the Inspector only reads').to.equal(true);
});

it('closes Child agents with their conversation and leaves workspace Files open', async () => {
  window.matchMedia = media(false);
  window.fetch = async () => new Response(JSON.stringify({workspace: 'default', files: [], next_cursor: null}), {
    status: 200, headers: {'Content-Type': 'application/json'},
  });
  const inspector = document.createElement('dl-inspector') as DlInspector;
  document.body.appendChild(inspector);

  await inspector.openTraces(childrenOf('run-1'));
  inspector.closeConversationContent();
  await inspector.updateComplete;
  expect(inspector.open).to.equal(false);

  await inspector.openFiles();
  inspector.closeConversationContent();
  expect(inspector.open).to.equal(true);
});

it('keeps the panel open for the Escape that cancels an IME composition', async () => {
  window.matchMedia = media(false);
  const inspector = document.createElement('dl-inspector') as DlInspector;
  document.body.appendChild(inspector);
  await inspector.openTraces(childrenOf('run-1'));
  const pressEscape = (isComposing: boolean, keyCode = 27) => document.dispatchEvent(new KeyboardEvent('keydown', {
    key: 'Escape', isComposing, keyCode, bubbles: true, cancelable: true,
  }));

  pressEscape(true);
  expect(inspector.open).to.equal(true);
  // WebKit reports the IME's own keydown after the composition has ended, as keyCode 229.
  pressEscape(false, 229);
  expect(inspector.open).to.equal(true);
  pressEscape(false);
  expect(inspector.open).to.equal(false);
});
