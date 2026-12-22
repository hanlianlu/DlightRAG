// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** The Run overview as the shipped stylesheets lay it out (the product-styles page of the runner):
 *  a dock-wide column that never pushes sideways, an objective that ends in an ellipsis, a bar whose
 *  parts are the Run's counts, finger-sized presses from 320px up, and no serious accessibility
 *  violations in either color mode. The Inspector mounts the component, so its class names and rules
 *  ship in the application's own stylesheets — these tests read what a reader actually gets. */

import {expect} from '@esm-bundle/chai';
import {resetMouse, sendMouse, setViewport} from '@web/test-runner-commands';
import type {
  AgentChildStatus,
  AgentRunStatus,
  AnswerPresentation,
  RunOverview,
} from '../api/conversations.ts';
import {getAnswerRunOverview} from '../api/conversations.ts';
import {pressArea, seriousViolations} from '../testing/axe.ts';
import {waitFor} from '../testing/dom.ts';
import {NOW, overview as overviewWire, serve} from '../testing/traces.ts';
import type {DlRunOverview, ListedChild} from './run-overview.ts';
import './run-overview.ts';

const originalViewport = {width: window.innerWidth, height: window.innerHeight};
const originalNow = Date.now;

/** One agent as the roster states it, with only the fields a row reads set. */
function listed(
  id: string,
  extra: Partial<AgentChildStatus> = {},
): AgentChildStatus & {childSessionId: string} {
  return {
    childSessionId: id,
    status: 'succeeded',
    objective: id === 'main' ? undefined : `Read ${id}`,
    modelRole: 'query',
    usage: null,
    operationId: null,
    operationSequence: null,
    operationStatus: null,
    cancellationOrigin: null,
    summary: null,
    resultHandles: [],
    startedAt: null,
    finishedAt: null,
    pendingQuestions: 0,
    resultSequence: null,
    feedback: null,
    ...extra,
  };
}

const run = (extra: Partial<AgentRunStatus> = {}): AgentRunStatus => ({
  status: 'succeeded',
  startedAt: '2026-10-05T12:00:00Z',
  finishedAt: '2026-10-05T12:01:00Z',
  ...extra,
});

/** One Artifact as a presentation states it; the delivery card reads its label, file and record. */
function artifact(resourceId: string, extra: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    resource_id: resourceId,
    media_type: 'text/markdown',
    label: `File ${resourceId}`,
    filename: `${resourceId}.md`,
    byte_size: 120,
    digest: 'abc',
    presentation: 'markdown',
    status: 'available',
    uri: `artifact://${resourceId}`,
    width: null,
    height: null,
    data_url: null,
    download_url: null,
    presentation_url: null,
    issue: null,
    attestation: null,
    ...extra,
  };
}

/** One Answer as the Run published it; a test states the parts the delivery card reads. */
function answer(extra: Record<string, unknown> = {}): AnswerPresentation {
  return {
    answerText: 'The answer.',
    parts: [],
    sources: [
      {id: '1', title: 'northwind-msa.pdf', sourceUrl: null, downloadUrl: null, chunks: []},
      {id: '2', title: 'amendment-3.pdf', sourceUrl: null, downloadUrl: null, chunks: []},
    ],
    linkCards: [],
    evidenceImages: [],
    artifacts: [artifact('summary')],
    artifactOutcome: {status: 'complete', issues: []},
    ...extra,
  } as unknown as AnswerPresentation;
}

async function readOverview(wire: Record<string, unknown> = overviewWire()): Promise<RunOverview> {
  serve({overview: () => Response.json(wire)});
  return await getAnswerRunOverview('run-1');
}

/** The component in the document, handed whatever a test needs it to show. */
async function mount(
  data: RunOverview | null,
  options: {
    run?: AgentRunStatus | null;
    presentation?: AnswerPresentation | null;
    entries?: ListedChild[];
    lead?: ListedChild | null;
  } = {},
): Promise<DlRunOverview> {
  const element = document.createElement('dl-run-overview') as DlRunOverview;
  element.overview = data;
  element.run = options.run === undefined ? run() : options.run;
  element.presentation = options.presentation ?? null;
  element.entries = options.entries ?? [];
  element.lead = options.lead === undefined ? listed('main') : options.lead;
  element.loading = false;
  element.failed = false;
  document.body.append(element);
  await element.updateComplete;
  return element;
}

const agentRows = (element: DlRunOverview): HTMLElement[] => [
  ...element.querySelectorAll<HTMLElement>('[data-agent-row]'),
];

async function openTab(element: DlRunOverview, tab: 'agents' | 'quality' | 'summary'): Promise<void> {
  element.querySelector<HTMLButtonElement>(`[data-overview-tab="${tab}"]`)!.click();
  await element.updateComplete;
}

const wideObjective = Array.from({length: 14}, (_, index) => `objective word ${index}`).join(' ');

/** The harness the panel is drawn in: a dock's own width, on the product's page. */
let harness: HTMLElement;

before(async () => {
  Date.now = () => NOW;
  await setViewport({width: 1280, height: 900});
  harness = document.createElement('div');
  harness.style.cssText = 'display:block;width:400px';
  document.body.append(harness);
});

after(async () => {
  Date.now = originalNow;
  harness.remove();
  await setViewport(originalViewport);
});

/** The mounted panel in the harness, after the stylesheet settles. */
async function drawn(wire: Record<string, unknown> = overviewWire(), width = 400): Promise<DlRunOverview> {
  if (!harness.isConnected) document.body.append(harness);
  harness.style.width = `${width}px`;
  const element = await mount(await readOverview(wire), {
    run: run(),
    lead: listed('main'),
    entries: [listed('child-1', {status: 'running', usage: {total_tokens: 1234}})],
    presentation: answer(),
  });
  harness.replaceChildren(element);
  await waitFor(() => element.querySelector<HTMLElement>('[data-lane-span]') !== null);
  return element;
}

afterEach(() => {
  harness.replaceChildren();
});

it('keeps the column inside a dock-wide panel, with the Run\'s parts proportional', async () => {
  const element = await drawn(overviewWire({
    totals: {
      steps: 9,
      kinds: {thinking: 0, tool: 6, say: 0, answer: 0, instruction: 0, delivery: 3},
      decisions: 1,
      marks: {failed: 1, degraded: 0, repeated: 0, redirect: 0},
      tool_time_ms: 0,
    },
  }));
  await openTab(element, 'summary');
  const box = element.getBoundingClientRect();
  expect(box.width).to.be.at.most(400.5);
  expect(element.scrollWidth, 'nothing pushes the column sideways').to.be.at.most(element.clientWidth + 1);
  const parts = [...element.querySelectorAll<HTMLElement>('[data-bar-segment]')];
  const bars = parts.map((part) => part.getBoundingClientRect().width);
  expect(parts.length).to.equal(2);
  // Six tool calls against three delivery checks: two to one, within a pixel of rounding.
  expect(bars[0]! / bars[1]!).to.be.closeTo(2, 0.05);
  expect(bars[0]!).to.be.greaterThan(100);
});

it('clamps a child\'s objective to one line and keeps the whole text in its title', async () => {
  const element = await drawn(overviewWire({
    agents: [
      {
        agent: 'main', label: 'main', order: 0, steps: 3, tool_calls: 2,
        marks: {failed: 1, degraded: 0, repeated: 0, redirect: 0}, tool_time_ms: 0,
        first_at: '2026-10-05T12:00:00Z', last_at: '2026-10-05T12:00:30Z',
      },
      {
        agent: 'child-1', label: wideObjective, order: 1, steps: 3, tool_calls: 1,
        marks: {failed: 0, degraded: 0, repeated: 0, redirect: 0}, tool_time_ms: 0,
        first_at: '2026-10-05T12:00:10Z', last_at: '2026-10-05T12:00:50Z',
      },
    ],
    findings: [],
    findings_total: 0,
  }));
  const child = agentRows(element).find((row) => row.dataset.agent === 'child-1')!;
  const name = child.querySelector<HTMLElement>('[class*="rowName"]')!;
  expect(getComputedStyle(name).overflow).to.equal('hidden');
  expect(getComputedStyle(name).textOverflow).to.equal('ellipsis');
  expect(getComputedStyle(name).whiteSpace).to.equal('nowrap');
  expect(name.scrollWidth).to.be.greaterThan(name.clientWidth);
  expect(name.getAttribute('title')).to.equal(wideObjective);
  // One line of the name, not a row grown by the words.
  const line = Number.parseFloat(getComputedStyle(name).lineHeight);
  expect(name.getBoundingClientRect().height).to.be.closeTo(line, 0.5);
});

it('keeps every press a finger can find, and the numbers readable, from 320px up', async () => {
  const busy = overviewWire({
    agents: [
      {
        agent: 'main', label: 'main', order: 0, steps: 5, tool_calls: 2,
        marks: {failed: 1, degraded: 0, repeated: 0, redirect: 0}, tool_time_ms: 0,
        first_at: '2026-10-05T12:00:00Z', last_at: '2026-10-05T12:00:30Z',
      },
      {
        agent: 'child-1', label: 'Read the filing', order: 1, steps: 3, tool_calls: 1,
        marks: {failed: 0, degraded: 0, repeated: 0, redirect: 0}, tool_time_ms: 0,
        first_at: '2026-10-05T12:00:10Z', last_at: '2026-10-05T12:00:50Z',
      },
    ],
    findings: [
      {
        agent: 'main', sequence: 2, kind: 'tool', at: '2026-10-05T12:00:20Z', name: 'read',
        subject: 'northwind-msa.pdf', outcome: 'failed', marks: ['failed'], excerpt: 'No file.',
      },
      {
        agent: 'child-1', sequence: 5, kind: 'delivery', at: '2026-10-05T12:00:45Z', name: null,
        subject: null, outcome: null, marks: [], excerpt: 'No verifier.',
      },
    ],
    findings_total: 2,
  });
  for (const width of [400, 320]) {
    const element = await drawn(busy, width);
    const visible = (selector: string): HTMLElement[] => [...element.querySelectorAll<HTMLElement>(selector)]
      .filter((control) => control.getClientRects().length > 0);

    // Tabs + agent ledger rows meet target-size floor and never overflow sideways.
    for (const control of visible('[data-overview-tab], [data-agent-row]')) {
      const area = pressArea(control);
      const name = control.dataset.overviewTab ?? control.dataset.agent ?? 'control';
      expect(area.height, `${width}px: ${name}`).to.be.at.least(23.5);
    }
    expect(element.scrollWidth, `${width}px: no sideways scroll`).to.be.at.most(element.clientWidth + 1);
    for (const metrics of element.querySelectorAll<HTMLElement>('[data-metrics]')) {
      expect(metrics.getBoundingClientRect().right).to.be.at.most(element.getBoundingClientRect().right + 1);
    }

    // Quality tab: filter chips + finding rows meet target-size floor.
    await openTab(element, 'quality');
    const findings = visible('[data-filter], [data-finding]');
    expect(findings.length).to.be.at.least(4);
    for (const finding of findings) {
      expect(pressArea(finding).height, `${width}px: quality control`).to.be.at.least(23.5);
    }
    expect(element.scrollWidth, `${width}px quality: no sideways scroll`).to.be.at.most(element.clientWidth + 1);

    // Overview tab: dimension toggles + agent legend buttons meet target-size floor.
    await openTab(element, 'summary');
    element.querySelector<HTMLElement>('[data-dimension="agent"]')!.click();
    await element.updateComplete;
    const summaryControls = visible('button[data-dimension], [data-legend-agent]');
    expect(summaryControls.length).to.be.at.least(4);
    for (const control of summaryControls) {
      expect(pressArea(control).height, `${width}px summary control`).to.be.at.least(23.5);
    }
    expect(element.scrollWidth, `${width}px summary: no sideways scroll`).to.be.at.most(element.clientWidth + 1);
    harness.replaceChildren();
  }
});

/** One Run with enough findings to overflow the quality region's bound. */
function manyFindings(count: number): Record<string, unknown> {
  return overviewWire({
    totals: {
      steps: count * 2,
      kinds: {thinking: 0, tool: count, say: 0, answer: 1, instruction: 0, delivery: 0},
      decisions: count,
      marks: {failed: count, degraded: 0, repeated: 0, redirect: 0},
      tool_time_ms: 0,
    },
    agents: [{
      agent: 'main', label: 'main', order: 0, steps: count * 2, tool_calls: count,
      marks: {failed: count, degraded: 0, repeated: 0, redirect: 0}, tool_time_ms: 0,
      first_at: '2026-10-05T12:00:00Z', last_at: '2026-10-05T12:00:30Z',
    }],
    findings: Array.from({length: count}, (_, index) => ({
      agent: 'main', sequence: index + 2, kind: 'tool', at: '2026-10-05T12:00:20Z',
      name: 'read', subject: `northwind-${index}.pdf`, outcome: 'failed',
      marks: ['failed'], excerpt: `The file ${index} could not be read.`,
    })),
    findings_total: count,
  });
}

it('shows interactive severity filter pills and findings directly inside the Quality tab', async () => {
  const element = await drawn(manyFindings(30));
  await openTab(element, 'quality');
  const quality = element.querySelector<HTMLElement>('[data-quality]')!;
  const filters = quality.querySelectorAll<HTMLButtonElement>('[data-filter]');
  expect(filters.length).to.be.at.least(2);
  expect(quality.querySelectorAll('[data-finding]').length).to.equal(30);
  expect(await seriousViolations(element)).to.deep.equal([]);
});

it('makes the agent bar pressable with a ring, and highlights the active agent in the ledger and legend', async () => {
  const element = await drawn(overviewWire({
    agents: [
      {
        agent: 'main', label: 'main', order: 0, steps: 5, tool_calls: 2,
        marks: {failed: 0, degraded: 0, repeated: 0, redirect: 0}, tool_time_ms: 0,
        first_at: '2026-10-05T12:00:00Z', last_at: '2026-10-05T12:00:30Z',
      },
      {
        agent: 'child-1', label: 'Read the filing', order: 1, steps: 3, tool_calls: 1,
        marks: {failed: 0, degraded: 0, repeated: 0, redirect: 0}, tool_time_ms: 0,
        first_at: '2026-10-05T12:00:10Z', last_at: '2026-10-05T12:00:50Z',
      },
    ],
    findings: [],
    findings_total: 0,
  }));
  element.selected = 'child-1';
  await element.updateComplete;

  // In the Agents ledger (primary master navigator), the active agent clearly wears the selected-row fill.
  const currentRow = element.querySelector<HTMLElement>('[data-agent-row][data-agent="child-1"]')!;
  const otherRow = element.querySelector<HTMLElement>('[data-agent-row][data-agent="main"]')!;
  expect(currentRow.getAttribute('aria-current')).to.equal('true');
  expect(otherRow.hasAttribute('aria-current')).to.equal(false);
  expect(getComputedStyle(currentRow).backgroundColor, 'active ledger row wears selected fill')
    .to.not.equal(getComputedStyle(otherRow).backgroundColor);

  // Hovering an unselected row lights it and restores it cleanly when the pointer moves off.
  const rowBox = otherRow.getBoundingClientRect();
  const baseOtherBg = getComputedStyle(otherRow).backgroundColor;
  await sendMouse({type: 'move', position: [Math.round(rowBox.left + 8), Math.round(rowBox.top + rowBox.height / 2)]});
  expect(getComputedStyle(otherRow).backgroundColor, 'hover lights an unselected row').to.not.equal(baseOtherBg);
  await resetMouse();
  expect(getComputedStyle(otherRow).backgroundColor).to.equal(baseOtherBg);

  // Overview tab: agent bar parts are pressable above/below the strip and show focus ring.
  await openTab(element, 'summary');
  element.querySelector<HTMLElement>('[data-dimension="agent"]')!.click();
  await element.updateComplete;

  const part = element.querySelector<HTMLElement>('[data-bar-segment][data-key="child-1"]')!;
  expect(part.tagName).to.equal('BUTTON');
  expect(part.getAttribute('aria-current')).to.equal('true');
  const box = part.getBoundingClientRect();
  const above = document.elementFromPoint(box.left + box.width / 2, box.top - 4);
  const below = document.elementFromPoint(box.left + box.width / 2, box.bottom + 4);
  expect(above === part || part.contains(above), 'the part answers above the strip').to.equal(true);
  expect(below === part || part.contains(below), 'and below it').to.equal(true);

  part.focus({focusVisible: true});
  expect(part.matches(':focus-visible')).to.equal(true);
  expect(getComputedStyle(part).outlineStyle).to.equal('solid');
  part.blur();

  const legendCurrent = element.querySelector<HTMLElement>('[data-legend-agent="child-1"]')!;
  const legendOther = element.querySelector<HTMLElement>('[data-legend-agent="main"]')!;
  expect(legendCurrent.getAttribute('aria-current')).to.equal('true');
  expect(getComputedStyle(legendCurrent).backgroundColor).to.not.equal(getComputedStyle(legendOther).backgroundColor);
});

it('marks the selected dimension, and only the selected one', async () => {
  const element = await drawn();
  await openTab(element, 'summary');
  const agentToggle = element.querySelector<HTMLElement>('[data-dimension="agent"]')!;
  const kindToggle = element.querySelector<HTMLElement>('[data-dimension="kind"]')!;
  const before = getComputedStyle(kindToggle).backgroundColor;
  agentToggle.click();
  await element.updateComplete;
  expect(agentToggle.getAttribute('aria-pressed')).to.equal('true');
  expect(kindToggle.getAttribute('aria-pressed')).to.equal('false');
  expect(getComputedStyle(kindToggle).backgroundColor).to.not.equal(before);
  expect(getComputedStyle(agentToggle).backgroundColor).to.equal(before);
});

it('has no serious accessibility violations across all three tabs', async () => {
  const busy = overviewWire({
    agents: [
      {
        agent: 'main', label: 'main', order: 0, steps: 5, tool_calls: 2,
        marks: {failed: 1, degraded: 0, repeated: 0, redirect: 0}, tool_time_ms: 0,
        first_at: '2026-10-05T12:00:00Z', last_at: '2026-10-05T12:00:30Z',
      },
      {
        agent: 'child-1', label: 'Read the filing', order: 1, steps: 3, tool_calls: 1,
        marks: {failed: 0, degraded: 0, repeated: 0, redirect: 0}, tool_time_ms: 0,
        first_at: '2026-10-05T12:00:10Z', last_at: '2026-10-05T12:00:50Z',
      },
    ],
    findings: [
      {
        agent: 'main', sequence: 2, kind: 'tool', at: '2026-10-05T12:00:20Z', name: 'read',
        subject: 'northwind-msa.pdf', outcome: 'failed', marks: ['failed'], excerpt: 'No file.',
      },
      {
        agent: 'child-1', sequence: 5, kind: 'delivery', at: '2026-10-05T12:00:45Z', name: null,
        subject: null, outcome: null, marks: [], excerpt: 'No verifier.',
      },
    ],
    findings_total: 2,
  });
  harness.style.width = '400px';
  if (!harness.isConnected) document.body.append(harness);
  const panel = await mount(await readOverview(busy), {
    run: run(),
    lead: listed('main'),
    entries: [listed('child-1')],
    presentation: answer({artifacts: [artifact('summary')]}),
  });
  harness.replaceChildren(panel);
  await panel.updateComplete;
  expect(await seriousViolations(panel), 'agents tab').to.deep.equal([]);

  await openTab(panel, 'quality');
  expect(await seriousViolations(panel), 'quality tab').to.deep.equal([]);

  await openTab(panel, 'summary');
  expect(await seriousViolations(panel), 'summary tab').to.deep.equal([]);
});
