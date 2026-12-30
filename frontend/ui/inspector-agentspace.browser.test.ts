// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** The Agentspace Inspector: default latest snapshot file tree, anchored snapshot picker,
 *  read-only previewer, parent-snapshot diff, version history, ZIP download, and quiet reset. */

import {expect} from '@esm-bundle/chai';
import {waitFor} from '../testing/dom.ts';
import type {DlInspectorAgentspace} from './inspector-agentspace.ts';
import './inspector-agentspace.ts';

const originalFetch = window.fetch;

const handles = () => ({
  conversations: {
    activeConversationId: 'c-1',
    subscribe: () => () => {},
  },
}) as unknown as DlInspectorAgentspace['handles'];

const RUN_ONE = 'run-one-00000000000000000000000000';
const RUN_TWO = 'run-two-00000000000000000000000000';

function serve(): string[] {
  const requests: string[] = [];
  window.fetch = async (input, init) => {
    const request = new Request(new URL(String(input), 'http://localhost'), init);
    const url = new URL(request.url);
    requests.push(`${request.method} ${url.pathname}${url.search}`);
    if (request.method === 'POST') return new Response(null, {status: 204});
    if (url.pathname.endsWith('/file')) {
      const path = url.searchParams.get('path') ?? '';
      const isRunOne = url.pathname.includes(RUN_ONE);
      if (path === 'scripts/model.py') {
        const body = isRunOne ? 'x = 1\ny = 2\n' : 'x = 1\ny = 3\nz = 4\n';
        return new Response(body, {
          status: 200,
          headers: {
            'Content-Type': 'text/plain; charset=utf-8',
            'X-Agentspace-Media-Type': 'text/x-python',
            'X-Agentspace-Total-Bytes': String(body.length),
            'X-Agentspace-Truncated': '0',
            'X-Agentspace-Is-Text': '1',
          },
        });
      }
      const md = '# Summary\n\nAll numbers verified.\n';
      return new Response(md, {
        status: 200,
        headers: {
          'Content-Type': 'text/plain; charset=utf-8',
          'X-Agentspace-Media-Type': 'text/markdown',
          'X-Agentspace-Total-Bytes': String(md.length),
          'X-Agentspace-Truncated': '0',
          'X-Agentspace-Is-Text': '1',
        },
      });
    }
    if (url.pathname.includes('/workspace/snapshots/')) {
      const isRunOne = url.pathname.includes(RUN_ONE);
      return Response.json({
        snapshot: {
          run_id: isRunOne ? RUN_ONE : RUN_TWO,
          parent_run_id: isRunOne ? null : RUN_ONE,
          manifest_digest: (isRunOne ? 'a' : 'b').repeat(64),
          file_count: isRunOne ? 1 : 2,
          created_at: isRunOne ? '2026-08-01T10:00:00Z' : '2026-08-02T10:00:00Z',
          changes: isRunOne
            ? {added: 1, changed: 0, removed: 0}
            : {added: 1, changed: 1, removed: 0},
        },
        files: isRunOne
          ? [
              {
                relative_path: 'scripts/model.py',
                content_digest: 'c'.repeat(64),
                size_bytes: 12,
                change: 'added',
              },
            ]
          : [
              {
                relative_path: 'scripts/model.py',
                content_digest: 'e'.repeat(64),
                size_bytes: 18,
                change: 'changed',
              },
              {
                relative_path: 'artifacts/summary.md',
                content_digest: 'd'.repeat(64),
                size_bytes: 32,
                change: 'added',
              },
            ],
      });
    }
    if (url.pathname.endsWith('/workspace/files')) {
      return Response.json({
        relative_path: 'scripts/model.py',
        versions: [
          {
            run_id: RUN_ONE,
            content_digest: 'c'.repeat(64),
            size_bytes: 12,
            created_at: '2026-08-01T10:00:00Z',
            change: 'added',
          },
          {
            run_id: RUN_TWO,
            content_digest: 'e'.repeat(64),
            size_bytes: 18,
            created_at: '2026-08-02T10:00:00Z',
            change: 'changed',
          },
        ],
      });
    }
    return Response.json({
      heads: [
        {
          lane_id: 'main',
          head_run_id: RUN_TWO,
          manifest_digest: 'b'.repeat(64),
          revision: 2,
          committed_at: '2026-08-02T10:00:00Z',
        },
      ],
      snapshots: [
        {
          run_id: RUN_TWO,
          parent_run_id: RUN_ONE,
          manifest_digest: 'b'.repeat(64),
          file_count: 2,
          created_at: '2026-08-02T10:00:00Z',
          changes: {added: 1, changed: 1, removed: 0},
        },
        {
          run_id: RUN_ONE,
          parent_run_id: null,
          manifest_digest: 'a'.repeat(64),
          file_count: 1,
          created_at: '2026-08-01T10:00:00Z',
          changes: {added: 1, changed: 0, removed: 0},
        },
      ],
    });
  };
  return requests;
}

async function mount(): Promise<DlInspectorAgentspace> {
  const panel = document.createElement('dl-inspector-agentspace') as DlInspectorAgentspace;
  panel.handles = handles();
  panel.active = true;
  document.body.append(panel);
  await waitFor(() => panel.textContent?.includes('summary.md') === true);
  return panel;
}

function buttonWith(panel: ParentNode, text: string): HTMLButtonElement {
  const button = [...panel.querySelectorAll('button')]
    .find((item) => item.textContent?.includes(text));
  if (!(button instanceof HTMLButtonElement)) throw new Error(`no button holds ${text}`);
  return button;
}

afterEach(() => {
  window.fetch = originalFetch;
  document.body.replaceChildren();
});

it('defaults directly to the latest snapshot folder tree with ZIP and trace actions', async () => {
  serve();
  const panel = await mount();

  expect(panel.textContent).to.contain('Run run-two');
  expect(panel.textContent).to.contain('artifacts');
  expect(panel.textContent).to.contain('summary.md');
  expect(panel.textContent).to.contain('model.py');
  expect(panel.querySelector('[data-download-zip]')?.getAttribute('href'))
    .to.equal(`/web/api/conversations/c-1/workspace/snapshots/${RUN_TWO}/archive`);
  expect(panel.textContent).to.not.contain('Branches');
});

it('opens read-only file previews, parent diffs, and file versions', async () => {
  const requests = serve();
  const panel = await mount();

  buttonWith(panel, 'model.py').click();
  await waitFor(() => panel.textContent?.includes('y = 3') === true);
  expect(panel.textContent).to.contain('scripts/model.py');

  buttonWith(panel, 'Diff').click();
  await waitFor(() => panel.textContent?.includes('y = 2') === true);
  expect(requests.some((request) => request.includes(`/workspace/snapshots/${RUN_ONE}/file`)))
    .to.equal(true);

  buttonWith(panel, 'Versions').click();
  await waitFor(() => panel.textContent?.includes('Every saved copy that carried this file') === true);
  expect(panel.textContent).to.contain('Run run-one');

  buttonWith(panel, 'Back to files').click();
  await waitFor(() => panel.textContent?.includes('summary.md') === true);
});

it('switches between snapshots through the anchored snapshot picker', async () => {
  serve();
  const panel = await mount();

  panel.querySelector<HTMLButtonElement>('[data-snapshot-trigger]')?.click();
  await waitFor(() => panel.textContent?.includes('Run run-one') === true);
  buttonWith(panel, 'Run run-one').click();
  await waitFor(() => panel.textContent?.includes('1 file') === true);
  expect(panel.textContent).to.not.contain('summary.md');
});

it('asks the Shell to open the active Run in Agent traces', async () => {
  serve();
  const panel = await mount();
  const opened: string[] = [];
  panel.addEventListener('dl-agentspace-open-run', (event) => {
    opened.push((event as CustomEvent<{runId: string}>).detail.runId);
  });

  panel.querySelector<HTMLButtonElement>('[data-open-trace]')?.click();
  expect(opened).to.deep.equal([RUN_TWO]);
});

it('jumps directly to a requested file via openFileInRun', async () => {
  serve();
  const panel = await mount();

  await panel.openFileInRun(RUN_TWO, 'artifacts/summary.md');
  await waitFor(() => panel.textContent?.includes('All numbers verified.') === true);
});

it('resets the agentspace after an explicit confirmation', async () => {
  const requests = serve();
  const panel = await mount();

  buttonWith(panel, 'Reset Agentspace…').click();
  await waitFor(() => panel.textContent?.includes('This deletes every saved copy') === true);
  buttonWith(panel, 'Reset Agentspace').click();

  await waitFor(() => requests.some((request) => (
    request === 'POST /web/api/conversations/c-1/workspace/reset'
  )));
});

it('says a conversation is needed when none is open', async () => {
  serve();
  const panel = document.createElement('dl-inspector-agentspace') as DlInspectorAgentspace;
  panel.handles = {
    conversations: {activeConversationId: null, subscribe: () => () => {}},
  } as unknown as DlInspectorAgentspace['handles'];
  document.body.append(panel);
  await panel.updateComplete;

  expect(panel.textContent).to.contain('Open a conversation');
});

it('renders HTML previews inside DlActiveArtifactFrame with strict CSP and refreshes to newer settled snapshots', async () => {
  const RUN_THREE = 'run-three-000000000000000000000000';
  let settled = false;
  window.fetch = async (input) => {
    const url = new URL(String(input), 'http://localhost');
    if (url.pathname.endsWith('/file')) {
      const htmlDoc = '<h1>Report</h1><script>window.__ran = true;</script>';
      return new Response(htmlDoc, {
        status: 200,
        headers: {
          'Content-Type': 'text/plain; charset=utf-8',
          'X-Agentspace-Media-Type': 'text/html',
          'X-Agentspace-Total-Bytes': String(htmlDoc.length),
          'X-Agentspace-Truncated': '0',
          'X-Agentspace-Is-Text': '1',
        },
      });
    }
    if (url.pathname.includes('/workspace/snapshots/')) {
      const isThree = url.pathname.includes(RUN_THREE);
      return Response.json({
        snapshot: {
          run_id: isThree ? RUN_THREE : RUN_TWO,
          parent_run_id: isThree ? RUN_TWO : null,
          manifest_digest: (isThree ? 'f' : 'b').repeat(64),
          file_count: isThree ? 2 : 1,
          created_at: isThree ? '2026-08-03T10:00:00Z' : '2026-08-02T10:00:00Z',
          changes: {added: 1, changed: 0, removed: 0},
        },
        files: isThree
          ? [
              {relative_path: 'report.html', content_digest: 'd'.repeat(64), size_bytes: 52, change: 'unchanged'},
              {relative_path: 'fresh.txt', content_digest: 'e'.repeat(64), size_bytes: 12, change: 'added'},
            ]
          : [
              {relative_path: 'report.html', content_digest: 'd'.repeat(64), size_bytes: 52, change: 'added'},
            ],
      });
    }
    return Response.json({
      heads: [{
        lane_id: 'main',
        head_run_id: settled ? RUN_THREE : RUN_TWO,
        manifest_digest: (settled ? 'f' : 'b').repeat(64),
        revision: settled ? 3 : 2,
        committed_at: settled ? '2026-08-03T10:00:00Z' : '2026-08-02T10:00:00Z',
      }],
      snapshots: settled
        ? [
            {
              run_id: RUN_THREE, parent_run_id: RUN_TWO, manifest_digest: 'f'.repeat(64),
              file_count: 2, created_at: '2026-08-03T10:00:00Z', changes: {added: 1, changed: 0, removed: 0},
            },
            {
              run_id: RUN_TWO, parent_run_id: null, manifest_digest: 'b'.repeat(64),
              file_count: 1, created_at: '2026-08-02T10:00:00Z', changes: {added: 1, changed: 0, removed: 0},
            },
          ]
        : [
            {
              run_id: RUN_TWO, parent_run_id: null, manifest_digest: 'b'.repeat(64),
              file_count: 1, created_at: '2026-08-02T10:00:00Z', changes: {added: 1, changed: 0, removed: 0},
            },
          ],
    });
  };

  const panel = document.createElement('dl-inspector-agentspace') as DlInspectorAgentspace;
  panel.handles = handles();
  panel.active = true;
  document.body.append(panel);
  await waitFor(() => panel.textContent?.includes('report.html') === true);

  buttonWith(panel, 'report.html').click();
  await waitFor(() => panel.querySelector('dl-active-artifact-frame') !== null);
  const frame = panel.querySelector('dl-active-artifact-frame')!;
  await (frame as HTMLElement & {updateComplete: Promise<boolean>}).updateComplete;
  const iframe = frame.shadowRoot?.querySelector('iframe');
  expect(iframe?.getAttribute('sandbox')).to.equal('');
  expect(iframe?.getAttribute('referrerpolicy')).to.equal('no-referrer');
  expect(iframe?.srcdoc).to.contain("default-src 'none'");
  expect(iframe?.srcdoc).to.contain("script-src 'none'");

  // Back to tree, then a new Run settles and refresh() advances directly to the new snapshot.
  buttonWith(panel, 'Back to files').click();
  await waitFor(() => panel.textContent?.includes('report.html') === true);
  settled = true;
  panel.refresh();
  await waitFor(() => panel.textContent?.includes('fresh.txt') === true);
});

it('closes only the snapshot picker on capture Escape and restores focus without leaking to outer panels', async () => {
  serve();

  let outerSawEscape = false;
  const onOuterEscape = (event: KeyboardEvent): void => {
    if (event.key === 'Escape') outerSawEscape = true;
  };
  document.addEventListener('keydown', onOuterEscape);
  try {
    const panel = document.createElement('dl-inspector-agentspace') as DlInspectorAgentspace;
    panel.handles = handles();
    panel.active = true;
    document.body.append(panel);
    await waitFor(() => panel.querySelector('[data-snapshot-trigger]') !== null);

    const trigger = panel.querySelector<HTMLButtonElement>('[data-snapshot-trigger]')!;
    trigger.focus();
    trigger.click();
    await panel.updateComplete;
    expect(panel.querySelector('[role="listbox"]') !== null).to.equal(true);

    document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}));
    await panel.updateComplete;
    expect(panel.querySelector('[role="listbox"]') === null).to.equal(true);
    expect(outerSawEscape, 'capture Escape stops before reaching outer inspector').to.equal(false);
    expect(document.activeElement === trigger).to.equal(true);
  } finally {
    document.removeEventListener('keydown', onOuterEscape);
  }
});
