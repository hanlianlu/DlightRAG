// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {expect} from '@esm-bundle/chai';
import {defineDesignSystemElements} from '../design-system/index.ts';
import {RUN_AGENT} from '../lib/agent-id.ts';
import {seriousViolations} from '../testing/axe.ts';
import {waitFor} from '../testing/dom.ts';
import {activityPage, answeredTurn, overview, roster, row, serve, sourceFor} from '../testing/traces.ts';
import {restoreDockFixtures} from '../testing/traces-dock.ts';
import './trajectory-dialog.ts';
import type {DlTrajectoryDialog} from './trajectory-dialog.ts';

defineDesignSystemElements();
restoreDockFixtures();

describe('Wide Trajectory Inspector dialog', () => {
  it('groups steps into causal Turns with Waterfall bars, extracts shell commands, switches tabs, drills into subagents, and passes axe', async () => {
    const childRow = row('child-1', 'succeeded', {objective: 'Patent Researcher'});
    const listedChild = {
      childSessionId: 'child-1',
      status: 'succeeded',
      objective: 'Patent Researcher',
      modelRole: 'research',
      usage: null,
      operationId: 'op-child-1',
      operationSequence: 1,
      operationStatus: 'succeeded',
      cancellationOrigin: null,
      summary: null,
      resultHandles: [],
      startedAt: '2026-10-05T12:00:01Z',
      finishedAt: '2026-10-05T12:00:04Z',
      pendingQuestions: 0,
      resultSequence: null,
      feedback: null,
    };
    serve({
      page: () => roster([childRow], null, 'succeeded'),
      transcript: (agent) => {
        if (agent === 'child-1') {
          return activityPage([
            {role: 'assistant', reasoning: 'Checking SEC 10-K filing.', content: 'Patent expires 2034.'},
          ], {running: false});
        }
        return activityPage([
          {
            role: 'assistant',
            reasoning: 'Inspect prior case.json and invoke Patent Researcher.',
            content: '',
            at: '2026-10-05T12:00:00.000Z',
            tool_calls: [
              {
                id: 'c1',
                name: 'run_command',
                subject: "python3 - <<'EOF'\nimport json\nopen('previous/case.json')\nEOF",
              },
              {
                id: 'c2',
                name: 'invoke_subagent',
                subject: 'Patent Researcher',
              },
            ],
          },
          {
            role: 'tool',
            tool_call_id: 'c1',
            name: 'run_command',
            content: 'Traceback: KeyError',
            is_error: true,
            at: '2026-10-05T12:00:01.200Z',
          },
          {
            role: 'tool',
            tool_call_id: 'c2',
            name: 'invoke_subagent',
            content: 'Spawned child-1 cleanly.',
            is_error: false,
            at: '2026-10-05T12:00:00.300Z',
          },
        ], {running: false});
      },
    });

    const baseSource = sourceFor('run-1', answeredTurn({state: 'succeeded'})).source;
    const source = {
      ...baseSource,
      entryDetail: async (_agent: string | null, sequence: number) => ({
        sequence,
        role: 'assistant' as const,
        content: '',
        reasoning: 'Inspect prior case.json and invoke Patent Researcher.',
        at: '2026-10-05T12:00:00.000Z',
        toolCalls: [
          {
            id: 'c1',
            name: 'run_command',
            subject: 'python3 ...',
            arguments: JSON.stringify({
              CommandLine: "python3 - <<'EOF'\nimport json\nprint('ok')\nEOF",
              WaitMsBeforeAsync: 5000,
            }),
            argumentError: null,
          },
          {
            id: 'c2',
            name: 'invoke_subagent',
            subject: 'Patent Researcher',
            arguments: JSON.stringify({Role: 'Patent Researcher'}),
            argumentError: null,
          },
        ],
        toolCallId: '',
        name: '',
        isError: false,
        stopReason: 'tool_use',
        usage: {input_tokens: 4200, cached_tokens: 2100, output_tokens: 310},
      }),
    };
    const host = document.createElement('dl-trajectory-dialog') as DlTrajectoryDialog;
    document.body.append(host);

    await host.open({
      source,
      agent: RUN_AGENT,
      entries: [listedChild],
      run: {status: 'succeeded', startedAt: '2026-10-05T12:00:00Z', finishedAt: '2026-10-05T12:00:05Z'},
      overview: overview({
        totals: {
          steps: 4,
          kinds: {thinking: 1, tool: 2, say: 0, answer: 1, instruction: 0, delivery: 0},
          decisions: 0,
          marks: {failed: 1, degraded: 0, repeated: 0, redirect: 0},
          tool_time_ms: 1500,
        },
        agents: [
          {
            agent: 'main', label: 'main', order: 0, steps: 3, tool_calls: 2,
            marks: {failed: 1, degraded: 0, repeated: 0, redirect: 0},
            tool_time_ms: 1500, first_at: '2026-10-05T12:00:00Z', last_at: '2026-10-05T12:00:02Z',
          },
          {
            agent: 'child-1', label: 'Patent Researcher', order: 1, steps: 1, tool_calls: 0,
            marks: {failed: 0, degraded: 0, repeated: 0, redirect: 0},
            tool_time_ms: 0, first_at: '2026-10-05T12:00:01Z', last_at: '2026-10-05T12:00:04Z',
          },
        ],
        findings: [],
        findings_total: 0,
      }) as never,
      presentation: null,
    });

    // Defaults to the failed tool step and renders its cleaned Python command + unescaped script block.
    await waitFor(() => host.querySelector('[data-trajectory-detail="tool:c1"]') !== null);
    await waitFor(() => host.querySelector('[data-structured-command]') !== null);
    expect(host.querySelector('[data-structured-command]')?.textContent).to.include("print('ok')");
    expect(host.querySelector('[data-trajectory-step="tool:c1"]')?.textContent).to.include('Python · previous/case.json');
    expect(host.querySelector('[data-turn-block="1"]') === null).to.equal(false);

    // Switch to Raw payload tab.
    host.querySelector<HTMLButtonElement>('[data-detail-tab="raw"]')?.click();
    await waitFor(() => host.querySelector('[data-copy-raw-args]') !== null);

    // Select the subagent tool step and drill straight into child-1's trajectory.
    host.querySelector<HTMLButtonElement>('[data-trajectory-step="tool:c2"]')?.click();
    await waitFor(() => host.querySelector('[data-drill-subagent="child-1"]') !== null);
    host.querySelector<HTMLButtonElement>('[data-drill-subagent="child-1"]')?.click();
    await waitFor(() => (host.textContent ?? '').includes('Patent expires 2034.'));

    // Expand toggle updates the .dl-wide-dialog attribute cleanly.
    const dialog = host.querySelector<HTMLDialogElement>('#trajectory-dialog');
    expect(dialog?.dataset.expanded).to.equal('false');
    host.querySelector<HTMLElement>('[data-expand-toggle]')?.click();
    await waitFor(() => dialog?.dataset.expanded === 'true');

    // Run overview mode renders cleanly inside the right pane.
    host.querySelector<HTMLButtonElement>('[data-overview-toggle]')?.click();
    await waitFor(() => host.querySelector('dl-run-overview') !== null);

    const violations = await seriousViolations(dialog!);
    expect(violations).to.deep.equal([]);
  });
});
