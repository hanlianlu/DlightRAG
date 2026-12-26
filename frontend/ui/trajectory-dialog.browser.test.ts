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

    // Clicking a Thinking step renders its localized badge, full reasoning, and turn token spend.
    host.querySelector<HTMLButtonElement>('[data-trajectory-step="thinking:1"]')?.click();
    await waitFor(() => host.querySelector('[data-trajectory-detail="thinking:1"]') !== null);
    expect(host.querySelector('[data-trajectory-detail="thinking:1"]')?.textContent).to.include('Thinking');
    expect(host.querySelector('[data-trajectory-detail="thinking:1"]')?.textContent).to.include('4.2k in');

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

  it('shows live indicator and does not freeze on initial instruction when new steps stream via since()', async () => {
    let polls = 0;
    const baseSource = sourceFor('run-live', answeredTurn({state: 'streaming'})).source;
    const liveSource = {
      ...baseSource,
      overview: async () => null as never,
      page: async () => ({children: [], nextCursor: null, run: {status: 'running', startedAt: '2026-10-05T12:00:00Z', finishedAt: null}}),
      activity: async () => ({
        messages: [{
          sequence: 1,
          role: 'user' as const,
          content: 'Analyze quarterly metrics',
          agent: RUN_AGENT,
          agentLabel: null,
          snippet: '',
          at: '2026-10-05T12:00:00.000Z',
          reasoning: '',
          toolCalls: [],
          toolCallId: '',
          name: '',
          isError: false,
        }],
        nextCursor: null,
        running: true,
      }),
      since: async (_agent: string | null, seq: number) => {
        polls += 1;
        if (seq < 2) {
          return {
            messages: [
              {
                sequence: 2,
                role: 'assistant' as const,
                content: '',
                agent: RUN_AGENT,
                agentLabel: null,
                snippet: '',
                at: '2026-10-05T12:00:01.000Z',
                reasoning: 'Checking live filings now.',
                toolCalls: [{id: 'c-live', name: 'web_search', subject: 'Northwind Q3 report'}],
                toolCallId: '',
                name: '',
                isError: false,
              },
              {
                sequence: 3,
                role: 'tool' as const,
                content: 'Throughput 1.89M',
                agent: RUN_AGENT,
                agentLabel: null,
                snippet: '',
                at: '2026-10-05T12:00:02.000Z',
                reasoning: '',
                toolCalls: [],
                toolCallId: 'c-live',
                name: 'web_search',
                isError: false,
              },
            ],
            nextCursor: null,
            running: false,
          };
        }
        return {messages: [], nextCursor: null, running: false};
      },
      entryDetail: undefined,
    };

    const host = document.createElement('dl-trajectory-dialog') as DlTrajectoryDialog;
    document.body.append(host);
    await host.open({
      source: liveSource,
      agent: RUN_AGENT,
      entries: [],
      run: {status: 'running', startedAt: '2026-10-05T12:00:00Z', finishedAt: null},
      overview: null,
      presentation: null,
    });
    await waitFor(() => host.querySelector('[data-trajectory-live]') !== null);
    expect(host.querySelector('dl-live-elapsed')?.getAttribute('mode')).to.equal('elapsed');
    await waitFor(() => host.querySelector('[data-trajectory-step="tool:c-live"]') !== null, 4000);
    expect(polls).to.be.greaterThan(0);
    expect(host.querySelector('[data-trajectory-detail="tool:c-live"]')?.textContent).to.include('Throughput 1.89M');
  });

  it('shows earlier-steps banner with Jump to latest when sequence-anchored and clears hasNewer on reload', async () => {
    const baseSource = sourceFor('run-anchored', answeredTurn({state: 'succeeded'})).source;
    const anchoredSource = {
      ...baseSource,
      activity: async (_agent: string | null, cursor: string | null) => {
        if (cursor === null) {
          return {
            messages: Array.from({length: 20}, (_, i) => ({
              sequence: 981 + i,
              role: 'assistant' as const,
              content: `head step ${981 + i}`,
              agent: RUN_AGENT,
              agentLabel: null,
              snippet: '',
              at: '2026-10-05T12:00:00.000Z',
              reasoning: '',
              toolCalls: [],
              toolCallId: '',
              name: '',
              isError: false,
            })),
            nextCursor: '981',
            running: false,
            counts: {all: 1000, tools: 0, thinking: 0, failed: 0, compaction: 0},
          };
        }
        const before = Number(cursor);
        const start = Math.max(1, before - 20);
        return {
          messages: Array.from({length: before - start}, (_, i) => ({
            sequence: start + i,
            role: 'assistant' as const,
            content: `early step ${start + i}`,
            agent: RUN_AGENT,
            agentLabel: null,
            snippet: '',
            at: '2026-10-05T11:00:00.000Z',
            reasoning: '',
            toolCalls: [],
            toolCallId: '',
            name: '',
            isError: false,
          })),
          nextCursor: start > 1 ? String(start) : null,
          running: false,
          counts: {all: 1000, tools: 0, thinking: 0, failed: 0, compaction: 0},
        };
      },
      entryDetail: undefined,
    };

    const host = document.createElement('dl-trajectory-dialog') as DlTrajectoryDialog;
    document.body.append(host);
    await host.open({
      source: anchoredSource,
      agent: RUN_AGENT,
      entries: [],
      run: {status: 'succeeded', startedAt: '2026-10-05T11:00:00Z', finishedAt: '2026-10-05T12:00:00Z'},
      overview: null,
      presentation: null,
      focusSequence: 12,
    });

    await waitFor(() => host.querySelector('[data-trajectory-anchored="true"]') !== null);
    const scopeText = host.querySelector('[data-trajectory-scope]')?.textContent ?? '';
    expect(scopeText).to.include('Showing earlier steps');
    expect(scopeText).to.not.include('Showing latest');

    host.querySelector<HTMLButtonElement>('[data-jump-latest]')!.click();
    await waitFor(() => host.querySelector('[data-trajectory-anchored="true"]') === null);
    await waitFor(() => (host.textContent ?? '').includes('head step 1000'));
    expect(host.querySelector('[data-trajectory-scope]')?.textContent ?? '').to.include('Showing latest');
  });

  it('jumps from a Run overview tool finding by tool_result sequence straight to that exact tool step', async () => {
    const baseSource = sourceFor('run-jump', answeredTurn({state: 'succeeded'})).source;
    const jumpSource = {
      ...baseSource,
      activity: async () => ({
        messages: [
          {
            sequence: 1,
            role: 'assistant' as const,
            content: '',
            agent: RUN_AGENT,
            agentLabel: null,
            snippet: '',
            at: '2026-10-05T12:00:00.000Z',
            reasoning: 'Run two checks.',
            toolCalls: [
              {id: 'c-1', name: 'run_command', subject: 'echo first'},
              {id: 'c-2', name: 'run_command', subject: 'python3 bad.py'},
            ],
            toolCallId: '',
            name: '',
            isError: false,
          },
          {
            sequence: 2,
            role: 'tool' as const,
            content: 'first ok',
            agent: RUN_AGENT,
            agentLabel: null,
            snippet: '',
            at: '2026-10-05T12:00:01.000Z',
            reasoning: '',
            toolCalls: [],
            toolCallId: 'c-1',
            name: 'run_command',
            isError: false,
          },
          {
            sequence: 3,
            role: 'tool' as const,
            content: 'ColumnNotFoundError: date',
            agent: RUN_AGENT,
            agentLabel: null,
            snippet: '',
            at: '2026-10-05T12:00:02.000Z',
            reasoning: '',
            toolCalls: [],
            toolCallId: 'c-2',
            name: 'run_command',
            isError: true,
          },
        ],
        nextCursor: null,
        running: false,
      }),
      entryDetail: undefined,
    };

    const host = document.createElement('dl-trajectory-dialog') as DlTrajectoryDialog;
    document.body.append(host);
    await host.open({
      source: jumpSource,
      agent: RUN_AGENT,
      entries: [],
      run: {status: 'succeeded', startedAt: '2026-10-05T12:00:00Z', finishedAt: '2026-10-05T12:00:03Z'},
      overview: overview({
        totals: {
          steps: 3,
          kinds: {thinking: 1, tool: 2, say: 0, answer: 0, instruction: 0, delivery: 0},
          decisions: 0,
          marks: {failed: 1, degraded: 0, repeated: 0, redirect: 0},
          tool_time_ms: 2000,
        },
        agents: [
          {
            agent: 'main', label: 'main', order: 0, steps: 3, tool_calls: 2,
            marks: {failed: 1, degraded: 0, repeated: 0, redirect: 0},
            tool_time_ms: 2000, first_at: '2026-10-05T12:00:00Z', last_at: '2026-10-05T12:00:02Z',
          },
        ],
        findings: [
          {
            agent: 'main',
            agent_label: 'main',
            sequence: 3,
            at: '2026-10-05T12:00:02Z',
            kind: 'tool',
            name: 'run_command',
            subject: 'python3 bad.py',
            outcome: 'failed',
            marks: ['failed'],
            excerpt: 'ColumnNotFoundError: date',
          },
        ],
        findings_total: 1,
      }) as never,
      presentation: null,
    });
    await waitFor(() => host.querySelector('[data-trajectory-step="tool:c-1"]') !== null);
    host.querySelector<HTMLButtonElement>('[data-trajectory-step="tool:c-1"]')?.click();
    await waitFor(() => host.querySelector('[data-trajectory-detail="tool:c-1"]') !== null);

    // Switch to Run Overview inside the studio, open the Quality tab, and click the finding pointing at sequence 3.
    host.querySelector<HTMLButtonElement>('[data-overview-toggle]')?.click();
    await waitFor(() => host.querySelector('dl-run-overview [data-overview-tab="quality"]') !== null);
    host.querySelector<HTMLButtonElement>('dl-run-overview [data-overview-tab="quality"]')?.click();
    await waitFor(() => host.querySelector('dl-run-overview [data-finding][data-sequence="3"]') !== null);
    host.querySelector<HTMLButtonElement>('dl-run-overview [data-finding][data-sequence="3"]')?.click();

    await waitFor(() => host.querySelector('[data-trajectory-detail="tool:c-2"]') !== null);
    expect(host.querySelector('[data-trajectory-detail="tool:c-2"]')?.textContent).to.include('ColumnNotFoundError: date');
  });

  it('displays Run-wide global metrics and failed counts even when viewing a child with zero local failures', async () => {
    const childRow = row('child-clean', 'succeeded', {objective: 'Clean Subagent'});
    serve({
      page: () => roster([childRow], null, 'succeeded'),
      transcript: () => activityPage([
        {role: 'assistant', reasoning: 'All checks clean.', content: 'Done cleanly.'},
      ], {
        running: false,
        nextBefore: 1,
        counts: {all: 12, tools: 5, thinking: 1, failed: 0, compaction: 0},
      }),
    });
    const source = sourceFor('run-1', answeredTurn({state: 'succeeded'})).source;
    const host = document.createElement('dl-trajectory-dialog') as DlTrajectoryDialog;
    document.body.append(host);
    await host.open({
      source,
      agent: {kind: 'child', id: 'child-clean'},
      entries: [{
        childSessionId: 'child-clean',
        status: 'succeeded',
        objective: 'Clean Subagent',
        modelRole: 'research',
        usage: null,
        operationId: 'op-clean',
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
      }],
      run: {status: 'succeeded', startedAt: '2026-10-05T12:00:00Z', finishedAt: '2026-10-05T12:00:10Z'},
      overview: overview({
        totals: {
          steps: 42,
          kinds: {thinking: 12, tool: 25, say: 4, answer: 1, instruction: 0, delivery: 0},
          decisions: 0,
          marks: {failed: 3, degraded: 0, repeated: 0, redirect: 0},
          tool_time_ms: 4000,
        },
        agents: [
          {
            agent: 'main', label: 'main', order: 0, steps: 30, tool_calls: 20,
            marks: {failed: 3, degraded: 0, repeated: 0, redirect: 0},
            tool_time_ms: 3500, first_at: '2026-10-05T12:00:00Z', last_at: '2026-10-05T12:00:10Z',
          },
          {
            agent: 'child-clean', label: 'Clean Subagent', order: 1, steps: 12, tool_calls: 5,
            marks: {failed: 0, degraded: 0, repeated: 0, redirect: 0},
            tool_time_ms: 500, first_at: '2026-10-05T12:00:01Z', last_at: '2026-10-05T12:00:04Z',
          },
        ],
        findings: [
          {
            agent: 'main',
            agent_label: 'main',
            sequence: 5,
            at: '2026-10-05T12:00:03Z',
            kind: 'tool',
            name: 'run_command',
            subject: 'pytest',
            outcome: 'failed',
            marks: ['failed'],
            excerpt: 'exit 1',
          },
        ],
        findings_total: 1,
      }) as never,
      presentation: null,
    });

    await waitFor(() => host.querySelector('[data-trajectory-metrics]') !== null);
    const metrics = host.querySelector('[data-trajectory-metrics]')!.textContent!.replace(/\s+/g, ' ');
    expect(metrics).to.include('2 agents');
    expect(metrics).to.include('42 steps');
    expect(metrics).to.include('3 failed');
    // Agent strip shows each agent's whole-agent step count and failure badge from RunOverview.
    expect(host.querySelector('[data-agent-chip-steps="main"]')?.textContent?.trim()).to.equal('30');
    expect(host.querySelector('[data-agent-chip-failed="main"]')?.textContent?.trim()).to.include('3');
    expect(host.querySelector('[data-agent-chip-steps="child-clean"]')?.textContent?.trim()).to.equal('12');
    // Paginated tree transparently states how many of the active agent's steps are currently loaded.
    expect(host.querySelector('[data-trajectory-scope]')?.textContent).to.include('of 12 steps');

    // Clicking the global failed pill when the current child has 0 local failures opens Run Overview → Quality.
    host.querySelector<HTMLButtonElement>('[data-jump-failed]')!.click();
    await waitFor(() => host.querySelector('dl-run-overview [data-overview-tab="quality"]')?.getAttribute('aria-selected') === 'true');
  });
});
