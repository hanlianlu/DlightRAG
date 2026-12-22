// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import {test} from 'node:test';
import type {ActivityMessage, AgentChildStatus} from '../api/conversations.ts';
import {projectActivity} from './activity.ts';
import {
  groupTrajectoryTurns,
  matchChildForTool,
  maxStepDurationMs,
  parseStructuredArgs,
  summarizeToolSubject,
  thinkingPreview,
  waterfallRatio,
} from './trajectory.ts';

function msg(overrides: Partial<ActivityMessage> & {sequence: number; role: ActivityMessage['role']}): ActivityMessage {
  return {
    content: '',
    reasoning: '',
    at: '2026-12-21T10:00:00Z',
    agentLabel: null,
    snippet: '',
    toolCalls: [],
    toolCallId: '',
    name: '',
    isError: false,
    agent: {kind: 'run'},
    ...overrides,
  };
}

test('summarizeToolSubject distills Python heredocs and script paths while leaving non-shell subjects verbatim', () => {
  assert.equal(
    summarizeToolSubject('run_command', "python3 - <<'EOF'\nimport json\nd = json.load(open('previous/case.json'))\nEOF"),
    'Python · previous/case.json',
  );
  assert.equal(
    summarizeToolSubject('run_command', 'cd /app 2>/dev/null || cd . ; python3 skills/company/scripts/schema_path.py previous/case.json'),
    'schema_path.py · previous/case.json',
  );
  assert.equal(
    summarizeToolSubject('search_web', 'volvo <b>2026</b> tariff exposure'),
    'volvo <b>2026</b> tariff exposure',
  );
  assert.equal(
    summarizeToolSubject('read_file', 'artifacts/case.json'),
    'artifacts/case.json',
  );
});

test('thinkingPreview strips markdown noise and returns the first meaningful sentence', () => {
  assert.equal(
    thinkingPreview('\n# Plan\n- **Check** `previous/case.json` first.\nSecond line.'),
    'Plan',
  );
  assert.equal(
    thinkingPreview('   \n- **Verify** patent expiry dates across 10-K filings.'),
    'Verify patent expiry dates across 10-K filings.',
  );
});

test('groupTrajectoryTurns groups assistant thinking + parallel tool calls into one causal Turn', () => {
  const messages: ActivityMessage[] = [
    msg({
      sequence: 1,
      role: 'assistant',
      reasoning: 'Check previous files in parallel.',
      at: '2026-12-21T10:00:00.000Z',
      toolCalls: [
        {id: 'c1', name: 'run_command', subject: "python3 - <<'EOF'\nopen('previous/case.json')\nEOF"},
        {id: 'c2', name: 'search_web', subject: 'ONC patent settlement'},
      ],
    }),
    msg({sequence: 2, role: 'tool', toolCallId: 'c1', name: 'run_command', content: 'ok', at: '2026-12-21T10:00:00.200Z'}),
    msg({sequence: 3, role: 'tool', toolCallId: 'c2', name: 'search_web', content: 'err', isError: true, at: '2026-12-21T10:00:01.000Z'}),
    msg({sequence: 4, role: 'compaction', content: 'Compacted earlier turns', coveredThroughSequence: 3, firstRetainedSequence: 4}),
    msg({sequence: 5, role: 'assistant', content: 'Final synthesis.'}),
  ];
  const steps = projectActivity(messages, {objective: '', running: false, controls: []});
  const turns = groupTrajectoryTurns(steps, messages);

  assert.equal(turns.length, 3);
  assert.equal(turns[0]!.turnNumber, 1);
  assert.equal(turns[0]!.toolCount, 2);
  assert.equal(turns[0]!.failedCount, 1);
  assert.equal(turns[0]!.hasThinking, true);
  assert.equal(turns[0]!.totalDurationMs, 1200);
  assert.equal(turns[0]!.entries[0]!.preview, 'Check previous files in parallel.');
  assert.equal(turns[0]!.entries[1]!.displaySubject, 'Python · previous/case.json');

  assert.equal(turns[1]!.turnNumber, null);
  assert.equal(turns[1]!.entries[0]!.step.kind, 'compaction');

  assert.equal(turns[2]!.turnNumber, 2);
  assert.equal(maxStepDurationMs(steps), 1000);
  assert.equal(waterfallRatio(1000, 1000), 1);
  assert.ok(waterfallRatio(200, 1000) > 0.4 && waterfallRatio(200, 1000) < 0.5);
});

test('parseStructuredArgs extracts shell commands as code blocks and keeps scalar fields clean', () => {
  const parsed = parseStructuredArgs('run_command', JSON.stringify({
    CommandLine: 'python3 -c "print(1)"\necho done',
    WaitMsBeforeAsync: 5000,
    toolSummary: 'Run quick script',
  }));
  assert.equal(parsed.codeBlock?.label, 'CommandLine');
  assert.equal(parsed.codeBlock?.code, 'python3 -c "print(1)"\necho done');
  assert.deepEqual(parsed.fields, [
    {key: 'WaitMsBeforeAsync', value: '5000'},
    {key: 'toolSummary', value: 'Run quick script'},
  ]);
});

test('matchChildForTool links subagent tool calls to matching child sessions', () => {
  const child: AgentChildStatus = {
    childSessionId: 'child-42',
    status: 'succeeded',
    objective: 'Codebase Researcher',
    modelRole: 'research',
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
  };
  assert.equal(matchChildForTool('invoke_subagent', 'Codebase Researcher', 'Launched child-42', [child]), child);
  assert.equal(matchChildForTool('read_file', 'child-42', 'ok', [child]), null);
});
