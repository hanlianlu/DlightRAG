// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {test} from 'node:test';
import assert from 'node:assert/strict';

import {prettyToolName, toolDisplay} from './tool-display.ts';
import {
  applyToolEvent,
  MAX_TOOL_ROWS,
  processGroupSummary,
  rowDurationMs,
  toolStatusText,
  type ToolRow,
} from './tool-events.ts';

test('known tools map to verbs with i18n ids', () => {
  const display = toolDisplay('load_skill');
  assert.deepEqual(display, {
    verb: 'Loading skill',
    verbId: 'chatFeature.tool.load_skill',
    known: true,
  });
});

test('unknown tools fall back to a prettified raw name without an i18n id', () => {
  assert.deepEqual(toolDisplay('acme_custom_tool'), {
    verb: 'Acme Custom Tool',
    verbId: null,
    known: false,
  });
  assert.equal(prettyToolName('agent-child:abc'), 'Agent Child Abc');
});

test('tool events build, update, and settle one trace row', () => {
  let rows = applyToolEvent([], 'tool_start', {tool_name: 'load_skill', call_id: 'c1'}, 1000);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].state, 'running');
  assert.equal(rows[0].object, '');

  rows = applyToolEvent(rows, 'tool_progress', {call_id: 'c1', object_label: 'code-review'}, 1000);
  assert.equal(rows[0].object, 'code-review');

  rows = applyToolEvent(
    rows,
    'tool_end',
    {call_id: 'c1', outcome: 'succeeded', duration_ms: 1200},
    1000,
  );
  assert.equal(rows[0].state, 'done');
  assert.equal(rows[0].durationMs, 1200);
  assert.equal(toolStatusText(rows), 'Loading skill — code-review');
});

test('search status identifies the original query', () => {
  let rows = applyToolEvent([], 'tool_start', {tool_name: 'search_web', call_id: 'c1'}, 1000);
  rows = applyToolEvent(rows, 'tool_progress', {
    call_id: 'c1',
    object_label: 'quarterly revenue 2026',
  }, 1000);

  assert.equal(toolStatusText(rows), 'Searching the web — quarterly revenue 2026');
});

test('base file tools keep curated verbs with catalog entries', () => {
  assert.deepEqual(toolDisplay('bash'), {
    verb: 'Running a command',
    verbId: 'chatFeature.tool.bash',
    known: true,
  });
  assert.deepEqual(toolDisplay('grep'), {
    verb: 'Searching files',
    verbId: 'chatFeature.tool.grep',
    known: true,
  });

  let rows = applyToolEvent([], 'tool_start', {tool_name: 'bash', call_id: 'c1'}, 1000);
  rows = applyToolEvent(rows, 'tool_progress', {call_id: 'c1', object_label: 'npm test'}, 1000);
  assert.equal(toolStatusText(rows), 'Running a command — npm test');
});

test('failed outcome marks the row failed', () => {
  let rows = applyToolEvent([], 'tool_start', {tool_name: 'bash', call_id: 'c1'}, 1000);
  rows = applyToolEvent(rows, 'tool_end', {call_id: 'c1', outcome: 'failed', duration_ms: 30}, 1000);
  assert.equal(rows[0].state, 'failed');
});

test('the trace keeps at most the newest rows', () => {
  let rows: ReturnType<typeof applyToolEvent> = [];
  for (let i = 0; i < MAX_TOOL_ROWS + 3; i++) {
    rows = applyToolEvent(rows, 'tool_start', {tool_name: 'read', call_id: `c${i}`}, 1000);
  }
  assert.equal(rows.length, MAX_TOOL_ROWS);
  assert.equal(rows[rows.length - 1].callId, `c${MAX_TOOL_ROWS + 2}`);
});

test('malformed events never corrupt the trace', () => {
  assert.deepEqual(applyToolEvent([], 'tool_start', {}, 1000), []);
  assert.deepEqual(applyToolEvent([], 'tool_end', {call_id: 'c1'}, 1000), []);
  let rows = applyToolEvent([], 'tool_start', {tool_name: 'read', call_id: 'c1'}, 1000);
  rows = applyToolEvent(rows, 'tool_progress', {call_id: 'c1', object_label: ''}, 1000);
  assert.equal(rows[0].object, '');
  assert.deepEqual(applyToolEvent(rows, 'telemetry', {call_id: 'c1'}, 1000), rows);
});

test('a server label names a Connection tool and never survives as a hash', () => {
  let rows = applyToolEvent([], 'tool_start', {
    tool_name: 'mcp_connection_deadbeef',
    call_id: 'c1',
    tool_label: 'Personal tools · search_issues',
  }, 1000);
  assert.equal(rows[0].label, 'Personal tools · search_issues');
  assert.equal(toolStatusText(rows), 'Personal tools · search_issues');

  rows = applyToolEvent(rows, 'tool_end', {
    call_id: 'c1',
    tool_label: 'Personal tools · search_issues',
    outcome: 'succeeded',
    duration_ms: 2400,
  }, 1000);
  assert.equal(toolStatusText(rows), 'Personal tools · search_issues');

  const unresolved = applyToolEvent([], 'tool_start', {
    tool_name: 'mcp_connection_deadbeef',
    call_id: 'c2',
  }, 1000);
  assert.equal(unresolved[0].label, null);
  assert.equal(toolStatusText(unresolved), 'Calling an MCP tool');
});

test('a running row ticks from the instant this viewer saw it start', () => {
  let rows = applyToolEvent([], 'tool_start', {tool_name: 'read', call_id: 'c1'}, 1000);
  assert.equal(rows[0].startedAt, 1000);
  assert.equal(rowDurationMs(rows[0], 1000), 0);
  assert.equal(rowDurationMs(rows[0], 12_500), 11_500);

  rows = applyToolEvent(rows, 'tool_end', {
    call_id: 'c1',
    outcome: 'succeeded',
    duration_ms: 11_000,
  }, 20_000);
  assert.equal(rows[0].startedAt, null);
  assert.equal(rowDurationMs(rows[0], 99_999), 11_000, 'server truth, not the viewer clock');
});

test('a settlement without a measured duration shows none', () => {
  let rows = applyToolEvent([], 'tool_start', {tool_name: 'read', call_id: 'c1'}, 1000);
  rows = applyToolEvent(rows, 'tool_end', {call_id: 'c1', outcome: 'outcome_unknown'}, 5000);
  assert.equal(rows[0].state, 'failed');
  assert.equal(rowDurationMs(rows[0], 9999), null);
});

test('every non-succeeded outcome fails the row except structured review returns', () => {
  for (const outcome of ['failed', 'invalid_arguments', 'tool_contract_changed', 'outcome_unknown']) {
    const rows = applyToolEvent(
      applyToolEvent([], 'tool_start', {tool_name: 'read', call_id: 'c1'}, 1000),
      'tool_end',
      {call_id: 'c1', outcome},
      1000,
    );
    assert.equal(rows[0].state, 'failed', outcome);
  }
  const reviewed = applyToolEvent(
    applyToolEvent([], 'tool_start', {tool_name: 'attach_artifact', call_id: 'c2'}, 1000),
    'tool_end',
    {call_id: 'c2', outcome: 'failed', facts: {review_returned: true}},
    1000,
  );
  assert.equal(reviewed[0].state, 'review');
});

test('a label arriving later fills a row that started unnamed', () => {
  let rows = applyToolEvent([], 'tool_start', {tool_name: 'mcp_x', call_id: 'c1'}, 1000);
  rows = applyToolEvent(rows, 'tool_progress', {
    call_id: 'c1',
    tool_label: 'Notes · ping',
    object_label: 'ping',
  }, 1000);
  assert.equal(rows[0].label, 'Notes · ping');
  assert.equal(toolStatusText(rows), 'Notes · ping — ping');
});

test('a replayed start continues counting from the server-reported time', () => {
  const rows = applyToolEvent([], 'tool_start', {
    tool_name: 'mcp_connection_deadbeef',
    call_id: 'c1',
    elapsed_ms: 21_000,
  }, 1_000_000);
  assert.equal(rows[0].startedAt, 979_000);
  assert.equal(rowDurationMs(rows[0], 1_001_000), 22_000);
  assert.equal(rowDurationMs(rows[0], 1_000_000), 21_000);

  const live = applyToolEvent([], 'tool_start', {
    tool_name: 'read',
    call_id: 'c2',
    elapsed_ms: 0,
  }, 5000);
  assert.equal(live[0].startedAt, 5000);
});

test('the capped list still counts every step and times the group from its first call', () => {
  let rows = applyToolEvent([], 'tool_start', {tool_name: 'read', call_id: 'c1'}, 1000);
  for (let i = 1; i < MAX_TOOL_ROWS + 3; i++) {
    rows = applyToolEvent(rows, 'tool_start', {
      tool_name: 'search_web',
      call_id: `c${i}`,
    }, 2000 + i);
  }
  assert.equal(rows.length, MAX_TOOL_ROWS, 'the rows stay capped');
  const newest = rows[rows.length - 1];
  assert.equal(newest.ordinal, MAX_TOOL_ROWS + 3, 'the count outlives the dropped rows');
  assert.equal(newest.traceStartedAt, 1000, 'the group clock starts at the first call');
  assert.deepEqual(processGroupSummary(rows, null, 5000), {
    verb: 'Searching the web',
    verbId: 'chatFeature.tool.search_web',
    phase: null,
    count: MAX_TOOL_ROWS + 3,
    durationMs: 4000,
  });
});

test('the newest call names the group, and a server label outranks its catalogued verb', () => {
  let rows = applyToolEvent([], 'tool_start', {tool_name: 'bash', call_id: 'c1'}, 1000);
  assert.deepEqual(processGroupSummary(rows, null, 1500), {
    verb: 'Running a command',
    verbId: 'chatFeature.tool.bash',
    phase: null,
    count: 1,
    durationMs: 500,
  });

  rows = applyToolEvent(rows, 'tool_start', {
    tool_name: 'mcp_connection_deadbeef',
    call_id: 'c2',
    tool_label: 'Personal tools · search_issues',
  }, 2000);
  assert.deepEqual(processGroupSummary(rows, null, 3000), {
    verb: 'Personal tools · search_issues',
    verbId: null,
    phase: null,
    count: 2,
    durationMs: 2000,
  }, 'a server label is the line, and the clock still starts at the first call');
});

test('no call yet leaves the phase to name the work, with no count and no clock', () => {
  assert.equal(processGroupSummary([], null, 1000), null);
  assert.deepEqual(processGroupSummary([], 'working', 1000), {
    verb: '',
    verbId: null,
    phase: 'working',
    count: 0,
    durationMs: null,
  });
});

test('a hand-built row without the trace facts states its own place and nothing it did not measure', () => {
  const hand: ToolRow = {
    callId: 'c1',
    label: null,
    name: 'read',
    verb: 'Reading a document',
    verbId: 'chatFeature.tool.read',
    object: '',
    state: 'done',
    startedAt: null,
    durationMs: 1200,
  };
  assert.deepEqual(processGroupSummary([hand], null, 1000), {
    verb: 'Reading a document',
    verbId: 'chatFeature.tool.read',
    phase: null,
    count: 1,
    durationMs: null,
  });
});

