// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createSchedule,
  deleteSchedule,
  listScheduleFires,
  listSchedules,
  pauseSchedule,
  previewCadence,
  runScheduleNow,
  updateSchedule,
} from './schedules.ts';
import {ApiError} from './wire.ts';

const originalFetch = globalThis.fetch;
const originalDocument = globalThis.document;
test.beforeEach(() => {
  Object.defineProperty(globalThis, 'document', {
    configurable: true,
    value: {cookie: 'dlightrag_web_csrf=csrf-token'},
  });
});
test.afterEach(() => {
  globalThis.fetch = originalFetch;
  Object.defineProperty(globalThis, 'document', {configurable: true, value: originalDocument});
});

const wireSchedule = {
  schedule_id: 'schedule/1',
  name: 'Weekly review',
  prompt: 'Summarize the week.',
  workspaces: ['alpha'],
  target: 'new_conversation',
  conversation_id: null,
  zone: 'Europe/Stockholm',
  cron: '0 8 * * 1',
  at: null,
  max_tokens_per_day: 2_000_000,
  goal_max_rounds: null,
  independent: false,
  state: 'active',
  pause_reason: null,
  changed_by: 'owner',
  change_reason: null,
  check: null,
  next_fire_at: '2026-12-14T07:00:00.000000Z',
  created_at: '2026-12-07T10:00:20.000000Z',
  updated_at: '2026-12-07T10:00:20.000000Z',
};

/** One Fire as the wire sends it: every field present, null where it has nothing to say. */
function wireFire(extra: Record<string, unknown>): Record<string, unknown> {
  return {
    reason: null, run_id: null, conversation_id: null, missed_count: null, last_slot: null, origin: 'clock',
    input_preview: null, last_error: null, flag_message: null, plan: null, ...extra,
  };
}

interface Sent {
  url: string;
  init: RequestInit | undefined;
}

function answering(reply: unknown, status = 200): Sent[] {
  const sent: Sent[] = [];
  globalThis.fetch = async (url, init) => {
    sent.push({url: String(url), init});
    return Response.json(reply, {status});
  };
  return sent;
}

test('the list keeps its times as dates, its recurrence or single time as stated, and carries the default ceiling', async () => {
  answering({
    schedules: [wireSchedule, {...wireSchedule, schedule_id: 's2', cron: null, at: '2099-06-01T06:00:00.000000Z', state: 'paused', pause_reason: 'paused by its owner', changed_by: 'agent'}],
    default_max_tokens_per_day: 1_500_000,
  });

  const {schedules, defaultMaxTokensPerDay} = await listSchedules();

  assert.equal(defaultMaxTokensPerDay, 1_500_000);
  assert.deepEqual(schedules[0], {
    scheduleId: 'schedule/1',
    name: 'Weekly review',
    prompt: 'Summarize the week.',
    workspaces: ['alpha'],
    target: 'new_conversation',
    conversationId: null,
    zone: 'Europe/Stockholm',
    cron: '0 8 * * 1',
    at: null,
    maxTokensPerDay: 2_000_000,
    goalMaxRounds: null,
    independent: false,
    state: 'active',
    pauseReason: null,
    changedBy: 'owner',
    changeReason: null,
    check: null,
    nextFireAt: new Date('2026-12-14T07:00:00Z'),
  });
  assert.equal(schedules[1].cron, null);
  assert.deepEqual(schedules[1].at, new Date('2099-06-01T06:00:00Z'));
  assert.equal(schedules[1].pauseReason, 'paused by its owner');
  assert.equal(schedules[1].changedBy, 'agent');
});

test('a Schedule this client cannot interpret fails the read instead of being guessed', async () => {
  answering({schedules: [{...wireSchedule, state: 'sleeping'}], default_max_tokens_per_day: 1});
  await assert.rejects(listSchedules(), ApiError);
  answering({schedules: [{...wireSchedule, next_fire_at: 'Monday'}], default_max_tokens_per_day: 1});
  await assert.rejects(listSchedules(), ApiError);
  answering({schedules: [{...wireSchedule, changed_by: 'someone'}], default_max_tokens_per_day: 1});
  await assert.rejects(listSchedules(), ApiError);
});

test('a new Schedule is one POST of snake_case JSON with the CSRF token, and answers the Schedule', async () => {
  const sent = answering(wireSchedule, 201);

  const created = await createSchedule({
    name: 'Weekly review',
    prompt: 'Summarize the week.',
    workspaces: ['alpha'],
    target: 'same_conversation',
    zone: 'Europe/Stockholm',
    cron: '0 8 * * 1',
    maxTokensPerDay: 500,
    goalMaxRounds: 4,
  });

  assert.equal(created.scheduleId, 'schedule/1');
  assert.equal(sent[0].url, '/web/api/schedules');
  assert.equal(sent[0].init?.method, 'POST');
  const headers = new Headers(sent[0].init?.headers);
  assert.equal(headers.get('X-CSRF-Token'), 'csrf-token');
  assert.equal(headers.get('Content-Type'), 'application/json');
  assert.deepEqual(JSON.parse(String(sent[0].init?.body)), {
    name: 'Weekly review',
    prompt: 'Summarize the week.',
    workspaces: ['alpha'],
    target: 'same_conversation',
    zone: 'Europe/Stockholm',
    cron: '0 8 * * 1',
    max_tokens_per_day: 500,
    goal_max_rounds: 4,
  });
});

test('a new schedule says it is independent only when it is, and an edit has no way to say it', async () => {
  const sent = answering({...wireSchedule, independent: true});

  const created = await createSchedule({
    name: 'Alone', prompt: 'Ask.', workspaces: ['alpha'], target: 'new_conversation',
    maxTokensPerDay: 500, zone: 'UTC', cron: '0 8 * * 1', independent: true,
  });
  await createSchedule({
    name: 'Plain', prompt: 'Ask.', workspaces: ['alpha'], target: 'new_conversation',
    maxTokensPerDay: 500, zone: 'UTC', cron: '0 8 * * 1',
  });

  assert.equal(created.independent, true);
  assert.equal(JSON.parse(String(sent[0].init?.body)).independent, true);
  assert.equal('independent' in JSON.parse(String(sent[1].init?.body)), false);
});

test('a schedule the server states no independence for is refused', async () => {
  const {independent: _independent, ...without} = wireSchedule;
  answering(without);

  await assert.rejects(pauseSchedule('s1'), /HTTP 200/);
});

test('an edit names only what changed, and an id that needs escaping is escaped', async () => {
  const sent = answering(wireSchedule);

  await updateSchedule('schedule/1', {name: 'Monday review', maxTokensPerDay: 10});

  assert.equal(sent[0].url, '/web/api/schedules/schedule%2F1');
  assert.equal(sent[0].init?.method, 'PATCH');
  assert.deepEqual(JSON.parse(String(sent[0].init?.body)), {name: 'Monday review', max_tokens_per_day: 10});
});

test('pausing and deleting are bodiless writes that carry the CSRF token, and a refusal keeps the server\'s reason', async () => {
  const sent = answering(wireSchedule);
  await pauseSchedule('s1');
  assert.deepEqual([sent[0].url, sent[0].init?.method, sent[0].init?.body], ['/web/api/schedules/s1/pause', 'POST', undefined]);
  assert.equal(new Headers(sent[0].init?.headers).get('X-CSRF-Token'), 'csrf-token');

  globalThis.fetch = async () => new Response(null, {status: 204});
  await deleteSchedule('s1');

  globalThis.fetch = async () => Response.json(
    {detail: 'a completed Schedule has nothing left to pause', error_type: 'conflict'},
    {status: 409},
  );
  await assert.rejects(pauseSchedule('s1'), (error: unknown) => (
    error instanceof ApiError && error.status === 409 && error.detail === 'a completed Schedule has nothing left to pause'
  ));
  globalThis.fetch = async () => Response.json({detail: 'Schedule not found', error_type: 'not_found'}, {status: 404});
  await assert.rejects(deleteSchedule('s1'), (error: unknown) => error instanceof ApiError && error.status === 404);
});

test('running now answers the Fire, whose state says what became of it', async () => {
  const sent = answering({
    fire_id: 'f1',
    schedule_id: 's1',
    slot: '2026-12-07T10:00:20.000000Z',
    state: 'refused',
    reason: 'its owner can no longer read any of its workspaces',
    run_id: null,
    conversation_id: null,
    missed_count: null,
    last_slot: null,
    origin: 'manual',
    input_preview: null,
    last_error: null,
    flag_message: null,
    plan: null,
  });

  const fire = await runScheduleNow('s1');

  assert.equal(sent[0].url, '/web/api/schedules/s1/run');
  assert.deepEqual(fire, {
    fireId: 'f1',
    slot: new Date('2026-12-07T10:00:20Z'),
    state: 'refused',
    reason: 'its owner can no longer read any of its workspaces',
    conversationId: null,
    missedCount: null,
    origin: 'manual',
    inputPreview: null,
    flagMessage: null,
    plan: null,
  });
});

test('a page of Fires is asked for by its cursor and answers the cursor of the next', async () => {
  const sent = answering({
    fires: [wireFire({
      fire_id: 'f2', slot: '2026-12-14T07:00:00.000000Z', state: 'succeeded', conversation_id: 'c1',
    })],
    next_cursor: '2026-12-14T07:00:00.000000Z',
  });

  const page = await listScheduleFires('s1', '2026-12-21T07:00:00.000000Z');

  assert.equal(sent[0].url, '/web/api/schedules/s1/fires?limit=20&cursor=2026-12-21T07%3A00%3A00.000000Z');
  assert.equal(page.items[0].conversationId, 'c1');
  assert.equal(page.nextCursor, '2026-12-14T07:00:00.000000Z');
});

test('a preview answers the slots as dates, and a cadence saving would refuse is the refusal with its reason', async () => {
  const sent = answering({
    zone: 'UTC',
    slots: [
      {at: '2026-12-08T08:00:00.000000Z', local: '2026-12-08T08:00:00+00:00'},
      {at: '2026-12-15T08:00:00.000000Z', local: '2026-12-15T08:00:00+00:00'},
    ],
  });

  const slots = await previewCadence({zone: 'UTC', cron: '0 8 * * 2'}, false);

  assert.deepEqual(slots, [new Date('2026-12-08T08:00:00Z'), new Date('2026-12-15T08:00:00Z')]);
  assert.deepEqual(JSON.parse(String(sent[0].init?.body)), {zone: 'UTC', cron: '0 8 * * 2', check: false});

  globalThis.fetch = async () => Response.json(
    {detail: 'slots may be at least 60 minutes apart', error_type: 'validation'},
    {status: 422},
  );
  await assert.rejects(previewCadence({zone: 'UTC', cron: '* * * * *'}, false), (error: unknown) => (
    error instanceof ApiError && error.status === 422 && error.detail === 'slots may be at least 60 minutes apart'
  ));
});

test('a Fire reads the line its run told its owner and what it decided about the Schedule\'s clock', async () => {
  answering({
    fires: [wireFire({
      fire_id: 'f1', slot: '2026-12-07T10:00:00.000000Z', state: 'succeeded', conversation_id: 'c1',
      flag_message: 'Results are due 15 Feb.',
      plan: {kind: 'next', at: '2027-02-15T08:00:00.000000Z', reason: 'Nothing moves before then.'},
    }), wireFire({fire_id: 'f0', slot: '2026-12-06T10:00:00.000000Z', state: 'succeeded'})],
    next_cursor: null,
  });

  const page = await listScheduleFires('s1', null);

  assert.equal(page.items[0].flagMessage, 'Results are due 15 Feb.');
  assert.deepEqual(page.items[0].plan, {
    kind: 'next', at: new Date('2027-02-15T08:00:00Z'), reason: 'Nothing moves before then.',
  });
  // A Fire that told nothing and decided nothing says null for both.
  assert.equal(page.items[1].flagMessage, null);
  assert.equal(page.items[1].plan, null);
});

test('a Schedule that carries a check command reads it whole with what its checks did, as dates and counts', async () => {
  answering({
    schedules: [{
      ...wireSchedule,
      target: 'same_conversation',
      check: {
        command: 'python3 watch/check.py',
        last_at: '2026-12-07T10:05:20.000000Z',
        last_result: 'failed',
        last_note: 'it did not end within 120 seconds',
        checks_today: 7,
        seconds_today: 340,
        limit_seconds: 3600,
        failures: 1,
        held: true,
      },
    }],
    default_max_tokens_per_day: 1,
  });

  const {schedules} = await listSchedules();

  assert.deepEqual(schedules[0].check, {
    command: 'python3 watch/check.py',
    lastAt: new Date('2026-12-07T10:05:20Z'),
    lastResult: 'failed',
    lastNote: 'it did not end within 120 seconds',
    checksToday: 7,
    secondsToday: 340,
    limitSeconds: 3600,
    failures: 1,
    held: true,
  });
});

test('a Fire a check started or failed says so, and shows the first line of what the check printed', async () => {
  answering({
    fires: [wireFire({
      fire_id: 'f1', slot: '2026-12-07T10:00:00.000000Z', state: 'started', conversation_id: 'c1',
      origin: 'check', input_preview: 'new annual report dated 2026-12-01',
    }), wireFire({
      fire_id: 'f0', slot: '2026-12-07T09:55:00.000000Z', state: 'check_failed',
      reason: 'it did not end within 120 seconds', origin: 'check',
    })],
    next_cursor: null,
  });

  const page = await listScheduleFires('s1', null);

  assert.equal(page.items[0].origin, 'check');
  assert.equal(page.items[0].inputPreview, 'new annual report dated 2026-12-01');
  assert.equal(page.items[1].state, 'check_failed');
  assert.equal(page.items[1].inputPreview, null);
});

test('a Fire an outside call started reads as external, with the first line of the text it carried', async () => {
  answering({
    fires: [wireFire({
      fire_id: 'f1', slot: '2026-12-07T10:00:00.000000Z', state: 'started', conversation_id: 'c1',
      origin: 'external', input_preview: 'Build 4471 failed on main.',
    })],
    next_cursor: null,
  });

  const page = await listScheduleFires('s1', null);

  assert.equal(page.items[0].origin, 'external');
  assert.equal(page.items[0].inputPreview, 'Build 4471 failed on main.');
});

test('a Fire or a Schedule that leaves out a field the server always sends is refused, not read with a default', async () => {
  const {plan: _plan, ...withoutPlan} = wireFire({fire_id: 'f1', slot: '2026-12-07T10:00:00.000000Z', state: 'succeeded'});
  answering({fires: [withoutPlan], next_cursor: null});
  await assert.rejects(listScheduleFires('s1', null), ApiError);

  const {check: _check, ...withoutCheck} = wireSchedule;
  answering({schedules: [withoutCheck], default_max_tokens_per_day: 1});
  await assert.rejects(listSchedules(), ApiError);
});
