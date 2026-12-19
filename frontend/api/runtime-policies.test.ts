// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  getRuntimePolicy,
  listRuntimePolicies,
  listRuntimePolicyChanges,
  putRuntimePolicy,
  restoreRuntimePolicy,
  type RuntimePolicy,
  shapeVocabulary,
} from './runtime-policies.ts';
import {ApiError} from './wire.ts';
import {readFileSync} from 'node:fs';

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

/** One policy as the wire sends it: a plain document of one bounded number. */
function wirePolicy(extra: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    key: 'standing',
    title: 'Trust',
    description: 'What it is.',
    consequence: 'What a change does.',
    targeted: false,
    shape: {
      kind: 'object',
      fields: [{
        name: 'max_age_days',
        title: 'Days',
        description: 'Days.',
        default: 30,
        shape: {kind: 'integer', minimum: 1, maximum: 3650},
      }],
    },
    default: {max_age_days: 30},
    policy: {max_age_days: 7},
    version: '2026-10-09T08:00:00.000001Z',
    updated_at: '2026-10-09T08:00:00.123456Z',
    updated_by: 'admin@example.com',
    unreadable: null,
    ...extra,
  };
}

test('the list is read in the reader\'s language, and each policy arrives typed with its shape in camel case', async () => {
  const requested: string[] = [];
  globalThis.fetch = async (input) => {
    requested.push(String(input));
    return Response.json({policies: [wirePolicy()], access_note: null});
  };

  const {policies: [policy]} = await listRuntimePolicies('zh');

  assert.deepEqual(requested, ['/web/api/runtime-policies?locale=zh']);
  assert.equal(policy?.key, 'standing');
  assert.deepEqual(policy?.document, {max_age_days: 7});
  assert.equal(policy?.version, '2026-10-09T08:00:00.000001Z');
  assert.deepEqual(policy?.updatedAt, new Date('2026-10-09T08:00:00.123Z'));
  assert.deepEqual(policy?.shape, {
    kind: 'object',
    fields: [{
      name: 'max_age_days',
      title: 'Days',
      description: 'Days.',
      default: 30,
      shape: {kind: 'integer', minimum: 1, maximum: 3650},
    }],
  });
});

test('a targeted policy\'s shape is a value and the bounds of its rules, and a value that may be nothing keeps the policy\'s word for it', async () => {
  globalThis.fetch = async () => Response.json({
    access_note: null,
    policies: [wirePolicy({
      key: 'active_answer_runs',
      targeted: true,
      shape: {
        kind: 'targeted',
        value: {kind: 'nullable', of: {kind: 'integer', minimum: 1}, none_label: 'no limit'},
        max_rules: 100,
        claim_max_length: 64,
        match_max_length: 256,
      },
      default: {default: null, rules: []},
      policy: {default: null, rules: []},
    })],
  });

  const {policies: [policy]} = await listRuntimePolicies('en');

  assert.deepEqual(policy?.shape, {
    kind: 'targeted',
    value: {kind: 'nullable', of: {kind: 'integer', minimum: 1}, noneLabel: 'no limit'},
    maxRules: 100,
    claimMaxLength: 64,
    matchMaxLength: 256,
  });
});

test('a shape this client does not know is read as JSON text, in its place and nowhere else', async () => {
  globalThis.fetch = async () => Response.json({
    access_note: null,
    policies: [wirePolicy({
      shape: {
        kind: 'object',
        fields: [
          {name: 'known', title: 'Known', description: '', default: 1, shape: {kind: 'integer'}},
          {name: 'novel', title: 'Novel', description: '', default: 1, shape: {kind: 'calendar', zone: 'UTC'}},
          {name: 'broken', title: 'Broken', description: '', default: 1, shape: {kind: 'integer', minimum: 'low'}},
        ],
      },
    })],
  });

  const {policies: [policy]} = await listRuntimePolicies('en');

  assert.deepEqual(policy?.shape.kind === 'object' && policy.shape.fields.map((field) => field.shape.kind), ['integer', 'json', 'json']);
});

test('a reply that is no policy list is refused, never read as an empty list', async () => {
  for (const body of [{}, {policies: [{key: 'standing'}], access_note: null}, {policies: 'none', access_note: null}, {policies: []}, []]) {
    globalThis.fetch = async () => Response.json(body);
    await assert.rejects(listRuntimePolicies('en'), ApiError);
  }
});

test('a policy whose stored document no longer fits arrives with no document and the reason', async () => {
  globalThis.fetch = async () => Response.json({policies: [wirePolicy({policy: null, unreadable: 'standing: max_age_days: wrong'})], access_note: null});

  const {policies: [policy]} = await listRuntimePolicies('en') as unknown as {policies: [RuntimePolicy]};

  assert.equal(policy.document, null);
  assert.equal(policy.unreadable, 'standing: max_age_days: wrong');
});

test('a write names the version it was made from, carries the CSRF token, and sends the document as it stands', async () => {
  let seen: {url: string; init: RequestInit | undefined} | undefined;
  globalThis.fetch = async (input, init) => {
    seen = {url: String(input), init};
    return Response.json(wirePolicy({policy: {max_age_days: 14}}));
  };

  const saved = await putRuntimePolicy('standing', {max_age_days: 14}, '2026-10-09T08:00:00.000001Z', 'en');

  assert.equal(seen?.url, '/web/api/runtime-policies/standing?locale=en');
  assert.equal(seen?.init?.method, 'PUT');
  assert.deepEqual(seen?.init?.headers, {
    'Content-Type': 'application/json',
    'X-CSRF-Token': 'csrf-token',
    'If-Match': '2026-10-09T08:00:00.000001Z',
  });
  assert.equal(seen?.init?.body, '{"max_age_days":14}');
  assert.deepEqual(saved.document, {max_age_days: 14});
});

test('a key is encoded into the path it is written to', async () => {
  const requested: string[] = [];
  globalThis.fetch = async (input) => {
    requested.push(String(input));
    return Response.json(wirePolicy());
  };

  await getRuntimePolicy('a/b c', 'en');

  assert.equal(requested[0], '/web/api/runtime-policies/a%2Fb%20c?locale=en');
});

test('a document the server refuses keeps the server\'s own words, and a stale version is a conflict', async () => {
  globalThis.fetch = async () => Response.json(
    {detail: 'max_age_days: Input should be greater than or equal to 1', error_type: 'validation'},
    {status: 422},
  );
  await assert.rejects(putRuntimePolicy('standing', {max_age_days: 0}, '0', 'en'), (error: unknown) => {
    assert.ok(error instanceof ApiError);
    assert.equal(error.status, 422);
    assert.equal(error.detail, 'max_age_days: Input should be greater than or equal to 1');
    return true;
  });

  globalThis.fetch = async () => Response.json({detail: 'changed since you read it', error_type: 'conflict'}, {status: 409});
  await assert.rejects(putRuntimePolicy('standing', {max_age_days: 3}, '0', 'en'), (error: unknown) => {
    assert.ok(error instanceof ApiError);
    assert.equal(error.status, 409);
    assert.equal(error.errorType, 'conflict');
    return true;
  });

  globalThis.fetch = async () => Response.json({detail: 'forbidden', error_type: 'auth'}, {status: 403});
  await assert.rejects(listRuntimePolicies('en'), (error: unknown) => error instanceof ApiError && error.status === 403);
});

test('the history is read newest first, with the documents before and after, the moment as a date, and where the next page starts', async () => {
  const requested: string[] = [];
  globalThis.fetch = async (input) => {
    requested.push(String(input));
    return Response.json({
      changes: [
        {change_id: 9, changed_at: '2026-10-09T08:01:00Z', changed_by: 'ops', previous: {max_age_days: 7}, value: {max_age_days: 14}},
        {change_id: 8, changed_at: '2026-10-09T08:00:00Z', changed_by: 'admin', previous: null, value: {max_age_days: 7}},
      ],
      next_before: 8,
    });
  };

  const page = await listRuntimePolicyChanges('standing', 10);
  await listRuntimePolicyChanges('standing', 10, page.nextBefore);

  assert.deepEqual(requested, [
    '/web/api/runtime-policies/standing/changes?limit=10',
    '/web/api/runtime-policies/standing/changes?limit=10&before=8',
  ]);
  assert.deepEqual(page.changes.map((change) => [change.changeId, change.changedBy, change.previous, change.value]), [
    [9, 'ops', {max_age_days: 7}, {max_age_days: 14}],
    [8, 'admin', null, {max_age_days: 7}],
  ]);
  assert.deepEqual(page.changes[0]?.changedAt, new Date('2026-10-09T08:01:00Z'));
  assert.equal(page.nextBefore, 8);
});

test('the last page of the history names no next, and a reply with no cursor is refused', async () => {
  globalThis.fetch = async () => Response.json({changes: [], next_before: null});
  assert.equal((await listRuntimePolicyChanges('standing', 10)).nextBefore, null);
  globalThis.fetch = async () => Response.json({changes: []});
  await assert.rejects(listRuntimePolicyChanges('standing', 10), ApiError);
});

test('a change that restored the default has no document after it', async () => {
  globalThis.fetch = async () => Response.json({
    changes: [{change_id: 3, changed_at: '2026-10-09T08:02:00Z', changed_by: 'ops', previous: {max_age_days: 14}, value: null}],
    next_before: null,
  });

  const page = await listRuntimePolicyChanges('standing', 10);

  assert.equal(page.changes[0]?.value, null);
  assert.deepEqual(page.changes[0]?.previous, {max_age_days: 14});
});

test('a change with no moment, or a list with no word on who may change the policies, is refused', async () => {
  globalThis.fetch = async () => Response.json({
    changes: [{change_id: 3, changed_at: null, changed_by: 'ops', previous: null, value: {}}],
    next_before: null,
  });
  await assert.rejects(listRuntimePolicyChanges('standing', 10), ApiError);
  globalThis.fetch = async () => Response.json({policies: [wirePolicy()]});
  await assert.rejects(listRuntimePolicies('en'), ApiError);
});

test('the list carries the sentence said where every signed-in user may change the policies', async () => {
  globalThis.fetch = async () => Response.json({policies: [wirePolicy()], access_note: 'No access rules here.'});

  assert.equal((await listRuntimePolicies('en')).accessNote, 'No access rules here.');
});

test('restoring the default names the version it was made from and the language, and answers the policy as it stands', async () => {
  let seen: {url: string; init: RequestInit | undefined} | undefined;
  globalThis.fetch = async (input, init) => {
    seen = {url: String(input), init};
    return Response.json(wirePolicy({policy: {max_age_days: 30}, version: '0', updated_at: null, updated_by: null}));
  };

  const restored = await restoreRuntimePolicy('standing', 'v7', 'zh');

  assert.equal(seen?.url, '/web/api/runtime-policies/standing?locale=zh');
  assert.equal(seen?.init?.method, 'DELETE');
  assert.deepEqual(seen?.init?.headers, {'X-CSRF-Token': 'csrf-token', 'If-Match': 'v7'});
  assert.equal(restored.version, '0');
  assert.equal(restored.updatedAt, null);
});

test('the shapes this client draws are the ones the server writes, with the keys it reads of each', () => {
  // `policy-shape-vocabulary.json` is the server's own list (`dlightrag.application.policies.shape`), which a test of
  // its own holds to what it writes. A kind or key on one side only is a form drawn as JSON text, or a field not read.
  const server = JSON.parse(readFileSync(new URL('./policy-shape-vocabulary.json', import.meta.url), 'utf8')) as unknown;

  assert.deepEqual(shapeVocabulary(), server);
});
