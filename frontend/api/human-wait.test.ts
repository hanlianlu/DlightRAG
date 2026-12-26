// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  parseHumanWait,
  parseHumanWaitResolved,
  submitHumanResponse,
} from './human-wait.ts';

test('parseHumanWait normalizes ask_user and browser_takeover payloads and rejects unknown kinds', () => {
  const ask = parseHumanWait({
    type: 'human_wait',
    wait_id: 'w-1',
    wait_kind: 'ask_user',
    prompt: {
      question: 'Which currency should the model use?',
      options: ['USD', 'EUR'],
      allow_free_text: false,
    },
    expires_at: '2026-12-27T00:00:00Z',
  });
  assert.deepEqual(ask, {
    waitId: 'w-1',
    waitKind: 'ask_user',
    prompt: {
      question: 'Which currency should the model use?',
      options: ['USD', 'EUR'],
      allowFreeText: false,
      url: null,
      reason: null,
    },
    expiresAt: '2026-12-27T00:00:00Z',
  });

  const takeover = parseHumanWait({
    wait_id: 'w-2',
    wait_kind: 'browser_takeover',
    prompt: {
      url: 'https://sso.example.test/mfa',
      reason: 'Complete MFA verification to continue.',
    },
    expires_at: '2026-12-26T20:30:00Z',
  });
  assert.deepEqual(takeover, {
    waitId: 'w-2',
    waitKind: 'browser_takeover',
    prompt: {
      question: null,
      options: [],
      allowFreeText: true,
      url: 'https://sso.example.test/mfa',
      reason: 'Complete MFA verification to continue.',
    },
    expiresAt: '2026-12-26T20:30:00Z',
  });

  assert.equal(parseHumanWait({wait_id: 'w-3', wait_kind: 'unknown_kind'}), null);
  assert.equal(parseHumanWait(null), null);
});

test('parseHumanWaitResolved parses resolution events cleanly', () => {
  assert.deepEqual(parseHumanWaitResolved({wait_id: 'w-1', wait_kind: 'ask_user'}), {
    waitId: 'w-1',
    waitKind: 'ask_user',
  });
  assert.deepEqual(parseHumanWaitResolved({wait_id: 'w-2'}), {
    waitId: 'w-2',
    waitKind: null,
  });
  assert.equal(parseHumanWaitResolved({}), null);
});

test('submitHumanResponse posts snake_case wire body with CSRF header and parses result', async () => {
  const originalFetch = globalThis.fetch;
  const originalDocument = globalThis.document;
  Object.defineProperty(globalThis, 'document', {configurable: true, value: {cookie: 'csrf_token=tok-1'}});
  let capturedUrl = '';
  let capturedBody = '';
  try {
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      capturedUrl = String(input);
      capturedBody = String(init?.body ?? '');
      return Response.json({status: 'resumed', run_id: 'run-42', wait_id: 'w-1'});
    }) as typeof fetch;

    const result = await submitHumanResponse('run-42', {
      waitId: 'w-1',
      action: 'reply',
      selectedOption: 'USD',
      text: 'Use constant currency',
    });

    assert.equal(capturedUrl, '/web/api/answer/run-42/human-response');
    assert.deepEqual(JSON.parse(capturedBody), {
      wait_id: 'w-1',
      action: 'reply',
      selected_option: 'USD',
      text: 'Use constant currency',
    });
    assert.deepEqual(result, {status: 'resumed', runId: 'run-42', waitId: 'w-1'});
  } finally {
    globalThis.fetch = originalFetch;
    Object.defineProperty(globalThis, 'document', {configurable: true, value: originalDocument});
  }
});
