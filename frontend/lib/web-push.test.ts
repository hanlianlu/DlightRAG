// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
import assert from 'node:assert/strict';
import {test} from 'node:test';
import {applicationServerKeysMatch, urlBase64ToUint8Array} from './web-push.ts';

test('applicationServerKeysMatch detects matching and rotated VAPID public keys', () => {
  // Base64url-encoded 4-byte test keys
  const keyA = 'AQIDBA';
  const keyB = 'AQIDBQ';
  const bufA = urlBase64ToUint8Array(keyA).buffer;
  const bufB = urlBase64ToUint8Array(keyB).buffer;

  assert.equal(applicationServerKeysMatch(bufA, keyA), true);
  assert.equal(applicationServerKeysMatch(bufA, keyB), false);
  assert.equal(applicationServerKeysMatch(bufB, keyA), false);
  assert.equal(applicationServerKeysMatch(null, keyA), false);
  assert.equal(applicationServerKeysMatch(undefined, keyA), false);
});
