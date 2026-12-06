// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
import assert from 'node:assert/strict';
import test from 'node:test';
import {FIELD_WORDS, placeLabel, ROLES, rotationFailureNote} from './settings-models-labels.ts';

test('a place of the document is told as the card it is on and the field it is, in the words of the page', () => {
  const said: Record<string, string> = {
    'chat.default': 'Chat',
    'chat.default.model': 'Chat · Model',
    'chat.default.connection': 'Chat · Connection',
    'chat.default.model_kwargs.top_p': 'Chat · Model options (JSON) · top_p',
    embedding: 'Embedding',
    'embedding.dim': 'Embedding · Dimension',
    'embedding.provider': 'Embedding · Provider',
    'rerank.enabled': 'Rerank · Enabled',
    'rerank.strategy': 'Rerank · Reranker',
    'rerank.scorer': 'Rerank · Scoring model',
    'rerank.scorer.model_kwargs': 'Rerank · Scoring model · Model options (JSON)',
    'web.search[1].adapter': 'Web search #2 · Provider',
    'web.search[1].connection': 'Web search #2 · Connection',
    'web.extract[0].adapter': 'Web extract #1 · Provider',
    'web.search': 'Web search',
  };
  for (const [place, words] of Object.entries(said)) assert.equal(placeLabel(place), words, place);
});

test('every role and every field the page shows has words, and a role is told under Chat', () => {
  assert.deepEqual(ROLES.map(([role]) => placeLabel(`chat.roles.${role}.model`)), ['Chat · Extract · Model', 'Chat · Keyword · Model', 'Chat · Query · Model', 'Chat · Vision (VLM) · Model']);
  assert.equal(placeLabel('chat.roles.extract'), 'Chat · Extract');
  for (const key of Object.keys(FIELD_WORDS)) assert.notEqual(placeLabel(`embedding.${key}`), `Embedding · ${key}`, `${key} has words of its own`);
});

test('a place this cannot parse comes back as it came, and a field it does not know keeps its own name; nothing throws', () => {
  for (const place of ['', 'nothing', 'chat', 'chat.roles', 'web.search[x]', 'web.fetch[0].adapter', '.model', 'embedding.']) assert.equal(placeLabel(place), place);
  assert.equal(placeLabel('embedding.something_new'), 'Embedding · something_new');
});

test('a rotated key that did not pass is told by why and where, and a failure without a place by why alone', () => {
  assert.equal(
    rotationFailureNote([
      {where: 'chat.default', errorClass: 'unauthorized'}, {where: 'chat.roles.extract', errorClass: 'unauthorized'},
      {where: 'web.search[1]', errorClass: 'rate_limited+timeout'},
    ]),
    'The new key was saved, but its check failed (Chat and Chat · Extract: the key was refused, Web search #2: it was rate limited and it timed out).',
  );
  assert.equal(rotationFailureNote([{where: null, errorClass: 'timeout'}]), 'The new key was saved, but its check failed (it timed out).');
  assert.equal(
    rotationFailureNote([{where: 'embedding', errorClass: 'a-class-the-server-adds-later'}]),
    'The new key was saved, but its check failed (Embedding: an unexpected error).',
  );
});
