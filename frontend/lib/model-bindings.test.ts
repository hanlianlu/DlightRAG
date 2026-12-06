// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
import assert from 'node:assert/strict';
import test from 'node:test';
import type {BindingsDocument} from '../api/models.ts';
import {OPENROUTER, VOYAGE, wireDocument} from '../testing/models.ts';
import {changes, draftOf, emptyDraft, endpointHost, getAt, missingOf, newChat, newEmbedding, newWebEntry, placeOf, setAt, shortRevision} from './model-bindings.ts';

const document = wireDocument() as unknown as BindingsDocument;

test('a deployment with nothing published starts from a draft that names no model, and cannot be published', () => {
  assert.deepEqual([...missingOf(emptyDraft())], ['chat.default', 'embedding']);
  assert.deepEqual(emptyDraft().chat.roles, {extract: 'inherit', keyword: 'inherit', query: 'inherit', vlm: 'inherit'});
  assert.equal(missingOf(draftOf(document)).size, 0);
});

test('a draft lacks every place a publication cannot do without, by the server\'s names, and only where it is switched on', () => {
  let draft = setAt(draftOf(document), ['chat', 'default', 'model'], '');
  draft = setAt(draft, ['embedding', 'dim'], undefined);
  draft = setAt(draft, ['chat', 'roles', 'vlm'], {connection: '', provider: 'openai', model: 'v'});
  draft = setAt(draft, ['web', 'search'], [{adapter: 'exa', connection: ''}]);
  assert.deepEqual([...missingOf(draft)], ['chat.default.model', 'chat.roles.vlm.connection', 'embedding.dim', 'web.search[0].connection']);
  const hosted = setAt(setAt(draftOf(document), ['rerank'], {enabled: true, strategy: 'voyage_reranker', connection: OPENROUTER, model: ''}), ['chat', 'default', 'model'], 'x');
  assert.deepEqual([...missingOf(hosted)], ['rerank.model']);
  assert.equal(missingOf(setAt(hosted, ['rerank', 'enabled'], false)).size, 0);
  assert.deepEqual([placeOf(['web', 'search', 0, 'connection']), placeOf(['chat', 'roles', 'extract'])], ['web.search[0].connection', 'chat.roles.extract']);
});

test('editing returns a new draft and leaves the published document alone; undefined removes the key', () => {
  const draft = draftOf(document);
  const edited = setAt(draft, ['chat', 'default', 'model'], 'other');
  assert.deepEqual([getAt(edited, ['chat', 'default', 'model']), getAt(draft, ['chat', 'default', 'model']), document.chat.default.model], ['other', 'gpt-test', 'gpt-test']);
  assert.equal('temperature' in (setAt(edited, ['chat', 'default', 'temperature'], undefined).chat.default ?? {}), false);
  assert.equal(getAt(setAt(draft, ['chat', 'roles', 'extract'], {connection: OPENROUTER, provider: 'openai', model: 'x'}), ['chat', 'roles', 'extract', 'model']), 'x');
});

test('the diff names each place that changed as the server names it, whether it was added, changed or removed', () => {
  const before = draftOf(document);
  assert.deepEqual(changes(before, structuredClone(before)), []);
  const edited = setAt(setAt(before, ['chat', 'default', 'model'], 'other'), ['chat', 'default', 'temperature'], undefined);
  const after = setAt(edited, ['web', 'search'], [...before.web.search, {adapter: 'tavily', connection: VOYAGE}]);
  const found = new Map(changes(before, after).map((change) => [change.where, [change.before, change.after]]));
  assert.deepEqual(found.get('chat.default.model'), ['gpt-test', 'other']);
  assert.deepEqual(found.get('web.search[1].adapter'), [undefined, 'tavily']);
  assert.deepEqual(found.get('chat.default.temperature'), [1, undefined]);
  assert.equal(found.size, 4, 'the added entry also states its Connection');
  // An option that is no longer stated falls back to the server's default; an assignment that is gone has none.
  const fallsBack = new Map(changes(before, after).map((change) => [change.where, change.fallsBack]));
  assert.deepEqual([fallsBack.get('chat.default.temperature'), fallsBack.get('chat.default.model')], [true, false]);
  const own = setAt(before, ['chat', 'roles', 'extract'], {connection: OPENROUTER, provider: 'openai', model: 'x'});
  assert.equal(changes(own, before).find((change) => change.where === 'chat.roles.extract.model')?.fallsBack, false);
  assert.ok(changes(emptyDraft(), before).some((change) => change.where === 'embedding.model'));
});

test('an endpoint and a revision have short names', () => {
  assert.deepEqual([endpointHost('https://openrouter.example.test/v1?x=1'), endpointHost('http://localhost:8000'), endpointHost(null)], ['openrouter.example.test', 'localhost:8000', null]);
  assert.equal(shortRevision(`sha256:${'a'.repeat(64)}`), 'sha256:aaaaaaaa');
});

test('a new assignment names its Connection and provider and states no option, so no sampling parameter is defaulted', () => {
  assert.deepEqual(newChat(OPENROUTER), {connection: OPENROUTER, provider: 'openai', model: ''});
  assert.deepEqual(newEmbedding(VOYAGE), {connection: VOYAGE, provider: 'voyage', model: '', dim: 1024});
  assert.deepEqual([newWebEntry('exa', OPENROUTER), newWebEntry('browser', OPENROUTER)], [{adapter: 'exa', connection: OPENROUTER}, {adapter: 'browser'}]);
});

test('a container that was null and now holds values says so in the places below it, and has no line of its own', () => {
  const before = emptyDraft();
  const after = setAt(setAt(before, ['chat', 'default'], newChat(OPENROUTER)), ['chat', 'default', 'model'], 'm1');
  const lines = changes(before, after).map((change) => change.where);
  assert.deepEqual(lines, ['chat.default.connection', 'chat.default.provider', 'chat.default.model']);
  assert.deepEqual(changes(after, before).map((change) => change.where), lines);
});
