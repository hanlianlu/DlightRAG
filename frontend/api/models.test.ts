// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
import assert from 'node:assert/strict';
import test from 'node:test';
import {draftOf} from '../lib/model-bindings.ts';
import {OLDER, OPENROUTER, REVISION, USES, wireConnection, wireDocument, wireHead, wirePublication, wireRevision} from '../testing/models.ts';
import {
  type BindingsDocument, checkModelConnection, createModelConnection, getBindings, getCatalogue, getModelConnections, getRevision, getRevisions,
  isRevisionConflict, PublicationRefused, publishBindings, restoreBindings, rotateModelConnection,
} from './models.ts';
import {ApiError} from './wire.ts';

const originalFetch = globalThis.fetch;
const originalDocument = globalThis.document;
test.beforeEach(() => {
  Object.defineProperty(globalThis, 'document', {configurable: true, value: {cookie: 'dlightrag_web_csrf=csrf-token'}});
});
test.afterEach(() => {
  globalThis.fetch = originalFetch;
  Object.defineProperty(globalThis, 'document', {configurable: true, value: originalDocument});
});

/** Answer every request with `response`, and keep what was sent. */
function answering(response: () => Response): {url: string; init: RequestInit}[] {
  const sent: {url: string; init: RequestInit}[] = [];
  globalThis.fetch = async (input, init) => {
    sent.push({url: String(input), init: init ?? {}});
    return response();
  };
  return sent;
}

test('a Connection reads as its name, host, key tag, last check and state, and nothing else', async () => {
  answering(() => Response.json({connections: [
    wireConnection(OPENROUTER, 'OpenRouter', {last_check: {at: '2026-12-04T10:05:00Z', outcome: 'failed', latency_ms: 80, error_class: 'unauthorized'}}),
    wireConnection('c2', 'Voyage', {host: null, key_tag: null, state: 'revoked'}),
  ]}));
  const [first, second] = await getModelConnections();
  assert.deepEqual(first, {
    connectionId: OPENROUTER, name: 'OpenRouter', host: 'openrouter.example.test', state: 'active', keyTag: 'a1b2c3',
    keyTags: ['a1b2c3'],
    lastCheck: {at: new Date('2026-12-04T10:05:00Z'), outcome: 'failed', latencyMs: 80, errorClass: 'unauthorized'},
  });
  assert.deepEqual([second?.host, second?.keyTag, second?.keyTags, second?.state, second?.lastCheck], [null, null, [], 'revoked', null]);

  answering(() => Response.json({connections: [
    wireConnection(OPENROUTER, 'Exa', {host: null, key_tag: '5f1f93', key_tags: ['5f1f93', 'a1b2c3', 'd4e5f6']}),
  ]}));
  const [exa] = await getModelConnections();
  assert.deepEqual(exa?.keyTags, ['5f1f93', 'a1b2c3', 'd4e5f6']);
});

test('a reply that carries a key, a header value or an envelope is refused, not dropped', async () => {
  for (const leak of [{keys: ['k']}, {headers: {'X-Org': 'v'}}, {envelope: 'sealed'}, {base_url: 'https://x.test/v1?key=k'}]) {
    answering(() => Response.json({connections: [wireConnection(OPENROUTER, 'OpenRouter', leak)]}));
    await assert.rejects(getModelConnections(), (error: unknown) => error instanceof ApiError && error.status === 200);
  }
});

test('Connection commands send their keys and headers once, with the CSRF token, and name the wire a check calls', async () => {
  let sent = answering(() => Response.json(wireConnection('c3', 'DeepSeek'), {status: 201}));
  await createModelConnection({name: 'DeepSeek', baseUrl: null, secret: {keys: ['k1', 'k2'], headers: {'X-Org': 'acme'}}});
  assert.equal(sent[0]?.url, '/web/api/models/connections');
  assert.equal(new Headers(sent[0]?.init.headers).get('X-CSRF-Token'), 'csrf-token');
  assert.deepEqual(JSON.parse(String(sent[0]?.init.body)), {name: 'DeepSeek', base_url: null, keys: ['k1', 'k2'], headers: {'X-Org': 'acme'}});

  sent = answering(() => Response.json({
    connection: wireConnection(OPENROUTER, 'OpenRouter'),
    failures: [{where: 'chat.default', error_class: 'unauthorized'}, {where: null, error_class: 'timeout'}],
  }));
  assert.deepEqual(await rotateModelConnection(OPENROUTER, {keys: ['new'], headers: {}}), {
    failures: [{where: 'chat.default', errorClass: 'unauthorized'}, {where: null, errorClass: 'timeout'}],
  });
  assert.equal(sent[0]?.url, `/web/api/models/connections/${OPENROUTER}/rotate`);
  // A rotation that passed says no failure, and a reply in the old shape or with more than it should say is refused.
  answering(() => Response.json({connection: wireConnection(OPENROUTER, 'OpenRouter'), failures: []}));
  assert.deepEqual(await rotateModelConnection(OPENROUTER, {keys: ['new'], headers: {}}), {failures: []});

  sent = answering(() => Response.json({connection: wireConnection(OPENROUTER, 'OpenRouter'), failures: []}));
  assert.deepEqual(
    await rotateModelConnection(OPENROUTER, {keySlots: [{keep: '5f1f93'}, {replace: 'sk-two-new'}], keepHeaders: true}),
    {failures: []},
  );
  assert.deepEqual(JSON.parse(String(sent[0]?.init.body)), {
    key_slots: [{keep: '5f1f93'}, {replace: 'sk-two-new'}],
    keep_headers: true,
  });
  for (const reply of [{warning: 'saved, not accepted'}, {failures: [{where: null, error_class: 'timeout', reason: 'x'}]}, {failures: [{where: 'embedding'}]}]) {
    answering(() => Response.json({connection: wireConnection(OPENROUTER, 'OpenRouter'), ...reply}));
    await assert.rejects(rotateModelConnection(OPENROUTER, {keys: ['new'], headers: {}}), ApiError);
  }

  sent = answering(() => Response.json(wireConnection(OPENROUTER, 'OpenRouter')));
  await checkModelConnection(OPENROUTER, {kind: 'embedding', provider: 'voyage', model: 'embed-test', dim: 1024});
  assert.deepEqual(JSON.parse(String(sent[0]?.init.body)), {use: {kind: 'embedding', provider: 'voyage', model: 'embed-test', dim: 1024}});
});

test('the head reads as it is published, unconfigured, or unreadable, and a document of another shape is refused', async () => {
  answering(() => Response.json(wireHead()));
  const head = await getBindings();
  assert.deepEqual([head.revision, head.document?.chat.default.model, head.document?.chat.roles.extract], [REVISION, 'gpt-test', 'inherit']);
  assert.deepEqual(head.uses, USES);
  assert.deepEqual(head.document?.web.extract, [{adapter: 'browser'}]);
  answering(() => Response.json(wireHead(null, null)));
  assert.deepEqual(await getBindings().then((value) => [value.revision, value.document]), [null, null]);
  // A head this release cannot read still has its revision, which a publication replaces.
  answering(() => Response.json(wireHead(OLDER, null)));
  assert.deepEqual(await getBindings().then((value) => [value.revision, value.document]), [OLDER, null]);
  const {chat: _chat, ...partial} = wireDocument();
  answering(() => Response.json(wireHead(REVISION, partial)));
  await assert.rejects(getBindings(), ApiError);
  // The uses are the server's to count: a head without them, or with one that is not a list of places, is refused.
  answering(() => Response.json({...wireHead(), uses: undefined}));
  await assert.rejects(getBindings(), ApiError);
  answering(() => Response.json(wireHead(REVISION, wireDocument(), {[OPENROUTER]: 'chat.default'} as unknown as Record<string, string[]>)));
  await assert.rejects(getBindings(), ApiError);
});

test('publishing names the revision it was read from and sends the document as the reader edited it', async () => {
  const sent = answering(() => Response.json(wirePublication(false)));
  const draft = draftOf(wireDocument() as unknown as BindingsDocument);
  draft.chat.default = {...draft.chat.default!, model: 'edited'};
  const answer = await publishBindings(REVISION, draft);
  const body = JSON.parse(String(sent[0]?.init.body));
  assert.equal(sent[0]?.url, '/web/api/models/bindings/publish');
  assert.deepEqual([body.expected_revision, body.document.chat.default.model], [REVISION, 'edited']);
  assert.deepEqual([answer.published, answer.revision], [false, REVISION]);
  // A publication that does not say whether it published is not read as one that did.
  answering(() => Response.json(wireHead()));
  await assert.rejects(publishBindings(REVISION, draft), ApiError);
});

test('the history lists each revision with who published it and when, and one revision reads as its document', async () => {
  answering(() => Response.json({revisions: [wireRevision(REVISION, 'alice', '2026-12-04T10:05:00Z'), wireRevision(OLDER)]}));
  const [newest, older] = await getRevisions();
  assert.deepEqual(newest, {revision: REVISION, publishedAt: new Date('2026-12-04T10:05:00Z'), publishedBy: 'alice'});
  assert.equal(older?.revision, OLDER);
  answering(() => Response.json({...wireRevision(OLDER), document: wireDocument()}));
  assert.equal((await getRevision(OLDER)).chat.default.model, 'gpt-test');
  const sent = answering(() => Response.json({...wireRevision(OLDER), document: {}}));
  await assert.rejects(getRevision(OLDER), ApiError);
  assert.equal(sent[0]?.url, `/web/api/models/bindings/revisions/${encodeURIComponent(OLDER)}`);
  answering(() => Response.json({revisions: [{...wireRevision(OLDER), secret: 'x'}]}));
  await assert.rejects(getRevisions(), ApiError);
});

test('a restore names the revision and the head it was read over, and is refused as a publication is', async () => {
  const sent = answering(() => Response.json(wirePublication(true, OLDER)));
  assert.equal((await restoreBindings(OLDER, REVISION)).revision, OLDER);
  assert.equal(sent[0]?.url, '/web/api/models/bindings/restore');
  assert.deepEqual(JSON.parse(String(sent[0]?.init.body)), {revision: OLDER, expected_revision: REVISION});
  const results = [{where: 'chat.default', step: 'validation', reason: 'this Connection is retired'}];
  answering(() => Response.json({detail: 'refused', error_type: 'validation', results}, {status: 422}));
  await assert.rejects(restoreBindings(OLDER, REVISION), (error: unknown) => error instanceof PublicationRefused && error.results[0]?.step === 'validation');
});

test('a publication that failed a step carries each place that failed; a moved head and a bad body do not', async () => {
  const results = [{where: 'chat.default', step: 'live_check', reason: 'unauthorized'}];
  answering(() => Response.json({detail: 'refused at live_check', error_type: 'validation', results}, {status: 422}));
  await assert.rejects(publishBindings(null, draftOf(null)), (error: unknown) => (
    error instanceof PublicationRefused && error.status === 422 && error.results[0]?.where === 'chat.default' && error.results[0].reason === 'unauthorized'
  ));
  answering(() => Response.json({detail: 'Model Bindings revision changed; current=x', error_type: 'conflict', error_kind: 'bindings_revision_conflict'}, {status: 409}));
  await assert.rejects(publishBindings(null, draftOf(null)), (error: unknown) => (
    error instanceof ApiError && !(error instanceof PublicationRefused) && error.status === 409 && isRevisionConflict(error)
  ));
  // Only that kind is a moved head: any other 409 is a refusal with its own reason.
  answering(() => Response.json({detail: 'something else is in the way', error_type: 'conflict'}, {status: 409}));
  await assert.rejects(publishBindings(null, draftOf(null)), (error: unknown) => (
    error instanceof ApiError && error.status === 409 && !isRevisionConflict(error) && error.detail === 'something else is in the way'
  ));
  answering(() => Response.json({detail: 'body.document.chat: Field required', error_type: 'validation'}, {status: 422}));
  await assert.rejects(publishBindings(null, draftOf(null)), (error: unknown) => (
    error instanceof ApiError && !(error instanceof PublicationRefused) && error.detail === 'body.document.chat: Field required'
  ));
});

test('the catalogue reads as the models it knows and the endpoint it knows them on', async () => {
  answering(() => Response.json({revision: 'c1', models: [{provider: 'openai', model: 'm', base_url: null, source: 'builtin', profile: {}}]}));
  assert.deepEqual(await getCatalogue(), [{provider: 'openai', model: 'm', baseUrl: null}]);
});
