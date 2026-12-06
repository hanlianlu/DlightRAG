// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** What the Models tests share: the wire as the server sends it, and the reads the page makes when it opens. */

import type {Handler} from './settings.ts';

export const OPENROUTER = '11111111-1111-4111-8111-111111111111';
export const VOYAGE = '22222222-2222-4222-8222-222222222222';
export const REVISION = `sha256:${'a'.repeat(64)}`;
export const OLDER = `sha256:${'b'.repeat(64)}`;

/** One Connection as the wire sends it: active, never tested, with no key to show but its tag. */
export function wireConnection(id: string, name: string, extra: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    connection_id: id, name, host: 'openrouter.example.test', state: 'active', secret_version: 1, key_tag: 'a1b2c3', last_check: null,
    created_at: '2026-12-04T10:00:00Z', created_by: 'owner', updated_at: '2026-12-04T10:00:00Z', updated_by: 'owner', ...extra,
  };
}

export function wireChat(connection: string, model: string): Record<string, unknown> {
  return {
    connection, provider: 'openai', model, api_family: 'chat_completion', structured_output: 'auto', temperature: 1, timeout: 240,
    max_retries: 3, reasoning: null, agentic_reasoning: null, model_kwargs: {}, agentic_model_kwargs: {},
  };
}

/** The published document in full: the default chat model, every role on it, Voyage embedding, no rerank, one Web provider. */
export function wireDocument(): Record<string, unknown> {
  return {
    chat: {default: wireChat(OPENROUTER, 'gpt-test'), roles: {extract: 'inherit', keyword: 'inherit', query: 'inherit', vlm: 'inherit'}},
    embedding: {
      connection: VOYAGE, provider: 'voyage', model: 'embed-test', dim: 1024, max_token_size: 8192, input_modality: 'auto',
      startup_probe: true, timeout: 120, max_concurrency: 16, batch_size: 64,
    },
    rerank: {
      enabled: false, strategy: 'chat_llm_reranker', input_modality: 'auto', score_threshold: null, max_concurrency: 8, batch_size: 8,
      connection: null, model: null, scorer: null,
    },
    web: {search: [{adapter: 'exa', connection: OPENROUTER}], extract: [{adapter: 'browser'}]},
  };
}

export const CONNECTIONS = [wireConnection(OPENROUTER, 'OpenRouter'), wireConnection(VOYAGE, 'Voyage', {host: null})];

/** Where the published document calls each Connection, as the server counts it. */
export const USES = {[OPENROUTER]: ['chat.default', 'web.search[0]'], [VOYAGE]: ['embedding']};

export function wireHead(
  revision: string | null = REVISION, document: Record<string, unknown> | null = wireDocument(), uses: Record<string, string[]> = document === null ? {} : USES,
): Record<string, unknown> {
  return {revision, document, connections: CONNECTIONS, uses};
}

/** The head as a publication or a restore answers it. */
export function wirePublication(published = true, ...head: Parameters<typeof wireHead>): Record<string, unknown> {
  return {...wireHead(...head), published};
}

/** One entry of the history, as the server lists it. */
export function wireRevision(revision: string, publishedBy = 'owner', publishedAt = '2026-12-04T10:00:00Z'): Record<string, unknown> {
  return {revision, parent_revision: null, published_at: publishedAt, published_by: publishedBy};
}

/** The reads the Models page makes as it opens, over a deployment that is configured. */
export function modelsRoutes(): Record<string, Handler> {
  const known = (model: string, host: string): Record<string, unknown> => ({
    provider: 'openai', model, base_url: `https://${host}/v1`, source: 'builtin', profile: {},
  });
  return {
    'GET /web/api/models/connections': () => Response.json({connections: CONNECTIONS}),
    'GET /web/api/models/bindings': () => Response.json(wireHead()),
    'GET /web/api/models/bindings/revisions': () => Response.json({revisions: [wireRevision(REVISION)]}),
    'GET /web/api/models/catalogue': () => Response.json({revision: 'c1', models: [known('known-model', 'openrouter.example.test'), known('elsewhere', 'other.example.test')]}),
  };
}
