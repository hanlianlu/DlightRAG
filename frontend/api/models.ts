// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The administrator's Models wire (ADR 0127): Model Connections, Model Bindings, and the catalogue that
 *  suggests model names.
 *
 * A secret is write-only: a request carries keys and header values, and every reply is strict, so a reply that
 * began to carry one is refused where it can be seen. The Bindings document is the product's own published
 * format (what `dlightrag models apply` reads and every revision stores), edited and sent back as it is, so
 * its keys keep the names it publishes; everything else is translated here.
 */

import * as v from 'valibot';
import {csrfHeaders} from './csrf.ts';
import {ApiError, apiErrorFromBody, parseWire, refusalBody, refusalEnvelope, timestamp} from './wire.ts';

export const CHAT_PROVIDERS = ['openai', 'anthropic', 'gemini'] as const;
export const STRUCTURED_OUTPUTS = ['auto', 'json_schema', 'json_object'] as const;
export const REASONING_LEVELS = ['off', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'] as const;
export const EMBEDDING_PROVIDERS = ['azure_cohere', 'cohere', 'gemini', 'jina', 'openai', 'openai_compatible', 'voyage'] as const;
export const INPUT_MODALITIES = ['auto', 'text', 'multimodal'] as const;
export const RERANK_STRATEGIES = [
  'chat_llm_reranker', 'jina_reranker', 'aliyun_reranker', 'local_reranker', 'voyage_reranker', 'cohere_reranker', 'azure_cohere',
] as const;
export const API_FAMILIES = ['chat_completion', 'response', 'interactions'] as const;
export const WEB_ADAPTERS = ['exa', 'tavily', 'deepseek'] as const;
/** What a Web extract chain may name: the providers that hold a key, and the Agent Browser, which holds none. */
export const EXTRACT_ADAPTERS = [...WEB_ADAPTERS, 'browser'] as const;

// ── Connections ──

const lastCheck = v.pipe(
  v.strictObject({at: timestamp, outcome: v.picklist(['ok', 'failed']), latency_ms: v.number(), error_class: v.nullable(v.string())}),
  v.transform((w) => ({at: w.at, outcome: w.outcome, latencyMs: w.latency_ms, errorClass: w.error_class})),
);
const connection = v.pipe(
  v.strictObject({
    connection_id: v.string(), name: v.string(), host: v.nullable(v.string()),
    state: v.picklist(['active', 'retired', 'revoked']), secret_version: v.number(), key_tag: v.nullable(v.string()),
    key_tags: v.optional(v.array(v.string())),
    last_check: v.nullable(lastCheck),
    created_at: timestamp, created_by: v.string(), updated_at: timestamp, updated_by: v.string(),
  }),
  v.transform((w) => ({
    connectionId: w.connection_id,
    name: w.name,
    host: w.host,
    state: w.state,
    keyTag: w.key_tag,
    keyTags: w.key_tags ?? (w.key_tag === null ? [] : [w.key_tag]),
    lastCheck: w.last_check,
  })),
);
/** One account at one endpoint, as an administrator sees it: never a key, header value or envelope. */
export type ModelConnection = v.InferOutput<typeof connection>;

/** The call a test is made for: the wire it goes over and what is called on it. */
export type ConnectionUse =
  | {kind: 'chat'; provider: string; model: string; api_family?: string; structured_output?: string}
  | {kind: 'embedding'; provider: string; model: string; dim: number}
  | {kind: 'rerank'; strategy: string; model: string}
  | {kind: 'web'; adapter: string};

/** What an administrator writes of a secret: interchangeable keys, and credential-bearing headers. */
export interface ConnectionSecret {
  keys: string[];
  headers: Record<string, string>;
}

/** One slot in a granular rotation: keep an existing key by its 6-hex tag, or supply a new key. */
export type RotationKeySlot = {keep: string} | {replace: string};

/** Either full replacement (`keys` + `headers`) or granular per-slot rotation (`keySlots`). */
export type RotateSecretInput =
  | ConnectionSecret
  | {keySlots: RotationKeySlot[]; headers?: Record<string, string>; keepHeaders?: boolean};

// ── Bindings ──

const level = v.nullable(v.picklist(REASONING_LEVELS));
const options = v.record(v.string(), v.unknown());
const chatAssignment = v.strictObject({
  connection: v.string(), provider: v.picklist(CHAT_PROVIDERS), model: v.string(),
  api_family: v.picklist(API_FAMILIES), structured_output: v.picklist(STRUCTURED_OUTPUTS),
  temperature: v.nullable(v.number()), timeout: v.number(), max_retries: v.number(),
  reasoning: level, agentic_reasoning: level, model_kwargs: options, agentic_model_kwargs: options,
});
const role = v.union([v.literal('inherit'), chatAssignment]);
const webEntry = v.strictObject({adapter: v.picklist(WEB_ADAPTERS), connection: v.string()});
const webChainEntry = v.union([webEntry, v.strictObject({adapter: v.literal('browser')})]);
const bindingsDocument = v.strictObject({
  chat: v.strictObject({default: chatAssignment, roles: v.strictObject({extract: role, keyword: role, query: role, vlm: role})}),
  embedding: v.strictObject({
    connection: v.string(), provider: v.picklist(EMBEDDING_PROVIDERS), model: v.string(), dim: v.number(), max_token_size: v.number(),
    input_modality: v.picklist(INPUT_MODALITIES), startup_probe: v.boolean(), timeout: v.number(), max_concurrency: v.number(),
    batch_size: v.number(),
  }),
  rerank: v.strictObject({
    enabled: v.boolean(), strategy: v.picklist(RERANK_STRATEGIES), input_modality: v.picklist(INPUT_MODALITIES),
    score_threshold: v.nullable(v.number()), max_concurrency: v.number(), batch_size: v.number(),
    connection: v.nullable(v.string()), model: v.nullable(v.string()), scorer: v.nullable(role),
  }),
  web: v.strictObject({search: v.array(webEntry), extract: v.array(webChainEntry)}),
});

export type BindingsDocument = v.InferOutput<typeof bindingsDocument>;
export type ChatRoleName = keyof BindingsDocument['chat']['roles'];
export type WebEntry = v.InferOutput<typeof webEntry>;
export type WebChainEntry = v.InferOutput<typeof webChainEntry>;

/** An assignment as it is edited: what names it, and any option the reader has stated. The server fills the
 *  options a document leaves out from the engine's defaults, so a fresh assignment states none. */
type Assignment<T, Named extends keyof T> = Pick<T, Named> & Partial<Omit<T, Named>>;
export type ChatDraft = Assignment<BindingsDocument['chat']['default'], 'connection' | 'provider' | 'model'>;
export type EmbeddingDraft = Assignment<BindingsDocument['embedding'], 'connection' | 'provider' | 'model' | 'dim'>;
export type RerankDraft = Assignment<Omit<BindingsDocument['rerank'], 'scorer'>, 'enabled' | 'strategy'>
  & {scorer?: ChatDraft | 'inherit' | null};

/** The document being edited. `null` is a model nobody has chosen yet, which a publication refuses. */
export interface BindingsDraft {
  chat: {default: ChatDraft | null; roles: Record<ChatRoleName, ChatDraft | 'inherit'>};
  embedding: EmbeddingDraft | null;
  rerank: RerankDraft;
  web: {search: WebEntry[]; extract: WebChainEntry[]};
}

const headFields = {
  revision: v.nullable(v.string()), document: v.nullable(bindingsDocument), connections: v.array(connection),
  // Where the document calls each of those Connections, as the server counts them: the page repeats no rule of its own.
  uses: v.record(v.string(), v.array(v.string())),
};
const head = v.strictObject(headFields);
/** The published bindings. `revision` is null before the first publication, and `document` alone is null when this
 *  release cannot read the head: publishing over it, from that revision, replaces it. */
export type BindingsHead = v.InferOutput<typeof head>;
const publication = v.strictObject({...headFields, published: v.boolean()});
/** The head after a publication or a restore; `published` is false where the document was the head already. */
export type Publication = v.InferOutput<typeof publication>;

const revisionFields = {revision: v.string(), parent_revision: v.nullable(v.string()), published_at: timestamp, published_by: v.string()};
const revisions = v.pipe(
  v.strictObject({
    revisions: v.array(v.pipe(
      v.strictObject(revisionFields),
      v.transform((w) => ({revision: w.revision, publishedAt: w.published_at, publishedBy: w.published_by})),
    )),
  }),
  v.transform((w) => w.revisions),
);
/** One revision ever published: who published it, and when. */
export type RevisionSummary = v.InferOutput<typeof revisions>[number];
const revisionDocument = v.pipe(v.strictObject({...revisionFields, document: bindingsDocument}), v.transform((w) => w.document));

const catalogue = v.pipe(
  v.object({models: v.array(v.object({provider: v.string(), model: v.string(), base_url: v.nullable(v.string())}))}),
  v.transform((w) => w.models.map((entry) => ({provider: entry.provider, model: entry.model, baseUrl: entry.base_url}))),
);
/** A model the catalogue knows, and the endpoint it knows it on (`null` is the SDK's own). */
export type CatalogueModel = v.InferOutput<typeof catalogue>[number];

// ── Refusals ──

/** What a publication that lost to another publication answers (`ApiError.errorKind`), told from every other 409. */
export const BINDINGS_REVISION_CONFLICT = 'bindings_revision_conflict';
export const isRevisionConflict = (error: unknown): boolean => error instanceof ApiError && error.errorKind === BINDINGS_REVISION_CONFLICT;

/** What a revision deletion refused because the revision is published or pinned by an active Run answers. */
export const BINDINGS_REVISION_IN_USE = 'bindings_revision_in_use';
export const isRevisionInUse = (error: unknown): boolean => error instanceof ApiError && error.errorKind === BINDINGS_REVISION_IN_USE;

const deletedRevision = v.strictObject({deleted: v.string()});
const prunedRevisions = v.pipe(
  v.strictObject({deleted: v.array(v.string()), kept_in_use: v.number()}),
  v.transform((w) => ({deleted: w.deleted, keptInUse: w.kept_in_use})),
);
export type PruneRevisionsResult = v.InferOutput<typeof prunedRevisions>;

const publicationResults = v.array(v.strictObject({where: v.string(), step: v.string(), reason: v.string()}));

/** A publication that failed a step: nothing was published, and each place that failed is named. */
export class PublicationRefused extends ApiError {
  readonly results: v.InferOutput<typeof publicationResults>;

  constructor(refusal: ApiError, results: v.InferOutput<typeof publicationResults>) {
    super(refusal.status, refusal);
    this.name = 'PublicationRefused';
    this.results = results;
  }
}

async function refused(response: Response): Promise<ApiError> {
  const body = await refusalBody(response);
  const error = apiErrorFromBody(response.status, body);
  const results = v.safeParse(publicationResults, refusalEnvelope(body).results);
  return results.success ? new PublicationRefused(error, results.output) : error;
}

// ── Requests ──

async function send<Input, Output>(
  method: 'GET' | 'POST' | 'PATCH' | 'DELETE', path: string, schema: v.GenericSchema<Input, Output>, body?: unknown, signal?: AbortSignal,
): Promise<Output> {
  const init: RequestInit = method === 'GET' ? {signal} : {
    method, headers: csrfHeaders(body === undefined ? undefined : 'application/json'),
    body: body === undefined ? undefined : JSON.stringify(body), signal,
  };
  return parseWire(await fetch(`/web/api/models${path}`, init), schema, refused);
}

const connections = v.pipe(v.strictObject({connections: v.array(connection)}), v.transform((w) => w.connections));
const rotationFailure = v.pipe(
  v.strictObject({where: v.nullable(v.string()), error_class: v.string()}),
  v.transform((w) => ({where: w.where, errorClass: w.error_class})),
);
/** One call a rotated key did not pass: the place of the bindings that makes it (`null` for a call the bindings do
 *  not make, which a rotation that named its own use checks), and the server's class for how it failed. */
export type RotationFailure = v.InferOutput<typeof rotationFailure>;
const rotation = v.pipe(v.strictObject({connection, failures: v.array(rotationFailure)}), v.transform((w) => ({failures: w.failures})));
const at = (id: string): string => `/connections/${encodeURIComponent(id)}`;

export const getModelConnections = (signal?: AbortSignal): Promise<ModelConnection[]> =>
  send('GET', '/connections', connections, undefined, signal);
export const createModelConnection = (
  input: {name: string; baseUrl: string | null; secret: ConnectionSecret}, signal?: AbortSignal,
): Promise<ModelConnection> => send('POST', '/connections', connection, {name: input.name, base_url: input.baseUrl, ...input.secret}, signal);
export const renameModelConnection = (id: string, name: string, signal?: AbortSignal): Promise<ModelConnection> =>
  send('PATCH', at(id), connection, {name}, signal);
/** Replace or partially rotate a Connection's secret; the reply lists each call the new key was saved but did not pass. */
export const rotateModelConnection = (
  id: string,
  secret: RotateSecretInput,
  signal?: AbortSignal,
): Promise<{failures: RotationFailure[]}> => {
  const body = 'keySlots' in secret
    ? {
        key_slots: secret.keySlots,
        ...(secret.keepHeaders ? {keep_headers: true} : {headers: secret.headers ?? {}}),
      }
    : secret;
  return send('POST', `${at(id)}/rotate`, rotation, body, signal);
};
export const checkModelConnection = (id: string, use: ConnectionUse, signal?: AbortSignal): Promise<ModelConnection> =>
  send('POST', `${at(id)}/check`, connection, {use}, signal);
export const retireModelConnection = (id: string, signal?: AbortSignal): Promise<ModelConnection> =>
  send('POST', `${at(id)}/retire`, connection, undefined, signal);
export const revokeModelConnection = (id: string, signal?: AbortSignal): Promise<ModelConnection> =>
  send('POST', `${at(id)}/revoke`, connection, undefined, signal);

export const getBindings = (signal?: AbortSignal): Promise<BindingsHead> => send('GET', '/bindings', head, undefined, signal);
/** Publish over the head the writer read. A head that moved is `isRevisionConflict`; a step that failed,
 *  `PublicationRefused`. */
export const publishBindings = (expectedRevision: string | null, document: BindingsDraft, signal?: AbortSignal): Promise<Publication> =>
  send('POST', '/bindings/publish', publication, {expected_revision: expectedRevision, document}, signal);
export const getRevisions = (signal?: AbortSignal): Promise<RevisionSummary[]> => send('GET', '/bindings/revisions', revisions, undefined, signal);
export const getRevision = (revision: string, signal?: AbortSignal): Promise<BindingsDocument> =>
  send('GET', `/bindings/revisions/${encodeURIComponent(revision)}`, revisionDocument, undefined, signal);
/** Delete one unused historical revision; refuses the published head and revisions pinned by in-flight Runs. */
export const deleteRevision = (revision: string, signal?: AbortSignal): Promise<{deleted: string}> =>
  send('DELETE', `/bindings/revisions/${encodeURIComponent(revision)}`, deletedRevision, undefined, signal);
/** Delete every unused non-head historical revision, keeping any pinned by in-flight Runs. */
export const pruneRevisions = (signal?: AbortSignal): Promise<PruneRevisionsResult> =>
  send('POST', '/bindings/revisions/prune', prunedRevisions, undefined, signal);
/** Publish an old revision again, over the head the writer read; it is judged as any publication is. */
export const restoreBindings = (revision: string, expectedRevision: string | null, signal?: AbortSignal): Promise<Publication> =>
  send('POST', '/bindings/restore', publication, {revision, expected_revision: expectedRevision}, signal);
export const getCatalogue = (signal?: AbortSignal): Promise<CatalogueModel[]> => send('GET', '/catalogue', catalogue, undefined, signal);
