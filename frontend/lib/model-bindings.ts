// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The Model Bindings draft an administrator edits, and what it changes against the published head.
 *
 * A place in the document is named as the server names it (`chat.roles.extract`, `web.search[0]`), so the
 * diff, the Connections' "used by" lines and a refusal's `where` read in one vocabulary.
 */

import type {BindingsDocument, BindingsDraft, ChatDraft, EmbeddingDraft, WebChainEntry} from '../api/models.ts';

export type Path = readonly (string | number)[];

/** A place of the document as the server names it: `chat.roles.extract`, `web.search[0]`. */
export function placeOf(path: Path): string {
  return path.reduce<string>((place, key) => (typeof key === 'number' ? `${place}[${key}]` : place === '' ? key : `${place}.${key}`), '');
}

/** What an unconfigured deployment starts from: no model chosen, every role on the default. */
export function emptyDraft(): BindingsDraft {
  return {
    chat: {default: null, roles: {extract: 'inherit', keyword: 'inherit', query: 'inherit', vlm: 'inherit'}},
    embedding: null,
    rerank: {enabled: false, strategy: 'chat_llm_reranker'},
    web: {search: [], extract: []},
  };
}

/** What a chat assignment starts from: the Connection, a provider, and no model. No option is stated, so the
 *  server fills in the engine's own: no sampling parameter is ever defaulted here. */
export const newChat = (connection: string): ChatDraft => ({connection, provider: 'openai', model: ''});

/** What an embedding assignment starts from, in the same way, with the dimension of the provider's own model. */
export const newEmbedding = (connection: string): EmbeddingDraft => ({connection, provider: 'voyage', model: '', dim: 1024});

/** What a Web chain gains when a provider is added to it: a provider that holds a key starts on a Connection,
 *  and the Agent Browser holds none. */
export function newWebEntry(adapter: WebChainEntry['adapter'], connection: string): WebChainEntry {
  return adapter === 'browser' ? {adapter} : {adapter, connection};
}

/** A draft to edit: a copy of the published document, or an empty one where there is none to read. */
export function draftOf(document: BindingsDocument | null): BindingsDraft {
  return document === null ? emptyDraft() : structuredClone(document);
}

const blank = (value: unknown): boolean => value === undefined || value === null || value === '' || Number.isNaN(value);

/** The places a publication cannot do without and the draft does not state yet, as the server names them. */
export function missingOf(draft: BindingsDraft): ReadonlySet<string> {
  const missing = new Set<string>();
  const need = (where: string, node: object, keys: readonly string[]): void => {
    for (const key of keys) if (blank((node as Record<string, unknown>)[key])) missing.add(`${where}.${key}`);
  };
  const assignment = (where: string, node: ChatDraft | 'inherit' | null | undefined): void => {
    if (node && node !== 'inherit') need(where, node, ['connection', 'model']);
  };
  if (draft.chat.default === null) missing.add('chat.default');
  assignment('chat.default', draft.chat.default);
  for (const [role, node] of Object.entries(draft.chat.roles)) assignment(`chat.roles.${role}`, node);
  if (draft.embedding === null) missing.add('embedding');
  else need('embedding', draft.embedding, ['connection', 'model', 'dim']);
  // A reranker that is off needs no wire, and a chat reranker's model is its scorer's.
  if (draft.rerank.enabled) {
    if (draft.rerank.strategy === 'chat_llm_reranker') assignment('rerank.scorer', draft.rerank.scorer);
    else need('rerank', draft.rerank, ['connection', 'model']);
  }
  for (const operation of ['search', 'extract'] as const) {
    draft.web[operation].forEach((entry, index) => {
      if ('connection' in entry && blank(entry.connection)) missing.add(`web.${operation}[${index}].connection`);
    });
  }
  return missing;
}

/** What the draft holds at `path`, or `undefined` where it holds nothing. */
export function getAt(draft: BindingsDraft, path: Path): unknown {
  return path.reduce<unknown>((node, key) => (node as Record<string | number, unknown> | undefined)?.[key], draft);
}

function put(node: unknown, path: Path, value: unknown): unknown {
  const [key, ...rest] = path;
  if (key === undefined) return value;
  const next = put((node as Record<string | number, unknown> | undefined)?.[key], rest, value);
  if (Array.isArray(node)) return Object.assign([...node], {[key]: next});
  const {[key]: _replaced, ...others} = (node ?? {}) as Record<string | number, unknown>;
  return next === undefined ? others : {...others, [key]: next};
}

/** The draft with `value` at `path`; `undefined` removes the key, so the server's default applies. */
export function setAt(draft: BindingsDraft, path: Path, value: unknown): BindingsDraft {
  return put(draft, path, value) as BindingsDraft;
}

/** Every leaf of a document by its place; an empty object or list is a leaf of its own. */
function leavesOf(node: unknown, where = '', into = new Map<string, unknown>()): Map<string, unknown> {
  const entries = Array.isArray(node)
    ? node.map((item, index) => [`${where}[${index}]`, item] as const)
    : node !== null && typeof node === 'object'
      ? Object.entries(node).map(([key, item]) => [where === '' ? key : `${where}.${key}`, item] as const)
      : null;
  if (entries === null || entries.length === 0) {
    into.set(where, node);
  } else {
    for (const [place, item] of entries) leavesOf(item, place, into);
  }
  return into;
}

export interface Change {
  where: string;
  before: unknown;
  after: unknown;
  /** The option is no longer stated though what holds it is, so the server's default applies. */
  fallsBack: boolean;
}

/** What publishing `after` over `before` would change, leaf by leaf; an absent leaf is `undefined`. */
export function changes(before: BindingsDraft, after: BindingsDraft): Change[] {
  const was = leavesOf(before);
  const will = leavesOf(after);
  const holder = (where: string): string => where.replace(/(\.[^.[\]]+|\[\d+\])$/, '');
  /** Whether a place has leaves of its own below it: it is a container, whatever it states on the other side. */
  const holds = (leaves: Map<string, unknown>, place: string): boolean => [...leaves.keys()].some((leaf) => leaf.startsWith(`${place}.`) || leaf.startsWith(`${place}[`));
  // What holds the option still does (an object, even an empty one), so the default is what the server fills in.
  const stated = (place: string): boolean => (typeof will.get(place) === 'object' && will.get(place) !== null) || holds(will, place);
  return [...new Set([...will.keys(), ...was.keys()])]
    .map((where) => ({where, before: was.get(where), after: will.get(where), fallsBack: !will.has(where) && stated(holder(where))}))
    // An empty text states what no text does: a field started and not yet filled in has not changed.
    .filter((change) => JSON.stringify(change.before === '' ? undefined : change.before) !== JSON.stringify(change.after === '' ? undefined : change.after))
    // A container that was `null` and now holds values (or the other way) says so in the places below it, not in a line of its own.
    .filter((change) => !((change.before === null && holds(will, change.where)) || (change.after === null && holds(was, change.where))));
}

/** The host and port of an endpoint, as a Connection states where it is called; `null` is the SDK's own. */
export function endpointHost(baseUrl: string | null): string | null {
  return baseUrl?.match(/^[a-z][a-z0-9+.-]*:\/\/([^/?#]*)/i)?.[1] ?? null;
}

/** A revision as one line names it: the first digits of its hash. */
export function shortRevision(revision: string): string {
  return revision.slice(0, 'sha256:'.length + 8);
}
