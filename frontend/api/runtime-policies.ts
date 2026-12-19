// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The administrator's Runtime Policies wire (ADR 0042): every policy the application knows, with what each
 *  holds, its default, the shape its form is drawn from, and its history.
 *
 * Nothing about a policy is written here. The server derives each item from the policy's own definition
 * (its words in the reader's language, the model that validates its document, what a change does at once), so
 * a policy the application adds arrives with a form. A shape this client does not know is read as `json`, which
 * the page edits as text, so a newer server never takes the page down.
 *
 * A write names the `version` it was made from (`If-Match`); the server refuses it with 409 if the policy has
 * been written since. A document the policy cannot hold is refused with 422 and the server's own text, which
 * the page shows as it stands.
 */

import * as v from 'valibot';
import {csrfHeaders} from './csrf.ts';
import {parseWire, timestamp} from './wire.ts';

export type Json = null | boolean | number | string | Json[] | {[key: string]: Json};
export type JsonObject = {[key: string]: Json};

const jsonValue: v.GenericSchema<Json> = v.lazy(() =>
  v.union([v.null(), v.boolean(), v.number(), v.string(), v.array(jsonValue), v.record(v.string(), jsonValue)]),
);
const jsonObject = v.record(v.string(), jsonValue);

/** How a form draws one value, in a closed vocabulary. Bounds appear only where the policy's model states one. */
export type PolicyShape =
  | {kind: 'boolean'}
  | {
    kind: 'integer' | 'number';
    minimum?: number;
    maximum?: number;
    exclusiveMinimum?: number;
    exclusiveMaximum?: number;
  }
  | {kind: 'string'; minLength?: number; maxLength?: number}
  | {kind: 'choice'; options: readonly string[]}
  /** `noneLabel` is the policy's own word for nothing, such as "no limit", where it has one. */
  | {kind: 'nullable'; of: PolicyShape; noneLabel?: string}
  | {kind: 'list'; item: PolicyShape; maxItems?: number}
  | {kind: 'object'; fields: readonly PolicyField[]}
  /** A default and the rules that give some callers another value: `value` is what both hold. */
  | {kind: 'targeted'; value: PolicyShape; maxRules: number; claimMaxLength: number; matchMaxLength: number}
  | {kind: 'json'};

export interface PolicyField {
  name: string;
  title: string;
  description: string;
  default: Json;
  shape: PolicyShape;
}

const bound = v.optional(v.number());

/** The kinds of the vocabulary this client draws, each with the keys it reads beside `kind`. Written once: the schema
 *  below is built from it, and a test holds it to the server's own list (`policy-shape-vocabulary.json`), so a kind
 *  either side adds that the other does not know fails there and is not silently drawn as JSON text. */
function shapeVariants() {
  return [
    v.object({kind: v.literal('boolean')}),
    v.object({kind: v.literal('integer'), minimum: bound, maximum: bound, exclusive_minimum: bound, exclusive_maximum: bound}),
    v.object({kind: v.literal('number'), minimum: bound, maximum: bound, exclusive_minimum: bound, exclusive_maximum: bound}),
    v.object({kind: v.literal('string'), min_length: bound, max_length: bound}),
    v.object({kind: v.literal('choice'), options: v.array(v.string())}),
    v.object({kind: v.literal('nullable'), of: shapeSchema, none_label: v.optional(v.string())}),
    v.object({kind: v.literal('list'), item: shapeSchema, max_items: bound}),
    v.object({kind: v.literal('object'), fields: v.array(fieldSchema)}),
    v.object({
      kind: v.literal('targeted'),
      value: shapeSchema,
      max_rules: v.number(),
      claim_max_length: v.number(),
      match_max_length: v.number(),
    }),
    v.object({kind: v.literal('json')}),
  ] as const;
}

/** What the client reads of a shape: each kind with the keys it carries beside `kind`, and the keys of a field. */
export function shapeVocabulary(): {kinds: Record<string, string[]>; field: string[]} {
  return {
    kinds: Object.fromEntries(
      shapeVariants().map((option) => [option.entries.kind.literal, Object.keys(option.entries).filter((key) => key !== 'kind')]),
    ),
    field: Object.keys(fieldEntries),
  };
}

const shapeSchema: v.GenericSchema<unknown, PolicyShape> = v.fallback(
  v.pipe(
    v.lazy(() => v.variant('kind', shapeVariants())),
    v.transform((w): PolicyShape => {
      switch (w.kind) {
        case 'integer':
        case 'number':
          return {
            kind: w.kind,
            ...(w.minimum !== undefined && {minimum: w.minimum}),
            ...(w.maximum !== undefined && {maximum: w.maximum}),
            ...(w.exclusive_minimum !== undefined && {exclusiveMinimum: w.exclusive_minimum}),
            ...(w.exclusive_maximum !== undefined && {exclusiveMaximum: w.exclusive_maximum}),
          };
        case 'string':
          return {
            kind: 'string',
            ...(w.min_length !== undefined && {minLength: w.min_length}),
            ...(w.max_length !== undefined && {maxLength: w.max_length}),
          };
        case 'nullable':
          return {kind: 'nullable', of: w.of, ...(w.none_label !== undefined && {noneLabel: w.none_label})};
        case 'list':
          return {kind: 'list', item: w.item, ...(w.max_items !== undefined && {maxItems: w.max_items})};
        case 'targeted':
          return {
            kind: 'targeted',
            value: w.value,
            maxRules: w.max_rules,
            claimMaxLength: w.claim_max_length,
            matchMaxLength: w.match_max_length,
          };
        default:
          return w;
      }
    }),
  ),
  {kind: 'json'},
);

const fieldEntries = {
  name: v.string(),
  title: v.string(),
  description: v.string(),
  default: jsonValue,
  shape: shapeSchema,
};
const fieldSchema: v.GenericSchema<unknown, PolicyField> = v.object(fieldEntries);

const runtimePolicy = v.pipe(
  v.object({
    key: v.string(),
    title: v.string(),
    description: v.string(),
    consequence: v.nullable(v.string()),
    targeted: v.boolean(),
    shape: shapeSchema,
    default: jsonObject,
    policy: v.nullable(jsonObject),
    version: v.string(),
    updated_at: v.nullable(timestamp),
    updated_by: v.nullable(v.string()),
    unreadable: v.nullable(v.string()),
  }),
  v.transform((w) => ({
    key: w.key,
    title: w.title,
    description: w.description,
    /** What a change does at once, in the policy's own words; null where it reaches only what comes after. */
    consequence: w.consequence,
    targeted: w.targeted,
    shape: w.shape,
    default: w.default,
    /** What the policy holds; null when the stored document no longer fits it (`unreadable` says why). */
    document: w.policy,
    /** The token a write names to say which state it was made from. */
    version: w.version,
    updatedAt: w.updated_at,
    updatedBy: w.updated_by,
    unreadable: w.unreadable,
  })),
);
export type RuntimePolicy = v.InferOutput<typeof runtimePolicy>;

const runtimePolicyList = v.pipe(
  v.object({policies: v.array(runtimePolicy), access_note: v.nullable(v.string())}),
  v.transform((w) => ({
    policies: w.policies,
    /** Said once above them all where the deployment has no access rules, so every signed-in user may change them. */
    accessNote: w.access_note,
  })),
);
export type RuntimePolicyList = v.InferOutput<typeof runtimePolicyList>;

const runtimePolicyChange = v.pipe(
  v.object({
    change_id: v.number(),
    changed_at: timestamp,
    changed_by: v.string(),
    previous: v.nullable(jsonObject),
    /** Null where the change restored the default: nothing is stored for the policy from then on. */
    value: v.nullable(jsonObject),
  }),
  v.transform((w) => ({
    changeId: w.change_id,
    changedAt: w.changed_at,
    changedBy: w.changed_by,
    previous: w.previous,
    value: w.value,
  })),
);
/** One write of a policy: who, when, and the document it replaced (the code default where it held none) and the one it
 *  left, or none where it restored the default. */
export type RuntimePolicyChange = v.InferOutput<typeof runtimePolicyChange>;

const runtimePolicyChanges = v.pipe(
  v.object({changes: v.array(runtimePolicyChange), next_before: v.nullable(v.number())}),
  v.transform((w) => ({changes: w.changes, nextBefore: w.next_before})),
);
/** A page of the history, newest first, and where the next one starts (`before` of its request), or null at the end. */
export type RuntimePolicyChangePage = v.InferOutput<typeof runtimePolicyChanges>;

const BASE = '/web/api/runtime-policies';

function localized(path: string, locale: string): string {
  return `${path}?locale=${encodeURIComponent(locale)}`;
}

/** Every policy the application knows, in the order it registers them. */
export async function listRuntimePolicies(locale: string, signal?: AbortSignal): Promise<RuntimePolicyList> {
  return parseWire(await fetch(localized(BASE, locale), {signal}), runtimePolicyList);
}

/** One policy as the list gives it: what a refused write is followed by, to show what is stored now. */
export async function getRuntimePolicy(key: string, locale: string, signal?: AbortSignal): Promise<RuntimePolicy> {
  return parseWire(await fetch(localized(`${BASE}/${encodeURIComponent(key)}`, locale), {signal}), runtimePolicy);
}

/** Replace a policy's document whole, on the version it was read at; the reply is the policy as stored now. */
export async function putRuntimePolicy(
  key: string,
  document: JsonObject,
  version: string,
  locale: string,
  signal?: AbortSignal,
): Promise<RuntimePolicy> {
  return parseWire(
    await fetch(localized(`${BASE}/${encodeURIComponent(key)}`, locale), {
      method: 'PUT',
      headers: {...csrfHeaders('application/json'), 'If-Match': version},
      body: JSON.stringify(document),
      signal,
    }),
    runtimePolicy,
  );
}

/** Return a policy to its code default, on the version it was read at: the stored document is deleted, so the policy
 *  follows the code from then on. The reply is the policy as it stands, holding its default and no version. */
export async function restoreRuntimePolicy(
  key: string,
  version: string,
  locale: string,
  signal?: AbortSignal,
): Promise<RuntimePolicy> {
  return parseWire(
    await fetch(localized(`${BASE}/${encodeURIComponent(key)}`, locale), {
      method: 'DELETE',
      headers: {...csrfHeaders(), 'If-Match': version},
      signal,
    }),
    runtimePolicy,
  );
}

/** A page of one policy's changes, newest first; `before` is the `nextBefore` of the page before it. */
export async function listRuntimePolicyChanges(
  key: string,
  limit: number,
  before: number | null = null,
  signal?: AbortSignal,
): Promise<RuntimePolicyChangePage> {
  const query = `limit=${limit}${before === null ? '' : `&before=${before}`}`;
  return parseWire(await fetch(`${BASE}/${encodeURIComponent(key)}/changes?${query}`, {signal}), runtimePolicyChanges);
}
