// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** What the Runtime policies tests share: policies as the wire sends them, and a server that keeps them the way the
 *  real one does (a version that moves with every write, a refusal that names a document it cannot hold, a history). */

import type {Handler} from './settings.ts';

export type Wire = Record<string, unknown>;

const integer = (extra: Record<string, unknown> = {}) => ({kind: 'integer', ...extra});
const field = (name: string, title: string, shape: Wire, fallback: unknown, description = `${title}, in words.`): Wire => ({
  name,
  title,
  description,
  default: fallback,
  shape,
});

/** One policy as the wire sends it; every part can be replaced. */
export function wirePolicy(key: string, extra: Wire = {}): Wire {
  return {
    key,
    title: `Title of ${key}`,
    description: `What ${key} is.`,
    consequence: null,
    targeted: false,
    shape: {kind: 'object', fields: []},
    default: {},
    policy: {},
    version: '0',
    updated_at: null,
    updated_by: null,
    unreadable: null,
    ...extra,
  };
}

/** A plain document of one bounded number, with a consequence: the shape of `standing`. */
export function standingPolicy(extra: Wire = {}): Wire {
  return wirePolicy('standing', {
    title: 'Trust in a kept identity',
    description: 'How long a kept identity is trusted.',
    consequence: 'Lowering it stops Schedules at once.',
    shape: {kind: 'object', fields: [field('max_age_days', 'Days an identity is trusted', integer({minimum: 1, maximum: 3650}), 30, 'Days.')]},
    default: {max_age_days: 30},
    policy: {max_age_days: 30},
    ...extra,
  });
}

/** A targeted switch with no rules: the shape of `answer_feedback`. */
export function feedbackPolicy(extra: Wire = {}): Wire {
  return wirePolicy('answer_feedback', {
    title: 'Answer feedback',
    description: 'Whether the thumbs are offered.',
    consequence: 'Turning it off takes the thumbs away from the next request.',
    targeted: true,
    shape: {kind: 'targeted', value: {kind: 'boolean'}, max_rules: 3, claim_max_length: 64, match_max_length: 256},
    default: {default: true, rules: []},
    policy: {default: true, rules: []},
    ...extra,
  });
}

/** A targeted value that may be nothing, with the policy's word for it: the shape of `active_answer_runs`. */
export function limitPolicy(extra: Wire = {}): Wire {
  return wirePolicy('active_answer_runs', {
    title: 'Answers in progress',
    description: 'How many Answers one owner may have at once.',
    targeted: true,
    shape: {
      kind: 'targeted',
      value: {kind: 'nullable', of: integer({minimum: 1}), none_label: 'no limit'},
      max_rules: 100,
      claim_max_length: 64,
      match_max_length: 256,
    },
    default: {default: null, rules: []},
    policy: {default: null, rules: []},
    ...extra,
  });
}

/** A targeted choice: the shape of `agent_effort_ceiling`. */
export function ceilingPolicy(extra: Wire = {}): Wire {
  return wirePolicy('agent_effort_ceiling', {
    title: 'Agent effort ceiling',
    targeted: true,
    shape: {kind: 'targeted', value: {kind: 'choice', options: ['low', 'high', 'max']}, max_rules: 100, claim_max_length: 64, match_max_length: 256},
    default: {default: 'max', rules: []},
    policy: {default: 'max', rules: []},
    ...extra,
  });
}

/** One field of every kind a form draws, and one it falls back to JSON text for. */
export function everythingPolicy(extra: Wire = {}): Wire {
  const document = {switch: true, days: 3, ratio: 0.05, name: 'abc', mode: 'open', limit: null, names: ['a'], blob: {x: 1}};
  return wirePolicy('everything', {
    title: 'Everything',
    description: 'One of each.',
    shape: {
      kind: 'object',
      fields: [
        field('switch', 'Switch', {kind: 'boolean'}, true, 'A switch.'),
        field('days', 'Days', integer({minimum: 1, maximum: 10}), 3, 'Days.'),
        field('ratio', 'Ratio', {kind: 'number', exclusive_minimum: 0, maximum: 0.1}, 0.05, 'A ratio.'),
        field('name', 'Name', {kind: 'string', max_length: 8}, 'abc', 'A name.'),
        field('mode', 'Mode', {kind: 'choice', options: ['open', 'allowlist']}, 'open', 'A mode.'),
        field('limit', 'Limit', {kind: 'nullable', of: integer({minimum: 1}), none_label: 'no limit'}, null, 'A limit.'),
        field('names', 'Names', {kind: 'list', item: {kind: 'string'}, max_items: 3}, [], 'Some names.'),
        field('blob', 'Blob', {kind: 'json'}, {}, 'Anything.'),
      ],
    },
    default: document,
    policy: document,
    ...extra,
  });
}

interface Change {
  change_id: number;
  changed_at: string;
  changed_by: string;
  previous: Wire | null;
  /** Null where the change restored the default. */
  value: Wire | null;
}

/** The policy routes over policies kept in memory: a write on the version that was read replaces the document and moves
 *  the version; a write on any other is a conflict; a key named in `refuse` answers 422 with that text. */
export class PolicyServer {
  readonly policies = new Map<string, Wire>();
  readonly changes = new Map<string, Change[]>();
  readonly refuse = new Map<string, string>();
  readonly writes: {key: string; body: unknown; ifMatch: string | null; search: string}[] = [];
  /** The restores asked for: the policy, the version they named and the language they asked in. */
  readonly restores: {key: string; ifMatch: string | null; search: string}[] = [];
  readonly reads: string[] = [];
  /** What the list says once above every policy; null where the deployment has access rules. */
  accessNote: string | null = null;
  /** Answer the list with this status instead, such as 403. */
  denied: number | null = null;
  /** Answer a page of the history with this status instead, such as 503. */
  historyRefused: number | null = null;
  readonly historyReads: string[] = [];
  private historyGate: Promise<void> | null = null;

  /** Hold every answer of the history until the function this returns is called. */
  holdHistory(): () => void {
    let release!: () => void;
    this.historyGate = new Promise<void>((resolve) => { release = resolve; });
    return () => { release(); this.historyGate = null; };
  }
  private counter = 0;

  constructor(policies: Wire[]) {
    for (const policy of policies) this.policies.set(String(policy.key), policy);
  }

  /** Someone else writes the policy: the document and a version the page has not read. */
  writeElsewhere(key: string, document: Wire, by = 'ops@example.com'): void {
    this.store(key, document, by);
  }

  /** The policy restored to the default: nothing stored, a version that says so, and a change with no document after it. */
  private restoreDefault(key: string, by: string): Wire {
    const current = this.policies.get(key) as Wire;
    this.counter += 1;
    const moment = new Date(Date.UTC(2026, 9, 9, 8, 0, 0) + this.counter * 60_000).toISOString().replace('.000Z', 'Z');
    const next = {...current, policy: current.default, version: '0', updated_at: null, updated_by: null};
    this.policies.set(key, next);
    const history = this.changes.get(key) ?? [];
    history.unshift({change_id: this.counter, changed_at: moment, changed_by: by, previous: current.policy as Wire | null, value: null});
    this.changes.set(key, history);
    return next;
  }

  private store(key: string, document: Wire, by: string): Wire {
    const current = this.policies.get(key) as Wire;
    this.counter += 1;
    const moment = new Date(Date.UTC(2026, 9, 9, 8, 0, 0) + this.counter * 60_000).toISOString().replace('.000Z', 'Z');
    const next = {...current, policy: document, version: `v${this.counter}`, updated_at: moment, updated_by: by};
    this.policies.set(key, next);
    const history = this.changes.get(key) ?? [];
    history.unshift({change_id: this.counter, changed_at: moment, changed_by: by, previous: current.policy as Wire | null, value: document});
    this.changes.set(key, history);
    return next;
  }

  /** The routes, for `wire()`. */
  routes(): Record<string, Handler> {
    const routes: Record<string, Handler> = {
      'GET /web/api/runtime-policies': (request) => {
        this.reads.push(`list${request.search}`);
        return this.denied === null
          ? Response.json({policies: [...this.policies.values()], access_note: this.accessNote})
          : Response.json({detail: 'forbidden', error_type: 'auth'}, {status: this.denied});
      },
    };
    for (const key of this.policies.keys()) {
      const path = `/web/api/runtime-policies/${key}`;
      routes[`GET ${path}`] = () => Response.json(this.policies.get(key));
      routes[`GET ${path}/changes`] = async (request) => {
        this.historyReads.push(request.search);
        if (this.historyGate !== null) await this.historyGate;
        if (this.historyRefused !== null) return new Response('unavailable', {status: this.historyRefused});
        const query = new URLSearchParams(request.search);
        const limit = Number(query.get('limit') ?? 20);
        const before = query.get('before');
        const older = (this.changes.get(key) ?? []).filter((change) => before === null || change.change_id < Number(before));
        const page = older.slice(0, limit);
        return Response.json({changes: page, next_before: older.length > limit ? page[page.length - 1]?.change_id : null});
      };
      routes[`DELETE ${path}`] = (request) => {
        const ifMatch = request.headers.get('If-Match');
        this.restores.push({key, ifMatch, search: request.search});
        const current = this.policies.get(key) as Wire;
        if (ifMatch !== null && ifMatch !== current.version) {
          return Response.json({detail: 'changed since you read it', error_type: 'conflict'}, {status: 409});
        }
        return Response.json(current.version === '0' ? current : this.restoreDefault(key, 'admin@example.com'));
      };
      routes[`PUT ${path}`] = (request) => {
        const ifMatch = request.headers.get('If-Match');
        this.writes.push({key, body: request.body, ifMatch, search: request.search});
        const refusal = this.refuse.get(key);
        if (refusal !== undefined) return Response.json({detail: refusal, error_type: 'validation'}, {status: 422});
        const current = this.policies.get(key) as Wire;
        if (ifMatch !== null && ifMatch !== current.version) {
          return Response.json({detail: 'changed since you read it', error_type: 'conflict'}, {status: 409});
        }
        return Response.json(this.store(key, request.body as Wire, 'admin@example.com'));
      };
    }
    return routes;
  }
}
