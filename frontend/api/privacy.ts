// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The Settings Privacy wire: whether the owner lets their conversations improve the product.
 *
 * Contribution is on by default for every owner until they turn it off. A read and a write answer
 * alike with what the server stores: on by default (`since: null`), re-enabled after turning off
 * (`since: Date`), or off (`since: null`). Off can never carry a timestamp, so a reply that splits
 * them is refused like any other bad reply, and the page shows its failed read rather than guessing.
 */

import * as v from 'valibot';
import {csrfHeaders} from './csrf.ts';
import {parseWire, timestamp} from './wire.ts';

const privacySettings = v.variant('contribute', [
  v.object({contribute: v.literal(true), since: v.nullable(timestamp)}),
  v.object({contribute: v.literal(false), since: v.null()}),
]);

export type PrivacySettings = v.InferOutput<typeof privacySettings>;

const PATH = '/web/api/privacy/settings';

export async function getPrivacySettings(signal?: AbortSignal): Promise<PrivacySettings> {
  return parseWire(await fetch(PATH, {signal}), privacySettings);
}

/** Turn the owner's permission on or off; the reply is what the server now stores. */
export async function putPrivacySettings(contribute: boolean, signal?: AbortSignal): Promise<PrivacySettings> {
  return parseWire(await fetch(PATH, {
    method: 'PUT',
    headers: csrfHeaders('application/json'),
    body: JSON.stringify({contribute}),
    signal,
  }), privacySettings);
}
