// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Web Push subscription registration API client (ADR 0131 Decision 12). */

import * as v from 'valibot';
import {csrfHeaders} from './csrf.ts';
import {apiError, parseWire} from './wire.ts';

export interface PushSubscriptionPayload {
  readonly endpoint: string;
  readonly keys: {
    readonly p256dh: string;
    readonly auth: string;
  };
  readonly locale: string;
}

const putSubscriptionResponse = v.pipe(
  v.object({
    subscription_id: v.string(),
  }),
  v.transform((w) => ({subscriptionId: w.subscription_id})),
);

export async function putPushSubscription(
  payload: PushSubscriptionPayload,
): Promise<{subscriptionId: string}> {
  const response = await fetch('/web/api/push/subscription', {
    method: 'PUT',
    headers: csrfHeaders('application/json'),
    body: JSON.stringify(payload),
  });
  return parseWire(response, putSubscriptionResponse);
}

export async function deletePushSubscription(endpoint: string): Promise<void> {
  const response = await fetch('/web/api/push/subscription', {
    method: 'DELETE',
    headers: csrfHeaders('application/json'),
    body: JSON.stringify({endpoint}),
  });
  if (!response.ok) throw await apiError(response);
}
