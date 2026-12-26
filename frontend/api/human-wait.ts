// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Wire schemas and client command for durable `WaitingForHuman` pauses (ADR 0136):
 *  structured clarification (`ask_user`) and interactive Live Browser takeover (`browser_takeover`). */

import * as v from 'valibot';
import {csrfHeaders} from './csrf.ts';
import {parseWire} from './wire.ts';

const humanWaitPromptSchema = v.pipe(
  v.object({
    question: v.optional(v.nullable(v.string())),
    options: v.optional(v.nullable(v.array(v.string()))),
    allow_free_text: v.optional(v.nullable(v.boolean())),
    url: v.optional(v.nullable(v.string())),
    reason: v.optional(v.nullable(v.string())),
  }),
  v.transform((w) => ({
    question: w.question ?? null,
    options: w.options ?? [],
    allowFreeText: w.allow_free_text ?? true,
    url: w.url ?? null,
    reason: w.reason ?? null,
  })),
);

export const humanWaitSchema = v.pipe(
  v.object({
    wait_id: v.string(),
    wait_kind: v.picklist(['ask_user', 'browser_takeover']),
    prompt: v.optional(humanWaitPromptSchema, {}),
    expires_at: v.optional(v.nullable(v.string())),
  }),
  v.transform((w) => ({
    waitId: w.wait_id,
    waitKind: w.wait_kind,
    prompt: w.prompt,
    expiresAt: w.expires_at ?? null,
  })),
);
export type HumanWait = v.InferOutput<typeof humanWaitSchema>;

const humanWaitResolvedSchema = v.pipe(
  v.object({
    wait_id: v.string(),
    wait_kind: v.optional(v.nullable(v.string())),
  }),
  v.transform((w) => ({
    waitId: w.wait_id,
    waitKind: w.wait_kind ?? null,
  })),
);
export type HumanWaitResolved = v.InferOutput<typeof humanWaitResolvedSchema>;

const humanResponseResultSchema = v.pipe(
  v.object({
    status: v.picklist(['resumed', 'already_resolved']),
    run_id: v.string(),
    wait_id: v.string(),
  }),
  v.transform((w) => ({
    status: w.status,
    runId: w.run_id,
    waitId: w.wait_id,
  })),
);
export type HumanResponseResult = v.InferOutput<typeof humanResponseResultSchema>;

export interface HumanResponseInput {
  readonly waitId: string;
  readonly action: 'reply' | 'hand_back';
  readonly selectedOption?: string | null;
  readonly text?: string | null;
}

/** Parse one `human_wait` SSE payload, or return null if malformed/unknown. */
export function parseHumanWait(wire: unknown): HumanWait | null {
  const parsed = v.safeParse(humanWaitSchema, wire);
  return parsed.success ? parsed.output : null;
}

/** Parse one `human_wait_resolved` SSE payload, or return null if malformed. */
export function parseHumanWaitResolved(wire: unknown): HumanWaitResolved | null {
  const parsed = v.safeParse(humanWaitResolvedSchema, wire);
  return parsed.success ? parsed.output : null;
}

/** Submit the owner's response to resume a paused `WaitingForHuman` Run. */
export async function submitHumanResponse(
  runId: string,
  input: HumanResponseInput,
  signal?: AbortSignal,
): Promise<HumanResponseResult> {
  const response = await fetch(
    `/web/api/answer/${encodeURIComponent(runId)}/human-response`,
    {
      method: 'POST',
      headers: csrfHeaders('application/json'),
      body: JSON.stringify({
        wait_id: input.waitId,
        action: input.action,
        ...(input.selectedOption !== undefined ? {selected_option: input.selectedOption} : {}),
        ...(input.text !== undefined ? {text: input.text} : {}),
      }),
      signal,
    },
  );
  return parseWire(response, humanResponseResultSchema);
}
