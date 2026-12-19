// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

// Builds the `/web/api/answer` request body for one submission. With no attachments
// it posts the compact JSON envelope; with attachments it posts one multipart
// form carrying the same envelope fields plus repeated `attachments` file parts
// in user order. The server contract (parse_web_answer_request) reads exactly
// these names: query, workspaces, optional conversation_id, submission_id,
// attachments, optional requested_skill, effort, timezone, independent, delivery.

import type {AgentEffort} from './agent-effort.ts';

/** How a send reaches a conversation whose Run is already live: held for the next turn, or
 *  injected into the live one. Absent means the server's default, which is the queue. */
export type AnswerDelivery = 'queue' | 'steer';

interface AnswerEnvelope {
    query: string;
    workspaces: string[];
    conversationId: string | null;
    submissionId: string;
    requestedSkill?: string;
    effort?: AgentEffort;
    /** The IANA time zone of the person asking, so the Run states the date and time as they read them. */
    timezone?: string;
    /** Begin the conversation with no way to read or message the owner's other conversations. */
    independent?: boolean;
    delivery?: AnswerDelivery;
}

interface AnswerRequestInit {
    body: BodyInit;
    headers?: Record<string, string>;
}

export function buildAnswerRequest(
    envelope: AnswerEnvelope,
    attachments: readonly File[],
): AnswerRequestInit {
    if (attachments.length === 0) {
        return {
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
                query: envelope.query,
                workspaces: envelope.workspaces,
                conversation_id: envelope.conversationId,
                submission_id: envelope.submissionId,
                ...(envelope.requestedSkill ? {requested_skill: envelope.requestedSkill} : {}),
                ...(envelope.effort ? {effort: envelope.effort} : {}),
                ...(envelope.timezone ? {timezone: envelope.timezone} : {}),
                ...(envelope.independent ? {independent: true} : {}),
                ...(envelope.delivery ? {delivery: envelope.delivery} : {}),
            }),
        };
    }
    const form = new FormData();
    form.append('query', envelope.query);
    form.append('workspaces', JSON.stringify(envelope.workspaces));
    if (envelope.conversationId) form.append('conversation_id', envelope.conversationId);
    form.append('submission_id', envelope.submissionId);
    if (envelope.requestedSkill) form.append('requested_skill', envelope.requestedSkill);
    if (envelope.effort) form.append('effort', envelope.effort);
    if (envelope.timezone) form.append('timezone', envelope.timezone);
    if (envelope.independent) form.append('independent', 'true');
    if (envelope.delivery) form.append('delivery', envelope.delivery);
    for (const file of attachments) form.append('attachments', file, file.name);
    return {body: form};
}
