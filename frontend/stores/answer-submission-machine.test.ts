// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import {test} from 'node:test';
import {waitFor} from 'xstate';
import type {AnswerSubmissionAdapter} from '../api/answer-submission.ts';
import {AnswerSubmissionError} from '../api/web-command-error.ts';
import type {AcceptedAnswer} from '../api/conversations.ts';
import type {AttachmentLease} from './attachment-store.ts';
import {
  answerSubmissionSnapshot,
  createAnswerSubmissionActor,
} from './answer-submission-machine.ts';

const accepted = {
  kind: 'accepted' as const,
  conversation: {conversationId: 'c1', title: null, createdAt: '', updatedAt: '', forkedFromConversationId: null, forkedFromTitle: null, schedule: null, goalPhase: null, goalObjective: null},
  turn: {
    turnId: 't1', turnNumber: 1, answerRunId: 'run-1', submissionId: 'submission-1',
    status: 'queued' as const, cancelRequested: false, userText: 'Question', assistantText: '',
    userAttachments: [], steeringMessages: [], presentation: null, usage: {},
    errorKind: null, errorMessage: null, answerSequence: null, feedback: null, createdAt: '',
  },
} as AcceptedAnswer;
const intent = {
  submissionId: 'submission-1',
  conversationId: 'c1',
  query: 'Question',
  workspaces: ['default'],
};

function lease(): AttachmentLease & {accepted: number; restored: number; discarded: number} {
  const value = {
    items: [], accepted: 0, restored: 0, discarded: 0,
    get settled() { return value.accepted + value.restored + value.discarded > 0; },
    accept() { value.accepted += 1; },
    restore() { value.restored += 1; },
    discard() { value.discarded += 1; },
  };
  return value;
}

async function reaches(
  actor: ReturnType<typeof createAnswerSubmissionActor>,
  state: Parameters<ReturnType<typeof actor.getSnapshot>['matches']>[0],
) {
  actor.start();
  await waitFor(actor, (snapshot) => snapshot.matches(state));
  return answerSubmissionSnapshot(actor);
}

test('successful POST accepts the attachment lease', async () => {
  const held = lease();
  const adapter: AnswerSubmissionAdapter = {
    submit: async () => accepted,
    lookup: async () => { throw new Error('unused'); },
  };
  const actor = createAnswerSubmissionActor({intent, lease: held, adapter});
  const snapshot = await reaches(actor, 'accepted');
  assert.equal(snapshot.outcome, accepted);
  assert.equal(held.accepted, 0);
  actor.send({type: 'HANDOFF'});
  await waitFor(actor, (next) => next.matches('handedOff'));
  assert.equal(held.accepted, 1);
});

test('ambiguous POST reconciles by lookup and never posts automatically again', async () => {
  let posts = 0;
  let lookups = 0;
  const adapter: AnswerSubmissionAdapter = {
    submit: async () => {
      posts += 1;
      throw new AnswerSubmissionError(0, 'ambiguous', 'network');
    },
    lookup: async () => {
      lookups += 1;
      return accepted;
    },
  };
  const snapshot = await reaches(createAnswerSubmissionActor({intent, lease: lease(), adapter}), 'accepted');
  assert.equal(snapshot.outcome, accepted);
  assert.equal(posts, 1);
  assert.equal(lookups, 1);
});

test('absent lookup becomes user-retryable and Retry explicitly posts once more', async () => {
  let posts = 0;
  const adapter: AnswerSubmissionAdapter = {
    submit: async () => {
      posts += 1;
      if (posts === 1) throw new AnswerSubmissionError(503, 'service_unavailable', 'down');
      return accepted;
    },
    lookup: async () => null,
  };
  const actor = createAnswerSubmissionActor({intent, lease: lease(), adapter});
  await reaches(actor, 'retryable');
  assert.equal(posts, 1);
  actor.send({type: 'RETRY'});
  await waitFor(actor, (snapshot) => snapshot.matches('accepted'));
  assert.equal(posts, 2);
});

test('every typed request correction remains editable without reconciliation', async () => {
  const failures: Array<[number, ConstructorParameters<typeof AnswerSubmissionError>[1]]> = [
    [400, 'invalid_request'],
    [403, 'scope_forbidden'],
    [404, 'conversation_missing'],
    [413, 'attachment_rejected'],
    [422, 'invalid_request'],
  ];
  for (const [status, kind] of failures) {
    let lookups = 0;
    const adapter: AnswerSubmissionAdapter = {
      submit: async () => { throw new AnswerSubmissionError(status, kind, 'edit'); },
      lookup: async () => {
        lookups += 1;
        return null;
      },
    };
    const actor = createAnswerSubmissionActor({intent, lease: lease(), adapter});
    await reaches(actor, 'editable');
    assert.equal(lookups, 0);
    actor.send({type: 'DISCARD'});
  }
});

test('a sign-in refusal was never accepted, so it stays editable without reconciliation', async () => {
  let lookups = 0;
  const adapter: AnswerSubmissionAdapter = {
    submit: async () => { throw new AnswerSubmissionError(401, 'ambiguous', ''); },
    lookup: async () => {
      lookups += 1;
      return null;
    },
  };
  const actor = createAnswerSubmissionActor({intent, lease: lease(), adapter});
  actor.start();
  await waitFor(actor, (snapshot) => !snapshot.matches('submitting'));

  assert.equal(answerSubmissionSnapshot(actor).status, 'editable');
  assert.equal(lookups, 0);
  actor.send({type: 'DISCARD'});
});

test('a refusal for want of a configured model is editable and offers no Retry', async () => {
  let lookups = 0;
  const adapter: AnswerSubmissionAdapter = {
    submit: async () => {
      throw new AnswerSubmissionError(503, 'service_unavailable', 'no model', 'no_model_configured');
    },
    lookup: async () => {
      lookups += 1;
      return null;
    },
  };
  const actor = createAnswerSubmissionActor({intent, lease: lease(), adapter});
  actor.start();
  await waitFor(actor, (snapshot) => !snapshot.matches('submitting'));

  assert.equal(answerSubmissionSnapshot(actor).status, 'editable');
  assert.equal(lookups, 0, 'nothing was accepted, so there is nothing to look for');
  actor.send({type: 'DISCARD'});
});

test('editable failures restore the same lease only after Edit', async () => {
  const held = lease();
  const adapter: AnswerSubmissionAdapter = {
    submit: async () => { throw new AnswerSubmissionError(413, 'attachment_rejected', 'large'); },
    lookup: async () => accepted,
  };
  const actor = createAnswerSubmissionActor({intent, lease: held, adapter});
  await reaches(actor, 'editable');
  assert.equal(held.restored, 0);
  actor.send({type: 'EDIT'});
  await waitFor(actor, (snapshot) => snapshot.matches('edited'));
  assert.equal(held.restored, 1);
});

test('a refusal over the reader\'s own limit is retryable, keeps the draft, and Retry posts once more', async () => {
  const held = lease();
  let posts = 0;
  const adapter: AnswerSubmissionAdapter = {
    submit: async () => {
      posts += 1;
      if (posts === 1) {
        throw new AnswerSubmissionError(
          429, 'service_unavailable', 'at your limit', 'active_run_limit',
        );
      }
      return accepted;
    },
    // The server refused before accepting anything, so there is nothing to find.
    lookup: async () => null,
  };
  const actor = createAnswerSubmissionActor({intent, lease: held, adapter});

  const refused = await reaches(actor, 'retryable');

  assert.equal(refused.error?.status, 429);
  assert.equal(refused.error?.errorKind, 'active_run_limit');
  assert.deepEqual(
    [held.accepted, held.restored, held.discarded],
    [0, 0, 0],
    'the draft and its files are held for the reader to retry, edit, or discard',
  );
  actor.send({type: 'RETRY'});
  await waitFor(actor, (snapshot) => snapshot.matches('accepted'));
  assert.equal(posts, 2);
});

test('a delivered send ends as delivered and accepts the lease without a turn', async () => {
  const held = lease();
  const receipt = {
    kind: 'queue' as const,
    message: {
      messageId: 'message-1', content: 'later', position: 1, createdAt: '',
    },
  };
  const adapter: AnswerSubmissionAdapter = {
    submit: async () => receipt,
    lookup: async () => { throw new Error('unused'); },
  };
  const actor = createAnswerSubmissionActor({intent, lease: held, adapter});
  const snapshot = await reaches(actor, 'delivered');

  assert.deepEqual(snapshot.outcome, receipt);
  assert.equal(held.accepted, 1);
});
