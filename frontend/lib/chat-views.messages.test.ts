// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import {test} from 'node:test';
import {chatMessageView} from './chat-views.ts';

test('a message is a node of its own: it keeps its direction, its other end and its words', () => {
  const view = chatMessageView({
    messageId: 'm-1',
    sequence: 7,
    direction: 'received',
    otherConversationId: 'c-2',
    otherTitle: 'Gold research',
    text: '<b>Not markup</b>',
    wake: true,
    createdAt: '2026-12-18T09:00:00Z',
  });

  assert.deepEqual(view, {
    kind: 'message',
    id: 'm-1',
    sequence: 7,
    direction: 'received',
    otherTitle: 'Gold research',
    text: '<b>Not markup</b>',
    wake: true,
    createdAt: '2026-12-18T09:00:00Z',
  });
});
