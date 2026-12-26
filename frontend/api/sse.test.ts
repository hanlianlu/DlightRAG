// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import test from 'node:test';
import {createSSEParser} from './sse.ts';

test('dispatches events terminated by a blank line across arbitrary chunk boundaries', () => {
  const seen: Array<{type: string; data: string; id: string}> = [];
  const parser = createSSEParser((type, data, id) => {
    seen.push({type, data, id});
  });

  parser.push('id: 1\nevent: token\ndata: {"text":"hi"}\n\nid: 2\nevent: tok');
  parser.push('en\ndata: {"text":"!"}\r\n\r\n');
  parser.flush();

  assert.deepEqual(seen, [
    {type: 'token', data: '{"text":"hi"}', id: '1'},
    {type: 'token', data: '{"text":"!"}', id: '2'},
  ]);
});

test('flush discards incomplete buffered events without a trailing blank line per WHATWG SSE', () => {
  const seen: Array<{type: string; data: string; id: string}> = [];
  const parser = createSSEParser((type, data, id) => {
    seen.push({type, data, id});
  });

  parser.push('id: 1\nevent: token\ndata: {"text":"ok"}\n\n');
  // Truncated frame at EOF (missing trailing blank line and incomplete JSON).
  parser.push('id: 2\nevent: token\ndata: {"text":"trun');
  parser.flush();

  assert.deepEqual(seen, [{type: 'token', data: '{"text":"ok"}', id: '1'}]);

  // Discarded buffer state must not leak into a subsequent event if reused.
  parser.push('id: 3\nevent: done\ndata: {"status":"succeeded"}\n\n');
  assert.deepEqual(seen, [
    {type: 'token', data: '{"text":"ok"}', id: '1'},
    {type: 'done', data: '{"status":"succeeded"}', id: '3'},
  ]);
});
