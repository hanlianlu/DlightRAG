// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import test from 'node:test';
import {answerErrorText, errorKindText, runErrorText, storedRunErrorText} from './run-errors.ts';

const SERVICE_ERROR = {source: 'Service error. Please try again.', id: 'errors.service'};

test('answer errors reject non-object payloads', () => {
  assert.deepEqual(answerErrorText('Document parsing failed.'), SERVICE_ERROR);
});

test('answer errors accept structured message payloads', () => {
  assert.deepEqual(
    answerErrorText({message: 'Could not read report.pdf.', error_kind: 'PARSE_FAILED'}),
    {source: 'Could not read report.pdf.', id: null},
  );
});

test('answer errors use the fallback for empty messages', () => {
  assert.deepEqual(answerErrorText(''), SERVICE_ERROR);
  assert.deepEqual(
    answerErrorText({message: '   '}, {source: 'Unavailable.', id: null}),
    {source: 'Unavailable.', id: null},
  );
});

test('answer errors do not expose malformed payload fields', () => {
  assert.deepEqual(
    answerErrorText({detail: 'raw provider failure', error: {secret: 'token'}}),
    SERVICE_ERROR,
  );
  assert.deepEqual(answerErrorText(null), SERVICE_ERROR);
});

test('known kinds carry their catalog id and unknown or inherited names do not', () => {
  assert.deepEqual(errorKindText('unsupported_resource_capability'), {
    source: 'This request needs a resource capability the answering model does not have.',
    id: 'errors.kind.unsupported_resource_capability',
  });
  // The names the previous release sent in upper case are no kinds now: a Run that failed under one
  // and kept it in its record (a database not converted) is shown by its message, in no localized line.
  assert.equal(errorKindText('ANSWER_CONTEXT_OVERFLOW'), null);
  assert.deepEqual(storedRunErrorText('ANSWER_CONTEXT_OVERFLOW', 'The conversation is too long.'), {
    source: 'The conversation is too long.',
    id: null,
  });
  assert.equal(errorKindText('constructor'), null);
  assert.equal(errorKindText(null), null);
});

test('a conversation that no longer fits the model is told in its own words for each cause', () => {
  assert.deepEqual(storedRunErrorText('answer_context_overflow', 'raw'), {
    source: 'This conversation no longer fits the context window of the model, and none of its earlier '
      + 'part can be summarized to make room. Start a new conversation, or send a shorter message.',
    id: 'errors.kind.answer_context_overflow',
  });
  assert.deepEqual(runErrorText({kind: 'answer_output_truncated', message: 'raw'}), {
    source: 'The model reached its output limit before it wrote any answer. Try again, or ask again at '
      + 'a lower effort.',
    id: 'errors.kind.answer_output_truncated',
  });
  assert.deepEqual(runErrorText({kind: 'answer_compaction_failed', message: 'raw'}), {
    source: 'This conversation grew past what the model can read, and summarizing its earlier part '
      + 'failed. Try again; if it fails again, start a new conversation.',
    id: 'errors.kind.answer_compaction_failed',
  });
});

test('a live failure prefers kind copy, then the server message', () => {
  assert.deepEqual(runErrorText({kind: 'answer_resource_invalid', message: 'raw'}), {
    source: 'An answer attachment or link could not be admitted safely.',
    id: 'errors.kind.answer_resource_invalid',
  });
  assert.deepEqual(runErrorText({message: 'Server said why.'}), {
    source: 'Server said why.',
    id: null,
  });
});

test('a stored failure prefers kind copy, then the server message', () => {
  assert.deepEqual(storedRunErrorText('answer_resource_invalid', 'raw'), {
    source: 'An answer attachment or link could not be admitted safely.',
    id: 'errors.kind.answer_resource_invalid',
  });
  assert.deepEqual(storedRunErrorText('run_execution_failed', 'Server said why.'), {
    source: 'Server said why.',
    id: null,
  });
});
