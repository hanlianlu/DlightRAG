// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import {test} from 'node:test';
import {firstSentence} from './first-sentence.ts';

test('takes the first sentence of the first line that has words', () => {
  assert.equal(firstSentence('Nothing moved since the last check. The price is flat.\n\nMore.'), 'Nothing moved since the last check.');
  assert.equal(firstSentence('\n\n  Results are due 15 Feb!  Then more.'), 'Results are due 15 Feb!');
});

test('keeps a stop inside a number or a name, and ends a Chinese sentence at its own mark', () => {
  assert.equal(firstSentence('The ratio is 3.5 and the filing is v2.1 as well.'), 'The ratio is 3.5 and the filing is v2.1 as well.');
  assert.equal(firstSentence('结论没有变化。下次观察日是 2 月 15 日。'), '结论没有变化。');
});

test('shows no Markdown marks: headings, quotes, lists, emphasis, code and links are their words', () => {
  assert.equal(firstSentence('## **No change** since `2026-12-01`.'), 'No change since 2026-12-01.');
  assert.equal(firstSentence('> - 1. See [the filing](https://example.com/x) now.'), 'See the filing now.');
  assert.equal(firstSentence('![chart](https://example.com/c.png) Margin held.'), 'chart Margin held.');
});

test('cuts a long sentence at a word with an ellipsis, and says nothing for an empty answer', () => {
  const long = `${'word '.repeat(60)}end.`;
  const line = firstSentence(long, 40);
  assert.ok(line.length <= 40);
  assert.ok(line.endsWith('…'));
  assert.ok(!line.slice(0, -1).endsWith(' '));
  assert.equal(firstSentence(''), '');
  assert.equal(firstSentence('\n \n'), '');
});
