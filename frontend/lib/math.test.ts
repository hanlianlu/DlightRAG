// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
import assert from 'node:assert/strict';
import test from 'node:test';
import {rewriteDollarMath} from './math.ts';

test('dollar amounts in a sentence stay text, whatever they surround', () => {
  const sentence = 'The base case ($16.99 per share, 55%) puts it above spot; the downside is $14.86.';
  assert.equal(rewriteDollarMath(sentence), sentence);
  assert.equal(rewriteDollarMath('It costs $5 and $10 in total'), 'It costs $5 and $10 in total');
});

test('a formula with a non-space on both inside edges becomes the inline form MathJax reads', () => {
  assert.equal(rewriteDollarMath('Let $x^2$ and $\\alpha$ be given'), 'Let \\(x^2\\) and \\(\\alpha\\) be given');
  assert.equal(rewriteDollarMath('Then $a + b$ holds'), 'Then \\(a + b\\) holds');
});

test('a closing dollar sign is not followed by a digit and not preceded by a space', () => {
  assert.equal(rewriteDollarMath('$x$1 and $y $ here'), '$x$1 and $y $ here');
});

test('display math and the backslash forms pass through untouched, with their dollars', () => {
  assert.equal(rewriteDollarMath('$$a$b$$'), '$$a$b$$');
  assert.equal(rewriteDollarMath('\\(a$b\\) and \\[c$d\\]'), '\\(a$b\\) and \\[c$d\\]');
});

test('an escaped dollar sign is a literal dollar sign and opens nothing', () => {
  assert.equal(rewriteDollarMath('Pay \\$5 or \\$x$'), 'Pay $5 or $x$');
  assert.equal(rewriteDollarMath('$a\\$b$'), '\\(a\\$b\\)');
});

test('an unclosed dollar sign is text', () => {
  assert.equal(rewriteDollarMath('only $x here'), 'only $x here');
  assert.equal(rewriteDollarMath('$$ never closed'), '$$ never closed');
});
