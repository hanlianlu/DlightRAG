// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import test from 'node:test';
import {parseStreamingInlines, parseStreamingMarkdown} from './streaming-markdown.ts';

test('parses headings, paragraphs with preserved line breaks, lists, quotes, rules, and fenced code', () => {
  const sample = [
    '# Title',
    '',
    'Line one',
    'Line two with **bold**, *italic*, and `code`.',
    '',
    '- First item',
    '- Second item',
    '',
    '1. Step one',
    '2. Step two',
    '',
    '> Quoted line',
    '',
    '---',
    '',
    '```ts',
    'const x = 1;',
    '```',
  ].join('\n');

  const blocks = parseStreamingMarkdown(sample);
  assert.equal(blocks.length, 7);
  assert.deepEqual(blocks[0], {kind: 'heading', level: 1, inlines: [{kind: 'text', text: 'Title'}]});
  assert.deepEqual(blocks[1], {
    kind: 'paragraph',
    lines: [
      [{kind: 'text', text: 'Line one'}],
      [
        {kind: 'text', text: 'Line two with '},
        {kind: 'strong', children: [{kind: 'text', text: 'bold'}]},
        {kind: 'text', text: ', '},
        {kind: 'em', children: [{kind: 'text', text: 'italic'}]},
        {kind: 'text', text: ', and '},
        {kind: 'code', text: 'code'},
        {kind: 'text', text: '.'},
      ],
    ],
  });
  assert.equal(blocks[2]?.kind, 'ul');
  assert.equal(blocks[3]?.kind, 'ol');
  assert.equal(blocks[4]?.kind, 'blockquote');
  assert.deepEqual(blocks[5], {kind: 'hr'});
  assert.deepEqual(blocks[6], {kind: 'code', lang: 'ts', code: 'const x = 1;'});
});

test('handles unclosed streaming fences and unclosed inline delimiters cleanly', () => {
  const partialFence = parseStreamingMarkdown('Intro\n\n```python\nprint("streaming")');
  assert.deepEqual(partialFence, [
    {kind: 'paragraph', lines: [[{kind: 'text', text: 'Intro'}]]},
    {kind: 'code', lang: 'python', code: 'print("streaming")'},
  ]);

  assert.deepEqual(parseStreamingInlines('Hello **wor'), [{kind: 'text', text: 'Hello **wor'}]);
  assert.deepEqual(parseStreamingInlines('snake_case_var stays plain'), [
    {kind: 'text', text: 'snake_case_var stays plain'},
  ]);
});

test('admits http/https links and rejects unsafe schemes as plain text', () => {
  assert.deepEqual(parseStreamingInlines('See [docs](https://example.com/a)'), [
    {kind: 'text', text: 'See '},
    {kind: 'link', label: 'docs', href: 'https://example.com/a'},
  ]);
  assert.deepEqual(parseStreamingInlines('Bad [xss](javascript:alert(1))'), [
    {kind: 'text', text: 'Bad [xss](javascript:alert(1))'},
  ]);
});
