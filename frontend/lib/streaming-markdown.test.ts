// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  parseStreamingInlines,
  parseStreamingMarkdown,
  StreamingMarkdownParser,
} from './streaming-markdown.ts';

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

test('parses GFM tables with alignments, inline formatting, and escaped pipes', () => {
  const sample = [
    'Intro line',
    '| Metric | Value | Notes |',
    '| :--- | ---: | :---: |',
    '| Revenue | **$100M** | `Q4` \\| verified |',
    '| Margin | *24%* | [source](https://example.com) |',
    '',
    'Closing paragraph.',
  ].join('\n');

  const blocks = parseStreamingMarkdown(sample);
  assert.equal(blocks.length, 3);
  assert.equal(blocks[0]?.kind, 'paragraph');
  assert.deepEqual(blocks[1], {
    kind: 'table',
    headers: [
      [{kind: 'text', text: 'Metric'}],
      [{kind: 'text', text: 'Value'}],
      [{kind: 'text', text: 'Notes'}],
    ],
    alignments: ['left', 'right', 'center'],
    rows: [
      [
        [{kind: 'text', text: 'Revenue'}],
        [{kind: 'strong', children: [{kind: 'text', text: '$100M'}]}],
        [{kind: 'code', text: 'Q4'}, {kind: 'text', text: ' | verified'}],
      ],
      [
        [{kind: 'text', text: 'Margin'}],
        [{kind: 'em', children: [{kind: 'text', text: '24%'}]}],
        [{kind: 'link', label: 'source', href: 'https://example.com'}],
      ],
    ],
  });
  assert.equal(blocks[2]?.kind, 'paragraph');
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
  assert.deepEqual(
    parseStreamingInlines('[1] See [RFC 9110](https://httpwg.org/specs/rfc9110.html) for details.'),
    [
      {kind: 'text', text: '[1] See '},
      {kind: 'link', label: 'RFC 9110', href: 'https://httpwg.org/specs/rfc9110.html'},
      {kind: 'text', text: ' for details.'},
    ],
  );
  assert.deepEqual(
    parseStreamingInlines('[outer [inner]](https://example.com) and [a](https://example.com/a)'),
    [
      {kind: 'text', text: '[outer [inner]](https://example.com) and '},
      {kind: 'link', label: 'a', href: 'https://example.com/a'},
    ],
  );
});

test('StreamingMarkdownParser produces identical ASTs across every character prefix and caches completed blocks', () => {
  const document = [
    '# Quarterly Update',
    '',
    'First paragraph with **bold**.',
    '---a-literal-dash-line',
    '',
    '| Col A | Col B |',
    '| :--- | ---: |',
    '| 1 | 2 |',
    '| 3 | 4 |',
    '',
    '```ts',
    'const total = 42;',
    '```',
    '',
    '- bullet one',
    '- bullet two',
    '',
    'Final paragraph.',
  ].join('\n');

  const parser = new StreamingMarkdownParser();
  let previousFirstBlock: unknown = null;
  let reusedCount = 0;

  for (let len = 1; len <= document.length; len += 1) {
    const prefix = document.slice(0, len);
    const incremental = parser.parse(prefix);
    const full = parseStreamingMarkdown(prefix);
    assert.deepEqual(incremental, full, `mismatch at prefix length ${len}`);
    if (parser.committedCount > 0 && previousFirstBlock !== null && incremental[0] === previousFirstBlock) {
      reusedCount += 1;
    }
    if (parser.committedCount > 0 && previousFirstBlock === null) {
      previousFirstBlock = incremental[0];
    }
  }

  assert.ok(parser.committedCount >= 4, 'leading completed blocks stay cached as immutable');
  assert.ok(reusedCount > 50, 'cached block references are reused without re-allocating');

  // Non-prefix reset falls back cleanly.
  const resetBlocks = parser.parse('# Fresh\n\nNew content');
  assert.deepEqual(resetBlocks, parseStreamingMarkdown('# Fresh\n\nNew content'));
});
