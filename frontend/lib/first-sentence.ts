// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** The longest the line of a folded row is, before it is cut with an ellipsis. */
export const FIRST_SENTENCE_LIMIT = 140;

/** A sentence ends at a stop followed by a space or the end of the text; the full-width marks end one by themselves. */
const SENTENCE_END = /[.!?](?=\s|$)|[。！？]/u;

/**
 * The first sentence of an answer, as one line of plain words for a row that folds the answer away.
 *
 * An answer is Markdown, and a row that quotes it must not show the marks: the first line that has words
 * is taken, its heading, quote and list marks are dropped, a link is its text, and emphasis and code lose
 * their markers. A sentence longer than `limit` is cut at a word with an ellipsis.
 */
export function firstSentence(markdown: string, limit = FIRST_SENTENCE_LIMIT): string {
  for (const raw of markdown.split('\n')) {
    const line = plain(raw);
    if (line === '') continue;
    const end = line.search(SENTENCE_END);
    const sentence = end === -1 ? line : line.slice(0, end + 1);
    return cut(sentence, limit);
  }
  return '';
}

function plain(line: string): string {
  return line
    .replace(/^\s*(?:#{1,6}\s+|>\s*|[-*+]\s+|\d+[.)]\s+)+/u, '')
    .replace(/!?\[([^\]]*)\]\([^)]*\)/gu, '$1')
    .replace(/(\*\*|__|\*|_|`|~~)/gu, '')
    .replace(/\s+/gu, ' ')
    .trim();
}

function cut(sentence: string, limit: number): string {
  if (sentence.length <= limit) return sentence;
  const room = sentence.slice(0, limit - 1);
  const space = room.lastIndexOf(' ');
  return `${(space > limit / 2 ? room.slice(0, space) : room).trimEnd()}…`;
}
