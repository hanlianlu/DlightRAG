// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

// Math in rich content: the one place that decides which dollar signs are
// math, and the typesetting entry point. Kept separate from the MathJax
// loader/config so that editing the loader does not change the bytes of every
// module that only typesets.

/** Elements whose text is never math: code is shown as written, and the rest
 *  is not prose. Mirrors MathJax's `skipHtmlTags`. */
const SKIPPED_TAGS = new Set(['SCRIPT', 'NOSCRIPT', 'STYLE', 'TEXTAREA', 'PRE', 'CODE']);

/** Regions MathJax already recognises by their own delimiters. A dollar inside
 *  one belongs to the math, so the scan steps over the whole region. */
const DELIMITED_REGIONS: readonly (readonly [string, string])[] = [
  ['$$', '$$'],
  ['\\(', '\\)'],
  ['\\[', '\\]'],
];

const DIGIT = /\d/;
const WHITESPACE = /\s/;

/** The index of the unescaped `$` that closes inline math opened before
 *  `from`, or -1. Pandoc's `tex_math_dollars` rule: the closing `$` has a
 *  non-space on its left and no digit on its right, so "$5 and $10" is two
 *  prices, not one formula. */
function closingDollar(text: string, from: number): number {
  for (let index = from; index < text.length; index++) {
    const char = text[index];
    if (char === '\\') {
      index++;
      continue;
    }
    if (char !== '$') continue;
    if (WHITESPACE.test(text[index - 1])) continue;
    if (DIGIT.test(text[index + 1] ?? '')) continue;
    return index;
  }
  return -1;
}

/** Rewrite one run of prose so every inline `$…$` formula is `\(…\)`.

 *  A single `$` opens a formula only when a non-space follows it (pandoc's
 *  `tex_math_dollars`), so currency written as "$16.99 per share" stays text.
 *  `$$…$$`, `\(…\)` and `\[…\]` are untouched; `\$` is a literal dollar sign and
 *  loses its backslash. MathJax does not know `$` as a delimiter, so every
 *  dollar left in the output is literal. */
export function rewriteDollarMath(text: string): string {
  let out = '';
  let index = 0;
  while (index < text.length) {
    const rest = text.slice(index);
    if (rest.startsWith('\\$')) {
      out += '$';
      index += 2;
      continue;
    }
    const region = DELIMITED_REGIONS.find(([open]) => rest.startsWith(open));
    if (region) {
      const [open, close] = region;
      const end = text.indexOf(close, index + open.length);
      const stop = end === -1 ? index + open.length : end + close.length;
      out += text.slice(index, stop);
      index = stop;
      continue;
    }
    if (text[index] === '$' && index + 1 < text.length && !WHITESPACE.test(text[index + 1])) {
      const close = closingDollar(text, index + 1);
      if (close > index + 1) {
        out += `\\(${text.slice(index + 1, close)}\\)`;
        index = close + 1;
        continue;
      }
    }
    out += text[index];
    index++;
  }
  return out;
}

/** Rewrite the inline `$…$` formulas in a container's prose text nodes.

 *  Layout-independent and run on mounted HTML, so it holds whether or not
 *  MathJax has loaded yet. Code blocks and inline code are never touched. */
export function rewriteDollarMathIn(container: Node): void {
  const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT, {
    acceptNode: (node) => {
      for (let element = node.parentElement; element && element !== container; element = element.parentElement) {
        if (SKIPPED_TAGS.has(element.tagName)) return NodeFilter.FILTER_REJECT;
      }
      return node.nodeValue?.includes('$') ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT;
    },
  });
  const texts: Text[] = [];
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    if (node instanceof Text) texts.push(node);
  }
  for (const text of texts) text.nodeValue = rewriteDollarMath(text.nodeValue ?? '');
}

export function renderMath(container: Element): void {
  if (!window.MathJax?.typesetPromise) return;
  window.MathJax.typesetPromise([container]).catch(() => {
    // MathJax may fail on genuinely malformed input; ignore.
  });
}
