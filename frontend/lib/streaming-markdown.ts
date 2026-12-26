// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Pure, linear-time incremental Markdown parser for live streaming output.
 *
 *  Produces a typed AST that Lit renders directly without `innerHTML`, keeping
 *  the single untrusted HTML sink (`lib/safe-html.ts`) intact while letting
 *  headings, paragraphs, line breaks, lists, blockquotes, inline formatting,
 *  and fenced code blocks render smoothly while tokens arrive.
 */

export type StreamingInline =
  | {readonly kind: 'text'; readonly text: string}
  | {readonly kind: 'code'; readonly text: string}
  | {readonly kind: 'strong'; readonly children: readonly StreamingInline[]}
  | {readonly kind: 'em'; readonly children: readonly StreamingInline[]}
  | {readonly kind: 'link'; readonly label: string; readonly href: string};

export type StreamingBlock =
  | {readonly kind: 'heading'; readonly level: 1 | 2 | 3 | 4; readonly inlines: readonly StreamingInline[]}
  | {readonly kind: 'code'; readonly lang: string; readonly code: string}
  | {readonly kind: 'blockquote'; readonly lines: readonly (readonly StreamingInline[])[]}
  | {readonly kind: 'ul'; readonly items: readonly (readonly StreamingInline[])[]}
  | {readonly kind: 'ol'; readonly items: readonly (readonly StreamingInline[])[]}
  | {readonly kind: 'hr'}
  | {readonly kind: 'paragraph'; readonly lines: readonly (readonly StreamingInline[])[]};

const HEADING_RE = /^(#{1,6})\s+(.*)$/;
const FENCE_RE = /^(`{3,}|~{3,})([^\s`~]*)\s*$/;
const HR_RE = /^(?:[-*_]\s*){3,}$/;
const UL_RE = /^[-*+]\s+(.*)$/;
const OL_RE = /^\d+\.\s+(.*)$/;
const BLOCKQUOTE_RE = /^>\s?(.*)$/;

function isSafeHttpUrl(raw: string): boolean {
  try {
    const parsed = new URL(raw);
    return parsed.protocol === 'http:' || parsed.protocol === 'https:';
  } catch {
    return false;
  }
}

/** Parse inline Markdown spans (code, bold, italic, safe http/https links).
 *  Unclosed streaming delimiters remain plain text until their closing token arrives. */
export function parseStreamingInlines(text: string): StreamingInline[] {
  const out: StreamingInline[] = [];
  let cursor = 0;

  const pushText = (chunk: string): void => {
    if (chunk === '') return;
    const prev = out.at(-1);
    if (prev?.kind === 'text') {
      out[out.length - 1] = {kind: 'text', text: prev.text + chunk};
    } else {
      out.push({kind: 'text', text: chunk});
    }
  };

  while (cursor < text.length) {
    const ch = text[cursor];

    // Inline code: `code`
    if (ch === '`') {
      const close = text.indexOf('`', cursor + 1);
      if (close > cursor + 1) {
        out.push({kind: 'code', text: text.slice(cursor + 1, close)});
        cursor = close + 1;
        continue;
      }
      pushText(ch);
      cursor += 1;
      continue;
    }

    // Bold: **text** or __text__
    if (
      (ch === '*' && text[cursor + 1] === '*')
      || (ch === '_' && text[cursor + 1] === '_')
    ) {
      const delim = ch === '*' ? '**' : '__';
      const close = text.indexOf(delim, cursor + 2);
      if (close > cursor + 2) {
        const inner = text.slice(cursor + 2, close);
        out.push({kind: 'strong', children: parseStreamingInlines(inner)});
        cursor = close + 2;
        continue;
      }
      pushText(delim);
      cursor += 2;
      continue;
    }

    // Italic: *text* or _text_ (avoiding snake_case mid-word underscores)
    if (ch === '*' || ch === '_') {
      const prevChar = cursor > 0 ? text[cursor - 1] : '';
      const nextChar = text[cursor + 1] ?? '';
      const wordBoundaryOk = ch === '*' || (!/\w/.test(prevChar) && nextChar !== ' ' && nextChar !== '');
      if (wordBoundaryOk && nextChar !== ' ' && nextChar !== '') {
        let close = text.indexOf(ch, cursor + 1);
        while (close > cursor + 1 && ch === '_' && /\w/.test(text[close + 1] ?? '')) {
          close = text.indexOf(ch, close + 1);
        }
        if (close > cursor + 1 && text[close - 1] !== ' ') {
          const inner = text.slice(cursor + 1, close);
          out.push({kind: 'em', children: parseStreamingInlines(inner)});
          cursor = close + 1;
          continue;
        }
      }
      pushText(ch);
      cursor += 1;
      continue;
    }

    // Safe link: [label](https://...)
    if (ch === '[') {
      const mid = text.indexOf('](', cursor + 1);
      if (mid > cursor + 1) {
        const close = text.indexOf(')', mid + 2);
        if (close > mid + 2) {
          const label = text.slice(cursor + 1, mid);
          const href = text.slice(mid + 2, close).trim();
          if (!label.includes('\n') && !href.includes(' ') && isSafeHttpUrl(href)) {
            out.push({kind: 'link', label, href});
            cursor = close + 1;
            continue;
          }
        }
      }
      pushText(ch);
      cursor += 1;
      continue;
    }

    // Scan to next special character for speed.
    let next = cursor + 1;
    while (
      next < text.length
      && text[next] !== '`'
      && text[next] !== '*'
      && text[next] !== '_'
      && text[next] !== '['
    ) {
      next += 1;
    }
    pushText(text.slice(cursor, next));
    cursor = next;
  }

  return out;
}

function isBlockStart(trimmed: string): boolean {
  return (
    trimmed === ''
    || FENCE_RE.test(trimmed)
    || HEADING_RE.test(trimmed)
    || HR_RE.test(trimmed)
    || BLOCKQUOTE_RE.test(trimmed)
    || UL_RE.test(trimmed)
    || OL_RE.test(trimmed)
  );
}

/** Parse streaming Markdown text into block AST nodes. Handles unclosed fenced code blocks gracefully. */
export function parseStreamingMarkdown(source: string): StreamingBlock[] {
  const normalized = source.replace(/\r\n/g, '\n');
  const lines = normalized.split('\n');
  const blocks: StreamingBlock[] = [];
  let i = 0;

  while (i < lines.length) {
    const raw = lines[i] ?? '';
    const trimmed = raw.trim();
    if (trimmed === '') {
      i += 1;
      continue;
    }

    const fence = FENCE_RE.exec(trimmed);
    if (fence) {
      const marker = fence[1] ?? '```';
      const markerChar = marker[0] ?? '`';
      const markerLen = marker.length;
      const lang = fence[2] ?? '';
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length) {
        const candidate = (lines[i] ?? '').trim();
        if (
          candidate.length >= markerLen
          && candidate.startsWith(markerChar.repeat(markerLen))
          && candidate.replaceAll(markerChar, '') === ''
        ) {
          i += 1;
          break;
        }
        codeLines.push(lines[i] ?? '');
        i += 1;
      }
      blocks.push({kind: 'code', lang, code: codeLines.join('\n')});
      continue;
    }

    const heading = HEADING_RE.exec(trimmed);
    if (heading) {
      const depth = Math.min((heading[1] ?? '#').length, 4) as 1 | 2 | 3 | 4;
      blocks.push({kind: 'heading', level: depth, inlines: parseStreamingInlines(heading[2] ?? '')});
      i += 1;
      continue;
    }

    if (HR_RE.test(trimmed)) {
      blocks.push({kind: 'hr'});
      i += 1;
      continue;
    }

    if (BLOCKQUOTE_RE.test(trimmed)) {
      const quoteLines: StreamingInline[][] = [];
      while (i < lines.length) {
        const match = BLOCKQUOTE_RE.exec((lines[i] ?? '').trim());
        if (!match) break;
        quoteLines.push(parseStreamingInlines(match[1] ?? ''));
        i += 1;
      }
      blocks.push({kind: 'blockquote', lines: quoteLines});
      continue;
    }

    if (UL_RE.test(trimmed)) {
      const items: StreamingInline[][] = [];
      while (i < lines.length) {
        const match = UL_RE.exec((lines[i] ?? '').trim());
        if (!match) break;
        items.push(parseStreamingInlines(match[1] ?? ''));
        i += 1;
      }
      blocks.push({kind: 'ul', items});
      continue;
    }

    if (OL_RE.test(trimmed)) {
      const items: StreamingInline[][] = [];
      while (i < lines.length) {
        const match = OL_RE.exec((lines[i] ?? '').trim());
        if (!match) break;
        items.push(parseStreamingInlines(match[1] ?? ''));
        i += 1;
      }
      blocks.push({kind: 'ol', items});
      continue;
    }

    const paraLines: StreamingInline[][] = [];
    while (i < lines.length) {
      const line = lines[i] ?? '';
      if (paraLines.length > 0 && isBlockStart(line.trim())) break;
      paraLines.push(parseStreamingInlines(line));
      i += 1;
    }
    blocks.push({kind: 'paragraph', lines: paraLines});
  }

  return blocks;
}
