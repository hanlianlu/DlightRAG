// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Pure, incremental Markdown parser for live streaming output and read-only Markdown previews.
 *
 *  Produces a typed AST that Lit renders directly without `innerHTML`, keeping
 *  the single untrusted HTML sink (`lib/safe-html.ts`) intact while letting
 *  headings, paragraphs, line breaks, lists, blockquotes, inline formatting,
 *  GFM tables, and fenced code blocks render smoothly while tokens arrive.
 *
 *  `StreamingMarkdownParser` caches completed leading blocks across prefix-extending
 *  updates so streaming a long answer does O(1) amortized work per frame instead of
 *  re-parsing from byte 0 on every token batch.
 */

export type StreamingInline =
  | {readonly kind: 'text'; readonly text: string}
  | {readonly kind: 'code'; readonly text: string}
  | {readonly kind: 'strong'; readonly children: readonly StreamingInline[]}
  | {readonly kind: 'em'; readonly children: readonly StreamingInline[]}
  | {readonly kind: 'link'; readonly label: string; readonly href: string};

export type TableAlignment = 'left' | 'center' | 'right' | null;

export type StreamingBlock =
  | {readonly kind: 'heading'; readonly level: 1 | 2 | 3 | 4; readonly inlines: readonly StreamingInline[]}
  | {readonly kind: 'code'; readonly lang: string; readonly code: string}
  | {readonly kind: 'blockquote'; readonly lines: readonly (readonly StreamingInline[])[]}
  | {readonly kind: 'ul'; readonly items: readonly (readonly StreamingInline[])[]}
  | {readonly kind: 'ol'; readonly items: readonly (readonly StreamingInline[])[]}
  | {
      readonly kind: 'table';
      readonly headers: readonly (readonly StreamingInline[])[];
      readonly alignments: readonly TableAlignment[];
      readonly rows: readonly (readonly (readonly StreamingInline[])[])[];
    }
  | {readonly kind: 'hr'}
  | {readonly kind: 'paragraph'; readonly lines: readonly (readonly StreamingInline[])[]};

const HEADING_RE = /^(#{1,6})\s+(.*)$/;
const FENCE_RE = /^(`{3,}|~{3,})([^\s`~]*)\s*$/;
const HR_RE = /^(?:[-*_]\s*){3,}$/;
const UL_RE = /^[-*+]\s+(.*)$/;
const OL_RE = /^\d+\.\s+(.*)$/;
const BLOCKQUOTE_RE = /^>\s?(.*)$/;
const TABLE_SEP_CELL_RE = /^(:?)-+(:?)$/;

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
          if (
            !label.includes('\n')
            && !label.includes('[')
            && !label.includes(']')
            && !href.includes(' ')
            && isSafeHttpUrl(href)
          ) {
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

/** Split one GFM table row into trimmed cells, preserving escaped `\|` pipes and pipes inside inline code. */
function splitTableRow(rawLine: string): string[] | null {
  const trimmed = rawLine.trim();
  if (!trimmed.includes('|')) return null;
  let body = trimmed;
  if (body.startsWith('|')) body = body.slice(1);
  if (body.endsWith('|') && !body.endsWith('\\|')) body = body.slice(0, -1);
  const cells: string[] = [];
  let current = '';
  let inCode = false;
  for (let i = 0; i < body.length; i += 1) {
    const ch = body[i];
    if (ch === '\\' && body[i + 1] === '|') {
      current += '|';
      i += 1;
      continue;
    }
    if (ch === '`') {
      inCode = !inCode;
      current += ch;
      continue;
    }
    if (ch === '|' && !inCode) {
      cells.push(current.trim());
      current = '';
      continue;
    }
    current += ch;
  }
  cells.push(current.trim());
  return cells.length > 0 ? cells : null;
}

/** Parse a GFM table alignment separator row (`| --- | :---: | ---: |`), or null if invalid. */
function parseTableAlignments(rawLine: string, expectedColumns: number): TableAlignment[] | null {
  const cells = splitTableRow(rawLine);
  if (cells === null || cells.length !== expectedColumns) return null;
  const alignments: TableAlignment[] = [];
  for (const cell of cells) {
    const match = TABLE_SEP_CELL_RE.exec(cell);
    if (!match) return null;
    const left = match[1] === ':';
    const right = match[2] === ':';
    if (left && right) alignments.push('center');
    else if (right) alignments.push('right');
    else if (left) alignments.push('left');
    else alignments.push(null);
  }
  return alignments;
}

function startsTableAt(lines: readonly string[], index: number): boolean {
  const headerLine = lines[index];
  const separatorLine = lines[index + 1];
  if (headerLine === undefined || separatorLine === undefined) return false;
  const headerCells = splitTableRow(headerLine);
  if (headerCells === null) return false;
  return parseTableAlignments(separatorLine, headerCells.length) !== null;
}

function isSimpleBlockStart(trimmed: string): boolean {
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

interface ParsedBlockWithOffset {
  readonly block: StreamingBlock;
  readonly startOffset: number;
}

/** Split normalized text into lines while tracking each line's exact character offset. */
function splitLinesWithOffsets(normalized: string): {lines: string[]; offsets: number[]} {
  const lines = normalized.split('\n');
  const offsets: number[] = new Array(lines.length);
  let pos = 0;
  for (let i = 0; i < lines.length; i += 1) {
    offsets[i] = pos;
    pos += (lines[i]?.length ?? 0) + 1;
  }
  return {lines, offsets};
}

function parseBlocksWithOffsets(normalized: string): ParsedBlockWithOffset[] {
  const {lines, offsets} = splitLinesWithOffsets(normalized);
  const blocks: ParsedBlockWithOffset[] = [];
  let i = 0;

  while (i < lines.length) {
    const raw = lines[i] ?? '';
    const trimmed = raw.trim();
    if (trimmed === '') {
      i += 1;
      continue;
    }

    const startOffset = offsets[i] ?? 0;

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
      blocks.push({startOffset, block: {kind: 'code', lang, code: codeLines.join('\n')}});
      continue;
    }

    const heading = HEADING_RE.exec(trimmed);
    if (heading) {
      const depth = Math.min((heading[1] ?? '#').length, 4) as 1 | 2 | 3 | 4;
      blocks.push({
        startOffset,
        block: {kind: 'heading', level: depth, inlines: parseStreamingInlines(heading[2] ?? '')},
      });
      i += 1;
      continue;
    }

    if (HR_RE.test(trimmed)) {
      blocks.push({startOffset, block: {kind: 'hr'}});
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
      blocks.push({startOffset, block: {kind: 'blockquote', lines: quoteLines}});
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
      blocks.push({startOffset, block: {kind: 'ul', items}});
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
      blocks.push({startOffset, block: {kind: 'ol', items}});
      continue;
    }

    if (startsTableAt(lines, i)) {
      const headerCells = splitTableRow(raw) ?? [];
      const alignments = parseTableAlignments(lines[i + 1] ?? '', headerCells.length) ?? [];
      const headers = headerCells.map((cell) => parseStreamingInlines(cell));
      const rows: StreamingInline[][][] = [];
      i += 2;
      while (i < lines.length) {
        const rowLine = lines[i] ?? '';
        const rowTrimmed = rowLine.trim();
        if (rowTrimmed === '' || isSimpleBlockStart(rowTrimmed) || !rowTrimmed.includes('|')) break;
        const rawCells = splitTableRow(rowLine);
        if (rawCells === null) break;
        const row: StreamingInline[][] = [];
        for (let col = 0; col < headers.length; col += 1) {
          row.push(parseStreamingInlines(rawCells[col] ?? ''));
        }
        rows.push(row);
        i += 1;
      }
      blocks.push({startOffset, block: {kind: 'table', headers, alignments, rows}});
      continue;
    }

    const paraLines: StreamingInline[][] = [];
    while (i < lines.length) {
      const line = lines[i] ?? '';
      if (paraLines.length > 0 && (isSimpleBlockStart(line.trim()) || startsTableAt(lines, i))) break;
      paraLines.push(parseStreamingInlines(line));
      i += 1;
    }
    blocks.push({startOffset, block: {kind: 'paragraph', lines: paraLines}});
  }

  return blocks;
}

/** Stateful incremental Markdown parser that caches completed leading blocks across
 *  prefix-extending streaming updates, giving O(1) amortized work per frame. */
export class StreamingMarkdownParser {
  #lastSource = '';
  #normalized = '';
  #committedOffset = 0;
  #committedBlocks: StreamingBlock[] = [];
  #blocks: readonly StreamingBlock[] = [];

  /** Number of leading blocks currently cached as immutable (useful for diagnostics & tests). */
  get committedCount(): number {
    return this.#committedBlocks.length;
  }

  /** Reset cached state (e.g. on a `reset` SSE event or non-prefix edit). */
  reset(): void {
    this.#lastSource = '';
    this.#normalized = '';
    this.#committedOffset = 0;
    this.#committedBlocks = [];
    this.#blocks = [];
  }

  /** Parse `source`, reusing already-committed leading blocks when `source` extends the previous input. */
  parse(source: string): readonly StreamingBlock[] {
    if (source === this.#lastSource) return this.#blocks;

    const extendsPrefix =
      this.#lastSource.length > 0
      && source.length > this.#lastSource.length
      && source.startsWith(this.#lastSource);

    if (extendsPrefix) {
      const appended = source.slice(this.#lastSource.length);
      // Handle a CRLF split right across a streaming chunk boundary (`\r` at end of prev + `\n` at start of next).
      if (this.#normalized.endsWith('\r') && appended.startsWith('\n')) {
        this.#normalized = `${this.#normalized.slice(0, -1)}\n${appended.slice(1).replace(/\r\n/g, '\n')}`;
      } else {
        this.#normalized += appended.replace(/\r\n/g, '\n');
      }
    } else {
      this.#committedOffset = 0;
      this.#committedBlocks = [];
      this.#normalized = source.replace(/\r\n/g, '\n');
    }

    this.#lastSource = source;
    const tail = this.#normalized.slice(this.#committedOffset);
    const parsedTail = parseBlocksWithOffsets(tail);

    // Every block strictly before the last tail block is guaranteed immutable once the last
    // tail block's opening line is terminated by `\n` (so future appended characters can never
    // reclassify that opening line or merge it backward into the preceding block).
    if (parsedTail.length >= 2) {
      const last = parsedTail[parsedTail.length - 1];
      if (last !== undefined && tail.indexOf('\n', last.startOffset) !== -1) {
        for (let k = 0; k < parsedTail.length - 1; k += 1) {
          const entry = parsedTail[k];
          if (entry !== undefined) this.#committedBlocks.push(entry.block);
        }
        this.#committedOffset += last.startOffset;
        this.#blocks = [...this.#committedBlocks, last.block];
        return this.#blocks;
      }
    }

    this.#blocks = [
      ...this.#committedBlocks,
      ...parsedTail.map((entry) => entry.block),
    ];
    return this.#blocks;
  }
}

/** Parse Markdown text into block AST nodes. Handles unclosed fenced code blocks and GFM tables cleanly. */
export function parseStreamingMarkdown(source: string): StreamingBlock[] {
  const normalized = source.replace(/\r\n/g, '\n');
  return parseBlocksWithOffsets(normalized).map((entry) => entry.block);
}
