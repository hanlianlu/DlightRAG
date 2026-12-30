// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Pure, incremental Markdown parser for live streaming output and read-only Markdown previews.
 *
 *  Backed by `marked`'s CommonMark/GFM `Lexer` to produce a typed AST that Lit renders directly
 *  without `innerHTML`, keeping the single untrusted HTML sink (`lib/safe-html.ts`) intact while
 *  supporting full GFM syntax (headings, line breaks, nested lists, task lists, blockquotes,
 *  strikethrough, escaping, GFM tables, and fenced code blocks) smoothly while tokens arrive.
 *
 *  `StreamingMarkdownParser` caches completed leading blocks across blank-line boundaries on
 *  prefix-extending updates so streaming a long answer does O(1) amortized work per frame.
 */

import {Lexer, type Links, type MarkedOptions, type Token, type Tokens} from 'marked';

export type StreamingInline =
  | {readonly kind: 'text'; readonly text: string}
  | {readonly kind: 'code'; readonly text: string}
  | {readonly kind: 'strong'; readonly children: readonly StreamingInline[]}
  | {readonly kind: 'em'; readonly children: readonly StreamingInline[]}
  | {readonly kind: 'del'; readonly children: readonly StreamingInline[]}
  | {readonly kind: 'br'}
  | {readonly kind: 'link'; readonly label: string; readonly href: string};

export type TableAlignment = 'left' | 'center' | 'right' | null;

export interface StreamingListItem {
  readonly inlines: readonly StreamingInline[];
  readonly blocks?: readonly StreamingBlock[];
}

export type StreamingBlock =
  | {readonly kind: 'heading'; readonly level: 1 | 2 | 3 | 4; readonly inlines: readonly StreamingInline[]}
  | {readonly kind: 'code'; readonly lang: string; readonly code: string}
  | {readonly kind: 'blockquote'; readonly blocks: readonly StreamingBlock[]}
  | {readonly kind: 'ul'; readonly items: readonly StreamingListItem[]}
  | {readonly kind: 'ol'; readonly start?: number; readonly items: readonly StreamingListItem[]}
  | {
      readonly kind: 'table';
      readonly headers: readonly (readonly StreamingInline[])[];
      readonly alignments: readonly TableAlignment[];
      readonly rows: readonly (readonly (readonly StreamingInline[])[])[];
    }
  | {readonly kind: 'hr'}
  | {readonly kind: 'paragraph'; readonly lines: readonly (readonly StreamingInline[])[]};

const EXPLICIT_HTTP_SCHEME_RE = /^https?:\/\//i;
const NUMERIC_CHAR_REF_RE = /&#(?:x([0-9a-fA-F]{1,6})|([0-9]{1,7}));/g;

/** Fresh options per lex call: `marked` mutates the options object to attach a stateful `Tokenizer`. */
function lexerOptions(): MarkedOptions {
  return {gfm: true, breaks: true};
}

function createLinksMap(): Links {
  return Object.create(null) as Links;
}

/** Validate and normalize an explicit `http://` or `https://` URL, rejecting scheme-relative forms
 *  such as `https:/api/reset` or `https:../admin` that browsers resolve against the current origin. */
function safeHttpHref(raw: string): string | null {
  const trimmed = raw.trim();
  if (!EXPLICIT_HTTP_SCHEME_RE.test(trimmed)) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null;
    return parsed.href;
  } catch {
    return null;
  }
}

/** Decode numeric HTML character references directly from raw Markdown text without HTML-escaping
 *  unrelated `&` characters (Lit renders text nodes natively, never via `innerHTML`). */
function decodeNumericCharRefs(raw: string): string {
  if (!raw.includes('&#')) return raw;
  return raw.replace(NUMERIC_CHAR_REF_RE, (full, hex: string | undefined, dec: string | undefined) => {
    const codePoint = hex !== undefined ? Number.parseInt(hex, 16) : Number.parseInt(dec ?? '', 10);
    if (!Number.isFinite(codePoint) || codePoint > 0x10ffff) return full;
    if (codePoint === 0 || (codePoint >= 0xd800 && codePoint <= 0xdfff)) return '\uFFFD';
    return String.fromCodePoint(codePoint);
  });
}

function pushText(out: StreamingInline[], chunk: string): void {
  if (chunk === '') return;
  const prev = out.at(-1);
  if (prev?.kind === 'text') {
    out[out.length - 1] = {kind: 'text', text: prev.text + chunk};
  } else {
    out.push({kind: 'text', text: chunk});
  }
}

function inlinePlainText(tokens: readonly Token[] | undefined, fallback: string): string {
  if (!tokens || tokens.length === 0) return decodeNumericCharRefs(fallback);
  let result = '';
  for (const token of tokens) {
    switch (token.type) {
      case 'text': {
        const t = token as Tokens.Text;
        result += t.tokens && t.tokens.length > 0
          ? inlinePlainText(t.tokens, t.text)
          : decodeNumericCharRefs(t.raw);
        break;
      }
      case 'escape':
      case 'codespan':
        result += (token as Tokens.Escape | Tokens.Codespan).text;
        break;
      case 'strong':
      case 'em':
      case 'del':
      case 'link': {
        const container = token as Tokens.Strong | Tokens.Em | Tokens.Del | Tokens.Link;
        result += inlinePlainText(container.tokens, container.text);
        break;
      }
      case 'br':
        result += ' ';
        break;
      default:
        result += token.raw;
        break;
    }
  }
  return result;
}

function appendInlines(tokens: readonly Token[] | undefined, out: StreamingInline[]): void {
  if (!tokens) return;
  for (const token of tokens) {
    switch (token.type) {
      case 'text': {
        const t = token as Tokens.Text;
        if (t.tokens && t.tokens.length > 0) appendInlines(t.tokens, out);
        else pushText(out, decodeNumericCharRefs(t.raw));
        break;
      }
      case 'checkbox': {
        const box = token as Tokens.Checkbox;
        pushText(out, box.checked ? '[x] ' : '[ ] ');
        break;
      }
      case 'escape':
        pushText(out, (token as Tokens.Escape).text);
        break;
      case 'codespan':
        out.push({kind: 'code', text: (token as Tokens.Codespan).text});
        break;
      case 'strong': {
        const s = token as Tokens.Strong;
        const children: StreamingInline[] = [];
        appendInlines(s.tokens, children);
        out.push({kind: 'strong', children});
        break;
      }
      case 'em': {
        const e = token as Tokens.Em;
        const children: StreamingInline[] = [];
        appendInlines(e.tokens, children);
        out.push({kind: 'em', children});
        break;
      }
      case 'del': {
        const d = token as Tokens.Del;
        const children: StreamingInline[] = [];
        appendInlines(d.tokens, children);
        out.push({kind: 'del', children});
        break;
      }
      case 'link': {
        const link = token as Tokens.Link;
        const href = safeHttpHref(link.href);
        if (href !== null) {
          out.push({
            kind: 'link',
            label: inlinePlainText(link.tokens, link.text),
            href,
          });
        } else {
          pushText(out, link.raw);
        }
        break;
      }
      case 'br':
        out.push({kind: 'br'});
        break;
      default:
        // Raw HTML, external images, and unknown inline syntax stay literal text (zero innerHTML,
        // zero arbitrary external image fetches).
        pushText(out, token.raw);
        break;
    }
  }
}

function convertInlineList(tokens: readonly Token[] | undefined, fallback = ''): StreamingInline[] {
  const out: StreamingInline[] = [];
  if (tokens && tokens.length > 0) {
    appendInlines(tokens, out);
  } else if (fallback !== '') {
    pushText(out, decodeNumericCharRefs(fallback));
  }
  return out;
}

/** Split inline tokens on explicit `br` tokens so preserved paragraph breaks render cleanly as `<br>`. */
function splitInlineLines(tokens: readonly Token[] | undefined, fallback = ''): StreamingInline[][] {
  if (!tokens || tokens.length === 0) {
    return fallback === '' ? [[]] : [[{kind: 'text', text: decodeNumericCharRefs(fallback)}]];
  }
  const lines: StreamingInline[][] = [[]];
  for (const token of tokens) {
    if (token.type === 'br') {
      lines.push([]);
      continue;
    }
    const current = lines[lines.length - 1];
    if (current !== undefined) appendInlines([token], current);
  }
  return lines;
}

function convertListItem(item: Tokens.ListItem): StreamingListItem {
  const inlines: StreamingInline[] = [];
  const nested: StreamingBlock[] = [];

  let leadConsumed = false;
  for (const child of item.tokens) {
    if (child.type === 'space' || child.type === 'def') continue;
    if (child.type === 'checkbox') {
      const box = child as Tokens.Checkbox;
      pushText(inlines, box.checked ? '[x] ' : '[ ] ');
      continue;
    }
    if (!leadConsumed && (child.type === 'text' || child.type === 'paragraph')) {
      const lead = child as Tokens.Text | Tokens.Paragraph;
      if (lead.tokens && lead.tokens.length > 0) {
        appendInlines(lead.tokens, inlines);
      } else {
        pushText(inlines, decodeNumericCharRefs(lead.text));
      }
      leadConsumed = true;
      continue;
    }
    const block = convertBlockToken(child);
    if (block !== null) nested.push(block);
  }

  if (item.tokens.length === 0 && item.text !== '') {
    pushText(inlines, decodeNumericCharRefs(item.text));
  }
  return nested.length > 0 ? {inlines, blocks: nested} : {inlines};
}

function convertBlockToken(token: Token): StreamingBlock | null {
  switch (token.type) {
    case 'space':
    case 'def':
    case 'checkbox':
      return null;
    case 'heading': {
      const h = token as Tokens.Heading;
      const level = Math.min(Math.max(h.depth, 1), 4) as 1 | 2 | 3 | 4;
      return {kind: 'heading', level, inlines: convertInlineList(h.tokens, h.text)};
    }
    case 'code': {
      const c = token as Tokens.Code;
      return {kind: 'code', lang: (c.lang ?? '').trim(), code: c.text};
    }
    case 'hr':
      return {kind: 'hr'};
    case 'blockquote': {
      const q = token as Tokens.Blockquote;
      const blocks = convertBlockTokens(q.tokens);
      if (blocks.length === 0) {
        return q.tokens.length === 0 && q.text !== ''
          ? {kind: 'blockquote', blocks: [{kind: 'paragraph', lines: [[{kind: 'text', text: decodeNumericCharRefs(q.text)}]]}]}
          : null;
      }
      return {kind: 'blockquote', blocks};
    }
    case 'list': {
      const list = token as Tokens.List;
      const items = list.items.map(convertListItem);
      if (list.ordered) {
        const start = typeof list.start === 'number' && list.start !== 1 ? list.start : undefined;
        return start !== undefined
          ? {kind: 'ol', start, items}
          : {kind: 'ol', items};
      }
      return {kind: 'ul', items};
    }
    case 'table': {
      const table = token as Tokens.Table;
      return {
        kind: 'table',
        headers: table.header.map((cell) => convertInlineList(cell.tokens, cell.text)),
        alignments: table.align,
        rows: table.rows.map((row) =>
          row.map((cell) => convertInlineList(cell.tokens, cell.text)),
        ),
      };
    }
    case 'paragraph': {
      const p = token as Tokens.Paragraph;
      return {kind: 'paragraph', lines: splitInlineLines(p.tokens, p.text)};
    }
    case 'text': {
      const t = token as Tokens.Text;
      return {kind: 'paragraph', lines: splitInlineLines(t.tokens, t.text)};
    }
    case 'html': {
      const raw = token.raw.replace(/\n+$/, '');
      if (raw === '') return null;
      const lines = raw.split('\n').map((line): StreamingInline[] => [{kind: 'text', text: line}]);
      return {kind: 'paragraph', lines};
    }
    default: {
      const raw = token.raw.trim();
      if (raw === '') return null;
      return {kind: 'paragraph', lines: [[{kind: 'text', text: raw}]]};
    }
  }
}

function convertBlockTokens(tokens: readonly Token[]): StreamingBlock[] {
  const blocks: StreamingBlock[] = [];
  for (const token of tokens) {
    const block = convertBlockToken(token);
    if (block !== null) blocks.push(block);
  }
  return blocks;
}

/** Collect reference-link definitions strictly within a committed token slice (including inside
 *  blockquotes and list items) without absorbing links from the uncommitted tail token. */
function collectDefs(tokens: readonly Token[], target: Links): void {
  for (const token of tokens) {
    if (token.type === 'def') {
      const def = token as Tokens.Def;
      if (!Object.hasOwn(target, def.tag)) {
        target[def.tag] = {href: def.href, title: def.title};
      }
      continue;
    }
    if (token.type === 'blockquote') {
      collectDefs((token as Tokens.Blockquote).tokens, target);
    } else if (token.type === 'list') {
      for (const item of (token as Tokens.List).items) {
        collectDefs(item.tokens, target);
      }
    }
  }
}

function hasNewLinks(found: Links, committed: Links): boolean {
  for (const key of Object.keys(found)) {
    if (!Object.hasOwn(committed, key)) return true;
  }
  return false;
}

function lexTail(source: string, inheritedLinks: Links): {tokens: Token[]; links: Links} {
  const lexer = new Lexer(lexerOptions());
  Object.assign(lexer.tokens.links, inheritedLinks);
  const tokens = lexer.lex(source);
  return {tokens, links: tokens.links};
}

/** Parse inline Markdown spans (code, bold, italic, strikethrough, escapes, safe http/https links).
 *  Unclosed streaming delimiters remain plain text until their closing token arrives. */
export function parseStreamingInlines(text: string): StreamingInline[] {
  if (text === '') return [];
  const tokens = Lexer.lexInline(text, lexerOptions());
  return convertInlineList(tokens, text);
}

/** Stateful incremental Markdown parser that caches completed leading blocks across blank-line
 *  boundaries on prefix-extending updates, giving O(1) amortized work per frame. */
export class StreamingMarkdownParser {
  #lastSource = '';
  #normalized = '';
  #committedOffset = 0;
  #committedBlocks: StreamingBlock[] = [];
  #committedLinks: Links = createLinksMap();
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
    this.#committedLinks = createLinksMap();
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
      this.#committedLinks = createLinksMap();
      this.#normalized = source.replace(/\r\n/g, '\n');
    }

    this.#lastSource = source;
    let tail = this.#normalized.slice(this.#committedOffset);
    let {tokens, links} = lexTail(tail, this.#committedLinks);

    // Any newly discovered link definition (top-level or nested inside a blockquote/list) can
    // retroactively resolve earlier reference links in the committed prefix, so re-lex once from 0.
    if (this.#committedOffset > 0 && hasNewLinks(links, this.#committedLinks)) {
      this.#committedOffset = 0;
      this.#committedBlocks = [];
      this.#committedLinks = createLinksMap();
      tail = this.#normalized;
      ({tokens, links} = lexTail(tail, this.#committedLinks));
    }

    // Commit strictly up to the last `space` (blank-line) boundary strictly before the final
    // non-space token, once that final token's opening line has ended with `\n`. Committing only
    // at blank-line boundaries keeps `lexer.state.lastToken` equivalent to a fresh lex and ensures
    // speculative multi-line tables or setext headings cannot split an already-committed paragraph.
    let lastContentIndex = -1;
    for (let i = tokens.length - 1; i >= 0; i -= 1) {
      if (tokens[i]?.type !== 'space') {
        lastContentIndex = i;
        break;
      }
    }

    const lastToken = lastContentIndex >= 0 ? tokens[lastContentIndex] : undefined;
    let commitEnd = -1;
    if (lastContentIndex >= 2 && lastToken !== undefined && lastToken.raw.includes('\n')) {
      for (let i = lastContentIndex - 1; i >= 1; i -= 1) {
        if (tokens[i]?.type === 'space') {
          commitEnd = i + 1;
          break;
        }
      }
    }

    if (commitEnd > 0) {
      const committedSlice = tokens.slice(0, commitEnd);
      let advance = 0;
      for (const token of committedSlice) {
        advance += token.raw.length;
        const block = convertBlockToken(token);
        if (block !== null) this.#committedBlocks.push(block);
      }
      // Record only definitions inside the committed slice, never from the uncommitted tail token.
      collectDefs(committedSlice, this.#committedLinks);
      this.#committedOffset += advance;
      const tailBlocks = convertBlockTokens(tokens.slice(commitEnd));
      this.#blocks = [...this.#committedBlocks, ...tailBlocks];
      return this.#blocks;
    }

    this.#blocks = [...this.#committedBlocks, ...convertBlockTokens(tokens)];
    return this.#blocks;
  }
}

/** Parse Markdown text into block AST nodes using `marked`'s CommonMark/GFM lexer. */
export function parseStreamingMarkdown(source: string): StreamingBlock[] {
  const normalized = source.replace(/\r\n/g, '\n');
  if (normalized === '') return [];
  return convertBlockTokens(Lexer.lex(normalized, lexerOptions()));
}
