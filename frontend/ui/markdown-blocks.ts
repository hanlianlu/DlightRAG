// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Safe Lit template renderer for `StreamingBlock[]` ASTs (no `innerHTML`).
 *
 *  Shared by live chat answer streaming (`ui/chat-message-list.ts`) and read-only
 *  Agentspace Markdown previews (`ui/inspector-agentspace.ts`).
 */

import {html, nothing, type TemplateResult} from 'lit';
import type {
  StreamingBlock,
  StreamingInline,
  TableAlignment,
} from '../lib/streaming-markdown.ts';

export interface MarkdownBlockClasses {
  readonly h1?: string;
  readonly h2?: string;
  readonly h3?: string;
  readonly h4?: string;
  readonly paragraph?: string;
  readonly blockquote?: string;
  readonly ul?: string;
  readonly ol?: string;
  readonly codeBlock?: string;
  readonly inlineCode?: string;
  readonly tableWrap?: string;
  readonly table?: string;
  readonly hr?: string;
}

const DEFAULT_CLASSES: MarkdownBlockClasses = {
  tableWrap: 'dl-scroll-x',
};

function renderInlines(
  inlines: readonly StreamingInline[],
  classes: MarkdownBlockClasses,
): (string | TemplateResult)[] {
  return inlines.map((token) => {
    switch (token.kind) {
      case 'text':
        return token.text;
      case 'code':
        return html`<code class=${classes.inlineCode ?? nothing}>${token.text}</code>`;
      case 'strong':
        return html`<strong>${renderInlines(token.children, classes)}</strong>`;
      case 'em':
        return html`<em>${renderInlines(token.children, classes)}</em>`;
      case 'del':
        return html`<del>${renderInlines(token.children, classes)}</del>`;
      case 'br':
        return html`<br>`;
      case 'link':
        return html`<a href=${token.href} target="_blank" rel="noopener noreferrer">${token.label}</a>`;
      default:
        return '';
    }
  });
}

function renderLines(
  lines: readonly (readonly StreamingInline[])[],
  classes: MarkdownBlockClasses,
): (string | TemplateResult)[] {
  const out: (string | TemplateResult)[] = [];
  for (let index = 0; index < lines.length; index += 1) {
    if (index > 0) out.push(html`<br>`);
    out.push(...renderInlines(lines[index] ?? [], classes));
  }
  return out;
}

function cellAlignStyle(alignment: TableAlignment | undefined): string | typeof nothing {
  if (alignment === 'center') return 'text-align:center';
  if (alignment === 'right') return 'text-align:right';
  if (alignment === 'left') return 'text-align:left';
  return nothing;
}

export function renderMarkdownBlocks(
  blocks: readonly StreamingBlock[],
  classes: MarkdownBlockClasses = DEFAULT_CLASSES,
): TemplateResult[] {
  return blocks.map((block) => {
    switch (block.kind) {
      case 'heading': {
        const content = renderInlines(block.inlines, classes);
        if (block.level === 1) return html`<h1 class=${classes.h1 ?? nothing}>${content}</h1>`;
        if (block.level === 2) return html`<h2 class=${classes.h2 ?? nothing}>${content}</h2>`;
        if (block.level === 3) return html`<h3 class=${classes.h3 ?? nothing}>${content}</h3>`;
        return html`<h4 class=${classes.h4 ?? nothing}>${content}</h4>`;
      }
      case 'code':
        return html`<pre class=${classes.codeBlock ?? nothing}><code>${block.code}</code></pre>`;
      case 'blockquote':
        return html`<blockquote class=${classes.blockquote ?? nothing}>${renderMarkdownBlocks(block.blocks, classes)}</blockquote>`;
      case 'ul':
        return html`<ul class=${classes.ul ?? nothing} role="list">${block.items.map((item) => html`<li>${renderInlines(item.inlines, classes)}${item.blocks ? renderMarkdownBlocks(item.blocks, classes) : nothing}</li>`)}</ul>`;
      case 'ol':
        return html`<ol class=${classes.ol ?? nothing} start=${block.start ?? nothing} role="list">${block.items.map((item) => html`<li>${renderInlines(item.inlines, classes)}${item.blocks ? renderMarkdownBlocks(item.blocks, classes) : nothing}</li>`)}</ol>`;
      case 'table':
        return html`
          <div class=${classes.tableWrap ?? 'dl-scroll-x'} tabindex="0">
            <table class=${classes.table ?? nothing}>
              <thead>
                <tr>
                  ${block.headers.map((cell, col) => html`<th style=${cellAlignStyle(block.alignments[col])}>${renderInlines(cell, classes)}</th>`)}
                </tr>
              </thead>
              ${block.rows.length === 0 ? nothing : html`
                <tbody>
                  ${block.rows.map((row) => html`
                    <tr>
                      ${row.map((cell, col) => html`<td style=${cellAlignStyle(block.alignments[col])}>${renderInlines(cell, classes)}</td>`)}
                    </tr>
                  `)}
                </tbody>
              `}
            </table>
          </div>
        `;
      case 'hr':
        return html`<hr class=${classes.hr ?? nothing}>`;
      case 'paragraph':
        return html`<p class=${classes.paragraph ?? nothing}>${renderLines(block.lines, classes)}</p>`;
      default:
        return html``;
    }
  });
}
