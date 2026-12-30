// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** Pure line diff (Myers algorithm via `diff`) and CSV preview helpers for read-only Agentspace inspection. */

import {diffArrays} from 'diff';

export type DiffLineKind = 'context' | 'add' | 'del';

export interface DiffLine {
  readonly kind: DiffLineKind;
  readonly oldLine: number | null;
  readonly newLine: number | null;
  readonly text: string;
}

export type DiffBlock =
  | {readonly kind: 'line'; readonly line: DiffLine}
  | {readonly kind: 'skip'; readonly count: number};

export interface LineDiffResult {
  readonly lines: readonly DiffLine[];
  readonly added: number;
  readonly removed: number;
  readonly tooLarge: boolean;
}

/** Bounds keeping inline diffs responsive on the main thread even for adversarial reordered files. */
const MAX_DIFF_EDIT_LENGTH = 4_000;
const MAX_DIFF_TIMEOUT_MS = 60;
const MAX_PURE_DIFF_LINES = 20_000;

function splitLines(text: string): string[] {
  if (text === '') return [];
  const normalized = text.replace(/\r\n?/g, '\n');
  const parts = normalized.split('\n');
  if (parts.at(-1) === '') parts.pop();
  return parts;
}

/** Compute a minimal line-by-line diff between `before` and `after` using Myers' O((M+N)D) algorithm. */
export function diffTextLines(before: string, after: string): LineDiffResult {
  const left = splitLines(before);
  const right = splitLines(after);

  let prefix = 0;
  const maxPrefix = Math.min(left.length, right.length);
  while (prefix < maxPrefix && left[prefix] === right[prefix]) prefix += 1;

  let suffix = 0;
  const maxSuffix = Math.min(left.length - prefix, right.length - prefix);
  while (
    suffix < maxSuffix
    && left[left.length - 1 - suffix] === right[right.length - 1 - suffix]
  ) {
    suffix += 1;
  }

  const midLeft = left.slice(prefix, left.length - suffix);
  const midRight = right.slice(prefix, right.length - suffix);

  // Fast O(N) path for pure insertions or pure deletions (no Myers search needed).
  if (midLeft.length === 0 || midRight.length === 0) {
    const delta = midLeft.length + midRight.length;
    if (delta > MAX_PURE_DIFF_LINES) {
      return {lines: [], added: midRight.length, removed: midLeft.length, tooLarge: true};
    }
    const lines: DiffLine[] = [];
    for (let i = 0; i < prefix; i += 1) {
      lines.push({kind: 'context', oldLine: i + 1, newLine: i + 1, text: left[i] ?? ''});
    }
    for (let i = 0; i < midLeft.length; i += 1) {
      lines.push({kind: 'del', oldLine: prefix + i + 1, newLine: null, text: midLeft[i] ?? ''});
    }
    for (let j = 0; j < midRight.length; j += 1) {
      lines.push({kind: 'add', oldLine: null, newLine: prefix + j + 1, text: midRight[j] ?? ''});
    }
    for (let k = 0; k < suffix; k += 1) {
      const oldIdx = left.length - suffix + k;
      const newIdx = right.length - suffix + k;
      lines.push({kind: 'context', oldLine: oldIdx + 1, newLine: newIdx + 1, text: left[oldIdx] ?? ''});
    }
    return {lines, added: midRight.length, removed: midLeft.length, tooLarge: false};
  }

  const changes = diffArrays(midLeft, midRight, {
    maxEditLength: MAX_DIFF_EDIT_LENGTH,
    timeout: MAX_DIFF_TIMEOUT_MS,
  });

  if (changes === undefined) {
    return {lines: [], added: midRight.length, removed: midLeft.length, tooLarge: true};
  }

  const lines: DiffLine[] = [];
  for (let i = 0; i < prefix; i += 1) {
    lines.push({kind: 'context', oldLine: i + 1, newLine: i + 1, text: left[i] ?? ''});
  }

  let oldLine = prefix + 1;
  let newLine = prefix + 1;
  let added = 0;
  let removed = 0;

  for (const part of changes) {
    for (const text of part.value) {
      if (part.removed) {
        lines.push({kind: 'del', oldLine, newLine: null, text});
        oldLine += 1;
        removed += 1;
      } else if (part.added) {
        lines.push({kind: 'add', oldLine: null, newLine, text});
        newLine += 1;
        added += 1;
      } else {
        lines.push({kind: 'context', oldLine, newLine, text});
        oldLine += 1;
        newLine += 1;
      }
    }
  }

  for (let k = 0; k < suffix; k += 1) {
    const oldIdx = left.length - suffix + k;
    const newIdx = right.length - suffix + k;
    lines.push({
      kind: 'context',
      oldLine: oldIdx + 1,
      newLine: newIdx + 1,
      text: left[oldIdx] ?? '',
    });
  }

  return {lines, added, removed, tooLarge: false};
}

/** Collapse long stretches of unchanged context lines around edits into skip markers. */
export function collapseDiffHunks(
  lines: readonly DiffLine[],
  contextLines = 3,
): readonly DiffBlock[] {
  const radius = Math.max(0, contextLines);
  const keep = new Uint8Array(lines.length);
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    if (line !== undefined && line.kind !== 'context') {
      const start = Math.max(0, i - radius);
      const end = Math.min(lines.length - 1, i + radius);
      for (let k = start; k <= end; k += 1) keep[k] = 1;
    }
  }

  const blocks: DiffBlock[] = [];
  let skipped = 0;
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    if (keep[i] === 1 && line !== undefined) {
      if (skipped > 0) {
        blocks.push({kind: 'skip', count: skipped});
        skipped = 0;
      }
      blocks.push({kind: 'line', line});
    } else {
      skipped += 1;
    }
  }
  if (skipped > 0) blocks.push({kind: 'skip', count: skipped});
  return blocks;
}

export interface CsvPreview {
  readonly headers: readonly string[];
  readonly rows: readonly (readonly string[])[];
  readonly truncated: boolean;
}

/** Parse bounded CSV/TSV text into headers and rows. */
export function parseCsvPreview(
  text: string,
  options: {delimiter?: ',' | '\t'; maxRows?: number} = {},
): CsvPreview {
  const delimiter = options.delimiter ?? ',';
  const maxRows = options.maxRows ?? 120;
  const records: string[][] = [];
  let row: string[] = [];
  let field = '';
  let inQuotes = false;
  let truncated = false;

  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i] ?? '';
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
      continue;
    }
    if (ch === '"') {
      inQuotes = true;
    } else if (ch === delimiter) {
      row.push(field);
      field = '';
    } else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i += 1;
      row.push(field);
      field = '';
      if (row.some((cell) => cell !== '')) {
        records.push(row);
        if (records.length > maxRows) {
          truncated = true;
          row = [];
          break;
        }
      }
      row = [];
    } else {
      field += ch;
    }
  }
  if (!truncated && (field !== '' || row.length > 0)) {
    row.push(field);
    if (row.some((cell) => cell !== '')) records.push(row);
  }

  const headers = records[0] ?? [];
  const rows = records.slice(1, maxRows + 1);
  return {headers, rows, truncated};
}
