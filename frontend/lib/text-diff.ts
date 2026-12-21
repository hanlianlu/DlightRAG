// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** Pure line diff and CSV preview helpers for read-only Agentspace inspection. */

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

/** Upper bound on lines per side so LCS stays instantaneous on the main thread. */
const MAX_DIFF_LINES = 1600;
const MAX_DP_CELLS = 1_600_000;

function splitLines(text: string): string[] {
  if (text === '') return [];
  const normalized = text.replace(/\r\n/g, '\n');
  const parts = normalized.split('\n');
  if (parts.at(-1) === '') parts.pop();
  return parts;
}

/** Compute a minimal line-by-line diff between `before` and `after`. */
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

  if (
    midLeft.length > MAX_DIFF_LINES
    || midRight.length > MAX_DIFF_LINES
    || midLeft.length * midRight.length > MAX_DP_CELLS
  ) {
    return {lines: [], added: midRight.length, removed: midLeft.length, tooLarge: true};
  }

  const m = midLeft.length;
  const n = midRight.length;
  const width = n + 1;
  const dp = new Int32Array((m + 1) * width);

  for (let i = m - 1; i >= 0; i -= 1) {
    const row = i * width;
    const nextRow = (i + 1) * width;
    for (let j = n - 1; j >= 0; j -= 1) {
      if (midLeft[i] === midRight[j]) {
        dp[row + j] = (dp[nextRow + j + 1] ?? 0) + 1;
      } else {
        const down = dp[nextRow + j] ?? 0;
        const across = dp[row + j + 1] ?? 0;
        dp[row + j] = Math.max(down, across);
      }
    }
  }

  const lines: DiffLine[] = [];
  for (let i = 0; i < prefix; i += 1) {
    lines.push({kind: 'context', oldLine: i + 1, newLine: i + 1, text: left[i] ?? ''});
  }

  let i = 0;
  let j = 0;
  let added = 0;
  let removed = 0;
  while (i < m && j < n) {
    const leftText = midLeft[i] ?? '';
    const rightText = midRight[j] ?? '';
    if (leftText === rightText) {
      lines.push({
        kind: 'context',
        oldLine: prefix + i + 1,
        newLine: prefix + j + 1,
        text: leftText,
      });
      i += 1;
      j += 1;
    } else if ((dp[(i + 1) * width + j] ?? 0) >= (dp[i * width + j + 1] ?? 0)) {
      lines.push({kind: 'del', oldLine: prefix + i + 1, newLine: null, text: leftText});
      removed += 1;
      i += 1;
    } else {
      lines.push({kind: 'add', oldLine: null, newLine: prefix + j + 1, text: rightText});
      added += 1;
      j += 1;
    }
  }
  while (i < m) {
    lines.push({kind: 'del', oldLine: prefix + i + 1, newLine: null, text: midLeft[i] ?? ''});
    removed += 1;
    i += 1;
  }
  while (j < n) {
    lines.push({kind: 'add', oldLine: null, newLine: prefix + j + 1, text: midRight[j] ?? ''});
    added += 1;
    j += 1;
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
  const keep = new Uint8Array(lines.length);
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    if (line !== undefined && line.kind !== 'context') {
      const start = Math.max(0, i - contextLines);
      const end = Math.min(lines.length - 1, i + contextLines);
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

/** Parse bounded CSV/TSV text into headers and rows without external packages. */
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
