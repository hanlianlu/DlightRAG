// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Pure trajectory projection: Turn grouping, Waterfall timing, semantic command summaries,
 *  thinking previews, and structured argument extraction for Agent Traces.
 *
 * Kept pure (no DOM, no stores, no product copy) so both the side-panel timeline and the
 * wide Trajectory Inspector share one tested model. */

import type {ActivityMessage, AgentChildStatus} from '../api/conversations.ts';
import {type ActivityStep, type ActivityStepMeta, activityTurnIndex} from './activity.ts';

export interface TrajectoryEntry {
  readonly step: ActivityStep;
  /** Transcript sequence for fetching entry detail (assistant turn sequence for tool calls). */
  readonly sequence: number | null;
  /** Tool result message sequence (what RunFinding.sequence points to for tool findings). */
  readonly resultSequence: number | null;
  readonly callId: string | null;
  readonly meta: ActivityStepMeta | null;
  /** Clean 1-line subject for display; falls back to raw subject for non-shell tools. */
  readonly displaySubject: string;
  /** First meaningful sentence of thinking text when applicable. */
  readonly preview: string;
}

export interface TrajectoryTurn {
  readonly id: string;
  /** 1-based LLM turn number, or null for standalone events (instruction, compaction, delivery, brief). */
  readonly turnNumber: number | null;
  readonly entries: readonly TrajectoryEntry[];
  readonly toolCount: number;
  readonly failedCount: number;
  readonly runningCount: number;
  readonly totalDurationMs: number | null;
  readonly hasThinking: boolean;
}

export interface StructuredToolArgs {
  /** Primary script/command/code block extracted from the arguments, if any. */
  readonly codeBlock: {readonly label: string; readonly code: string} | null;
  /** Short scalar parameters suitable for a compact key-value table. */
  readonly fields: readonly {readonly key: string; readonly value: string}[];
  /** Secondary long/multiline text fields (e.g. file content, prompt, patch). */
  readonly blocks: readonly {readonly key: string; readonly text: string}[];
  /** Pretty-printed raw JSON or text fallback. */
  readonly raw: string;
}

const SHELL_TOOLS = new Set([
  'run_command',
  'bash',
  'shell',
  'exec',
  'execute_command',
  'terminal',
  'python',
  'run_python',
]);

const SUBAGENT_TOOLS = new Set([
  'invoke_subagent',
  'spawn_subagent',
  'delegate',
  'subagent',
  'send_message',
]);

const PREVIEW_LIMIT = 92;

/** First meaningful line of a thinking block, stripped of markdown bullets/headings. */
export function thinkingPreview(text: string, limit = PREVIEW_LIMIT): string {
  for (const rawLine of text.split('\n')) {
    const cleaned = rawLine
      .trim()
      .replace(/^#+\s*/, '')
      .replace(/^[-*•]\s+/, '')
      .replace(/^\d+[.)]\s+/, '')
      .replace(/\*\*(.+?)\*\*/g, '$1')
      .replace(/`([^`]+)`/g, '$1')
      .replace(/\s+/g, ' ')
      .trim();
    if (cleaned.length >= 2) {
      const chars = Array.from(cleaned);
      return chars.length > limit
        ? `${chars.slice(0, limit - 1).join('').trimEnd()}…`
        : cleaned;
    }
  }
  return '';
}

/** Extract a concise human-readable label for noisy shell/Python heredoc commands while leaving
 *  normal tool subjects (search queries, URLs, file paths) untouched. */
export function summarizeToolSubject(toolName: string | undefined, rawSubject: string): string {
  const subject = rawSubject.trim();
  if (subject === '') return '';
  const normalizedTool = (toolName ?? '').toLowerCase();
  const looksLikeShell = SHELL_TOOLS.has(normalizedTool)
    || /^(?:cd\s|pwd\b|ls\b|python3?\s|uv\s+run\s|cat\s|rg\s|grep\s)/.test(subject);
  if (!looksLikeShell) return subject;

  // Strip boilerplate directory guard prefixes like `cd /app 2>/dev/null || cd . ; `
  const stripped = subject
    .replace(/^(?:cd\s+\S+(?:\s+2>\/dev\/null)?(?:\s*\|\|\s*cd\s+\S+)?\s*[;&]{1,2}\s*)+/i, '')
    .trim();
  const cmd = stripped || subject;

  // Python heredoc inline script: `python3 - <<'EOF' ...`
  const heredocMatch = /^(?:uv\s+run\s+)?python3?\s+(?:-\s*)?<<\s*['"]?(\w+)['"]?\s*([\s\S]*)$/i.exec(cmd);
  if (heredocMatch !== null) {
    const body = heredocMatch[2] ?? '';
    const fileMatch = /(?:open|Path|read_parquet|read_csv|read_json|read_text)\(\s*['"]([^'"]+)['"]/.exec(body);
    if (fileMatch?.[1]) return `Python · ${fileMatch[1]}`;
    const firstCode = body
      .split('\n')
      .map((line) => line.trim())
      .find((line) => line !== '' && !line.startsWith('#') && !line.startsWith('import ') && !line.startsWith('from '));
    if (firstCode) {
      const compact = firstCode.replace(/\s+/g, ' ');
      const chars = Array.from(compact);
      return `Python · ${chars.length > 64 ? `${chars.slice(0, 63).join('')}…` : compact}`;
    }
    return 'Python script';
  }

  // Python script execution: `python3 path/to/script.py args...`
  const pyScriptMatch = /^(?:uv\s+run\s+)?python3?\s+(?:-[a-z]\s+)*([^\s'"-][^\s'"]*\.py)(?:\s+(.*))?$/i.exec(cmd);
  if (pyScriptMatch?.[1]) {
    const scriptName = pyScriptMatch[1].split('/').at(-1) ?? pyScriptMatch[1];
    const rest = (pyScriptMatch[2] ?? '').replace(/\s+/g, ' ').trim();
    if (!rest) return scriptName;
    const chars = Array.from(rest);
    return `${scriptName} · ${chars.length > 56 ? `${chars.slice(0, 55).join('')}…` : rest}`;
  }

  return cmd;
}

/** Proportional Waterfall bar width (0..1) relative to the slowest visible step.
 *  Uses a square-root scale so both 80ms fast calls and 15s slow calls stay visually comparable. */
export function waterfallRatio(durationMs: number | null, maxDurationMs: number): number {
  if (durationMs === null || durationMs <= 0 || maxDurationMs <= 0) return 0;
  const linear = Math.min(1, durationMs / maxDurationMs);
  return Math.max(0.06, Math.sqrt(linear));
}

/** Max tool duration across a list of steps (ms), or 0 when none carry timing. */
export function maxStepDurationMs(steps: readonly ActivityStep[]): number {
  let max = 0;
  for (const step of steps) {
    if (step.kind === 'tool' && step.durationMs !== null && step.durationMs > max) {
      max = step.durationMs;
    }
  }
  return max;
}

function sequenceMapOf(messages: readonly ActivityMessage[]): ReadonlyMap<string, number> {
  const found = new Map<string, number>();
  for (const message of messages) {
    if (message.role !== 'assistant') continue;
    message.toolCalls.forEach((call, order) => {
      found.set(call.id ? `tool:${call.id}` : `tool:${message.sequence}.${order}`, message.sequence);
    });
  }
  return found;
}

function resultSequenceMapOf(messages: readonly ActivityMessage[]): ReadonlyMap<string, number> {
  const results = new Map<string, number>();
  for (const message of messages) {
    if (message.role === 'tool' && message.toolCallId && !results.has(message.toolCallId)) {
      results.set(message.toolCallId, message.sequence);
    }
  }
  const found = new Map<string, number>();
  for (const message of messages) {
    if (message.role !== 'assistant') continue;
    message.toolCalls.forEach((call, order) => {
      const resultSeq = call.id ? results.get(call.id) : undefined;
      if (resultSeq !== undefined) {
        found.set(call.id ? `tool:${call.id}` : `tool:${message.sequence}.${order}`, resultSeq);
      }
    });
  }
  return found;
}

function sequenceOf(step: ActivityStep, toolSequences: ReadonlyMap<string, number>): number | null {
  const match = /^(?:say|thinking|told|delivery|compaction):(\d+)$/.exec(step.key);
  if (match !== null) return Number(match[1]);
  return toolSequences.get(step.key) ?? null;
}

function callIdOf(step: ActivityStep): string | null {
  if (step.kind !== 'tool' || !step.key.startsWith('tool:')) return null;
  const raw = step.key.slice(5);
  return /^\d+\.\d+$/.test(raw) ? null : raw;
}

/** Group flat projected steps into causal LLM Turns while preserving standalone checkpoints
 *  (instructions, compactions, delivery notes, final brief) in chronological order. */
export function groupTrajectoryTurns(
  steps: readonly ActivityStep[],
  messages: readonly ActivityMessage[],
): readonly TrajectoryTurn[] {
  const toolSequences = sequenceMapOf(messages);
  const toolResultSequences = resultSequenceMapOf(messages);
  const turnIndex = activityTurnIndex(messages);
  const turns: TrajectoryTurn[] = [];
  let activeTurnNumber: number | null = null;
  let activeEntries: TrajectoryEntry[] = [];

  const flushActive = (): void => {
    if (activeEntries.length === 0) return;
    let toolCount = 0;
    let failedCount = 0;
    let runningCount = 0;
    let totalMs = 0;
    let hasTiming = false;
    let hasThinking = false;
    for (const entry of activeEntries) {
      if (entry.step.kind === 'tool') {
        toolCount += 1;
        if (entry.step.state === 'failed') failedCount += 1;
        if (entry.step.state === 'running') runningCount += 1;
        if (entry.step.durationMs !== null) {
          totalMs += entry.step.durationMs;
          hasTiming = true;
        }
      } else if (entry.step.kind === 'thinking' || (entry.step.kind === 'say' && entry.step.reasoning !== undefined)) {
        hasThinking = true;
      }
    }
    turns.push({
      id: activeTurnNumber !== null ? `turn:${activeTurnNumber}` : `standalone:${activeEntries[0]?.step.key ?? 'empty'}`,
      turnNumber: activeTurnNumber,
      entries: activeEntries,
      toolCount,
      failedCount,
      runningCount,
      totalDurationMs: hasTiming ? totalMs : null,
      hasThinking,
    });
    activeEntries = [];
    activeTurnNumber = null;
  };

  for (const step of steps) {
    const meta = turnIndex.get(step.key) ?? null;
    const entry: TrajectoryEntry = {
      step,
      sequence: sequenceOf(step, toolSequences),
      resultSequence: toolResultSequences.get(step.key) ?? null,
      callId: callIdOf(step),
      meta,
      displaySubject: step.kind === 'tool' ? summarizeToolSubject(meta?.toolName, step.subject) : '',
      preview: step.kind === 'thinking'
        ? thinkingPreview(step.text)
        : (step.kind === 'say' || step.kind === 'brief') && step.reasoning
          ? thinkingPreview(step.reasoning)
          : '',
    };
    const turnNo = meta?.turn ?? null;
    if (turnNo === null || step.kind === 'brief') {
      flushActive();
      activeTurnNumber = null;
      activeEntries = [entry];
      flushActive();
      continue;
    }
    if (activeTurnNumber !== turnNo) {
      flushActive();
      activeTurnNumber = turnNo;
    }
    activeEntries.push(entry);
  }
  flushActive();
  return turns;
}

/** Parse tool call arguments into a readable Structured view (code block + scalar fields + text blocks). */
export function parseStructuredArgs(toolName: string | undefined, rawArgs: unknown): StructuredToolArgs {
  if (rawArgs === undefined || rawArgs === null) {
    return {codeBlock: null, fields: [], blocks: [], raw: ''};
  }
  let parsed: unknown = rawArgs;
  let raw = '';
  if (typeof rawArgs === 'string') {
    const trimmed = rawArgs.trim();
    if (trimmed === '') return {codeBlock: null, fields: [], blocks: [], raw: ''};
    try {
      parsed = JSON.parse(trimmed);
      raw = JSON.stringify(parsed, null, 2);
    } catch {
      return {codeBlock: null, fields: [], blocks: [], raw: trimmed};
    }
  } else {
    try {
      raw = JSON.stringify(rawArgs, null, 2);
    } catch {
      raw = String(rawArgs);
    }
  }

  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return {codeBlock: null, fields: [], blocks: [], raw};
  }

  const record = parsed as Record<string, unknown>;
  const normalizedTool = (toolName ?? '').toLowerCase();
  const isShell = SHELL_TOOLS.has(normalizedTool);
  let codeBlock: {readonly label: string; readonly code: string} | null = null;
  const fields: {readonly key: string; readonly value: string}[] = [];
  const blocks: {readonly key: string; readonly text: string}[] = [];

  for (const [key, value] of Object.entries(record)) {
    if (value === undefined || value === null || value === '') continue;
    const lowerKey = key.toLowerCase();
    if (
      codeBlock === null
      && typeof value === 'string'
      && (
        (isShell && (lowerKey === 'command' || lowerKey === 'commandline' || lowerKey === 'cmd' || lowerKey === 'script' || lowerKey === 'code'))
        || lowerKey === 'script'
        || lowerKey === 'sql'
      )
    ) {
      codeBlock = {label: key, code: value};
      continue;
    }
    if (typeof value === 'string') {
      if (value.includes('\n') || value.length > 100) {
        blocks.push({key, text: value});
      } else {
        fields.push({key, value});
      }
    } else if (typeof value === 'number' || typeof value === 'boolean') {
      fields.push({key, value: String(value)});
    } else {
      const serialized = JSON.stringify(value, null, 2);
      if (serialized.length <= 80 && !serialized.includes('\n')) {
        fields.push({key, value: serialized});
      } else {
        blocks.push({key, text: serialized});
      }
    }
  }

  return {codeBlock, fields, blocks, raw};
}

/** Match a subagent-invocation tool step to a listed child session for inline drill-down. */
export function matchChildForTool(
  toolName: string | undefined,
  subject: string,
  resultText: string,
  children: readonly AgentChildStatus[],
): AgentChildStatus | null {
  if (children.length === 0) return null;
  const normalizedTool = (toolName ?? '').toLowerCase();
  if (!SUBAGENT_TOOLS.has(normalizedTool)) return null;
  for (const child of children) {
    if (child.childSessionId && (resultText.includes(child.childSessionId) || subject.includes(child.childSessionId))) {
      return child;
    }
  }
  const needle = subject.trim().toLowerCase();
  if (needle.length >= 3) {
    for (const child of children) {
      const objective = (child.objective ?? '').toLowerCase();
      if (objective && (objective.includes(needle) || needle.includes(objective))) return child;
    }
  }
  return null;
}
