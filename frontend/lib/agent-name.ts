// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {msg} from '@lit/localize';
import type {AgentId} from './agent-id.ts';

/** Role-framing preambles that many sub-agent prompts start with (identical across sibling children). */
const ROLE_PREAMBLE = /^(?:you are\b|act as\b|as an?\b|your role is\b|你是|请你作为|请作为|作为一名|作为一个|你的角色是)/i;

/** Explicit topic/task labels inside a prompt after a role preamble. */
const LABELED_TOPIC_EN =
  /(?:^|[.\n;]\s*)(?:your\s+)?(?:core\s+|primary\s+)?(?:task|focus|objective|scope|track|topic|assignment|mission|research\s+focus|deliverable)\s*(?:is\s+to|is|:)\s*(.+)/i;
const LABELED_TOPIC_ZH =
  /(?:^|[。\n；;]\s*)(?:你的)?(?:核心|主要)?(?:任务|重点|目标|方向|主题|研究方向|职责|负责)(?:是|为|：|:)\s*(.+)/;

/** Inline focus clauses attached directly to the first role-framing sentence. */
const INLINE_FOCUS_EN =
  /(?:\b(?:specializing in|focusing on|focused on|tasked with|responsible for|covering|investigating|analyzing|analysing|auditing|examining|evaluating|researching)\s+|(?:\s+[—–-]\s+|:\s+))(.+)/i;

/** Weak imperative fillers at the start of a follow-up sentence. */
const LEADING_FILLER = /^(?:your job is to\s+|you will\s+|you need to\s+|you must\s+|please\s+|请(?:你)?)/i;

function firstClause(text: string): string {
  const single = text.replace(/\s+/g, ' ').trim();
  const stop = single.search(/(?:\.\s|[。；;!?]|\n)/);
  const clause = (stop > 0 ? single.slice(0, stop) : single).trim();
  return clause.replace(/^[:"'“‘`(\s-]+|[:"'”’`),;.\s]+$/g, '').trim();
}

/** Extract a concise, distinguishing display title for a child agent.
 *
 *  Prefers an explicit `title` when provided by the spawn call. Otherwise, short/direct objectives
 *  pass through untouched, while boilerplate role-prefixed prompts ("You are a research sub-session
 *  for ...") have their distinguishing topic or first task clause extracted so sibling children do
 *  not render with cloned truncated labels.
 */
export function childDisplayTitle(
  title: string | null | undefined,
  objective: string | null | undefined,
): string | null {
  const explicit = (title ?? '').replace(/\s+/g, ' ').trim();
  if (explicit !== '') return explicit;

  const raw = (objective ?? '').trim();
  if (raw === '') return null;
  const normalized = raw.replace(/\s+/g, ' ');
  if (!ROLE_PREAMBLE.test(normalized)) return normalized;

  const labeled = LABELED_TOPIC_EN.exec(raw) ?? LABELED_TOPIC_ZH.exec(raw);
  if (labeled?.[1]) {
    const candidate = firstClause(labeled[1]);
    if (candidate.length >= 3) return candidate;
  }

  // Split at the end of the opening role sentence.
  const firstSentenceEnd = raw.search(/(?:\.\s|[。！？!?]\s*|\n)/);
  const firstSentence = (firstSentenceEnd > 0 ? raw.slice(0, firstSentenceEnd) : raw).trim();
  const inline = INLINE_FOCUS_EN.exec(firstSentence);
  if (inline?.[1]) {
    const candidate = firstClause(inline[1]);
    if (candidate.length >= 3) return candidate;
  }

  if (firstSentenceEnd > 0) {
    const rest = raw.slice(firstSentenceEnd + 1).trim();
    if (rest !== '') {
      const stripped = firstClause(rest).replace(LEADING_FILLER, '').trim();
      if (stripped.length >= 3) return stripped;
    }
  }

  return normalized;
}

/** What the product calls an agent that has no name of its own: the Run's own agent, or a child the
 *  roster gives neither an objective nor a label. Call it while rendering, so a language change is read. */
export function agentName(agent: AgentId): string {
  return agent.kind === 'run'
    ? msg('Main agent', {id: 'agentName.main'})
    : msg('Child agent', {id: 'agentName.child'});
}
