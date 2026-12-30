// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Web API client for the Notices inbox (ADR 0042 §5). */

import * as v from 'valibot';
import {csrfHeaders} from './csrf.ts';
import {apiError, parseWire, timestamp} from './wire.ts';

export type NoticeState = 'open' | 'resolved';
export type NoticeAudience = 'owner' | 'deployment';
export type NoticeSeverity = 'info' | 'action' | 'alert';
export type NoticeResolution = 'producer' | 'reader';
export type NoticeTargetKind = 'conversation' | 'schedule' | 'settings';

const noticeTargetSchema = v.object({
  kind: v.picklist(['conversation', 'schedule', 'settings']),
  ref: v.string(),
});
export type NoticeTarget = v.InferOutput<typeof noticeTargetSchema>;

const noticeSchema = v.pipe(
  v.object({
    notice_id: v.string(),
    type: v.string(),
    audience: v.picklist(['owner', 'deployment']),
    severity: v.picklist(['info', 'action', 'alert']),
    title: v.string(),
    body: v.string(),
    target: v.nullable(noticeTargetSchema),
    resolution: v.picklist(['producer', 'reader']),
    opened_seq: v.number(),
    opened_at: timestamp,
    last_raised_at: timestamp,
    occurrences: v.number(),
    resolved_at: v.nullable(timestamp),
    read: v.boolean(),
  }),
  v.transform((w) => ({
    noticeId: w.notice_id,
    type: w.type,
    audience: w.audience,
    severity: w.severity,
    title: w.title,
    body: w.body,
    target: w.target,
    resolution: w.resolution,
    openedSeq: w.opened_seq,
    openedAt: w.opened_at,
    lastRaisedAt: w.last_raised_at,
    occurrences: w.occurrences,
    resolvedAt: w.resolved_at,
    read: w.read,
  })),
);
export type Notice = v.InferOutput<typeof noticeSchema>;

const noticesPageSchema = v.pipe(
  v.object({
    notices: v.array(noticeSchema),
    next_cursor: v.nullable(v.string()),
  }),
  v.transform((w) => ({
    notices: w.notices,
    nextCursor: w.next_cursor,
  })),
);
export type NoticesPage = v.InferOutput<typeof noticesPageSchema>;

const noticesSummarySchema = v.object({
  unread: v.object({
    action: v.number(),
    alert: v.number(),
    info: v.number(),
  }),
});
export type NoticeUnread = v.InferOutput<typeof noticesSummarySchema>['unread'];

export interface ListNoticesOptions {
  state?: NoticeState;
  locale?: string;
  cursor?: string | null;
  limit?: number;
  signal?: AbortSignal;
}

export async function listNotices(options: ListNoticesOptions = {}): Promise<NoticesPage> {
  const params = new URLSearchParams();
  if (options.state) params.set('state', options.state);
  if (options.locale) params.set('locale', options.locale);
  if (options.cursor) params.set('cursor', options.cursor);
  if (options.limit !== undefined) params.set('limit', String(options.limit));
  const query = params.toString();
  const response = await fetch(query ? `/web/api/notices?${query}` : '/web/api/notices', {
    signal: options.signal,
  });
  return parseWire(response, noticesPageSchema);
}

export async function readNoticesSummary(signal?: AbortSignal): Promise<NoticeUnread> {
  const response = await fetch('/web/api/notices/summary', {signal});
  return (await parseWire(response, noticesSummarySchema)).unread;
}

export async function markNoticeRead(noticeId: string): Promise<void> {
  const response = await fetch(`/web/api/notices/${encodeURIComponent(noticeId)}/read`, {
    method: 'POST',
    headers: csrfHeaders(),
  });
  if (!response.ok) throw await apiError(response);
}

export async function markAllNoticesRead(upToOpenedSeq: number): Promise<void> {
  const response = await fetch('/web/api/notices/read', {
    method: 'POST',
    headers: csrfHeaders('application/json'),
    body: JSON.stringify({up_to_opened_seq: upToOpenedSeq}),
  });
  if (!response.ok) throw await apiError(response);
}

export async function markTargetNoticesRead(
  kind: NoticeTargetKind,
  ref: string,
  signal?: AbortSignal,
): Promise<NoticeUnread> {
  const response = await fetch('/web/api/notices/read-target', {
    method: 'POST',
    headers: csrfHeaders('application/json'),
    body: JSON.stringify({kind, ref}),
    signal,
  });
  return (await parseWire(response, noticesSummarySchema)).unread;
}

export async function markNoticeDone(noticeId: string): Promise<void> {
  const response = await fetch(`/web/api/notices/${encodeURIComponent(noticeId)}/done`, {
    method: 'POST',
    headers: csrfHeaders(),
  });
  if (!response.ok) throw await apiError(response);
}
