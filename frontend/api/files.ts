// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import * as v from 'valibot';
import {corpusRunReceipt, type WebCorpusRunReceipt} from './corpus-runs.ts';
import {csrfHeaders} from './csrf.ts';
import {parseWire} from './wire.ts';

const webFileItem = v.pipe(
  v.object({file_name: v.string(), file_path: v.string()}),
  v.transform((w) => ({fileName: w.file_name, filePath: w.file_path})),
);

const webFilePanelSnapshot = v.pipe(
  v.object({
    workspace: v.string(),
    files: v.array(webFileItem),
    next_cursor: v.optional(v.nullable(v.string())),
  }),
  v.transform((w) => ({
    workspace: w.workspace,
    files: w.files,
    nextCursor: w.next_cursor ?? null,
  })),
);
export type WebFilePanelSnapshot = v.InferOutput<typeof webFilePanelSnapshot>;

const webFailedFileItem = v.pipe(
  v.object({
    document_id: v.string(),
    file_name: v.string(),
    error: v.string(),
    updated_at: v.string(),
  }),
  v.transform((w) => ({
    documentId: w.document_id,
    fileName: w.file_name,
    error: w.error,
    updatedAt: w.updated_at,
  })),
);

const webFailedFilesPage = v.pipe(
  v.object({
    workspace: v.string(),
    failed: v.array(webFailedFileItem),
    next_cursor: v.optional(v.nullable(v.string())),
  }),
  v.transform((w) => ({
    workspace: w.workspace,
    failed: w.failed,
    nextCursor: w.next_cursor ?? null,
  })),
);
export type WebFailedFilesPage = v.InferOutput<typeof webFailedFilesPage>;

function url(path: string, workspace: string): string {
  const target = new URL(path, window.location.origin);
  if (workspace) target.searchParams.set('workspace', workspace);
  return target.pathname + target.search;
}

export async function getFilePanel(
  workspace: string,
  cursor: string | null = null,
  signal?: AbortSignal,
): Promise<WebFilePanelSnapshot> {
  const target = new URL(url('/web/api/files', workspace), window.location.origin);
  if (cursor !== null) target.searchParams.set('cursor', cursor);
  const response = await fetch(target.pathname + target.search, {signal});
  return parseWire(response, webFilePanelSnapshot);
}

export async function getFailedFiles(
  workspace: string,
  cursor: string | null = null,
  signal?: AbortSignal,
): Promise<WebFailedFilesPage> {
  const target = new URL(url('/web/api/files/failed', workspace), window.location.origin);
  if (cursor !== null) target.searchParams.set('cursor', cursor);
  const response = await fetch(target.pathname + target.search, {signal});
  return parseWire(response, webFailedFilesPage);
}

export async function startFailedFileRetry(
  workspace: string,
  signal?: AbortSignal,
): Promise<WebCorpusRunReceipt> {
  const response = await fetch(url('/web/api/files/retry', workspace), {
    method: 'POST',
    headers: csrfHeaders(),
    signal,
  });
  return parseWire(response, corpusRunReceipt);
}

export async function uploadFileBatch(
  workspace: string,
  files: readonly File[],
  signal?: AbortSignal,
): Promise<WebCorpusRunReceipt> {
  const body = new FormData();
  body.append('workspace', workspace);
  for (const file of files) {
    const relative = file as File & {_relativePath?: string; webkitRelativePath?: string};
    body.append('files', file, relative._relativePath || relative.webkitRelativePath || file.name);
  }
  const response = await fetch('/web/api/files/upload', {
    method: 'POST',
    headers: csrfHeaders(),
    body,
    signal,
  });
  return parseWire(response, corpusRunReceipt);
}

export async function deleteFilesRequest(
  workspace: string,
  filePaths: readonly string[],
  signal?: AbortSignal,
): Promise<WebCorpusRunReceipt> {
  const target = new URL('/web/api/files', window.location.origin);
  target.searchParams.set('workspace', workspace);
  for (const filePath of filePaths) {
    target.searchParams.append('file_path', filePath);
  }
  const response = await fetch(target.pathname + target.search, {
    method: 'DELETE',
    headers: csrfHeaders(),
    signal,
  });
  return parseWire(response, corpusRunReceipt);
}

export async function deleteFileRequest(
  workspace: string,
  filePath: string,
  signal?: AbortSignal,
): Promise<WebCorpusRunReceipt> {
  return deleteFilesRequest(workspace, [filePath], signal);
}
