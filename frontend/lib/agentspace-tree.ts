// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** Pure folder-tree and file-kind helpers for the read-only Agentspace explorer. */

import type {AgentspaceFile} from '../api/conversations.ts';

export type AgentspacePreviewKind =
  | 'markdown'
  | 'json'
  | 'csv'
  | 'tsv'
  | 'html'
  | 'image'
  | 'code'
  | 'binary';

export interface AgentspaceDirNode {
  readonly kind: 'dir';
  readonly name: string;
  readonly path: string;
  readonly children: AgentspaceTreeNode[];
  readonly fileCount: number;
  readonly hasChanges: boolean;
}

export interface AgentspaceFileNode {
  readonly kind: 'file';
  readonly name: string;
  readonly path: string;
  readonly file: AgentspaceFile;
}

export type AgentspaceTreeNode = AgentspaceDirNode | AgentspaceFileNode;

interface MutableDir {
  name: string;
  path: string;
  dirs: Map<string, MutableDir>;
  files: AgentspaceFileNode[];
}

function finalizeDir(node: MutableDir): AgentspaceDirNode {
  const subDirs = [...node.dirs.values()]
    .sort((left, right) => left.name.localeCompare(right.name))
    .map(finalizeDir);
  const files = [...node.files].sort((left, right) => left.name.localeCompare(right.name));
  const children: AgentspaceTreeNode[] = [...subDirs, ...files];
  const fileCount =
    files.length + subDirs.reduce((total, sub) => total + sub.fileCount, 0);
  const hasChanges =
    files.some((item) => item.file.change !== 'unchanged')
    || subDirs.some((sub) => sub.hasChanges);
  return {
    kind: 'dir',
    name: node.name,
    path: node.path,
    children,
    fileCount,
    hasChanges,
  };
}

/** Build a sorted folder-first tree from a snapshot's flat relative paths. */
export function buildAgentspaceTree(
  files: readonly AgentspaceFile[],
): readonly AgentspaceTreeNode[] {
  const root: MutableDir = {name: '', path: '', dirs: new Map(), files: []};
  for (const file of files) {
    const parts = file.relativePath.split('/').filter(Boolean);
    const name = parts.at(-1);
    if (name === undefined) continue;
    let cursor = root;
    for (let i = 0; i < parts.length - 1; i += 1) {
      const segment = parts[i];
      if (segment === undefined) continue;
      const nextPath = cursor.path === '' ? segment : `${cursor.path}/${segment}`;
      let child = cursor.dirs.get(segment);
      if (child === undefined) {
        child = {name: segment, path: nextPath, dirs: new Map(), files: []};
        cursor.dirs.set(segment, child);
      }
      cursor = child;
    }
    cursor.files.push({kind: 'file', name, path: file.relativePath, file});
  }
  return finalizeDir(root).children;
}

/** Return the directory paths that should start expanded for a snapshot tree. */
export function defaultExpandedDirs(
  nodes: readonly AgentspaceTreeNode[],
  totalFiles: number,
): Set<string> {
  const expanded = new Set<string>();
  const walk = (items: readonly AgentspaceTreeNode[], depth: number): void => {
    for (const item of items) {
      if (item.kind !== 'dir') continue;
      if (item.hasChanges || (totalFiles <= 24 && depth <= 1)) {
        expanded.add(item.path);
      }
      walk(item.children, depth + 1);
    }
  };
  walk(nodes, 0);
  return expanded;
}

/** Classify how the read-only Agentspace viewer should render a file. */
export function agentspacePreviewKind(
  relativePath: string,
  mediaType: string,
  isText: boolean,
): AgentspacePreviewKind {
  const lower = relativePath.toLowerCase();
  const mime = mediaType.toLowerCase().split(';')[0]?.trim() ?? '';
  if (mime.startsWith('image/')) return 'image';
  if (!isText) return 'binary';
  if (lower.endsWith('.md') || lower.endsWith('.markdown') || mime === 'text/markdown') {
    return 'markdown';
  }
  if (lower.endsWith('.json') || mime === 'application/json') return 'json';
  if (lower.endsWith('.csv') || mime === 'text/csv') return 'csv';
  if (lower.endsWith('.tsv') || mime === 'text/tab-separated-values') return 'tsv';
  if (lower.endsWith('.html') || lower.endsWith('.htm') || mime === 'text/html') return 'html';
  return 'code';
}

/** Format JSON safely for display, returning the original text if parsing fails. */
export function formatJsonPreview(text: string): string {
  try {
    return JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    return text;
  }
}
