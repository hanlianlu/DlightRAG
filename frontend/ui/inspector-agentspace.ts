// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The Agentspace Inspector: read-only interoperable explorer for the files this conversation's
 *  Agent works in — defaulting directly to the latest snapshot's folder tree with snapshot version
 *  switching, smart read-only previews (Markdown, JSON, CSV, code, image, sandboxed HTML),
 *  version diffs, file history, single-file downloads, and snapshot ZIP export.
 *
 *  Every read comes from the durable registers (`web_conversation_*` and
 *  `dlightrag_session_workspace_*`) and manifest-verified snapshot blobs through `ReaderView`:
 *  the panel never walks a filesystem and never edits bytes.
 */

import {msg, str} from '@lit/localize';
import {html, nothing, type PropertyValues, type TemplateResult} from 'lit';
import {repeat} from 'lit/directives/repeat.js';
import {
  agentspaceArchiveUrl,
  readAgentspaceFileContent,
  readAgentspaceFileHistory,
  readAgentspaceSnapshot,
  readConversationAgentspace,
  resetConversationAgentspace,
  type AgentspaceChange,
  type AgentspaceChangeCounts,
  type AgentspaceFile,
  type AgentspaceFileContent,
  type AgentspaceFileVersion,
  type AgentspaceSnapshot,
  type ConversationAgentspace,
} from '../api/conversations.ts';
import {ApiError} from '../api/wire.ts';
import {icon} from '../design-system/index.ts';
import {getLocale} from '../i18n/locale.ts';
import {
  agentspacePreviewKind,
  buildAgentspaceTree,
  defaultExpandedDirs,
  formatJsonPreview,
  type AgentspacePreviewKind,
  type AgentspaceTreeNode,
} from '../lib/agentspace-tree.ts';
import {capitalized, recentDay, shortDate, timeOfDay} from '../lib/date-format.ts';
import {formatFileSize} from '../lib/file-size.ts';
import {LightElement, StoreController} from '../lib/lit-host.ts';
import {
  collapseDiffHunks,
  diffTextLines,
  parseCsvPreview,
  type LineDiffResult,
} from '../lib/text-diff.ts';
import {productionHandles, type AppHandles} from '../stores/app-handles.ts';
import styles from '../styles/inspector-agentspace.module.css';
import './active-artifact-frame.ts';
import {requestToast} from './toast-request.ts';

const _NO_CONVERSATION = 'Open a conversation to see its Agentspace.';
const _LOADING = 'Reading the Agentspace…';
const _FAILED = 'The Agentspace could not be read.';
const _RETRY = 'Try again';
const _EMPTY = 'Nothing is saved yet. The files of the first answer to finish appear here.';
const _BRANCHES = 'Branches';
const _READING_COPY = 'Reading this saved copy…';
const _COPY_FAILED = 'This saved copy could not be read.';
const _NO_FILES = 'This copy carried no files.';
const _NO_CHANGED = 'No file changed in this Run.';
const _HISTORY_LEDE = 'Every saved copy that carried this file, oldest first.';
const _NO_HISTORY = 'No saved copy carried this file.';
const _READING_HISTORY = 'Reading this file’s versions…';
const _HISTORY_FAILED = 'This file’s versions could not be read.';
const _RESET = 'Reset Agentspace…';
const _RESET_NOTE = 'This deletes every saved copy for this conversation. Conversations forked from it, and the one it was forked from, share these files and are cleared with them. The conversations and their answers stay.';
const _RESET_CONFIRM = 'Reset Agentspace';
const _CANCEL = 'Cancel';
const _RESET_FAILED = 'The Agentspace could not be reset.';
const _RESET_REFUSED = 'This conversation is working; reset it after the current answer finishes.';

/** The first eight characters of a Run id, which is what a reader can match against the traces. */
function runShort(runId: string): string {
  return runId.slice(0, 8);
}

/** The day a copy settled: the reader's own word for a recent day, and its calendar date after. */
function dayLabel(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  const now = new Date();
  const recent = recentDay(date, now, getLocale());
  return recent === null ? shortDate(date, now, getLocale()) : capitalized(recent, getLocale());
}

/** The event a copy raises to open the Run it saved in the Inspector's traces dock. */
export interface AgentspaceRunOpenDetail {
  runId: string;
}

type FileTab = 'preview' | 'diff' | 'versions';
type TreeFilter = 'all' | 'changed';

/** Safe, dependency-free inline markdown formatting (bold, italic, inline code, links). */
function renderInlineMarkdown(text: string): TemplateResult[] {
  const out: TemplateResult[] = [];
  const pattern = /(`[^`]+`|\*\*[^*]+\*\*|\[[^\]]+\]\((https?:\/\/[^)\s]+)\))/g;
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    const start = match.index ?? 0;
    if (start > last) out.push(html`${text.slice(last, start)}`);
    const token = match[0];
    if (token.startsWith('`') && token.endsWith('`')) {
      out.push(html`<code class=${styles.mdInlineCode}>${token.slice(1, -1)}</code>`);
    } else if (token.startsWith('**') && token.endsWith('**')) {
      out.push(html`<strong>${token.slice(2, -2)}</strong>`);
    } else if (token.startsWith('[')) {
      const closeBracket = token.indexOf('](');
      const label = token.slice(1, closeBracket);
      const href = match[2] ?? '';
      out.push(html`<a href=${href} target="_blank" rel="noopener noreferrer">${label}</a>`);
    }
    last = start + token.length;
  }
  if (last < text.length) out.push(html`${text.slice(last)}`);
  return out;
}

/** Safe Lit-template Markdown renderer (headings, code fences, blockquotes, lists, paragraphs). */
function renderSafeMarkdown(source: string): TemplateResult {
  const lines = source.replace(/\r\n/g, '\n').split('\n');
  const blocks: TemplateResult[] = [];
  let i = 0;
  while (i < lines.length) {
    const raw = lines[i] ?? '';
    const trimmed = raw.trim();
    if (trimmed === '') {
      i += 1;
      continue;
    }
    if (trimmed.startsWith('```')) {
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !(lines[i] ?? '').trim().startsWith('```')) {
        codeLines.push(lines[i] ?? '');
        i += 1;
      }
      if (i < lines.length) i += 1;
      blocks.push(html`<pre class=${styles.mdCode}><code>${codeLines.join('\n')}</code></pre>`);
      continue;
    }
    const heading = /^(#{1,4})\s+(.*)$/.exec(trimmed);
    if (heading) {
      const level = (heading[1] ?? '#').length;
      const content = renderInlineMarkdown(heading[2] ?? '');
      if (level === 1) blocks.push(html`<h1 class=${styles.mdH1}>${content}</h1>`);
      else if (level === 2) blocks.push(html`<h2 class=${styles.mdH2}>${content}</h2>`);
      else if (level === 3) blocks.push(html`<h3 class=${styles.mdH3}>${content}</h3>`);
      else blocks.push(html`<h4 class=${styles.mdH4}>${content}</h4>`);
      i += 1;
      continue;
    }
    if (trimmed.startsWith('> ')) {
      const quoteLines: string[] = [];
      while (i < lines.length && (lines[i] ?? '').trim().startsWith('> ')) {
        quoteLines.push((lines[i] ?? '').trim().slice(2));
        i += 1;
      }
      blocks.push(html`<blockquote class=${styles.mdQuote}>${renderInlineMarkdown(quoteLines.join(' '))}</blockquote>`);
      continue;
    }
    if (/^[-*+]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^[-*+]\s+/.test((lines[i] ?? '').trim())) {
        items.push((lines[i] ?? '').trim().replace(/^[-*+]\s+/, ''));
        i += 1;
      }
      blocks.push(html`
        <ul class=${styles.mdList} role="list">
          ${items.map((item) => html`<li>${renderInlineMarkdown(item)}</li>`)}
        </ul>
      `);
      continue;
    }
    if (/^\d+\.\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^\d+\.\s+/.test((lines[i] ?? '').trim())) {
        items.push((lines[i] ?? '').trim().replace(/^\d+\.\s+/, ''));
        i += 1;
      }
      blocks.push(html`
        <ol class=${styles.mdOrdered} role="list">
          ${items.map((item) => html`<li>${renderInlineMarkdown(item)}</li>`)}
        </ol>
      `);
      continue;
    }
    const paraLines: string[] = [];
    while (i < lines.length) {
      const current = (lines[i] ?? '').trim();
      if (
        current === ''
        || current.startsWith('```')
        || /^#{1,4}\s+/.test(current)
        || current.startsWith('> ')
        || /^[-*+]\s+/.test(current)
        || /^\d+\.\s+/.test(current)
      ) {
        break;
      }
      paraLines.push(current);
      i += 1;
    }
    blocks.push(html`<p class=${styles.mdPara}>${renderInlineMarkdown(paraLines.join(' '))}</p>`);
  }
  return html`<div class=${styles.markdownBody}>${blocks}</div>`;
}

export class DlInspectorAgentspace extends LightElement {
  static properties = {
    handles: {attribute: false},
    active: {type: Boolean},
  };

  declare handles: AppHandles;
  declare active: boolean;
  #space: ConversationAgentspace | null = null;
  /** The Run whose snapshot is currently selected; defaults to the latest snapshot. */
  #selectedRunId: string | null = null;
  #files: readonly AgentspaceFile[] = [];
  #treeExpanded = new Set<string>();
  #filter: TreeFilter = 'all';
  #pickerOpen = false;
  #sliceLoading = false;
  #sliceFailed = false;

  /** Currently previewed file, or null while showing the folder tree. */
  #selectedFile: AgentspaceFile | null = null;
  #fileTab: FileTab = 'preview';
  #rawSource = false;
  #content: AgentspaceFileContent | null = null;
  #contentLoading = false;
  #contentFailed = false;
  #contentAbort: AbortController | null = null;

  /** Parent-snapshot diff state for the selected file. */
  #diff: LineDiffResult | null = null;
  #diffLoading = false;
  #diffFailed = false;
  #diffAbort: AbortController | null = null;

  /** Version history for the selected file. */
  #versions: readonly AgentspaceFileVersion[] = [];
  #historyLoading = false;
  #historyFailed = false;

  /** Pending cross-link target requested before the space finished loading. */
  #pendingTarget: {runId: string | null; relativePath: string} | null = null;

  /** The conversation the shown space belongs to, so a switch reloads instead of re-drawing it. */
  #loadedConversationId: string | null = null;
  #busy = false;
  #failure: string | null = null;
  #confirmReset = false;

  constructor() {
    super();
    this.handles = productionHandles();
    this.active = false;
    new StoreController(this, () => [this.handles.conversations]);
  }

  override connectedCallback(): void {
    super.connectedCallback();
    document.addEventListener('pointerdown', this.#outsidePointerDown, {signal: this.lifetime});
    void this.#load();
  }

  override disconnectedCallback(): void {
    this.#contentAbort?.abort();
    this.#diffAbort?.abort();
    super.disconnectedCallback();
  }

  protected override updated(changed: PropertyValues<this>): void {
    super.updated(changed);
    if (!this.active) return;
    const conversationId = this.handles.conversations.activeConversationId;
    if (changed.has('active') || conversationId !== this.#loadedConversationId) {
      void this.#load();
    }
  }

  /** Re-read the Agentspace when a Run settles so newly saved files appear automatically. */
  refresh(): void {
    if (!this.active) {
      this.#loadedConversationId = null;
      return;
    }
    void this.#load();
  }

  /** Jump straight to a specific file (and optional Run snapshot), e.g. from Agent Traces. */
  async openFileInRun(runId: string | null, relativePath: string): Promise<void> {
    const cleanPath = relativePath.replace(/^\.?\//, '');
    this.#pendingTarget = {runId, relativePath: cleanPath};
    const conversationId = this.handles.conversations.activeConversationId;
    if (conversationId === null) return;
    if (this.#space === null || this.#loadedConversationId !== conversationId) {
      await this.#load();
      return;
    }
    await this.#applyPendingTarget();
  }

  async #applyPendingTarget(): Promise<void> {
    const target = this.#pendingTarget;
    const space = this.#space;
    if (target === null || space === null) return;
    this.#pendingTarget = null;
    const fallbackSnapshot = space.snapshots[0];
    if (fallbackSnapshot === undefined) return;
    const matchRun =
      (target.runId !== null
        ? space.snapshots.find((item) => item.runId === target.runId)
        : undefined)
      ?? fallbackSnapshot;
    if (this.#selectedRunId !== matchRun.runId || this.#files.length === 0) {
      await this.#selectSnapshot(matchRun, {preserveFile: false});
    }
    const found =
      this.#files.find((item) => item.relativePath === target.relativePath)
      ?? this.#files.find((item) => item.relativePath.endsWith(`/${target.relativePath}`));
    if (found) {
      await this.#openFile(found);
    } else {
      requestToast(this, {
        tone: 'receipt',
        message: msg(str`${target.relativePath} is not in this saved copy.`, {
          id: 'inspectorAgentspace.fileMissing',
        }),
      });
    }
  }

  #outsidePointerDown = (event: PointerEvent): void => {
    if (!this.#pickerOpen) return;
    const target = event.target;
    if (target instanceof Node && this.querySelector('[data-snapshot-picker]')?.contains(target)) {
      return;
    }
    this.#pickerOpen = false;
    this.requestUpdate();
  };

  async #load(): Promise<void> {
    const conversationId = this.handles.conversations.activeConversationId;
    this.#loadedConversationId = conversationId;
    this.#confirmReset = false;
    this.#pickerOpen = false;
    if (conversationId === null) {
      this.#space = null;
      this.#clearSnapshotState();
      this.requestUpdate();
      return;
    }
    try {
      const space = await readConversationAgentspace(conversationId, this.lifetime);
      if (!this.isConnected || this.#loadedConversationId !== conversationId) return;
      const wasLatest =
        this.#space === null
        || this.#selectedRunId === null
        || this.#space.snapshots[0]?.runId === this.#selectedRunId;
      this.#space = space;
      this.#failure = null;
      const firstSnapshot = space.snapshots[0];
      if (firstSnapshot === undefined) {
        this.#clearSnapshotState();
      } else {
        const keepCurrent =
          !wasLatest && this.#selectedRunId !== null
            ? space.snapshots.find((item) => item.runId === this.#selectedRunId)
            : undefined;
        const targetSnapshot = keepCurrent ?? firstSnapshot;
        await this.#selectSnapshot(targetSnapshot, {
          preserveFile: this.#selectedFile !== null,
        });
        if (this.#pendingTarget !== null) {
          await this.#applyPendingTarget();
        }
      }
    } catch {
      if (!this.isConnected) return;
      this.#failure = _FAILED;
      this.#space = null;
    }
    this.requestUpdate();
  }

  #clearSnapshotState(): void {
    this.#selectedRunId = null;
    this.#files = [];
    this.#treeExpanded = new Set();
    this.#sliceLoading = false;
    this.#sliceFailed = false;
    this.#closeFile();
  }

  #closeFile(): void {
    this.#contentAbort?.abort();
    this.#contentAbort = null;
    this.#diffAbort?.abort();
    this.#diffAbort = null;
    this.#selectedFile = null;
    this.#fileTab = 'preview';
    this.#rawSource = false;
    this.#content = null;
    this.#contentLoading = false;
    this.#contentFailed = false;
    this.#diff = null;
    this.#diffLoading = false;
    this.#diffFailed = false;
    this.#versions = [];
    this.#historyLoading = false;
    this.#historyFailed = false;
  }

  #currentSnapshot(): AgentspaceSnapshot | null {
    if (this.#space === null || this.#selectedRunId === null) return null;
    return this.#space.snapshots.find((item) => item.runId === this.#selectedRunId) ?? null;
  }

  async #selectSnapshot(
    snapshot: AgentspaceSnapshot,
    options: {preserveFile?: boolean; reopenPath?: string} = {},
  ): Promise<void> {
    const conversationId = this.handles.conversations.activeConversationId;
    if (conversationId === null) return;
    const previousPath = options.reopenPath ?? (options.preserveFile ? this.#selectedFile?.relativePath : undefined);
    this.#selectedRunId = snapshot.runId;
    this.#pickerOpen = false;
    this.#files = [];
    this.#sliceFailed = false;
    this.#sliceLoading = true;
    if (!previousPath) this.#closeFile();
    this.requestUpdate();
    try {
      const detail = await readAgentspaceSnapshot(conversationId, snapshot.runId, this.lifetime);
      if (!this.isConnected || this.#selectedRunId !== snapshot.runId) return;
      this.#files = detail.files;
      const tree = buildAgentspaceTree(detail.files);
      this.#treeExpanded = defaultExpandedDirs(tree, detail.files.length);
      if (previousPath) {
        const match = detail.files.find((item) => item.relativePath === previousPath);
        if (match) {
          this.#sliceLoading = false;
          await this.#openFile(match);
          return;
        }
        this.#closeFile();
      }
    } catch {
      if (this.isConnected && this.#selectedRunId === snapshot.runId) this.#sliceFailed = true;
    } finally {
      if (this.isConnected && this.#selectedRunId === snapshot.runId) {
        this.#sliceLoading = false;
        this.requestUpdate();
      }
    }
  }

  async #openFile(file: AgentspaceFile): Promise<void> {
    const conversationId = this.handles.conversations.activeConversationId;
    const runId = this.#selectedRunId;
    if (conversationId === null || runId === null) return;
    this.#contentAbort?.abort();
    this.#diffAbort?.abort();
    const controller = new AbortController();
    this.#contentAbort = controller;
    this.#selectedFile = file;
    this.#fileTab = 'preview';
    this.#rawSource = false;
    this.#content = null;
    this.#contentLoading = true;
    this.#contentFailed = false;
    this.#diff = null;
    this.#diffLoading = false;
    this.#diffFailed = false;
    this.#versions = [];
    this.#historyLoading = false;
    this.#historyFailed = false;
    this.requestUpdate();

    try {
      const content = await readAgentspaceFileContent(
        conversationId,
        runId,
        file.relativePath,
        controller.signal,
      );
      if (!this.isConnected || this.#contentAbort !== controller) return;
      this.#content = content;
    } catch {
      if (this.isConnected && this.#contentAbort === controller) this.#contentFailed = true;
    } finally {
      if (this.isConnected && this.#contentAbort === controller) {
        this.#contentLoading = false;
        this.requestUpdate();
      }
    }
  }

  async #selectFileTab(tab: FileTab): Promise<void> {
    if (this.#fileTab === tab) return;
    this.#fileTab = tab;
    this.requestUpdate();
    if (tab === 'diff' && this.#diff === null && !this.#diffLoading) {
      await this.#loadDiff();
    } else if (tab === 'versions' && this.#versions.length === 0 && !this.#historyLoading) {
      await this.#loadHistory();
    }
  }

  async #loadDiff(): Promise<void> {
    const conversationId = this.handles.conversations.activeConversationId;
    const snapshot = this.#currentSnapshot();
    const file = this.#selectedFile;
    const currentText = this.#content?.text;
    if (
      conversationId === null
      || snapshot === null
      || snapshot.parentRunId === null
      || file === null
      || currentText === null
      || currentText === undefined
    ) {
      return;
    }
    this.#diffAbort?.abort();
    const controller = new AbortController();
    this.#diffAbort = controller;
    this.#diffLoading = true;
    this.#diffFailed = false;
    this.requestUpdate();
    try {
      const previous = await readAgentspaceFileContent(
        conversationId,
        snapshot.parentRunId,
        file.relativePath,
        controller.signal,
      );
      if (!this.isConnected || this.#diffAbort !== controller) return;
      this.#diff = diffTextLines(previous.text ?? '', currentText);
    } catch {
      if (this.isConnected && this.#diffAbort === controller) this.#diffFailed = true;
    } finally {
      if (this.isConnected && this.#diffAbort === controller) {
        this.#diffLoading = false;
        this.requestUpdate();
      }
    }
  }

  async #loadHistory(): Promise<void> {
    const conversationId = this.handles.conversations.activeConversationId;
    const file = this.#selectedFile;
    if (conversationId === null || file === null) return;
    this.#historyLoading = true;
    this.#historyFailed = false;
    this.requestUpdate();
    try {
      const history = await readAgentspaceFileHistory(
        conversationId,
        file.relativePath,
        this.lifetime,
      );
      if (!this.isConnected || this.#selectedFile?.relativePath !== file.relativePath) return;
      this.#versions = history.versions;
    } catch {
      if (this.isConnected && this.#selectedFile?.relativePath === file.relativePath) {
        this.#historyFailed = true;
      }
    } finally {
      if (this.isConnected && this.#selectedFile?.relativePath === file.relativePath) {
        this.#historyLoading = false;
        this.requestUpdate();
      }
    }
  }

  #backToFiles = (): void => {
    this.#closeFile();
    this.requestUpdate();
  };

  #toggleDir(dirPath: string): void {
    if (this.#treeExpanded.has(dirPath)) this.#treeExpanded.delete(dirPath);
    else this.#treeExpanded.add(dirPath);
    this.requestUpdate();
  }

  async #copyText(value: string, label: string): Promise<void> {
    try {
      await navigator.clipboard.writeText(value);
      requestToast(this, {tone: 'receipt', message: label});
    } catch {
      requestToast(this, {
        tone: 'error',
        message: msg('Could not copy to clipboard.', {id: 'inspectorAgentspace.copyClipboardFailed'}),
      });
    }
  }

  /** Ask the Shell to open this Run in the traces dock. */
  #openTrace(snapshot: AgentspaceSnapshot): void {
    this.dispatchEvent(new CustomEvent<AgentspaceRunOpenDetail>('dl-agentspace-open-run', {
      bubbles: true,
      composed: true,
      detail: {runId: snapshot.runId},
    }));
  }

  #askReset = (): void => {
    this.#confirmReset = true;
    this.requestUpdate();
  };

  #cancelReset = (): void => {
    this.#confirmReset = false;
    this.requestUpdate();
  };

  #reset = async (): Promise<void> => {
    const conversationId = this.handles.conversations.activeConversationId;
    if (conversationId === null || this.#busy) return;
    this.#busy = true;
    try {
      await resetConversationAgentspace(conversationId, this.lifetime);
      if (!this.isConnected) return;
      this.#space = null;
      this.#confirmReset = false;
      this.#clearSnapshotState();
      await this.#load();
    } catch (error) {
      if (!this.isConnected) return;
      const refused = error instanceof ApiError && error.errorKind === 'session_busy';
      requestToast(this, {
        tone: 'error',
        message: refused
          ? msg(_RESET_REFUSED, {id: 'inspectorAgentspace.resetRefused'})
          : msg(_RESET_FAILED, {id: 'inspectorAgentspace.resetFailed'}),
      });
    } finally {
      this.#busy = false;
      if (this.isConnected) this.requestUpdate();
    }
  };

  #changeLabel(change: AgentspaceChange): string {
    if (change === 'added') return msg('added', {id: 'inspectorAgentspace.changeAdded'});
    if (change === 'changed') return msg('changed', {id: 'inspectorAgentspace.changeChanged'});
    return msg('unchanged', {id: 'inspectorAgentspace.changeUnchanged'});
  }

  #fileCount(count: number): string {
    return count === 1
      ? msg('1 file', {id: 'inspectorAgentspace.oneFile'})
      : msg(str`${count} files`, {id: 'inspectorAgentspace.files'});
  }

  #changeChips(changes: AgentspaceChangeCounts): TemplateResult | typeof nothing {
    const chips: TemplateResult[] = [];
    if (changes.added > 0) {
      chips.push(html`
        <span class=${styles.change} data-change="added">
          <span aria-hidden="true">+${changes.added}</span>
          <span class="dl-sr-only">${msg(str`${changes.added} added`, {
            id: 'inspectorAgentspace.added',
          })}</span>
        </span>`);
    }
    if (changes.changed > 0) {
      chips.push(html`
        <span class=${styles.change} data-change="changed">
          <span aria-hidden="true">~${changes.changed}</span>
          <span class="dl-sr-only">${msg(str`${changes.changed} changed`, {
            id: 'inspectorAgentspace.changed',
          })}</span>
        </span>`);
    }
    if (changes.removed > 0) {
      chips.push(html`
        <span class=${styles.change} data-change="removed">
          <span aria-hidden="true">−${changes.removed}</span>
          <span class="dl-sr-only">${msg(str`${changes.removed} removed`, {
            id: 'inspectorAgentspace.removed',
          })}</span>
        </span>`);
    }
    return chips.length === 0 ? nothing : html`<span class=${styles.changes}>${chips}</span>`;
  }

  #branches(space: ConversationAgentspace): TemplateResult | typeof nothing {
    if (space.heads.length <= 1) return nothing;
    return html`
      <section class=${styles.branches} aria-label=${msg(_BRANCHES, {
        id: 'inspectorAgentspace.branchesAria',
      })}>
        <h3 class=${styles.branchesTitle}>${msg(_BRANCHES, {id: 'inspectorAgentspace.branches'})}</h3>
        <ul class=${styles.branchList} role="list">
          ${repeat(space.heads, (head) => head.laneId, (head) => html`
            <li class=${styles.branch}>
              <span class=${styles.branchName}>${head.laneId}</span>
              <span class=${styles.meta}>${msg(str`Run ${runShort(head.headRunId)}`, {
                id: 'inspectorAgentspace.run',
              })}</span>
            </li>
          `)}
        </ul>
      </section>
    `;
  }

  #snapshotToolbar(conversationId: string, space: ConversationAgentspace): TemplateResult | typeof nothing {
    const active = this.#currentSnapshot();
    if (active === null) return nothing;
    const isLatest = space.snapshots[0]?.runId === active.runId;
    const days: {label: string; snapshots: AgentspaceSnapshot[]}[] = [];
    for (const snapshot of space.snapshots) {
      const label = dayLabel(snapshot.createdAt);
      const day = days.at(-1);
      if (day !== undefined && day.label === label) day.snapshots.push(snapshot);
      else days.push({label, snapshots: [snapshot]});
    }
    const zipHref = agentspaceArchiveUrl(conversationId, active.runId);
    return html`
      <div class=${styles.toolbar}>
        <div class=${styles.pickerAnchor} data-snapshot-picker>
          <button
            type="button"
            class=${styles.pickerTrigger}
            data-snapshot-trigger
            aria-haspopup="listbox"
            aria-expanded=${this.#pickerOpen ? 'true' : 'false'}
            @click=${() => {
              this.#pickerOpen = !this.#pickerOpen;
              this.requestUpdate();
            }}
          >
            <span class=${styles.pickerTitle}>
              <span class=${styles.runLabel}>${msg(str`Run ${runShort(active.runId)}`, {
                id: 'inspectorAgentspace.run',
              })}</span>
              ${isLatest ? html`<span class="dl-tag">${msg('Latest', {
                id: 'inspectorAgentspace.latest',
              })}</span>` : nothing}
            </span>
            <span class=${styles.pickerMeta}>
              <span class=${styles.meta}>${dayLabel(active.createdAt)} ${timeOfDay(active.createdAt, getLocale())}</span>
              <span class=${styles.meta}>· ${this.#fileCount(active.fileCount)}</span>
              ${this.#changeChips(active.changes)}
            </span>
            ${icon('chevron-down', {size: 'xs', className: styles.pickerCaret})}
          </button>
          ${this.#pickerOpen ? html`
            <div
              class="dl-popover dl-anchored ${styles.pickerPopover}"
              role="listbox"
              aria-label=${msg('Saved copies', {id: 'inspectorAgentspace.snapshotsAria'})}
            >
              ${days.map((day) => html`
                <section class=${styles.pickerDay}>
                  <h4 class=${styles.pickerDayLabel}>${day.label}</h4>
                  <ul class=${styles.pickerList} role="list">
                    ${repeat(day.snapshots, (item) => item.runId, (item) => {
                      const selected = item.runId === active.runId;
                      return html`
                        <li>
                          <button
                            type="button"
                            class=${styles.pickerOption}
                            role="option"
                            aria-selected=${selected ? 'true' : 'false'}
                            @click=${() => void this.#selectSnapshot(item)}
                          >
                            <span class=${styles.clock}>${timeOfDay(item.createdAt, getLocale())}</span>
                            <span class=${styles.pickerOptionMain}>
                              <span class=${styles.runLabel}>${msg(str`Run ${runShort(item.runId)}`, {
                                id: 'inspectorAgentspace.run',
                              })}</span>
                              <span class=${styles.meta}>${this.#fileCount(item.fileCount)}</span>
                            </span>
                            ${this.#changeChips(item.changes)}
                          </button>
                        </li>
                      `;
                    })}
                  </ul>
                </section>
              `)}
            </div>
          ` : nothing}
        </div>
        <div class=${styles.toolbarActions}>
          <button
            type="button"
            class="dl-text-action"
            data-open-trace
            @click=${() => this.#openTrace(active)}
          >
            ${icon('open-external', {size: 'xs'})}${msg('Traces', {
              id: 'inspectorAgentspace.openTraceShort',
            })}
          </button>
          <a class="dl-text-action" href=${zipHref} download data-download-zip>
            ${icon('download', {size: 'xs'})}${msg('ZIP', {
              id: 'inspectorAgentspace.downloadZip',
            })}
          </a>
        </div>
      </div>
    `;
  }

  #treeNodeRow(node: AgentspaceTreeNode, depth: number): TemplateResult {
    const indent = `${depth * 0.85}rem`;
    if (node.kind === 'dir') {
      const expanded = this.#treeExpanded.has(node.path);
      return html`
        <li>
          <button
            type="button"
            class=${styles.dirRow}
            style=${`padding-inline-start: calc(var(--space-inline) + ${indent})`}
            aria-expanded=${expanded ? 'true' : 'false'}
            @click=${() => this.#toggleDir(node.path)}
          >
            ${icon('disclosure', {size: 'xs', className: styles.treeDisclosure})}
            ${icon('files', {size: 'xs', className: styles.folderIcon})}
            <span class=${styles.dirName} title=${node.path}>${node.name}</span>
            ${node.hasChanges ? html`<span class=${styles.dirChangeDot} aria-hidden="true"></span>` : nothing}
            <span class=${styles.size}>${node.fileCount}</span>
          </button>
          ${expanded ? html`
            <ul class=${styles.fileList} role="list">
              ${node.children.map((child) => this.#treeNodeRow(child, depth + 1))}
            </ul>
          ` : nothing}
        </li>
      `;
    }
    const {file} = node;
    return html`
      <li>
        <button
          type="button"
          class=${styles.fileRow}
          style=${`padding-inline-start: calc(var(--space-inline) + ${indent})`}
          data-change=${file.change}
          data-file-path=${file.relativePath}
          @click=${() => void this.#openFile(file)}
        >
          <span class=${styles.marker} aria-hidden="true"></span>
          <span class=${styles.path} title=${file.relativePath}>${node.name}</span>
          <span class=${styles.size}>${formatFileSize(file.sizeBytes)}</span>
        </button>
      </li>
    `;
  }

  #explorerBody(snapshot: AgentspaceSnapshot): TemplateResult {
    if (this.#sliceFailed) {
      return html`<p class="dl-note ${styles.quiet}" role="alert">${msg(_COPY_FAILED, {
        id: 'inspectorAgentspace.copyFailed',
      })}</p>`;
    }
    if (this.#sliceLoading) {
      return html`<p class="dl-note ${styles.quiet}" role="status">${msg(_READING_COPY, {
        id: 'inspectorAgentspace.readingCopy',
      })}</p>`;
    }
    if (this.#files.length === 0) {
      return html`<p class="dl-note ${styles.quiet}">${msg(_NO_FILES, {
        id: 'inspectorAgentspace.noFiles',
      })}</p>`;
    }
    const changedFiles = this.#files.filter((item) => item.change !== 'unchanged');
    const shownFiles = this.#filter === 'changed' ? changedFiles : this.#files;
    const tree = buildAgentspaceTree(shownFiles);

    return html`
      <div class=${styles.explorerMeta}>
        <div class="dl-tabs" role="tablist" aria-label=${msg('Filter files', {
          id: 'inspectorAgentspace.filterAria',
        })}>
          <button
            type="button"
            class="dl-tab"
            role="tab"
            aria-selected=${this.#filter === 'all' ? 'true' : 'false'}
            @click=${() => {
              this.#filter = 'all';
              this.requestUpdate();
            }}
          >
            ${msg(str`All (${this.#files.length})`, {id: 'inspectorAgentspace.filterAll'})}
          </button>
          <button
            type="button"
            class="dl-tab"
            role="tab"
            aria-selected=${this.#filter === 'changed' ? 'true' : 'false'}
            @click=${() => {
              this.#filter = 'changed';
              this.requestUpdate();
            }}
          >
            ${msg(str`Changed (${changedFiles.length})`, {id: 'inspectorAgentspace.filterChanged'})}
          </button>
        </div>
      </div>
      ${snapshot.changes.removed === 0 ? nothing : html`
        <p class="dl-note ${styles.removedNote}">${snapshot.changes.removed === 1
          ? msg('1 file was removed in this Run.', {id: 'inspectorAgentspace.oneRemoved'})
          : msg(str`${snapshot.changes.removed} files were removed in this Run.`, {
            id: 'inspectorAgentspace.removedFiles',
          })}</p>`}
      ${shownFiles.length === 0
        ? html`<p class="dl-note ${styles.quiet}">${msg(_NO_CHANGED, {
          id: 'inspectorAgentspace.noChanged',
        })}</p>`
        : html`
          <section class=${styles.treeBox} aria-label=${msg(str`Files saved by Run ${runShort(snapshot.runId)}`, {
            id: 'inspectorAgentspace.filesAria',
          })}>
            <ul class=${styles.fileList} role="list">
              ${tree.map((node) => this.#treeNodeRow(node, 0))}
            </ul>
          </section>
        `}
    `;
  }

  #codeWithLineNumbers(text: string): TemplateResult {
    const lines = text.replace(/\r\n/g, '\n').split('\n');
    return html`
      <div class=${styles.codeScroll}>
        <table class=${styles.codeTable}>
          <tbody>
            ${lines.map((line, index) => html`
              <tr>
                <td class=${styles.lineNum} aria-hidden="true">${index + 1}</td>
                <td class=${styles.lineText}>${line === '' ? ' ' : line}</td>
              </tr>
            `)}
          </tbody>
        </table>
      </div>
    `;
  }

  #renderPreviewBody(file: AgentspaceFile, content: AgentspaceFileContent): TemplateResult {
    const kind: AgentspacePreviewKind = agentspacePreviewKind(
      file.relativePath,
      content.mediaType,
      content.isText,
    );
    const text = content.text ?? '';
    const truncatedBanner = content.truncated
      ? html`<p class="dl-note ${styles.quiet}">${msg(
        'Showing the first 512 KB of this file. Download it to inspect the full contents.',
        {id: 'inspectorAgentspace.truncatedNotice'},
      )}</p>`
      : nothing;

    if (kind === 'image') {
      return html`
        <div class=${styles.imageStage}>
          <img class=${styles.previewImage} src=${content.url} alt=${file.relativePath} />
        </div>
      `;
    }
    if (kind === 'binary') {
      return html`
        <div class=${styles.binaryCard}>
          <p class=${styles.binaryMeta}>${content.mediaType} · ${formatFileSize(content.totalBytes)}</p>
          <a class="dl-btn" href=${content.downloadUrl} download>
            ${icon('download', {size: 'xs'})}${msg('Download file', {
              id: 'inspectorAgentspace.downloadFile',
            })}
          </a>
        </div>
      `;
    }
    if (kind === 'markdown') {
      return html`
        ${truncatedBanner}
        <div class=${styles.previewSubbar}>
          <button
            type="button"
            class="dl-text-action"
            data-toggle-raw
            @click=${() => {
              this.#rawSource = !this.#rawSource;
              this.requestUpdate();
            }}
          >
            ${this.#rawSource
              ? msg('Rendered view', {id: 'inspectorAgentspace.renderedView'})
              : msg('Raw source', {id: 'inspectorAgentspace.rawSource'})}
          </button>
        </div>
        ${this.#rawSource ? this.#codeWithLineNumbers(text) : renderSafeMarkdown(text)}
      `;
    }
    if (kind === 'html') {
      return html`
        ${truncatedBanner}
        <div class=${styles.previewSubbar}>
          <button
            type="button"
            class="dl-text-action"
            data-toggle-raw
            @click=${() => {
              this.#rawSource = !this.#rawSource;
              this.requestUpdate();
            }}
          >
            ${this.#rawSource
              ? msg('Sandboxed preview', {id: 'inspectorAgentspace.sandboxedPreview'})
              : msg('Raw source', {id: 'inspectorAgentspace.rawSource'})}
          </button>
        </div>
        ${this.#rawSource
          ? this.#codeWithLineNumbers(text)
          : html`<dl-active-artifact-frame
              class=${styles.htmlFrame}
              .source=${text}
              .active=${false}
              .label=${file.relativePath}
            ></dl-active-artifact-frame>`}
      `;
    }
    if (kind === 'csv' || kind === 'tsv') {
      const parsed = parseCsvPreview(text, {delimiter: kind === 'tsv' ? '\t' : ','});
      return html`
        ${truncatedBanner}
        <div class=${styles.tableScroll}>
          <table class=${styles.csvTable}>
            ${parsed.headers.length === 0 ? nothing : html`
              <thead>
                <tr>${parsed.headers.map((head) => html`<th>${head}</th>`)}</tr>
              </thead>
            `}
            <tbody>
              ${parsed.rows.map((row) => html`
                <tr>${row.map((cell) => html`<td>${cell}</td>`)}</tr>
              `)}
            </tbody>
          </table>
        </div>
        ${parsed.truncated ? html`<p class="dl-note ${styles.quiet}">${msg(
          'Showing the first 120 rows. Download the file to see all rows.',
          {id: 'inspectorAgentspace.csvTruncated'},
        )}</p>` : nothing}
      `;
    }
    if (kind === 'json') {
      return html`${truncatedBanner}${this.#codeWithLineNumbers(formatJsonPreview(text))}`;
    }
    return html`${truncatedBanner}${this.#codeWithLineNumbers(text)}`;
  }

  #renderDiffTab(): TemplateResult {
    if (this.#diffLoading) {
      return html`<p class="dl-note ${styles.quiet}" role="status">${msg('Comparing with previous copy…', {
        id: 'inspectorAgentspace.loadingDiff',
      })}</p>`;
    }
    if (this.#diffFailed) {
      return html`<p class="dl-note ${styles.quiet}" role="alert">${msg('Could not load the previous copy to diff.', {
        id: 'inspectorAgentspace.diffFailed',
      })}</p>`;
    }
    const diff = this.#diff;
    if (diff === null) return html``;
    if (diff.tooLarge) {
      return html`<p class="dl-note ${styles.quiet}">${msg(
        'This file is too large for an inline diff. Download both copies to compare locally.',
        {id: 'inspectorAgentspace.diffTooLarge'},
      )}</p>`;
    }
    const blocks = collapseDiffHunks(diff.lines);
    return html`
      <div class=${styles.diffSummary}>
        <span class=${styles.change} data-change="added">+${diff.added}</span>
        <span class=${styles.change} data-change="removed">−${diff.removed}</span>
      </div>
      <div class=${styles.codeScroll}>
        <table class=${styles.diffTable}>
          <tbody>
            ${blocks.map((block) => {
              if (block.kind === 'skip') {
                return html`
                  <tr class=${styles.diffSkip}>
                    <td colspan="4">${msg(str`⋯ ${block.count} unchanged lines ⋯`, {
                      id: 'inspectorAgentspace.diffSkipped',
                    })}</td>
                  </tr>
                `;
              }
              const {line} = block;
              const sign = line.kind === 'add' ? '+' : line.kind === 'del' ? '−' : ' ';
              return html`
                <tr class=${styles.diffRow} data-diff=${line.kind}>
                  <td class=${styles.lineNum}>${line.oldLine ?? ''}</td>
                  <td class=${styles.lineNum}>${line.newLine ?? ''}</td>
                  <td class=${styles.diffSign}>${sign}</td>
                  <td class=${styles.lineText}>${line.text === '' ? ' ' : line.text}</td>
                </tr>
              `;
            })}
          </tbody>
        </table>
      </div>
    `;
  }

  #renderVersionsTab(file: AgentspaceFile): TemplateResult {
    if (this.#historyLoading) {
      return html`<p class="dl-note ${styles.quiet}" role="status">${msg(_READING_HISTORY, {
        id: 'inspectorAgentspace.readingHistory',
      })}</p>`;
    }
    if (this.#historyFailed) {
      return html`<p class="dl-note ${styles.quiet}" role="alert">${msg(_HISTORY_FAILED, {
        id: 'inspectorAgentspace.historyFailed',
      })}</p>`;
    }
    if (this.#versions.length === 0) {
      return html`<p class="dl-note ${styles.quiet}">${msg(_NO_HISTORY, {
        id: 'inspectorAgentspace.noHistory',
      })}</p>`;
    }
    return html`
      <p class=${styles.lede}>${msg(_HISTORY_LEDE, {id: 'inspectorAgentspace.historyLede'})}</p>
      <ol class=${styles.historyList} role="list">
        ${repeat(this.#versions, (version) => version.runId, (version) => {
          const isCurrent = version.runId === this.#selectedRunId;
          const targetSnapshot = this.#space?.snapshots.find((item) => item.runId === version.runId);
          return html`
            <li>
              <button
                type="button"
                class=${styles.versionButton}
                ?disabled=${targetSnapshot === undefined || isCurrent}
                @click=${() => {
                  if (targetSnapshot) {
                    void this.#selectSnapshot(targetSnapshot, {reopenPath: file.relativePath});
                  }
                }}
              >
                <span class=${styles.rail}>
                  <span class=${styles.when}>${dayLabel(version.createdAt)}</span>
                  <span class=${styles.clock}>${timeOfDay(version.createdAt, getLocale())}</span>
                </span>
                <span class=${styles.versionBody}>
                  <span class=${styles.runLabel}>${msg(str`Run ${runShort(version.runId)}`, {
                    id: 'inspectorAgentspace.run',
                  })}</span>
                  <span class="dl-tag ${styles.badge}" data-change=${version.change}>${
                    this.#changeLabel(version.change)
                  }</span>
                  <span class=${styles.meta}>${formatFileSize(version.sizeBytes)}</span>
                </span>
              </button>
            </li>
          `;
        })}
      </ol>
    `;
  }

  #fileGrain(file: AgentspaceFile): TemplateResult {
    const snapshot = this.#currentSnapshot();
    const canDiff =
      snapshot?.parentRunId !== null
      && snapshot?.parentRunId !== undefined
      && file.change === 'changed'
      && this.#content?.isText === true
      && this.#content.text !== null;
    const downloadUrl = this.#content?.downloadUrl
      ?? (this.handles.conversations.activeConversationId && this.#selectedRunId
        ? agentspaceArchiveUrl(this.handles.conversations.activeConversationId, this.#selectedRunId)
        : '');

    return html`
      <div class=${styles.panel}>
        <div class=${styles.grainHeader}>
          <div class=${styles.grainTopBar}>
            <button type="button" class="dl-text-action" data-back @click=${this.#backToFiles}>
              ${icon('previous', {size: 'xs'})}${msg('Back to files', {
                id: 'inspectorAgentspace.backToFiles',
              })}
            </button>
            <div class=${styles.grainActions}>
              <button
                type="button"
                class="dl-text-action"
                data-copy-path
                @click=${() => void this.#copyText(
                  file.relativePath,
                  msg('Path copied.', {id: 'inspectorAgentspace.pathCopied'}),
                )}
              >
                ${msg('Copy path', {id: 'inspectorAgentspace.copyPath'})}
              </button>
              ${this.#content?.text !== null && this.#content?.text !== undefined ? html`
                <button
                  type="button"
                  class="dl-text-action"
                  data-copy-content
                  @click=${() => void this.#copyText(
                    this.#content?.text ?? '',
                    msg('Content copied.', {id: 'inspectorAgentspace.contentCopied'}),
                  )}
                >
                  ${msg('Copy', {id: 'inspectorAgentspace.copyContent'})}
                </button>
              ` : nothing}
              ${this.#content ? html`
                <a class="dl-text-action" href=${downloadUrl} download data-download-file>
                  ${icon('download', {size: 'xs'})}${msg('Download', {
                    id: 'inspectorAgentspace.download',
                  })}
                </a>
              ` : nothing}
            </div>
          </div>
          <div class=${styles.grainPathRow}>
            <span class=${styles.grainPath}>${file.relativePath}</span>
            <span class="dl-tag ${styles.badge}" data-change=${file.change}>${
              this.#changeLabel(file.change)
            }</span>
            <span class=${styles.meta}>${formatFileSize(file.sizeBytes)}</span>
          </div>
        </div>

        <div class="dl-tabs" role="tablist" aria-label=${msg('File inspection mode', {
          id: 'inspectorAgentspace.fileTabsAria',
        })}>
          <button
            type="button"
            class="dl-tab"
            role="tab"
            aria-selected=${this.#fileTab === 'preview' ? 'true' : 'false'}
            @click=${() => void this.#selectFileTab('preview')}
          >
            ${msg('Preview', {id: 'inspectorAgentspace.tabPreview'})}
          </button>
          ${canDiff ? html`
            <button
              type="button"
              class="dl-tab"
              role="tab"
              aria-selected=${this.#fileTab === 'diff' ? 'true' : 'false'}
              @click=${() => void this.#selectFileTab('diff')}
            >
              ${msg('Diff', {id: 'inspectorAgentspace.tabDiff'})}
            </button>
          ` : nothing}
          <button
            type="button"
            class="dl-tab"
            role="tab"
            aria-selected=${this.#fileTab === 'versions' ? 'true' : 'false'}
            @click=${() => void this.#selectFileTab('versions')}
          >
            ${msg('Versions', {id: 'inspectorAgentspace.tabVersions'})}
          </button>
        </div>

        ${this.#fileTab === 'preview'
          ? this.#contentLoading
            ? html`<p class="dl-note ${styles.quiet}" role="status">${msg('Reading file…', {
              id: 'inspectorAgentspace.readingFile',
            })}</p>`
            : this.#contentFailed || this.#content === null
              ? html`<p class="dl-note ${styles.quiet}" role="alert">${msg('This file could not be read.', {
                id: 'inspectorAgentspace.fileReadFailed',
              })}</p>`
              : this.#renderPreviewBody(file, this.#content)
          : this.#fileTab === 'diff'
            ? this.#renderDiffTab()
            : this.#renderVersionsTab(file)}
      </div>
    `;
  }

  #resetSection(): TemplateResult {
    if (this.#confirmReset) {
      return html`
        <div class=${styles.reset}>
          <p class=${styles.resetNote}>${msg(_RESET_NOTE, {
            id: 'inspectorAgentspace.resetNote',
          })}</p>
          <div class=${styles.resetActions}>
            <button type="button" class="dl-text-action ${styles.confirmReset}"
                    data-confirm-reset ?disabled=${this.#busy} @click=${this.#reset}>
              ${msg(_RESET_CONFIRM, {id: 'inspectorAgentspace.confirmReset'})}
            </button>
            <button type="button" class="dl-text-action" data-cancel-reset
                    @click=${this.#cancelReset}>${msg(_CANCEL, {
                      id: 'inspectorAgentspace.cancelReset',
                    })}</button>
          </div>
        </div>
      `;
    }
    return html`
      <div class=${styles.reset}>
        <button type="button" class="dl-text-action ${styles.resetAction}" data-reset
                ?disabled=${this.#busy} @click=${this.#askReset}>
          ${icon('remove', {size: 'xs'})}${msg(_RESET, {id: 'inspectorAgentspace.reset'})}
        </button>
      </div>
    `;
  }

  #failedState(): TemplateResult {
    return html`
      <div class=${styles.panel}>
        <p class=${styles.failed} role="alert">${msg(_FAILED, {
          id: 'inspectorAgentspace.failed',
        })}</p>
        <button type="button" class="dl-text-action" data-retry @click=${() => void this.#load()}>
          ${msg(_RETRY, {id: 'inspectorAgentspace.retry'})}
        </button>
      </div>
    `;
  }

  protected override render(): TemplateResult {
    const conversationId = this.handles.conversations.activeConversationId;
    if (conversationId === null) {
      return html`<div class=${styles.panel}><p class="dl-note ${styles.quiet}">${msg(
        _NO_CONVERSATION,
        {id: 'inspectorAgentspace.noConversation'},
      )}</p></div>`;
    }
    if (this.#failure !== null) return this.#failedState();
    if (this.#selectedFile !== null) return this.#fileGrain(this.#selectedFile);
    const space = this.#space;
    if (space === null) {
      return html`<div class=${styles.panel}><p class="dl-note ${styles.quiet}" role="status">${
        msg(_LOADING, {id: 'inspectorAgentspace.loading'})
      }</p></div>`;
    }
    const active = this.#currentSnapshot();
    return html`
      <div class=${styles.panel}>
        ${this.#branches(space)}
        ${space.snapshots.length === 0 || active === null
          ? html`<p class="dl-note ${styles.quiet}">${msg(_EMPTY, {
            id: 'inspectorAgentspace.empty',
          })}</p>`
          : html`
            ${this.#snapshotToolbar(conversationId, space)}
            ${this.#explorerBody(active)}
            ${this.#resetSection()}
          `}
      </div>
    `;
  }
}

customElements.define('dl-inspector-agentspace', DlInspectorAgentspace);

declare global {
  interface HTMLElementTagNameMap {
    'dl-inspector-agentspace': DlInspectorAgentspace;
  }

  interface HTMLElementEventMap {
    'dl-agentspace-open-run': CustomEvent<AgentspaceRunOpenDetail>;
  }
}
