// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {msg, str} from '@lit/localize';
import {html, nothing, type PropertyValues, type TemplateResult} from 'lit';
import {createRef, ref, type Ref} from 'lit/directives/ref.js';
import {repeat} from 'lit/directives/repeat.js';
import {
  deleteFilesRequest,
  getFilePanel,
  uploadFileBatch,
  type WebFilePanelSnapshot,
} from '../api/files.ts';
import {icon} from '../design-system/index.ts';
import {CorpusRunTracker, type TrackedCorpusRun} from '../lib/corpus-run-tracker.ts';
import {ApiError} from '../api/wire.ts';
import {authRefusal, isAbortError, refusalText} from '../lib/errors.ts';
import {LightElement, StoreController} from '../lib/lit-host.ts';
import {catalogText, localizedText, type LocalizedText} from '../lib/localized-text.ts';
import {KeysetPager} from '../lib/paged.ts';
import {type AppHandles, productionHandles } from '../stores/app-handles.ts';
import {withRelativePath} from './folder-upload.ts';
import {modalResult, publishModalState, showOwnedModal} from './modal.ts';
import {deleteWorkspaceRequest, resetWorkspaceRequest} from '../api/workspaces.ts';
import {requestToast} from './toast-request.ts';
import {corpusRepairNotice, resumeRepairLabel, resumeRepairResult} from './corpus-repair.ts';
import {loadOlderControl} from './load-older.ts';
import './failed-file-recovery.ts';
import fileStyles from '../styles/inspector-files.module.css';
import type {DlFailedFileRecovery} from './failed-file-recovery.ts';
import {InspectorFilesSession} from './inspector-files-session.ts';

/** One destructive Workspace action awaiting typed confirmation. */
interface WorkspaceActionIntent {
  kind: 'reset' | 'delete';
  workspace: string;
}

function uploadLabel(files: readonly File[], label?: string | null): string {
  if (label) return label;
  return files.length === 1
    ? files[0].name
    : msg(str`${files.length} files`, {id: 'inspectorFiles.nFiles'});
}

/** File-management content, async work, and upload intent owned by the Inspector. */
export class DlInspectorFiles extends LightElement {
  static properties = {
    handles: {attribute: false},
    active: {attribute: false},
    snapshot: {state: true},
    loading: {state: true},
    error: {state: true},
    uploading: {state: true},
    acceptedFiles: {state: true},
    actionIntent: {state: true},
    actionPending: {state: true},
    actionConfirmed: {state: true},
    fileFilter: {state: true},
    selectMode: {state: true},
    selectedPaths: {state: true},
  };

  declare handles: AppHandles;
  declare active: boolean;
  declare snapshot: WebFilePanelSnapshot | null;
  declare loading: boolean;
  declare error: LocalizedText | null;
  declare uploading: boolean;
  declare acceptedFiles: number;

  declare actionIntent: WorkspaceActionIntent | null;
  declare actionPending: boolean;
  declare actionConfirmed: boolean;
  declare fileFilter: string;
  declare selectMode: boolean;
  declare selectedPaths: ReadonlySet<string>;
  #actionReturnFocus: HTMLElement | null = null;
  /** The accepted Workspace Delete Run this panel is still tracking. */
  #deleteRunId: string | null = null;

  #workspace = '';
  /** A list refresh asked for while a mutation held the request slot. */
  #reloadDeferred = false;
  readonly #session = new InspectorFilesSession();
  readonly #tracker = new CorpusRunTracker({
    onChange: () => { this.requestUpdate(); },
    onSettled: (run) => { void this.#mutationSettled(run); },
    onLost: (error) => { void this.#mutationLost(error); },
  });
  readonly #olderFiles = new KeysetPager<WebFilePanelSnapshot>(async (cursor, signal) => {
    const workspace = this.#workspace;
    const page = await getFilePanel(workspace, cursor, signal);
    // A page of another Workspace must never join this list.
    if (page.workspace !== workspace) throw new Error('older file page changed workspace identity');
    return page;
  }, () => { this.requestUpdate(); });
  #appendedFiles = 0;
  #restoreOlderFocus = false;
  #deleteTrigger: HTMLElement | null = null;
  readonly #workspaceActionDialogRef: Ref<HTMLDialogElement> = createRef();
  readonly #workspaceActionConfirmInputRef: Ref<HTMLInputElement> = createRef();
  readonly #deleteFileDialogRef: Ref<HTMLDialogElement> = createRef();
  readonly #deleteFileTitleRef: Ref<HTMLElement> = createRef();
  readonly #deleteFileMessageRef: Ref<HTMLElement> = createRef();
  readonly #fileListRef: Ref<HTMLElement> = createRef();
  readonly #fileInputRef: Ref<HTMLInputElement> = createRef();
  readonly #folderInputRef: Ref<HTMLInputElement> = createRef();
  readonly #failedFileRecoveryRef: Ref<DlFailedFileRecovery> = createRef();

  constructor() {
    super();
    this.handles = productionHandles();
    this.active = false;
    this.snapshot = null;
    this.loading = true;
    this.error = null;
    this.uploading = false;
    this.acceptedFiles = 0;
    this.actionIntent = null;
    this.actionPending = false;
    this.actionConfirmed = false;
    this.fileFilter = '';
    this.selectMode = false;
    this.selectedPaths = new Set();
    this.#workspace = this.handles.ingest.workspace;
    /** Store reads: this.handles.ingest.workspace. */
    new StoreController(this, () => [this.handles.ingest]);
  }

  override connectedCallback(): void {
    super.connectedCallback();
    if (this.active) queueMicrotask(() => { void this.reload(); });
  }

  override disconnectedCallback(): void {
    this.pause();
    super.disconnectedCallback();
  }

  /** A panel that opens, or whose Workspace changes, starts loading before the render that shows it, so
   *  that render already says Loading and the state it sets does not draw a second time. */
  protected override willUpdate(changed: PropertyValues<this>): void {
    if (changed.has('active')) {
      if (this.active) void this.reload();
      else this.pause();
    }
    const workspace = this.handles.ingest.workspace;
    if (this.active && workspace !== this.#workspace && this.isConnected) {
      void this.reload();
    }
  }

  get hasActiveMutation(): boolean {
    return this.#session.mutating || this.#tracker.resuming;
  }

  /** The accepted Corpus Mutation this panel follows, kept after it settles. */
  get mutationRun(): TrackedCorpusRun | null {
    return this.#tracker.run;
  }

  get #deletingWorkspace(): boolean {
    return this.#deleteRunId !== null
      && this.mutationRun?.runId === this.#deleteRunId
      && this.#tracker.active;
  }

  async reload(showLoading = true): Promise<void> {
    const workspace = this.handles.ingest.workspace;
    this.#reloadDeferred = false;
    this.#invalidateOlderFiles();
    if (workspace !== this.#workspace) {
      // Hide the old Workspace before any new-Workspace I/O. A failed load must
      // never leave actionable rows from the previously selected Workspace.
      this.#workspaceActionDialogRef.value?.close();
      this.snapshot = null;
      this.#olderFiles.reset(null);
      this.acceptedFiles = 0;
      this.#tracker.clear();
      this.#deleteRunId = null;
      this.fileFilter = '';
      this.selectMode = false;
      this.selectedPaths = new Set();
    }
    this.#workspace = workspace;
    this.uploading = false;
    const signal = this.#session.startRequest();
    if (showLoading) this.loading = true;
    this.error = null;
    try {
      const snapshot = await getFilePanel(workspace, null, signal);
      if (!this.#isCurrent(signal, workspace)) return;
      if (snapshot.workspace !== workspace) {
        throw new Error('file panel response changed workspace identity');
      }
      this.snapshot = snapshot;
      this.#olderFiles.reset(snapshot.nextCursor);
      if (!this.#tracker.active) this.acceptedFiles = 0;
      if (this.selectMode) {
        if (snapshot.files.length <= 1) {
          this.selectMode = false;
          this.selectedPaths = new Set();
        } else {
          const valid = new Set(snapshot.files.map((file) => file.filePath));
          this.selectedPaths = new Set([...this.selectedPaths].filter((path) => valid.has(path)));
        }
      }
    } catch (error) {
      if (
        isAbortError(error)
        || !this.#isCurrent(signal, workspace)
      ) return;
      // Keep the workspace transition fail closed even when a transport ignores
      // AbortSignal and resolves an invalidated request later.
      if (this.snapshot?.workspace !== workspace) {
        this.snapshot = null;
        this.#olderFiles.reset(null);
      }
      this.error = refusalText(
        error,
        catalogText('Failed to load files.', 'inspectorFiles.loadFailed'),
      );
    } finally {
      if (this.#session.finishRequest(signal)) {
        this.loading = false;
        if (this.active && this.isConnected) this.#tracker.wake();
      }
    }
  }

  loadOlderFiles(): Promise<void> {
    if (
      this.loading || this.#session.requestBusy || !this.active
      || this.snapshot?.workspace !== this.handles.ingest.workspace
    ) return Promise.resolve();
    return this.#olderFiles.loadNext((older) => {
      const current = this.snapshot;
      if (!current) return;
      const paths = new Set(current.files.map((file) => file.filePath));
      const appended = older.files.filter((file) => {
        if (paths.has(file.filePath)) return false;
        paths.add(file.filePath);
        return true;
      });
      this.snapshot = {
        ...current,
        files: [...current.files, ...appended],
        nextCursor: older.nextCursor,
      };
      this.#appendedFiles = appended.length;
      if (older.nextCursor === null && this.#restoreOlderFocus) {
        this.#restoreOlderFocus = false;
        void this.updateComplete.then(() => {
          this.#fileListRef.value?.focus({preventScroll: true});
        });
      }
    });
  }

  async upload(files: readonly File[], label?: string | null): Promise<void> {
    if (files.length === 0) return;
    if (this.#deletingWorkspace) {
      requestToast(this, {
        tone: 'error',
        message: msg('This workspace is being deleted.', {id: 'inspectorFiles.uploadWhileDeleting'}),
      });
      return;
    }
    const workspace = this.handles.ingest.workspace;
    if (!this.handles.workspaces.changes(workspace).includes('ingest')) {
      requestToast(this, {tone: 'error', message: localizedText(authRefusal(403))});
      return;
    }
    this.#invalidateOlderFiles();
    this.#workspace = workspace;
    const signal = this.#session.startRequest();
    this.#session.beginMutation();
    // A followed Run settling now would reload the list and abort this request.
    this.#tracker.pause();
    let followed = false;
    this.uploading = true;
    this.error = null;
    const name = uploadLabel(files, label);
    requestToast(this, {message: msg(str`Uploading ${name}...`, {id: 'inspectorFiles.uploadingToast'})});
    try {
      const receipt = await uploadFileBatch(workspace, files, signal);
      if (!this.#isCurrent(signal, workspace)) return;
      this.acceptedFiles = receipt.fileCount ?? files.length;
      requestToast(this, {
        message: msg('Files received — Corpus update accepted', {id: 'inspectorFiles.filesReceived'}),
      });
      this.#tracker.follow(receipt);
      followed = true;
    } catch (error) {
      if (
        isAbortError(error)
        || !this.#isCurrent(signal, workspace)
      ) return;
      const message = refusalText(
        error,
        catalogText('Upload failed.', 'inspectorFiles.uploadFailed'),
      );
      this.error = message;
      requestToast(this, {tone: 'error', message: localizedText(message)});
    } finally {
      this.#session.finishMutation();
      if (this.#session.finishRequest(signal)) {
        this.uploading = false;
        this.loading = false;
      }
      if (!followed) this.#resumeFollowing();
      this.#reloadIfDeferred();
    }
  }

  pause(): void {
    this.#workspaceActionDialogRef.value?.close();
    this.#actionClosed();
    this.#invalidateOlderFiles();
    this.#session.pause();
    this.#tracker.pause();
    this.uploading = false;
  }

  async #deleteFile(filePath: string): Promise<void> {
    if (!filePath) return;
    await this.#deleteFiles([filePath], false);
  }

  async #deleteFiles(filePaths: readonly string[], fromSelectMode = false): Promise<void> {
    const paths = [...new Set(filePaths.filter(Boolean))];
    if (paths.length === 0) return;
    const dialog = this.#deleteFileDialogRef.value;
    const title = this.#deleteFileTitleRef.value;
    const message = this.#deleteFileMessageRef.value;
    if (!dialog || !title || !message) return;
    if (paths.length === 1) {
      const filename = paths[0].split('/').pop() || paths[0];
      title.textContent = msg('Delete file', {id: 'inspectorFiles.deleteTitle'});
      message.textContent = msg(
        str`${filename} will be permanently removed from this workspace.`,
        {id: 'inspectorFiles.deleteNotice'},
      );
    } else {
      title.textContent = msg(
        str`Delete ${paths.length} files?`,
        {id: 'inspectorFiles.deleteMultipleTitle'},
      );
      message.textContent = msg(
        str`${paths.length} files will be permanently removed from this workspace.`,
        {id: 'inspectorFiles.deleteMultipleNotice'},
      );
    }
    if (await modalResult(this, dialog, () => this.#restoreDeleteTrigger(), this.lifetime) !== 'confirm') return;
    const workspace = this.handles.ingest.workspace;
    this.#invalidateOlderFiles();
    const signal = this.#session.startRequest();
    this.#session.beginMutation();
    this.#tracker.pause();
    let followed = false;
    this.error = null;
    try {
      const receipt = await deleteFilesRequest(workspace, paths, signal);
      if (!this.#isCurrent(signal, workspace)) return;
      if (fromSelectMode) {
        this.selectMode = false;
        this.selectedPaths = new Set();
      }
      requestToast(this, {
        message: paths.length === 1
          ? msg('File deletion accepted.', {id: 'inspectorFiles.fileDeleted'})
          : msg(str`Deletion of ${paths.length} files accepted.`, {id: 'inspectorFiles.filesDeleted'}),
      });
      this.#tracker.follow(receipt);
      followed = true;
    } catch (error) {
      if (
        isAbortError(error)
        || !this.#isCurrent(signal, workspace)
      ) return;
      const message = refusalText(
        error,
        catalogText('Deletion failed.', 'inspectorFiles.deletionFailed'),
      );
      this.error = message;
      requestToast(this, {tone: 'error', message: localizedText(message)});
    } finally {
      this.#session.finishMutation();
      if (this.#session.finishRequest(signal)) this.loading = false;
      if (!followed) this.#resumeFollowing();
      this.#reloadIfDeferred();
    }
  }

  #toggleSelectMode = (): void => {
    this.selectMode = !this.selectMode;
    this.selectedPaths = new Set();
  };

  #toggleFileSelection(filePath: string, checked: boolean): void {
    const next = new Set(this.selectedPaths);
    if (checked) next.add(filePath);
    else next.delete(filePath);
    this.selectedPaths = next;
  }

  #toggleSelectAll(
    visibleFiles: readonly WebFilePanelSnapshot['files'][number][],
    allSelected: boolean,
  ): void {
    const next = new Set(this.selectedPaths);
    if (allSelected) {
      for (const file of visibleFiles) next.delete(file.filePath);
    } else {
      for (const file of visibleFiles) next.add(file.filePath);
    }
    this.selectedPaths = next;
  }

  async #mutationSettled(run: TrackedCorpusRun): Promise<void> {
    this.acceptedFiles = 0;
    if (run.runId === this.#deleteRunId) {
      this.#deleteRunId = null;
      await this.#settleWorkspaceDelete(run.workspace, run.status === 'succeeded');
      return;
    }
    const succeeded = run.status === 'succeeded';
    requestToast(this, {
      tone: succeeded ? 'receipt' : 'error',
      message: succeeded
        ? msg('Corpus update finished.', {id: 'inspectorFiles.corpusUpdateFinished'})
        : msg('Corpus update did not finish.', {id: 'inspectorFiles.corpusUpdateFailed'}),
    });
    await this.reload(false);
    await this.#failedFileRecoveryRef.value?.refresh(false);
  }

  /** The accepted Run's status is refused now; show the Corpus as it is. */
  async #mutationLost(error: unknown): Promise<void> {
    this.acceptedFiles = 0;
    this.#deleteRunId = null;
    requestToast(this, {
      tone: 'error',
      message: error instanceof ApiError && error.errorType === 'auth'
        ? localizedText(authRefusal(error.status))
        : msg('Corpus update status is no longer available.', {
          id: 'inspectorFiles.corpusRunStatusUnavailable',
        }),
    });
    await this.reload(false);
    await this.#failedFileRecoveryRef.value?.refresh(false);
  }

  /** A mutation that followed no new Run hands polling back to the one this panel still follows. */
  #resumeFollowing(): void {
    if (!this.#session.mutating && this.active && this.isConnected) this.#tracker.wake();
  }

  /** Show news from elsewhere (a recovery Run settling) without cancelling
   *  the reader's own upload, deletion, or Workspace action: a reload takes the
   *  request slot and would abort it, so it waits until the mutation ends. */
  #reloadAfterMutations(): void {
    if (this.#session.mutating) {
      this.#reloadDeferred = true;
      return;
    }
    void this.reload(false);
  }

  #reloadIfDeferred(): void {
    if (!this.#reloadDeferred || this.#session.mutating) return;
    this.#reloadDeferred = false;
    if (this.active && this.isConnected) void this.reload(false);
  }

  async #resumeRepair(): Promise<void> {
    const outcome = await this.#tracker.resume();
    if (outcome === 'stale') return;
    const message = resumeRepairResult(outcome);
    if (outcome === 'failed') this.error = message;
    requestToast(this, {tone: outcome === 'failed' ? 'error' : 'receipt', message: localizedText(message)});
  }

  #invalidateOlderFiles(): void {
    this.#olderFiles.cancel();
    this.#restoreOlderFocus = false;
  }

  /** The answer is still wanted: nothing has replaced its request, and the panel still shows its workspace. */
  #isCurrent(signal: AbortSignal, workspace: string): boolean {
    return this.#session.isCurrent(signal, workspace, this.handles.ingest.workspace);
  }

  #chooseFiles(): void {
    this.#fileInputRef.value?.click();
  }

  #chooseFolder(): void {
    this.#folderInputRef.value?.click();
  }

  #fileInputChanged(event: Event): void {
    const input = event.currentTarget as HTMLInputElement;
    const files = Array.from(input.files ?? []);
    input.value = '';
    if (files.length > 0) void this.upload(files);
  }

  #folderInputChanged(event: Event): void {
    const input = event.currentTarget as HTMLInputElement;
    const rawFiles = Array.from(input.files ?? []);
    input.value = '';
    if (rawFiles.length === 0) return;
    let folderName: string | null = null;
    const files = rawFiles.map((file) => {
      const path = file.webkitRelativePath || file.name;
      if (!folderName && file.webkitRelativePath) folderName = path.split('/')[0];
      return withRelativePath(file, path);
    });
    void this.upload(files, folderName);
  }

  #loadOlderFiles = (event: Event): void => {
    const button = event.currentTarget as HTMLButtonElement;
    this.#restoreOlderFocus = document.activeElement === button;
    void this.loadOlderFiles();
  };


  #restoreDeleteTrigger(): void {
    const trigger = this.#deleteTrigger;
    this.#deleteTrigger = null;
    trigger?.focus();
  }

  async #requestWorkspaceAction(
    kind: WorkspaceActionIntent['kind'],
    trigger: HTMLElement,
  ): Promise<void> {
    if (!this.active || this.loading || this.hasActiveMutation || this.#tracker.active) return;
    const workspace = this.handles.ingest.workspace;
    this.#actionReturnFocus = trigger;
    this.actionIntent = {kind, workspace};
    this.actionConfirmed = false;
    await this.updateComplete;
    const dialog = this.#workspaceActionDialogRef.value;
    if (!dialog || !this.active || !this.isConnected || workspace !== this.handles.ingest.workspace) return;
    const input = this.#workspaceActionConfirmInputRef.value;
    if (input) input.value = '';
    dialog.returnValue = '';
    showOwnedModal(this, dialog);
    window.requestAnimationFrame(() => {
      this.#workspaceActionConfirmInputRef.value?.focus();
    });
  }

  #displayName(workspace: string): string {
    return this.handles.workspaces.records.find((record) => record.workspace === workspace)
      ?.displayName ?? workspace;
  }

  #workspaceActionDialog(): TemplateResult {
    const intent = this.actionIntent;
    const deleting = intent?.kind === 'delete';
    const displayName = this.#displayName(intent?.workspace ?? '');
    const title = deleting
      ? msg('Delete workspace', {id: 'inspectorFiles.deleteWorkspaceTitle'})
      : msg('Reset Corpus', {id: 'inspectorFiles.resetTitle'});
    return html`
      <dialog id="workspace-action-dialog" class="workspace-dialog"
              ${ref(this.#workspaceActionDialogRef)}
              aria-labelledby="workspace-action-title" @cancel=${this.#actionCancelled}
              @close=${this.#actionClosed}>
        <form @submit=${this.#submitWorkspaceAction}>
          <h3 class="workspace-dialog-title" id="workspace-action-title">${title}</h3>
          ${deleting ? html`
            <p class="workspace-dialog-text">${msg('This will permanently delete the workspace and all of its Corpus data:', {id: 'inspectorFiles.deleteWorkspaceWarning'})} <strong>${displayName}</strong></p>
            <p class="workspace-dialog-text">${msg('Conversations and run history are kept.', {id: 'inspectorFiles.deleteWorkspaceKeeps'})}</p>
          ` : html`
            <p class="workspace-dialog-text">${msg('This will permanently remove all Corpus data while preserving workspace', {id: 'inspectorFiles.resetWarning'})} <strong>${displayName}</strong>.</p>
          `}
          <p class="workspace-dialog-text">${msg('Type the workspace name to confirm', {id: 'inspectorFiles.typeToConfirm'})}</p>
          <input type="text" id="workspace-action-confirm-input" class="dl-dialog-input"
                 ${ref(this.#workspaceActionConfirmInputRef)}
                 autocomplete="off"
                 placeholder=${msg('Type workspace name...', {id: 'inspectorFiles.confirmPlaceholder'})}
                 aria-label=${msg(str`Type ${displayName} to confirm`, {id: 'inspectorFiles.typeNameToConfirmAria'})}
                 .readOnly=${this.actionPending}
                 @input=${this.#actionInput}>
          <div class="dl-dialog-actions">
            <button type="button" ?disabled=${this.actionPending}
                    @click=${() => this.#workspaceActionDialogRef.value?.close()}>${msg('Cancel', {id: 'inspectorFiles.cancel'})}</button>
            <button type="submit" class="dl-dialog-danger"
                    ?disabled=${this.actionPending || !this.actionConfirmed}>
              ${deleting
                ? this.actionPending
                  ? msg('Accepting deletion…', {id: 'inspectorFiles.deletingWorkspace'})
                  : msg('Delete workspace', {id: 'inspectorFiles.deleteWorkspace'})
                : this.actionPending
                  ? msg('Accepting reset…', {id: 'inspectorFiles.resetting'})
                  : msg('Reset Corpus', {id: 'inspectorFiles.reset'})}
            </button>
          </div>
        </form>
      </dialog>
    `;
  }

  #actionInput = (event: Event): void => {
    const input = event.currentTarget as HTMLInputElement;
    const workspace = this.actionIntent?.workspace ?? '';
    const typed = input.value.trim();
    this.actionConfirmed = typed === this.#displayName(workspace) || typed === workspace;
  };

  #submitWorkspaceAction = async (event: SubmitEvent): Promise<void> => {
    event.preventDefault();
    const intent = this.actionIntent;
    if (!intent || this.actionPending || !this.actionConfirmed) return;
    const {kind, workspace} = intent;
    if (workspace !== this.handles.ingest.workspace || !this.active || this.hasActiveMutation
        || this.#tracker.active) return;
    this.#invalidateOlderFiles();
    const signal = this.#session.startRequest();
    this.#session.beginMutation();
    this.actionPending = true;
    try {
      const receipt = kind === 'delete'
        ? await deleteWorkspaceRequest(workspace, signal)
        : await resetWorkspaceRequest(workspace, signal);
      if (!this.#isCurrent(signal, workspace)) return;
      this.#deleteRunId = kind === 'delete' ? receipt.runId : null;
      this.#tracker.follow(receipt);
      this.#workspaceActionDialogRef.value?.close();
      requestToast(this, {
        message: kind === 'delete'
          ? msg(str`Workspace deletion accepted for ${workspace}.`, {id: 'inspectorFiles.deleteWorkspaceAccepted'})
          : msg(str`Corpus reset accepted for ${workspace}.`, {id: 'inspectorFiles.resetAccepted'}),
      });
    } catch (error) {
      if (!isAbortError(error) && this.#isCurrent(signal, workspace)) {
        requestToast(this, {
          tone: 'error',
          message: localizedText(refusalText(error, kind === 'delete'
            ? catalogText(
              'Could not accept workspace deletion.',
              'inspectorFiles.deleteWorkspaceFailed',
            )
            : catalogText('Could not accept Corpus reset.', 'inspectorFiles.resetFailed'))),
        });
      }
    } finally {
      this.#session.finishMutation();
      if (this.#session.finishRequest(signal)) {
        this.actionPending = false;
        await this.updateComplete;
        if (this.#workspaceActionDialogRef.value?.open) {
          this.#workspaceActionConfirmInputRef.value?.focus();
        }
      }
      this.#reloadIfDeferred();
    }
  };

  async #settleWorkspaceDelete(workspace: string, succeeded: boolean): Promise<void> {
    if (!succeeded) {
      requestToast(this, {
        tone: 'error',
        message: msg('Workspace deletion did not finish.', {id: 'inspectorFiles.deleteWorkspaceDidNotFinish'}),
      });
      await this.reload(false);
      return;
    }
    const name = this.#displayName(workspace);
    // Retargeting Files reloads this panel for the Workspace that remains.
    this.handles.workspaces.remove(workspace);
    this.handles.ingest.resetToPrimary();
    requestToast(this, {
      message: msg(str`Workspace ${name} deleted.`, {id: 'inspectorFiles.workspaceDeleted'}),
    });
  }

  #actionCancelled = (event: Event): void => {
    if (this.actionPending) event.preventDefault();
  };

  #actionClosed = (): void => {
    publishModalState(this);
    this.actionIntent = null;
    this.actionPending = false;
    this.actionConfirmed = false;
    const returnFocus = this.#actionReturnFocus;
    this.#actionReturnFocus = null;
    returnFocus?.focus();
  };

  #deleteDialog(): TemplateResult {
    return html`
      <dialog id="delete-file-dialog" class="confirm-dialog"
              ${ref(this.#deleteFileDialogRef)}
              aria-labelledby="delete-file-title" aria-describedby="delete-file-message">
        <form method="dialog">
          <h2 id="delete-file-title" ${ref(this.#deleteFileTitleRef)}></h2>
          <p id="delete-file-message" ${ref(this.#deleteFileMessageRef)}></p>
          <div class="dl-dialog-actions">
            <button type="submit" value="cancel">${msg('Cancel', {id: 'inspectorFiles.cancel'})}</button>
            <button type="submit" value="confirm" class="dl-dialog-danger">${msg('Delete', {id: 'inspectorFiles.delete'})}</button>
          </div>
        </form>
      </dialog>
    `;
  }

  #progress(): TemplateResult | typeof nothing {
    const run = this.#tracker.run;
    if (run && this.#tracker.waitingForRepair) {
      return html`
        <div id="ingest-progress" role="status">
          <div class=${fileStyles['file-status']}>
            <span>${corpusRepairNotice(run)}</span>
            <button type="button" ?disabled=${this.hasActiveMutation}
                    aria-busy=${this.#tracker.resuming ? 'true' : 'false'}
                    @click=${() => { void this.#resumeRepair(); }}>
              ${resumeRepairLabel()}
            </button>
          </div>
        </div>
      `;
    }
    if (!this.#tracker.active) return nothing;
    return html`
      <div id="ingest-progress">
        <div class=${fileStyles['file-status']}>
          <div class=${fileStyles.spinner}></div>
          <span>${this.#deletingWorkspace
            ? msg('Deleting workspace…', {id: 'inspectorFiles.workspaceDeleting'})
            : msg('Corpus update in progress…', {id: 'inspectorFiles.corpusUpdateRunning'})}</span>
        </div>
      </div>
    `;
  }

  protected override render(): TemplateResult {
    const snapshot = this.snapshot;
    const files = snapshot?.files ?? [];
    const actionsBusy = this.loading || this.hasActiveMutation || this.#tracker.active;
    const workspace = this.handles.ingest.workspace;
    const changes = this.handles.workspaces.changes(workspace);
    const isDefault = workspace === this.handles.workspaces.deploymentDefault;
    const resettable = changes.includes('reset');
    const deletable = changes.includes('delete_workspace');
    const canDelete = changes.includes('delete');
    const showFilter = files.length >= 8;
    const filterQuery = showFilter ? this.fileFilter.trim().toLowerCase() : '';
    const visibleFiles = filterQuery
      ? files.filter((file) => file.fileName.toLowerCase().includes(filterQuery))
      : files;
    const canSelect = canDelete && files.length > 1;
    const selecting = this.selectMode && canSelect;
    const availablePaths = new Set(files.map((file) => file.filePath));
    const selected = new Set([...this.selectedPaths].filter((path) => availablePaths.has(path)));
    const allVisibleSelected = visibleFiles.length > 0
      && visibleFiles.every((file) => selected.has(file.filePath));
    return html`
      ${this.#progress()}
      ${this.error
        ? html`<div class="file-error" role="alert">${localizedText(this.error)}</div>`
        : nothing}
      ${changes.includes('ingest') ? html`
      <div class=${`${fileStyles['upload-zone']}${this.uploading ? ` ${fileStyles['is-uploading']}` : ''}`} id="upload-zone">
        <button type="button" class=${fileStyles['upload-zone-file-action']}
                data-upload-file-action
                @click=${() => { this.#chooseFiles(); }}>
          <span class=${fileStyles['upload-text']}>${msg('Drop files or folders, or click to choose files', {id: 'inspectorFiles.dropHint'})}</span>
        </button>
        <button type="button" class=${fileStyles['upload-folder-action']}
                @click=${() => { this.#chooseFolder(); }}>${msg('Choose folder', {id: 'inspectorFiles.chooseFolder'})}</button>
        <input class="hidden" type="file" id="file-input" name="files" multiple
               ${ref(this.#fileInputRef)}
               @change=${(event: Event) => { this.#fileInputChanged(event); }}>
        <input class="hidden" type="file" id="folder-input" webkitdirectory directory multiple
               ${ref(this.#folderInputRef)}
               @change=${(event: Event) => { this.#folderInputChanged(event); }}>
        <div id="upload-spinner" class=${fileStyles['file-status']}>${msg('Uploading...', {id: 'inspectorFiles.uploadingStatus'})}</div>
      </div>
      ` : nothing}
      ${changes.includes('retry') ? html`
      <dl-failed-file-recovery
        ${ref(this.#failedFileRecoveryRef)}
        .workspace=${workspace}
        .active=${this.active}
        @dl-failed-file-recovery-complete=${() => { this.#reloadAfterMutations(); }}
      ></dl-failed-file-recovery>
      ` : nothing}
      ${this.loading ? html`
        <div class=${fileStyles['file-status']}><div class=${fileStyles.spinner}></div><span>${msg('Loading files...', {id: 'inspectorFiles.loadingFiles'})}</span></div>
      ` : nothing}
      ${!this.loading ? html`
        ${showFilter || canSelect ? html`
          <div class=${fileStyles['file-controls']}>
            <div class=${fileStyles['file-controls-row']}>
              ${showFilter ? html`
                <input
                  type="search"
                  class="dl-input ${fileStyles['file-filter']}"
                  data-file-filter
                  aria-label=${msg('Filter files', {id: 'inspectorFiles.filterFilesAria'})}
                  placeholder=${msg('Filter files…', {id: 'inspectorFiles.filterFilesPlaceholder'})}
                  .value=${this.fileFilter}
                  @input=${(event: Event) => {
                    this.fileFilter = (event.currentTarget as HTMLInputElement).value;
                  }}
                >
              ` : nothing}
              ${canSelect ? html`
                <button
                  type="button"
                  class=${`dl-text-action ${fileStyles['file-select-toggle']}`}
                  data-select-files
                  ?disabled=${actionsBusy && !selecting}
                  @click=${this.#toggleSelectMode}
                >${selecting
                  ? msg('Cancel', {id: 'inspectorFiles.cancel'})
                  : msg('Select', {id: 'inspectorFiles.select'})}</button>
              ` : nothing}
            </div>
            ${selecting ? html`
              <div class="dl-bulk-bar">
                <button
                  type="button"
                  class="dl-text-action"
                  data-select-all-files
                  ?disabled=${actionsBusy || visibleFiles.length === 0}
                  @click=${() => { this.#toggleSelectAll(visibleFiles, allVisibleSelected); }}
                >${allVisibleSelected
                  ? msg('Deselect all', {id: 'inspectorFiles.deselectAll'})
                  : msg('Select all', {id: 'inspectorFiles.selectAll'})}</button>
                <span class="dl-bulk-count" data-selected-file-count>
                  ${msg(str`${selected.size} selected`, {id: 'inspectorFiles.nSelected'})}
                </span>
                <button
                  type="button"
                  class="dl-btn dl-btn-danger-text"
                  data-delete-selected-files
                  ?disabled=${selected.size === 0 || actionsBusy}
                  @click=${(event: Event) => {
                    this.#deleteTrigger = event.currentTarget as HTMLElement;
                    const ordered = files
                      .map((file) => file.filePath)
                      .filter((path) => selected.has(path));
                    void this.#deleteFiles(ordered, true);
                  }}
                >${msg('Delete', {id: 'inspectorFiles.delete'})}</button>
              </div>
            ` : nothing}
          </div>
        ` : nothing}
        <div id="file-list" role="list" ${ref(this.#fileListRef)} aria-label=${msg('Processed files', {id: 'inspectorFiles.processedFilesAria'})} tabindex="-1">
          ${repeat(
            visibleFiles,
            (file) => file.filePath,
            (file) => html`
              <div class=${fileStyles['file-item']} role="listitem" data-file-item>
                ${selecting ? html`
                  <label class=${fileStyles['file-select-label']}>
                    <input
                      type="checkbox"
                      class="dl-checkbox"
                      .checked=${selected.has(file.filePath)}
                      ?disabled=${actionsBusy}
                      @change=${(event: Event) => {
                        this.#toggleFileSelection(
                          file.filePath,
                          (event.currentTarget as HTMLInputElement).checked,
                        );
                      }}
                    >
                    <span class=${fileStyles['file-name']} title=${file.filePath}>${file.fileName}</span>
                  </label>
                ` : html`
                  <span class=${fileStyles['file-name']} title=${file.filePath}>${file.fileName}</span>
                  ${canDelete ? html`
                  <button class=${fileStyles['file-delete']} type="button" data-file-delete
                          ?disabled=${actionsBusy}
                          aria-label=${msg(str`Delete ${file.fileName}`, {id: 'inspectorFiles.deleteFileAria'})}
                          @click=${(event: Event) => {
                            this.#deleteTrigger = event.currentTarget as HTMLElement;
                            void this.#deleteFile(file.filePath);
                          }}>
                    ${icon('close', {size: 'sm', className: fileStyles['file-delete-icon']})}
                  </button>
                  ` : nothing}
                `}
              </div>
            `,
          )}
        </div>
        ${filterQuery && visibleFiles.length === 0 ? html`
          <p class=${`dl-note ${fileStyles['file-filter-empty']}`} data-file-filter-empty>
            ${msg('No matching files.', {id: 'inspectorFiles.noMatchingFiles'})}
          </p>
        ` : nothing}
        ${loadOlderControl({
          list: 'files',
          pages: this.#olderFiles,
          label: msg('Load older files', {id: 'inspectorFiles.loadOlder'}),
          retryLabel: msg('Retry loading older files', {id: 'inspectorFiles.retryLoadOlder'}),
          loading: msg('Loading older files…', {id: 'inspectorFiles.loadingOlder'}),
          loaded: this.#appendedFiles === 1
            ? msg('Loaded 1 older file.', {id: 'inspectorFiles.loadedOneOlder'})
            : msg(str`Loaded ${this.#appendedFiles} older files.`, {id: 'inspectorFiles.loadedOlder'}),
          failed: msg('Older files could not be loaded.', {id: 'inspectorFiles.olderFilesFailed'}),
          onLoad: this.#loadOlderFiles,
          rowClass: fileStyles['file-page-control'],
        })}
      ` : nothing}
      ${!this.loading && !this.error && files.length === 0 && !this.#tracker.active ? html`
        <div class="dl-empty-state ${fileStyles['file-empty-state']}">
          <p class="dl-note dl-empty-state-body">${msg(str`No files ingested in workspace “${this.#workspace}”.`, {id: 'inspectorFiles.emptyState'})}</p>
        </div>
      ` : nothing}
      ${this.acceptedFiles > 0 && this.#tracker.active ? html`
        <div class=${`${fileStyles['ingest-queue-notice']} ${fileStyles['ingest-queue-notice--inline']}`}>
          ${this.acceptedFiles === 1
            ? msg('1 new file accepted for ingest', {id: 'inspectorFiles.acceptedOneForIngest'})
            : msg(str`${this.acceptedFiles} new files accepted for ingest`, {id: 'inspectorFiles.acceptedForIngest'})}
        </div>
      ` : nothing}
      ${resettable || deletable ? html`
      <details class="workspace-actions">
        <summary>${msg('Workspace actions', {id: 'inspectorFiles.workspaceActions'})}</summary>
        <div class="workspace-actions-body">
          ${resettable ? html`
          <button type="button" class="dl-btn dl-btn-danger-text" data-reset-workspace
                  ?disabled=${actionsBusy}
                  @click=${(event: Event) => { void this.#requestWorkspaceAction(
                    'reset', event.currentTarget as HTMLElement,
                  ); }}>${msg('Reset Corpus…', {id: 'inspectorFiles.resetAction'})}</button>
          ` : nothing}
          ${isDefault && resettable ? html`
            <p class="dl-note">${msg('The default workspace can be reset but not deleted.', {id: 'inspectorFiles.defaultWorkspaceKept'})}</p>
          ` : nothing}
          ${deletable ? html`
            <button type="button" class="dl-btn dl-btn-danger-text" data-delete-workspace
                    ?disabled=${actionsBusy}
                    @click=${(event: Event) => { void this.#requestWorkspaceAction(
                      'delete', event.currentTarget as HTMLElement,
                    ); }}>${msg('Delete workspace…', {id: 'inspectorFiles.deleteWorkspaceAction'})}</button>
          ` : nothing}
        </div>
      </details>
      ` : nothing}
      ${this.#workspaceActionDialog()}
      ${this.#deleteDialog()}
    `;
  }
}

customElements.define('dl-inspector-files', DlInspectorFiles);

declare global {
  interface HTMLElementTagNameMap {
    'dl-inspector-files': DlInspectorFiles;
  }
}
