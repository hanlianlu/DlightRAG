// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Settings → Models → History: every revision of the bindings ever published, newest first.
 *
 * A revision never changes, so viewing one is reading what it holds against what is published now, which is also
 * what restoring it would change. Restoring publishes it again over the head the reader saw: it is judged as any
 * publication is, a refusal names each place that failed, and the revision keeps the name it had.
 */

import {msg, str} from '@lit/localize';
import {html, nothing, type PropertyValues, type TemplateResult} from 'lit';
import {repeat} from 'lit/directives/repeat.js';
import {
  type BindingsDocument, type BindingsHead, deleteRevision, getRevision, getRevisions, isRevisionInUse, type ModelConnection,
  pruneRevisions, restoreBindings, type RevisionSummary,
} from '../api/models.ts';
import {icon} from '../design-system/index.ts';
import {getLocale} from '../i18n/locale.ts';
import {dateTime} from '../lib/date-format.ts';
import {raise} from '../lib/dom.ts';
import {LightElement} from '../lib/lit-host.ts';
import {changes, draftOf, shortRevision} from '../lib/model-bindings.ts';
import styles from '../styles/settings-models.module.css';
import {modalResult} from './modal.ts';
import {changeList, connectionName, failureNote, publication, reasonOf} from './settings-models-parts.ts';
import {requestToast} from './toast-request.ts';

const PRUNE_SCOPE = '__prune__';
type ConfirmState = {kind: 'delete'; revision: string} | {kind: 'prune'};

class DlSettingsModelsHistory extends LightElement {
  static properties = {
    head: {attribute: false}, connections: {attribute: false}, revisions: {state: true}, viewing: {state: true}, pending: {state: true},
    failure: {state: true}, unread: {state: true}, confirming: {state: true},
  };

  declare head: BindingsHead | null;
  declare connections: ModelConnection[];
  declare revisions: RevisionSummary[] | null;
  /** The revision being looked at, and what it holds. */
  declare viewing: {revision: string; document: BindingsDocument} | null;
  declare pending: boolean;
  /** Why the last read, restore, delete or prune did not happen, and the revision (or prune bar) it was for. */
  declare failure: {error: unknown; revision: string} | null;
  /** The list could not be read. */
  declare unread: boolean;
  /** The destructive action waiting for confirmation in `#models-history-confirm`. */
  declare confirming: ConfirmState | null;

  constructor() {
    super();
    this.head = null;
    this.connections = [];
    this.revisions = null;
    this.viewing = null;
    this.pending = false;
    this.failure = null;
    this.unread = false;
    this.confirming = null;
  }

  /** Read the list when the page opens, and again whenever the head moves: a new revision is the newest row. */
  protected override willUpdate(changed: PropertyValues<this>): void {
    if (changed.has('head') && this.head && this.head.revision !== changed.get('head')?.revision) void this.#load();
  }

  async #load(): Promise<void> {
    const signal = this.lifetime;
    if (signal.aborted) return;
    try {
      const revisions = await getRevisions(signal);
      if (signal.aborted) return;
      this.revisions = revisions;
      this.unread = false;
    } catch {
      if (!signal.aborted) this.unread = true;
    }
  }

  async #view(revision: string): Promise<void> {
    const signal = this.lifetime;
    if (this.viewing?.revision === revision) {
      this.viewing = null;
      return;
    }
    this.failure = null;
    try {
      const document = await getRevision(revision, signal);
      if (!signal.aborted) this.viewing = {revision, document};
    } catch (error) {
      if (!signal.aborted) this.failure = {error, revision};
    }
  }

  /** Publish the revision again over the head the reader saw; a head that moved since refuses it, as a publication is.
   *  Where it went through, the Restore that sent it is gone, and the reader is on the revision's View. */
  async #restore(revision: string): Promise<void> {
    const signal = this.lifetime;
    if (this.pending || signal.aborted) return;
    this.pending = true;
    this.failure = null;
    const outcome = await publication(signal, (sending) => restoreBindings(revision, this.head?.revision ?? null, sending));
    if (outcome === null) return;
    this.pending = false;
    if ('error' in outcome) {
      this.failure = {error: outcome.error, revision};
    } else {
      this.viewing = null;
      requestToast(this, {message: msg(str`Restored ${shortRevision(revision)}.`, {id: 'models.restored'})});
      await this.updateComplete;
      this.querySelector<HTMLElement>(`[data-revision="${revision}"] [data-view]`)?.focus();
    }
    raise(this, 'dl-models-changed');
  }

  async #delete(revision: string, trigger: HTMLElement): Promise<void> {
    const dialog = this.querySelector<HTMLDialogElement>('#models-history-confirm');
    const signal = this.lifetime;
    if (!dialog || this.pending || signal.aborted) return;
    this.confirming = {kind: 'delete', revision};
    await this.updateComplete;
    const outcome = await modalResult(this, dialog, () => trigger.focus(), signal);
    this.confirming = null;
    if (outcome !== 'confirm' || signal.aborted) return;
    this.pending = true;
    this.failure = null;
    const result = await publication(signal, (sending) => deleteRevision(revision, sending));
    if (result === null) return;
    this.pending = false;
    if ('error' in result) {
      this.failure = {error: result.error, revision};
      if (isRevisionInUse(result.error)) void this.#load();
      return;
    }
    if (this.viewing?.revision === revision) this.viewing = null;
    requestToast(this, {message: msg(str`Deleted ${shortRevision(revision)}.`, {id: 'models.deleted'})});
    await this.#load();
    await this.updateComplete;
    this.querySelector<HTMLElement>('[data-view]')?.focus();
  }

  async #prune(trigger: HTMLElement): Promise<void> {
    const dialog = this.querySelector<HTMLDialogElement>('#models-history-confirm');
    const signal = this.lifetime;
    if (!dialog || this.pending || signal.aborted) return;
    this.confirming = {kind: 'prune'};
    await this.updateComplete;
    const outcome = await modalResult(this, dialog, () => trigger.focus(), signal);
    this.confirming = null;
    if (outcome !== 'confirm' || signal.aborted) return;
    this.pending = true;
    this.failure = null;
    const result = await publication(signal, (sending) => pruneRevisions(sending));
    if (result === null) return;
    this.pending = false;
    if ('error' in result) {
      this.failure = {error: result.error, revision: PRUNE_SCOPE};
      return;
    }
    const {deleted, keptInUse} = result.result;
    if (this.viewing && deleted.includes(this.viewing.revision)) this.viewing = null;
    const message = deleted.length === 0
      ? keptInUse > 0
        ? msg(str`No revisions removed (${keptInUse} still pinned by in-flight Runs).`, {id: 'models.prunedNoneKept'})
        : msg('History is already clean.', {id: 'models.prunedNone'})
      : keptInUse > 0
        ? msg(str`Removed ${deleted.length} unused revisions (${keptInUse} kept for in-flight Runs).`, {id: 'models.prunedWithKept'})
        : deleted.length === 1
          ? msg('Removed 1 unused revision.', {id: 'models.prunedOne'})
          : msg(str`Removed ${deleted.length} unused revisions.`, {id: 'models.prunedMany'});
    requestToast(this, {message});
    await this.#load();
    await this.updateComplete;
    (this.querySelector<HTMLElement>('[data-prune]') ?? this.querySelector<HTMLElement>('[data-view]'))?.focus();
  }

  #rowFailure(error: unknown): TemplateResult {
    if (isRevisionInUse(error)) {
      return html`<p class="dl-callout" data-tone="alert" role="alert" data-failure data-in-use>${msg(
        'This revision is published or pinned by an in-flight Run, so it could not be deleted.',
        {id: 'models.deleteInUse'},
      )}</p>`;
    }
    return failureNote(error, {
      note: msg('Someone else published first, so nothing was restored. The changes above are against their version now.', {id: 'models.restoreConflict'}),
    });
  }

  #row(item: RevisionSummary): TemplateResult {
    const current = item.revision === this.head?.revision;
    const viewing = this.viewing?.revision === item.revision ? this.viewing : null;
    const diff = viewing ? changes(draftOf(this.head?.document ?? null), draftOf(viewing.document)) : [];
    const short = shortRevision(item.revision);
    const changesId = `models-revision-${item.revision.replace(/\W/g, '-')}`;
    return html`<li class=${styles.body} data-revision=${item.revision}>
      <div class=${styles.head}>
        <span class=${styles.heading}>
          <h4 class=${styles.title}><code>${short}</code></h4>${current ? html`<span class="dl-tag">${msg('Published', {id: 'models.current'})}</span>` : nothing}
        </span>
        <span class=${styles.heading}>
          <button type="button" class="dl-text-action dl-text-action--disclosure" data-view aria-expanded=${String(viewing !== null)} aria-controls=${changesId}
            aria-label=${msg(str`View ${short}`, {id: 'models.viewRevision'})}
            @click=${() => { void this.#view(item.revision); }}>${msg('View', {id: 'models.view'})}${icon('chevron-down', {size: 'xs'})}</button>
          ${current ? nothing : html`<button type="button" class="dl-btn dl-btn-danger-text" data-delete ?disabled=${this.pending}
            aria-label=${msg(str`Delete ${short}`, {id: 'models.deleteRevision'})}
            @click=${(event: Event) => { if (event.currentTarget instanceof HTMLElement) void this.#delete(item.revision, event.currentTarget); }}>${msg('Delete', {id: 'models.delete'})}</button>`}
        </span>
      </div>
      <p class="dl-note">${msg(str`${dateTime(item.publishedAt.toISOString(), getLocale())} by ${item.publishedBy}`, {id: 'models.publishedBy'})}</p>
      <div id=${changesId} ?hidden=${viewing === null}>${viewing === null ? nothing : html`<div class=${styles.stack}>
        ${diff.length === 0
          ? html`<p class="dl-note">${msg('Nothing differs from the published version.', {id: 'models.noChanges'})}</p>`
          : html`<p class="dl-note">${msg('Restoring it would change:', {id: 'models.restoreChanges'})}</p>${changeList(diff, (id) => connectionName(this.connections, id))}`}
        ${current ? nothing : html`<div class="dl-dialog-actions">
          <button type="button" class="dl-btn dl-btn-primary" data-restore ?disabled=${this.pending}
            @click=${() => { void this.#restore(item.revision); }}>${msg('Restore', {id: 'models.restore'})}</button>
        </div>`}
      </div>`}</div>
      ${this.failure?.revision === item.revision ? this.#rowFailure(this.failure.error) : nothing}
    </li>`;
  }

  /** What the list says of itself where it is not a list of revisions yet: still loading, nothing, or the rows. */
  #list(revisions: RevisionSummary[] | null): TemplateResult | typeof nothing {
    if (revisions === null) return this.unread ? nothing : html`<p class="dl-note" role="status">${msg('Loading history…', {id: 'models.historyLoading'})}</p>`;
    if (revisions.length === 0) return html`<p class="dl-note">${msg('Nothing has been published yet.', {id: 'models.noHistory'})}</p>`;
    const olderCount = revisions.filter((item) => item.revision !== this.head?.revision).length;
    return html`${olderCount > 0 ? html`<div class=${styles.head}>
        <p class="dl-note">${olderCount === 1
          ? msg('1 inactive revision', {id: 'models.historyOneOlder'})
          : msg(str`${olderCount} inactive revisions`, {id: 'models.historyManyOlder'})}</p>
        <button type="button" class="dl-btn dl-btn-danger-text" data-prune ?disabled=${this.pending}
          @click=${(event: Event) => { if (event.currentTarget instanceof HTMLElement) void this.#prune(event.currentTarget); }}>${msg('Clean unused history', {id: 'models.pruneHistory'})}</button>
      </div>` : nothing}
      ${this.failure?.revision === PRUNE_SCOPE ? html`<p class="dl-callout" data-tone="alert" role="alert" data-failure>${reasonOf(this.failure.error)}</p>` : nothing}
      <ul class="dl-list-card" role="list">
        ${repeat(revisions, (item) => item.revision, (item) => this.#row(item))}
      </ul>`;
  }

  #confirmDialog(): TemplateResult {
    const c = this.confirming;
    const title = c?.kind === 'prune'
      ? msg('Clean unused history?', {id: 'models.pruneTitle'})
      : c?.kind === 'delete'
        ? msg(str`Delete ${shortRevision(c.revision)}?`, {id: 'models.deleteTitle'})
        : msg('Delete this revision?', {id: 'models.deleteTitleEmpty'});
    const body = c?.kind === 'prune'
      ? msg('Removes all saved revisions except the published version and any pinned by in-flight Runs. This cannot be undone.', {id: 'models.pruneBody'})
      : msg('This removes the saved snapshot from history and cannot be undone. In-flight Runs are never affected.', {id: 'models.deleteBody'});
    const action = c?.kind === 'prune'
      ? msg('Clean unused history', {id: 'models.pruneHistory'})
      : msg('Delete', {id: 'models.delete'});
    return html`<dialog id="models-history-confirm" class="confirm-dialog" aria-labelledby="models-history-confirm-title">
      <form method="dialog" novalidate>
        <h2 id="models-history-confirm-title">${title}</h2>
        <p>${body}</p>
        <div class="dl-dialog-actions">
          <button type="submit" value="cancel">${msg('Cancel', {id: 'models.cancel'})}</button>
          <button type="submit" value="confirm" class="dl-dialog-danger">${action}</button>
        </div>
      </form>
    </dialog>`;
  }

  protected override render(): TemplateResult {
    return html`<div class=${styles.root}>
      ${this.unread ? html`<p class="dl-callout" data-tone="alert" role="alert">${msg('Could not read the history.', {id: 'models.historyFailed'})}</p>
        <button type="button" class="dl-btn ${styles.lone}" @click=${() => { void this.#load(); }}>${msg('Retry', {id: 'models.retry'})}</button>` : nothing}
      ${this.#list(this.revisions)}
      ${this.#confirmDialog()}
    </div>`;
  }
}

customElements.define('dl-settings-models-history', DlSettingsModelsHistory);

declare global {
  interface HTMLElementTagNameMap {
    'dl-settings-models-history': DlSettingsModelsHistory;
  }
}
