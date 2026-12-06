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
  type BindingsDocument, type BindingsHead, getRevision, getRevisions, type ModelConnection, restoreBindings, type RevisionSummary,
} from '../api/models.ts';
import {icon} from '../design-system/index.ts';
import {getLocale} from '../i18n/locale.ts';
import {dateTime} from '../lib/date-format.ts';
import {raise} from '../lib/dom.ts';
import {LightElement} from '../lib/lit-host.ts';
import {changes, draftOf, shortRevision} from '../lib/model-bindings.ts';
import styles from '../styles/settings-models.module.css';
import shared from '../styles/settings-page.module.css';
import {changeList, connectionName, failureNote, publication} from './settings-models-parts.ts';
import {requestToast} from './toast-request.ts';

class DlSettingsModelsHistory extends LightElement {
  static properties = {
    head: {attribute: false}, connections: {attribute: false}, revisions: {state: true}, viewing: {state: true}, pending: {state: true},
    failure: {state: true}, unread: {state: true},
  };

  declare head: BindingsHead | null;
  declare connections: ModelConnection[];
  declare revisions: RevisionSummary[] | null;
  /** The revision being looked at, and what it holds. */
  declare viewing: {revision: string; document: BindingsDocument} | null;
  declare pending: boolean;
  /** Why the last read or restore did not happen, and the revision it was for. */
  declare failure: {error: unknown; revision: string} | null;
  /** The list could not be read. */
  declare unread: boolean;

  constructor() {
    super();
    this.head = null;
    this.connections = [];
    this.revisions = null;
    this.viewing = null;
    this.pending = false;
    this.failure = null;
    this.unread = false;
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
        <button type="button" class="dl-text-action dl-text-action--disclosure" data-view aria-expanded=${String(viewing !== null)} aria-controls=${changesId}
          aria-label=${msg(str`View ${short}`, {id: 'models.viewRevision'})}
          @click=${() => { void this.#view(item.revision); }}>${msg('View', {id: 'models.view'})}${icon('chevron-down', {size: 'xs'})}</button>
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
      ${this.failure?.revision === item.revision ? failureNote(this.failure.error, {
        note: msg('Someone else published first, so nothing was restored. The changes above are against their version now.', {id: 'models.restoreConflict'}),
      }) : nothing}
    </li>`;
  }

  /** What the list says of itself where it is not a list of revisions yet: still loading, nothing, or the rows. */
  #list(revisions: RevisionSummary[] | null): TemplateResult | typeof nothing {
    if (revisions === null) return this.unread ? nothing : html`<p class="dl-note" role="status">${msg('Loading history…', {id: 'models.historyLoading'})}</p>`;
    if (revisions.length === 0) return html`<p class="dl-note">${msg('Nothing has been published yet.', {id: 'models.noHistory'})}</p>`;
    return html`<ul class="dl-list-card" role="list">
      ${repeat(revisions, (item) => item.revision, (item) => this.#row(item))}
    </ul>`;
  }

  protected override render(): TemplateResult {
    return html`<div class=${styles.root}>
      ${this.unread ? html`<p class=${shared.note} role="alert">${msg('Could not read the history.', {id: 'models.historyFailed'})}</p>
        <button type="button" class="dl-btn ${styles.lone}" @click=${() => { void this.#load(); }}>${msg('Retry', {id: 'models.retry'})}</button>` : nothing}
      ${this.#list(this.revisions)}
    </div>`;
  }
}

customElements.define('dl-settings-models-history', DlSettingsModelsHistory);

declare global {
  interface HTMLElementTagNameMap {
    'dl-settings-models-history': DlSettingsModelsHistory;
  }
}
