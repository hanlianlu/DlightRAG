// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Settings → Models: the administrator's deployment-wide page for model Connections and the roles that use them.
 *
 * The page owns what its panes share: the Connections, the published bindings, and the catalogue that suggests
 * model names. A pane that changes what the server holds says so, and the page reads it again; the panes stay
 * mounted while one shows, so a draft on Roles survives a look at Connections. Only a caller who holds
 * `models.manage` is offered the page, and the server checks the action on every route besides.
 */

import {msg} from '@lit/localize';
import {html, type PropertyValues, type TemplateResult} from 'lit';
import {createRef, ref, type Ref} from 'lit/directives/ref.js';
import {
  type BindingsHead,
  type CatalogueModel,
  getBindings,
  getCatalogue,
  getModelConnections,
  type ModelConnection,
} from '../api/models.ts';
import {rovingFocusKeydown} from '../design-system/index.ts';
import {LightElement} from '../lib/lit-host.ts';
import styles from '../styles/settings-models.module.css';
import './settings-models-connections.ts';
import './settings-models-history.ts';
import './settings-models-roles.ts';
import {loadState} from './settings-parts.ts';
import {reportSettingsSummary} from './settings-summary.ts';

type Pane = 'connections' | 'roles' | 'history';

const PANES: readonly (readonly [Pane, () => string])[] = [
  ['connections', () => msg('Connections', {id: 'models.paneConnections'})],
  ['roles', () => msg('Roles', {id: 'models.paneRoles'})],
  ['history', () => msg('History', {id: 'models.paneHistory'})],
];

interface Loaded {
  connections: ModelConnection[];
  head: BindingsHead;
  catalogue: CatalogueModel[];
}

class DlSettingsModels extends LightElement {
  static properties = {loaded: {state: true}, failed: {state: true}, pane: {state: true}};

  declare loaded: Loaded | null;
  /** The first read failed; once there is something to show, a failed read keeps it. */
  declare failed: boolean;
  declare pane: Pane;
  /** Counts reads, so one that a later read overtook changes nothing when it lands. */
  #generation = 0;
  /** The tab of each pane, once drawn: the keyboard moves among these, in the order the panes stand. */
  readonly #tabs: Record<Pane, Ref<HTMLElement>> = {connections: createRef(), roles: createRef(), history: createRef()};

  constructor() {
    super();
    this.loaded = null;
    this.failed = false;
    this.pane = 'connections';
  }

  override connectedCallback(): void {
    super.connectedCallback();
    void this.#load();
  }

  /** The reader has changes on Roles that are not published, which leaving Settings would lose. */
  get dirty(): boolean {
    return this.querySelector('dl-settings-models-roles')?.dirty ?? false;
  }

  protected override updated(changed: PropertyValues<this>): void {
    if (changed.has('loaded') && this.loaded) {
      reportSettingsSummary(this, {
        section: 'models',
        connections: this.loaded.connections.filter((connection) => connection.state === 'active').length,
        configured: this.loaded.head.revision !== null,
      });
    }
  }

  async #load(): Promise<void> {
    const signal = this.lifetime;
    if (signal.aborted) return;
    const generation = ++this.#generation;
    try {
      // The catalogue only suggests names, so one that cannot be read leaves the model fields free text.
      const [connections, head, catalogue] = await Promise.all([
        getModelConnections(signal),
        getBindings(signal),
        this.loaded?.catalogue ?? getCatalogue(signal).catch((): CatalogueModel[] => []),
      ]);
      if (signal.aborted || generation !== this.#generation) return;
      this.loaded = {connections, head, catalogue};
      this.failed = false;
    } catch {
      if (!signal.aborted && generation === this.#generation && this.loaded === null) this.failed = true;
    }
  }

  #retry = async (): Promise<void> => {
    this.failed = false;
    await this.#load();
  };

  protected override render(): TemplateResult {
    const loaded = this.loaded;
    if (loaded === null) {
      return loadState({
        host: this,
        failed: this.failed,
        loading: msg('Loading models…', {id: 'models.loading'}),
        failure: msg('Could not load the model configuration.', {id: 'models.loadFailed'}),
        retry: msg('Retry', {id: 'models.retry'}),
        onRetry: this.#retry,
      });
    }
    // A pane costs nothing to show, so the tab a key lands on is the one that shows: focus selects.
    return html`<div class=${styles.root} @dl-models-changed=${() => { void this.#load(); }}>
      <div class="dl-tabs" role="tablist" aria-label=${msg('Models', {id: 'models.title'})}
        @keydown=${(event: KeyboardEvent) => { rovingFocusKeydown(event, PANES.flatMap(([pane]) => this.#tabs[pane].value ?? []), {orientation: 'horizontal'}); }}>
        ${PANES.map(([pane, label]) => html`<button class="dl-tab" type="button" role="tab" id="models-tab-${pane}" aria-selected=${String(this.pane === pane)}
          aria-controls="models-panel-${pane}" tabindex=${this.pane === pane ? '0' : '-1'} ${ref(this.#tabs[pane])}
          @focus=${() => { this.pane = pane; }} @click=${() => { this.pane = pane; }}>${label()}</button>`)}
      </div>
      <dl-settings-models-connections class=${styles.panel} id="models-panel-connections" role="tabpanel"
        aria-labelledby="models-tab-connections" ?hidden=${this.pane !== 'connections'}
        .connections=${loaded.connections} .head=${loaded.head}></dl-settings-models-connections>
      <dl-settings-models-roles class=${styles.panel} id="models-panel-roles" role="tabpanel"
        aria-labelledby="models-tab-roles" ?hidden=${this.pane !== 'roles'}
        .connections=${loaded.connections} .head=${loaded.head} .catalogue=${loaded.catalogue}></dl-settings-models-roles>
      <dl-settings-models-history class=${styles.panel} id="models-panel-history" role="tabpanel"
        aria-labelledby="models-tab-history" ?hidden=${this.pane !== 'history'}
        .connections=${loaded.connections} .head=${loaded.head}></dl-settings-models-history>
    </div>`;
  }
}

customElements.define('dl-settings-models', DlSettingsModels);

declare global {
  interface HTMLElementTagNameMap {
    'dl-settings-models': DlSettingsModels;
  }
}
