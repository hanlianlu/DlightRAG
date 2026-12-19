// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Settings → Models → Roles: which Connection's model each role calls, and with what options.
 *
 * The page edits a draft of the published document and says what publishing it would change. Publishing names
 * the revision the draft was read from: a head that has moved since refuses it. The draft is never replaced by a
 * newer head the reader has not chosen to load; it is read against that head instead, and publishes over it. A
 * refusal names each place that failed. Nothing here pre-judges what the server decides (the embedding guard, the
 * catalogue and the live call are its to run) beyond a field the document cannot do without.
 */

import {msg, str} from '@lit/localize';
import {html, nothing, type PropertyValues, type TemplateResult} from 'lit';
import {repeat} from 'lit/directives/repeat.js';
import {
  BINDINGS_REVISION_CONFLICT, type BindingsDraft, type BindingsHead, type CatalogueModel, type ChatDraft,
  EXTRACT_ADAPTERS, isRevisionConflict, type ModelConnection, publishBindings, type RerankDraft, RERANK_STRATEGIES, WEB_ADAPTERS, type WebChainEntry,
} from '../api/models.ts';
import {ApiError} from '../api/wire.ts';
import {type DlIconButton, icon} from '../design-system/index.ts';
import {raise} from '../lib/dom.ts';
import {LightElement} from '../lib/lit-host.ts';
import {
  changes, draftOf, emptyDraft, endpointHost, missingOf, newChat, newEmbedding, newWebEntry, type Path, placeOf, setAt, shortRevision,
} from '../lib/model-bindings.ts';
import styles from '../styles/settings-models.module.css';
import shared from '../styles/settings-page.module.css';
import {type Choice, ROLES, SAME_AS_DEFAULT, STATE_LABEL, type WebProvider, webProviderName} from './settings-models-labels.ts';
import {
  CHAT_OPTIONS, CHAT_PROVIDER, type ConflictNote, changeList, connectionName, DIMENSION, EMBEDDING_OPTIONS, EMBEDDING_PROVIDER, type FieldEnv, type FieldSpec,
  failureNote, forProvider, iconAction, MODEL, pickerField, placeText, publication, RERANK_OPTIONS, RERANK_STRATEGY, renderField, renderFields, scopeOf,
} from './settings-models-parts.ts';
import {requestToast} from './toast-request.ts';

class DlSettingsModelsRoles extends LightElement {
  static properties = {
    head: {attribute: false}, connections: {attribute: false}, catalogue: {attribute: false},
    draft: {state: true}, unparsed: {state: true}, pending: {state: true}, failure: {state: true}, opened: {state: true},
  };

  declare head: BindingsHead | null;
  declare connections: ModelConnection[];
  declare catalogue: CatalogueModel[];
  declare draft: BindingsDraft;
  /** JSON the reader typed that does not parse yet, by control. */
  declare unparsed: ReadonlyMap<string, string>;
  declare pending: boolean;
  /** Why the last publication did not happen; a head that moved under the draft reads as the same conflict. */
  declare failure: unknown;
  /** The Options that are showing, by id. */
  declare opened: ReadonlySet<string>;
  /** The revision the draft is read against (`undefined` before it was read), and the document it was. */
  #based: string | null | undefined;
  #baseline: BindingsDraft = emptyDraft();
  /** What the draft still lacks, as of the last render. */
  #gaps: ReadonlySet<string> = new Set();

  constructor() {
    super();
    this.head = null;
    this.connections = [];
    this.catalogue = [];
    this.draft = emptyDraft();
    this.unparsed = new Map();
    this.pending = false;
    this.failure = null;
    this.opened = new Set();
  }

  override connectedCallback(): void {
    super.connectedCallback();
    this.#guardUnload();
  }

  override disconnectedCallback(): void {
    window.removeEventListener('beforeunload', this.#askBeforeLeaving);
    super.disconnectedCallback();
  }

  protected override willUpdate(changed: PropertyValues<this>): void {
    if (changed.has('head') && this.head) this.#follow(this.head);
  }

  protected override updated(): void {
    this.#guardUnload();
  }

  /** Whether the reader has changes that are not published: edits, or JSON they typed that does not parse yet. */
  get dirty(): boolean {
    return this.unparsed.size > 0 || changes(this.#baseline, this.draft).length > 0;
  }

  /** Leaving the page (a reload, a closed tab) would lose the changes that are not published, so the browser asks
   *  first; Settings asks as it closes, by the same `dirty`. The same function is added and removed, so doing either
   *  twice changes nothing. */
  readonly #askBeforeLeaving = (event: BeforeUnloadEvent): void => {
    event.preventDefault();
    event.returnValue = '';
  };

  #guardUnload(): void {
    if (this.dirty) window.addEventListener('beforeunload', this.#askBeforeLeaving);
    else window.removeEventListener('beforeunload', this.#askBeforeLeaving);
  }

  /** Take a new head for the draft's own, unless the reader has edits to lose: those stay, read against the new head. */
  #follow(head: BindingsHead): void {
    if (this.#based !== undefined && head.revision === this.#based) return;
    if (this.#based === undefined || !this.dirty) {
      this.#reset(head);
      return;
    }
    this.#based = head.revision;
    this.#baseline = draftOf(head.document);
    this.failure = new ApiError(409, {errorKind: BINDINGS_REVISION_CONFLICT});
  }

  #reset(head: BindingsHead): void {
    this.#based = head.revision;
    this.#baseline = draftOf(head.document);
    this.draft = structuredClone(this.#baseline);
    this.unparsed = new Map();
    this.failure = null;
  }

  #set(path: Path, value: unknown): void {
    this.draft = setAt(this.draft, path, value);
    if (!isRevisionConflict(this.failure)) this.failure = null;
  }

  /** Replace a whole assignment, which takes with it what the reader typed into its JSON options. */
  #replace(path: Path, value: unknown): void {
    const scope = `${scopeOf(path)}-`;
    this.unparsed = new Map([...this.unparsed].filter(([id]) => !id.startsWith(scope)));
    this.#set(path, value);
  }

  #setUnparsed = (id: string, text: string | null): void => {
    const next = new Map(this.unparsed);
    if (text === null) next.delete(id);
    else next.set(id, text);
    this.unparsed = next;
  };

  /** The Connection a new assignment starts on: the first the administrator can still use. */
  get #firstConnection(): string {
    return this.connections.find((connection) => connection.state === 'active')?.connectionId ?? '';
  }

  #env(path: Path, suggestions?: readonly string[]): FieldEnv {
    return {
      scope: scopeOf(path), set: (key, value) => { this.#set([...path, key], value); },
      json: {unparsed: this.unparsed, set: this.#setUnparsed}, suggestions, place: path, missing: this.#gaps,
    };
  }

  /** The models the catalogue knows on this Connection's endpoint, for the provider the assignment calls. */
  #suggestions(connection: string, provider: string): string[] {
    const host = this.connections.find((item) => item.connectionId === connection)?.host ?? null;
    return this.catalogue.filter((entry) => entry.provider === provider && endpointHost(entry.baseUrl) === host).map((entry) => entry.model);
  }

  #connectionField(path: Path, current: string | undefined, context?: string): TemplateResult {
    // A Connection that is retired or revoked can no longer be chosen, but stays on the assignment that holds it.
    const choices: Choice[] = this.connections.filter((connection) => connection.state === 'active' || connection.connectionId === current).map((connection) => ({
      value: connection.connectionId,
      label: () => (connection.state === 'active' ? connection.name
        : msg(str`${connection.name} (${STATE_LABEL[connection.state]()})`, {id: 'models.connectionState'})),
    }));
    return pickerField({
      key: 'connection', id: `${scopeOf(path)}-connection`, label: msg('Connection', {id: 'models.connection'}), value: current ?? '', choices,
      placeholder: msg('Choose a Connection', {id: 'models.chooseConnection'}), lacking: this.#gaps.has(placeOf([...path, 'connection'])), context,
      onChange: (value) => { this.#set([...path, 'connection'], value); },
    });
  }

  #toggleOptions(id: string): void {
    const next = new Set(this.opened);
    if (!next.delete(id)) next.add(id);
    this.opened = next;
  }

  /** The options of an assignment, which the reader opens when they want them, and cannot shut over JSON that
   *  does not parse yet: its problem would be out of sight while Publish waits on it. */
  #options(path: Path, name: string, specs: readonly FieldSpec[], model: Readonly<Record<string, unknown>>, env: FieldEnv): TemplateResult {
    const scope = scopeOf(path);
    const id = `${scope}-options`;
    const unfinished = [...this.unparsed.keys()].some((json) => json.startsWith(`${scope}-`) && !json.slice(scope.length + 1).includes('-'));
    const open = unfinished || this.opened.has(id);
    return html`<div class=${styles.stack}>
      <button type="button" class="dl-text-action dl-text-action--disclosure ${styles.lone}" aria-expanded=${String(open)} aria-controls=${id}
        aria-disabled=${String(unfinished)} aria-label=${msg(str`Options for ${name}`, {id: 'models.optionsFor'})}
        @click=${() => { if (!unfinished) this.#toggleOptions(id); }}>${msg('Options', {id: 'models.options'})}${icon('chevron-down', {size: 'xs'})}</button>
      <div id=${id} ?hidden=${!open}><div class="${styles.grid} ${styles.optionsGrid}">${renderFields(specs, model, env)}</div></div>
    </div>`;
  }

  #chatModel(path: Path, model: ChatDraft, name: string): TemplateResult {
    const {specs, env: fields} = forProvider(CHAT_OPTIONS, model.provider, this.#env(path, this.#suggestions(model.connection, model.provider)));
    return html`<div class=${styles.grid}>
        ${this.#connectionField(path, model.connection)}${renderField(CHAT_PROVIDER, model.provider, fields)}${renderField(MODEL, model.model, fields)}
      </div>
      ${this.#options(path, name, specs, model, fields)}`;
  }

  /** A chat role: the default's assignment, or its own, which starts as a copy of the default's. */
  #choice(path: Path, name: string, value: ChatDraft | 'inherit' | null | undefined): TemplateResult {
    const own = typeof value === 'object' && value !== null;
    const group = scopeOf(path);
    const start = (): ChatDraft => structuredClone(this.draft.chat.default) ?? newChat(this.#firstConnection);
    return html`<div class=${styles.role} data-role=${path.at(-1)}>
      <div class=${styles.head}><h5 class=${styles.title}>${name}</h5>
        <div class="dl-chips" role="radiogroup" aria-label=${name}>
          <label class="dl-chip"><input type="radio" name=${group} value="inherit" .checked=${!own}
            @change=${() => { this.#replace(path, 'inherit'); }}>${SAME_AS_DEFAULT()}</label>
          <label class="dl-chip"><input type="radio" name=${group} value="own" .checked=${own}
            @change=${() => { this.#replace(path, start()); }}>${msg('Its own model', {id: 'models.ownModel'})}</label>
        </div></div>
      ${typeof value === 'object' && value !== null ? this.#chatModel(path, value, name) : nothing}
    </div>`;
  }

  /** One card: its heading and note, its body, and what follows the body inside it. */
  #card(card: {key: string; title: string; note?: string; body: TemplateResult | typeof nothing; tail?: TemplateResult}): TemplateResult {
    const {key, title, note, body, tail} = card;
    return html`<section class=${shared.card} aria-labelledby="models-${key}-title" data-card=${key}>
      <div class=${styles.body}><h4 id="models-${key}-title" class=${styles.title} tabindex="-1">${title}</h4>${note ? html`<p class="dl-note">${note}</p>` : nothing}${body}</div>${tail ?? nothing}
    </section>`;
  }

  #start(kind: 'chat' | 'embedding', label: string, run: () => void): TemplateResult {
    return html`<button type="button" class="dl-btn ${styles.lone}" id="models-start-${kind}" data-start=${kind} @click=${run}>${label}</button>`;
  }

  #chat(): TemplateResult {
    const model = this.draft.chat.default;
    return this.#card({
      key: 'chat', title: msg('Chat models', {id: 'models.chat'}), note: msg('The default model answers wherever a role does not have its own.', {id: 'models.chatHint'}),
      body: model === null
        ? this.#start('chat', msg('Choose the default model', {id: 'models.chooseDefault'}), () => { this.#replace(['chat', 'default'], newChat(this.#firstConnection)); })
        : this.#chatModel(['chat', 'default'], model, msg('Default model', {id: 'models.defaultModel'})),
      tail: html`${ROLES.map(([role, name]) => this.#choice(['chat', 'roles', role], name(), this.draft.chat.roles[role]))}`,
    });
  }

  #embedding(): TemplateResult {
    const model = this.draft.embedding;
    const env = this.#env(['embedding']);
    return this.#card({
      key: 'embedding', title: msg('Embedding', {id: 'models.embedding'}),
      note: msg('Once the corpus holds vectors, the model and the dimension cannot change here: a query must embed as the corpus did.', {id: 'models.embeddingHint'}),
      body: model === null
        ? this.#start('embedding', msg('Choose the embedding model', {id: 'models.chooseEmbedding'}), () => { this.#replace(['embedding'], newEmbedding(this.#firstConnection)); })
        : html`<div class=${styles.grid}>
            ${this.#connectionField(['embedding'], model.connection)}${renderField(EMBEDDING_PROVIDER, model.provider, env)}
            ${renderField(MODEL, model.model, env)}${renderField(DIMENSION, model.dim, env)}
          </div>${this.#options(['embedding'], msg('Embedding', {id: 'models.embedding'}), EMBEDDING_OPTIONS, model, env)}`,
    });
  }

  /** The reranker as one wire or the other: a chat model that scores names no Connection of its own. */
  #rerankAs(rerank: RerankDraft, enabled: boolean, strategy: RerankDraft['strategy']): void {
    const scoring = strategy === 'chat_llm_reranker';
    this.#replace(['rerank'], {
      ...rerank, enabled, strategy, scorer: scoring ? (rerank.scorer ?? 'inherit') : null,
      connection: scoring ? null : (rerank.connection ?? this.#firstConnection), model: scoring ? null : (rerank.model ?? ''),
    });
  }

  /** Turned off, the reranker keeps what is complete and drops what is half stated, which no field shows any more;
   *  the hidden JSON options of its scorer go with it, so nothing unseen holds back a publication. */
  #rerankOff(rerank: RerankDraft): void {
    const {scorer: stated = null} = rerank;
    const scorer = typeof stated === 'object' && stated !== null && !(stated.connection && stated.model) ? null : stated;
    const hosted = Boolean(rerank.connection && rerank.model);
    this.#replace(['rerank'], {...rerank, enabled: false, scorer, connection: hosted ? rerank.connection : null, model: hosted ? rerank.model : null});
  }

  #rerank(): TemplateResult {
    const rerank = this.draft.rerank;
    const env: FieldEnv = {
      ...this.#env(['rerank']),
      set: (key, value) => {
        const strategy = RERANK_STRATEGIES.find((candidate) => candidate === value);
        if (key === 'strategy' && strategy) this.#rerankAs(rerank, true, strategy);
        else this.#set(['rerank', key], value);
      },
    };
    const hosted = rerank.strategy !== 'chat_llm_reranker';
    const chip = (on: boolean, label: string): TemplateResult => html`<label class="dl-chip"><input type="radio" name="models-rerank-enabled"
      value=${on ? 'on' : 'off'} .checked=${rerank.enabled === on}
      @change=${() => { if (on) this.#rerankAs(rerank, true, rerank.strategy); else this.#rerankOff(rerank); }}>${label}</label>`;
    return this.#card({
      key: 'rerank', title: msg('Rerank', {id: 'models.rerank'}),
      body: html`
        <div class="dl-chips" role="radiogroup" aria-label=${msg('Rerank', {id: 'models.rerank'})}>
          ${chip(false, msg('Off', {id: 'models.off'}))}${chip(true, msg('On', {id: 'models.on'}))}
        </div>
        ${rerank.enabled ? html`<div class=${styles.grid}>
            ${renderField(RERANK_STRATEGY, rerank.strategy, env)}
            ${hosted ? html`${this.#connectionField(['rerank'], rerank.connection ?? undefined)}${renderField(MODEL, rerank.model ?? '', env)}` : nothing}
          </div>
          ${hosted ? nothing : this.#choice(['rerank', 'scorer'], msg('Scoring model', {id: 'models.scorer'}), rerank.scorer)}
          ${this.#options(['rerank'], msg('Rerank', {id: 'models.rerank'}), RERANK_OPTIONS, rerank, env)}` : nothing}`,
    });
  }

  /** Move focus within one Web chain once the draft has drawn it again: `find` names the control, from the card. */
  async #focusInChain(operation: 'search' | 'extract', find: (card: HTMLElement) => HTMLElement | null | undefined): Promise<void> {
    await this.updateComplete;
    const card = this.querySelector<HTMLElement>(`[data-card="web-${operation}"]`);
    if (card) find(card)?.focus();
  }

  /** One Web chain: the providers tried in this order, each on a Connection (the Agent Browser holds no key). */
  #chain(operation: 'search' | 'extract', title: string): TemplateResult {
    const chain: readonly WebChainEntry[] = this.draft.web[operation];
    const offered: readonly WebProvider[] = operation === 'search' ? WEB_ADAPTERS : EXTRACT_ADAPTERS;
    const free = offered.filter((adapter) => !chain.some((entry) => entry.adapter === adapter));
    const write = (next: readonly WebChainEntry[]): void => { this.#replace(['web', operation], next); };
    /** An entry takes a place in the chain, and focus follows it: to the control that moved it, or to the opposite
     *  one where that control is now disabled (the entry is at an end). */
    const move = (adapter: WebProvider, from: number, to: number): void => {
      const next = [...chain];
      next.splice(to, 0, ...next.splice(from, 1));
      write(next);
      const [same, opposite] = to < from ? (['move-up', 'move-down'] as const) : (['move-down', 'move-up'] as const);
      void this.#focusInChain(operation, (card) => {
        const row = card.querySelector(`[data-entry="${adapter}"]`);
        const button = row?.querySelector<DlIconButton>(`[data-action="${same}"]`);
        return button?.disabled === false ? button : row?.querySelector<DlIconButton>(`[data-action="${opposite}"]`);
      });
    };
    /** The entry that stood after the removed one is the reader's next stop, and Add where none does. */
    const remove = (index: number): void => {
      write(chain.filter((_, position) => position !== index));
      void this.#focusInChain(operation, (card) => card.querySelectorAll<DlIconButton>('[data-entry] [data-action="remove"]')[index]
        ?? card.querySelector<HTMLElement>('[data-add-adapter]'));
    };
    /** The Add button that was pressed goes with the provider it added, so focus goes to what the new entry needs: its Connection. */
    const add = (adapter: WebProvider): void => {
      write([...chain, newWebEntry(adapter, this.#firstConnection)]);
      void this.#focusInChain(operation, (card) => {
        const row = card.querySelector(`[data-entry="${adapter}"]`);
        return row?.querySelector<HTMLElement>('[data-picker-trigger]') ?? row?.querySelector<DlIconButton>('[data-action="remove"]');
      });
    };
    return this.#card({
      key: `web-${operation}`, title, note: msg('Tried in this order; the next one takes over when every key of one is out.', {id: 'models.chainHint'}),
      body: html`
        ${chain.length === 0 ? html`<p class="dl-note">${msg('Off: no provider is set.', {id: 'models.chainOff'})}</p>` : nothing}
        <ol class="${shared.list} ${styles.chain}" role="list">
          ${repeat(chain, (entry) => entry.adapter, (entry, index) => {
            const name = webProviderName(entry.adapter);
            const nameId = `${scopeOf(['web', operation, index])}-name`;
            return html`<li class=${styles.entry} data-entry=${entry.adapter}>
              <div class=${styles.head}>
                <span id=${nameId} class=${styles.title}>${name}</span>
                <span class=${styles.actions}>
                  ${iconAction('move-up', msg(str`Move ${name} up`, {id: 'models.moveUp'}), () => { move(entry.adapter, index, index - 1); }, index === 0)}
                  ${iconAction('move-down', msg(str`Move ${name} down`, {id: 'models.moveDown'}), () => { move(entry.adapter, index, index + 1); }, index === chain.length - 1)}
                  ${iconAction('remove', msg(str`Remove ${name}`, {id: 'models.removeEntry'}), () => { remove(index); })}
                </span>
              </div>
              ${'connection' in entry ? this.#connectionField(['web', operation, index], entry.connection, nameId)
                : html`<p class="dl-note">${msg('The Agent Browser holds no key.', {id: 'models.browserNoKey'})}</p>`}
            </li>`;
          })}
        </ol>
        ${free.length === 0 ? nothing : html`<div class=${styles.add} data-add=${operation}>
          ${free.map((adapter) => html`<button type="button" class="dl-btn" data-add-adapter=${adapter}
            aria-label=${msg(str`Add ${webProviderName(adapter)}`, {id: 'models.addProvider'})} @click=${() => { add(adapter); }}>${icon('add', {size: 'xs'})}${webProviderName(adapter)}</button>`)}
        </div>`}`,
    });
  }

  /** Focus goes to a card's heading once the draft has been drawn again: the control that sent the command is gone or off. */
  async #focusHeading(card: string): Promise<void> {
    await this.updateComplete;
    this.querySelector<HTMLElement>(`#models-${card}-title`)?.focus();
  }

  async #publish(trigger: HTMLElement): Promise<void> {
    const signal = this.lifetime;
    if (this.pending || signal.aborted) return;
    // Publish is off while the request is out, and a browser may move focus off a control that turns off: where the
    // reader pressed it by the keyboard and the publication fails, they are put back on it.
    const held = document.activeElement === trigger;
    this.pending = true;
    this.failure = null;
    const outcome = await publication(signal, (sending) => publishBindings(this.#based ?? null, this.draft, sending));
    if (outcome === null) return;
    this.pending = false;
    if ('error' in outcome) {
      this.failure = outcome.error;
      if (held) {
        await this.updateComplete;
        trigger.focus();
      }
    } else {
      const head = outcome.result;
      this.#reset(head);
      requestToast(this, {message: head.published
        ? msg(str`Published ${shortRevision(head.revision ?? '')}.`, {id: 'models.published'})
        : msg('These models were already published. Nothing changed.', {id: 'models.alreadyPublished'})});
      void this.#focusHeading('publish');
    }
    raise(this, 'dl-models-changed');
  }

  #loadPublished = (): void => {
    if (!this.head) return;
    this.#reset(this.head);
    void this.#focusHeading('publish');
  };

  /** What a head that moved under the draft says: the draft stays, and is read against that head. */
  get #conflict(): ConflictNote {
    return {
      note: msg('Someone else published first, so nothing was published here. Your changes are kept; the list above shows them against their version.', {id: 'models.conflict'}),
      action: {label: msg('Discard my changes and load the published version', {id: 'models.discardMine'}), run: this.#loadPublished},
    };
  }

  /** What Publish still waits for, each by the place the document names, with the control that states it. */
  get #blockers(): readonly {place: string; control: string}[] {
    const starts: Record<string, string> = {'chat.default': 'models-start-chat', embedding: 'models-start-embedding'};
    const lacking = [...this.#gaps].map((place) => ({place, control: starts[place] ?? `models-${place.replace(/\[(\d+)\]/g, '.$1').split('.').join('-')}`}));
    const unfinished = [...this.unparsed.keys()].map((control) => ({place: control.replace(/^models-/, '').split('-').join('.'), control}));
    return [...lacking, ...unfinished];
  }

  /** Take the reader to the control a place still needs. */
  #reveal(control: string): void {
    this.querySelector<HTMLElement>(`[id="${control}"]`)?.focus();
  }

  #publishCard(): TemplateResult {
    const diff = changes(this.#baseline, this.draft);
    const blockers = this.pending ? [] : this.#blockers;
    const ready = blockers.length === 0 && diff.length > 0 && !this.pending;
    return this.#card({
      key: 'publish', title: msg('Publish', {id: 'models.publish'}),
      body: html`
        ${diff.length === 0 ? html`<p class="dl-note">${msg('Nothing differs from the published version.', {id: 'models.noChanges'})}</p>`
          : changeList(diff, (id) => connectionName(this.connections, id))}
        ${this.failure === null ? nothing : failureNote(this.failure, this.#conflict)}
        <div class="dl-dialog-actions"><button type="button" class="dl-btn dl-btn-primary" data-publish ?disabled=${!ready}
          aria-describedby=${blockers.length > 0 ? 'models-publish-reason' : nothing}
          @click=${(event: Event) => { if (event.currentTarget instanceof HTMLElement) void this.#publish(event.currentTarget); }}>${msg('Publish', {id: 'models.publish'})}</button></div>
        ${blockers.length === 0 ? nothing : html`<div id="models-publish-reason" class="dl-note" data-blockers>${msg('Publish is waiting on:', {id: 'models.waitingOn'})}
          <ul class="${shared.list} ${styles.blockers}" role="list">${blockers.map((blocker) => html`<li><button type="button" class="dl-text-action"
            @click=${() => { this.#reveal(blocker.control); }}>${placeText(blocker.place)}</button></li>`)}</ul></div>`}`,
    });
  }

  protected override render(): TemplateResult {
    const head = this.head;
    this.#gaps = missingOf(this.draft);
    return html`<div class=${styles.root}>
      ${head?.revision != null && head.document === null ? html`<p class="dl-callout" data-tone="alert" role="alert" data-unreadable>${msg(
        'The published configuration can no longer be read by this version. Publishing a new one replaces it.', {id: 'models.unreadable'})}</p>` : nothing}
      ${head?.revision === null ? html`<p class="dl-note">${msg('No models are configured yet. Choose a default chat model and an embedding model, then publish.', {id: 'models.unconfigured'})}</p>` : nothing}
      ${this.#chat()}${this.#embedding()}${this.#rerank()}
      ${this.#chain('search', msg('Web search', {id: 'models.webSearch'}))}${this.#chain('extract', msg('Web extract', {id: 'models.webExtract'}))}
      ${this.#publishCard()}
    </div>`;
  }
}

customElements.define('dl-settings-models-roles', DlSettingsModelsRoles);

declare global {
  interface HTMLElementTagNameMap {
    'dl-settings-models-roles': DlSettingsModelsRoles;
  }
}
