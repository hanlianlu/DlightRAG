// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Settings → Models → Connections: the accounts the deployment calls models and Web providers with.
 *
 * A Connection is an endpoint and its keys. The keys are write-only: a field that takes one is never filled, its
 * value is read once when the form is sent, and no reply carries one. What the page can say of a key is its tag,
 * which tells two apart without revealing either. A Connection the published bindings call cannot be retired; the
 * server says so, and the page shows what it says, at the card or form that asked. A command that went through is
 * told as a toast, like every other Settings page's.
 */

import {msg, str} from '@lit/localize';
import {html, nothing, type TemplateResult} from 'lit';
import {repeat} from 'lit/directives/repeat.js';
import {
  type BindingsHead, checkModelConnection, type ConnectionSecret, type ConnectionUse, createModelConnection, type ModelConnection,
  renameModelConnection, retireModelConnection, revokeModelConnection, type RotateSecretInput, rotateModelConnection, type RotationKeySlot,
} from '../api/models.ts';
import type {DlIconButton} from '../design-system/index.ts';
import {getLocale} from '../i18n/locale.ts';
import {dateTime} from '../lib/date-format.ts';
import {raise, typedValue} from '../lib/dom.ts';
import {LightElement} from '../lib/lit-host.ts';
import {unreachable} from '../lib/unreachable.ts';
import styles from '../styles/settings-models.module.css';
import shared from '../styles/settings-page.module.css';
import {errorWords, rotationFailureNote, STATE_LABEL} from './settings-models-labels.ts';
import {modalResult} from './modal.ts';
import {
  API_FAMILY, CHAT_PROVIDER, DIMENSION, EMBEDDING_PROVIDER, type FieldEnv, type FieldSpec, forProvider, iconAction, MODEL, placeText, reasonOf, renderFields,
  RERANK_STRATEGY, STRUCTURED_OUTPUT, WEB_ADAPTER,
} from './settings-models-parts.ts';
import {requestToast} from './toast-request.ts';

type UseKind = ConnectionUse['kind'];
const USE_KINDS: readonly UseKind[] = ['chat', 'embedding', 'rerank', 'web'];
const USE_LABEL: Record<UseKind, () => string> = {
  chat: () => msg('Chat', {id: 'models.useChat'}),
  embedding: () => msg('Embedding', {id: 'models.useEmbedding'}),
  rerank: () => msg('Rerank', {id: 'models.useRerank'}),
  web: () => msg('Web', {id: 'models.useWeb'}),
};
/** What a test states for each kind of call; a chat model that scores is a chat use, so no rerank offers it. */
const USE_FIELDS: Record<UseKind, readonly FieldSpec[]> = {
  chat: [CHAT_PROVIDER, MODEL, API_FAMILY, STRUCTURED_OUTPUT],
  embedding: [EMBEDDING_PROVIDER, MODEL, DIMENSION],
  rerank: [{...RERANK_STRATEGY, choices: RERANK_STRATEGY.choices.filter((strategy) => strategy.value !== 'chat_llm_reranker')}, MODEL],
  web: [WEB_ADAPTER],
};
/** What a test form starts from: every choice that must be stated is on its first option. */
const startOf = (kind: UseKind): Record<string, unknown> => Object.fromEntries(
  USE_FIELDS[kind].flatMap((spec) => (spec.input === 'choice' && !spec.blank ? [[spec.key, spec.choices[0]?.value]] : [])),
);

/** The call a test form states, or `null` while a field the call cannot do without is still empty. */
function connectionUse(kind: UseKind, stated: Readonly<Record<string, unknown>>): ConnectionUse | null {
  const text = (key: string): string | undefined => {
    const value = stated[key];
    return typeof value === 'string' && value !== '' ? value : undefined;
  };
  const [provider, model, strategy, adapter] = [text('provider'), text('model'), text('strategy'), text('adapter')];
  switch (kind) {
    case 'chat':
      return provider && model ? {kind, provider, model, api_family: text('api_family'), structured_output: text('structured_output')} : null;
    case 'embedding':
      return provider && model && typeof stated.dim === 'number' ? {kind, provider, model, dim: stated.dim} : null;
    case 'rerank':
      return strategy && model ? {kind, strategy, model} : null;
    case 'web':
      return adapter ? {kind, adapter} : null;
    default:
      return unreachable(kind);
  }
}

type Action = {id: string; kind: 'test' | 'rotate' | 'rename'};

/** What a command says once it is done: that it went through, told as a toast; or what stays at the card or form
 *  that sent it. A refusal, a key that was saved but did not pass its check, and a test that failed are problems;
 *  a test that passed is a result. */
type Reply = {toast: string} | {notice: {tone: 'problem' | 'result'; text: string}};
interface Notice {
  tone: 'problem' | 'result';
  text: string;
  /** Where it shows: the card or form that asked. */
  at: string;
}
const ADDING = 'add';
/** What follows a command that went through: its form closes, focus goes to its card's heading (the button that
 *  sent it is gone or off), or nothing moves. */
type After = 'close' | 'heading' | 'stay';
/** What a field takes, as the server bounds it. */
const NAME_CHARS = 100;
const KEY_CHARS = 4096;
const HEADER_NAME_CHARS = 64;
const HEADER_VALUE_CHARS = 1024;

/** One key slot in the Add or Rotate form; existing keys carry their 6-hex tag so leaving the field
 *  blank keeps that key without re-entering it. */
interface KeyRow {
  id: number;
  existingTag: string | null;
}

/** A pair of header fields. A value with no name would be dropped without a word, so the name is required
 *  once the value holds something; the page knows that much of the value and no more. */
interface HeaderRow {
  id: number;
  valued: boolean;
}

/** What a form field holds as the reader sent it. */
const fieldText = (data: FormData, name: string): string => {
  const value = data.get(name);
  return typeof value === 'string' ? value.trim() : '';
};
const fieldTexts = (data: FormData, name: string): string[] => data.getAll(name).flatMap((value) => (typeof value === 'string' ? [value.trim()] : []));

/** The keys and headers a form states; a blank field states nothing. */
function headersOf(data: FormData): Record<string, string> {
  const [names, values] = [fieldTexts(data, 'header-name'), fieldTexts(data, 'header-value')];
  return Object.fromEntries(names.flatMap((name, index) => (name === '' ? [] : [[name, values[index] ?? '']] as const)));
}

function secretOf(data: FormData): ConnectionSecret {
  return {
    keys: fieldTexts(data, 'key').filter((key) => key !== ''),
    headers: headersOf(data),
  };
}

/** Build either a classic full replacement (when every slot supplies a new key) or a granular slot patch
 *  (when at least one existing key is kept untouched by leaving its input blank). */
function rotationSecretOf(data: FormData, rows: readonly KeyRow[], hasHeaderRows: boolean): RotateSecretInput {
  const typed = fieldTexts(data, 'key');
  const headers = headersOf(data);
  const slots: RotationKeySlot[] = [];
  for (const [index, row] of rows.entries()) {
    const entered = typed[index] ?? '';
    if (entered !== '') slots.push({replace: entered});
    else if (row.existingTag !== null) slots.push({keep: row.existingTag});
  }
  const keepsExisting = slots.some((slot) => 'keep' in slot);
  if (!keepsExisting) {
    return {
      keys: slots.flatMap((slot) => ('replace' in slot ? [slot.replace] : [])),
      headers,
    };
  }
  return hasHeaderRows
    ? {keySlots: slots, headers, keepHeaders: false}
    : {keySlots: slots, keepHeaders: true};
}

class DlSettingsModelsConnections extends LightElement {
  static properties = {
    connections: {attribute: false}, head: {attribute: false}, adding: {state: true}, action: {state: true}, keyRows: {state: true},
    headerRows: {state: true}, useKind: {state: true}, use: {state: true}, revoking: {state: true}, pending: {state: true},
    notice: {state: true},
  };

  declare connections: ModelConnection[];
  declare head: BindingsHead | null;
  declare adding: boolean;
  declare action: Action | null;
  /** The key fields a secret form shows, and its pairs of header fields, by a number each: a row that is removed
   *  takes what was typed in it, and no other. */
  declare keyRows: KeyRow[];
  declare headerRows: HeaderRow[];
  /** What the test form calls: its kind, and the fields it states. */
  declare useKind: UseKind;
  declare use: Record<string, unknown>;
  declare revoking: ModelConnection | null;
  declare pending: boolean;
  declare notice: Notice | null;
  #rowCount = 0;
  /** Where focus returns when a form closes: the button that opened it, which the form may have replaced. */
  #returnTo = '[data-add]';

  constructor() {
    super();
    this.connections = [];
    this.head = null;
    this.adding = false;
    this.action = null;
    this.keyRows = [];
    this.headerRows = [];
    this.useKind = 'chat';
    this.use = {};
    this.revoking = null;
    this.pending = false;
    this.notice = null;
  }

  /** Open the form of one action, or the add form. */
  #open(action: Action | null): void {
    this.#returnTo = action === null ? '[data-add]' : `[data-connection="${action.id}"] [data-act="${action.kind}"]`;
    this.adding = action === null;
    this.action = action;
    if (action?.kind === 'rotate') {
      const target = this.connections.find((item) => item.connectionId === action.id);
      const tags = target?.keyTags ?? [];
      this.keyRows = tags.length > 0
        ? tags.map((tag) => ({id: this.#rowCount++, existingTag: tag}))
        : [{id: this.#rowCount++, existingTag: null}];
    } else {
      this.keyRows = [{id: this.#rowCount++, existingTag: null}];
    }
    this.headerRows = [];
    this.useKind = 'chat';
    this.use = startOf('chat');
    this.notice = null;
  }

  async #close(): Promise<void> {
    this.adding = false;
    this.action = null;
    await this.updateComplete;
    this.querySelector<HTMLElement>(this.#returnTo)?.focus();
  }

  /** Send one command, whose notice shows at `at` (the add form, or a Connection's card); the page reads again either way. */
  async #run(at: string, work: (signal: AbortSignal) => Promise<Reply>, after: After = 'stay'): Promise<void> {
    const signal = this.lifetime;
    if (this.pending || signal.aborted) return;
    this.pending = true;
    this.notice = null;
    let reply: Reply;
    let sent = true;
    try {
      reply = await work(signal);
    } catch (error) {
      sent = false;
      reply = {notice: {tone: 'problem', text: reasonOf(error)}};
    }
    if (signal.aborted) return;
    this.pending = false;
    if ('toast' in reply) requestToast(this, {message: reply.toast});
    else this.notice = {...reply.notice, at};
    // Focus moves once the buttons can take it again, which they cannot while a command is in flight.
    if (sent && after === 'close') await this.#close();
    if (sent && after === 'heading') {
      await this.updateComplete;
      this.querySelector<HTMLElement>(`[data-connection="${at}"] [data-heading]`)?.focus();
    }
    raise(this, 'dl-models-changed');
  }

  /** A form's handler: it reads its fields when sent, and what it answers is what the page tells the reader. */
  #submit(at: string, send: (data: FormData, signal: AbortSignal) => Promise<Reply>): (event: SubmitEvent) => void {
    return (event) => {
      event.preventDefault();
      const form = event.currentTarget;
      if (!(form instanceof HTMLFormElement)) return;
      const data = new FormData(form);
      void this.#run(at, (signal) => send(data, signal), 'close');
    };
  }

  /** What a command left at `at`: a problem is an alert of its own, and a result is told in a polite region that is
   *  always on the page, so that it is announced when it comes. */
  #noticeAt(at: string): TemplateResult {
    const notice = this.notice?.at === at ? this.notice : null;
    return html`${notice?.tone === 'problem' ? html`<p class="dl-field-error" role="alert" data-notice>${notice.text}</p>` : nothing}
      <div class=${styles.live} aria-live="polite">${notice?.tone === 'result' ? html`<p class="dl-note" data-notice>${notice.text}</p>` : nothing}</div>`;
  }

  /** A secret is typed once and kept by no one: password managers are told to leave the field alone. */
  #sealed(
    name: string,
    id: string,
    label: string,
    max: number,
    required: boolean,
    onInput?: (event: Event) => void,
    placeholder?: string,
  ): TemplateResult {
    return html`<input id=${id} class="dl-input ${styles.control}" type="password" name=${name} maxlength=${max} autocomplete="off"
      data-1p-ignore data-lpignore="true" data-bwignore ?required=${required} aria-label=${label}
      placeholder=${placeholder ?? nothing} @input=${onInput}>`;
  }

  /** A row is added, and the reader is where they type into it. */
  async #addRow(kind: 'key' | 'header'): Promise<void> {
    if (kind === 'key') this.keyRows = [...this.keyRows, {id: this.#rowCount++, existingTag: null}];
    else this.headerRows = [...this.headerRows, {id: this.#rowCount++, valued: false}];
    await this.updateComplete;
    [...this.querySelectorAll(`[data-row="${kind}"]`)].at(-1)?.querySelector('input')?.focus();
  }

  /** A row is removed, and the reader is on the row that stood after it, or on Add where none does. */
  async #removeRow(kind: 'key' | 'header', index: number): Promise<void> {
    if (kind === 'key') this.keyRows = this.keyRows.filter((_, position) => position !== index);
    else this.headerRows = this.headerRows.filter((_, position) => position !== index);
    await this.updateComplete;
    const next = this.querySelectorAll<DlIconButton>(`[data-row="${kind}"] [data-action="remove"]`)[index];
    (next && !next.disabled ? next : this.querySelector<HTMLElement>(`[data-add-row="${kind}"]`))?.focus();
  }

  #setValued(row: HeaderRow, valued: boolean): void {
    if (row.valued !== valued) this.headerRows = this.headerRows.map((each) => (each === row ? {...each, valued} : each));
  }

  #secretFields(mode: 'add' | 'rotate' = 'add'): TemplateResult {
    const hasExisting = mode === 'rotate' && this.keyRows.some((row) => row.existingTag !== null);
    return html`
      <fieldset class="dl-field">
        <legend class="dl-field-label">${msg('Keys', {id: 'models.keys'})}</legend>
        ${repeat(this.keyRows, (row) => row.id, (row, index) => html`<div class=${styles.secretRow} data-row="key" data-existing-tag=${row.existingTag ?? nothing}>
          ${mode === 'rotate'
            ? html`<div class="dl-field">
                <label class="dl-field-label ${styles.keyLabel}" for="models-key-${row.id}">
                  <span>${msg(str`Key ${index + 1}`, {id: 'models.keyN'})}</span>
                  ${row.existingTag !== null ? html`<span class="dl-tag">${row.existingTag}</span>` : nothing}
                </label>
                ${row.existingTag !== null
                  ? this.#sealed(
                      'key',
                      `models-key-${row.id}`,
                      msg(str`Key ${index + 1} (${row.existingTag})`, {id: 'models.keyNTag'}),
                      KEY_CHARS,
                      false,
                      undefined,
                      msg(str`Leave blank to keep ${row.existingTag}`, {id: 'models.keepKeyPlaceholder'}),
                    )
                  : this.#sealed(
                      'key',
                      `models-key-${row.id}`,
                      msg(str`Key ${index + 1}`, {id: 'models.keyN'}),
                      KEY_CHARS,
                      true,
                      undefined,
                      msg('Enter new key', {id: 'models.newKeyPlaceholder'}),
                    )}
              </div>`
            : this.#sealed('key', `models-key-${row.id}`, msg(str`Key ${index + 1}`, {id: 'models.keyN'}), KEY_CHARS, index === 0)}
          ${iconAction('remove', msg(str`Remove key ${index + 1}`, {id: 'models.removeKey'}), () => { void this.#removeRow('key', index); }, this.keyRows.length === 1)}
        </div>`)}
        ${hasExisting
          ? html`<p class="dl-note">${msg('Leave an existing key blank to keep it, enter a new value to replace it, or remove it.', {id: 'models.rotateKeysHint'})}</p>`
          : nothing}
        <button type="button" class="dl-btn ${styles.lone}" data-add-row="key" @click=${() => { void this.#addRow('key'); }}>${msg('Add another key', {id: 'models.addKey'})}</button>
      </fieldset>
      <fieldset class="dl-field">
        <legend class="dl-field-label">${msg('Request headers', {id: 'models.headers'})}</legend>
        ${repeat(this.headerRows, (row) => row.id, (row, index) => html`<div class=${styles.secretRow} data-row="header">
          <div class=${styles.pair}>
            <div class="dl-field"><label class="dl-field-label" for="models-header-name-${row.id}">${msg('Header name', {id: 'models.headerName'})}</label>
              <input id="models-header-name-${row.id}" class="dl-input ${styles.control}" name="header-name" maxlength=${HEADER_NAME_CHARS} autocomplete="off"
                ?required=${row.valued} aria-label=${msg(str`Header name ${index + 1}`, {id: 'models.headerNameN'})}></div>
            <div class="dl-field"><label class="dl-field-label" for="models-header-value-${row.id}">${msg('Header value', {id: 'models.headerValue'})}</label>
              ${this.#sealed('header-value', `models-header-value-${row.id}`, msg(str`Header value ${index + 1}`, {id: 'models.headerValueN'}), HEADER_VALUE_CHARS, false,
                (event) => { this.#setValued(row, typedValue(event) !== ''); })}</div>
          </div>
          ${iconAction('remove', msg(str`Remove header ${index + 1}`, {id: 'models.removeHeader'}), () => { void this.#removeRow('header', index); })}
        </div>`)}
        <button type="button" class="dl-btn ${styles.lone}" data-add-row="header" @click=${() => { void this.#addRow('header'); }}>${msg('Add a header', {id: 'models.addHeader'})}</button>
        <p class="dl-note">${msg('Keys of one account are interchangeable. A header carries a credential a gateway wants. Neither is shown again.', {id: 'models.secretHint'})}</p>
      </fieldset>`;
  }

  #actions(submit: string): TemplateResult {
    return html`<div class="dl-dialog-actions">
      <button type="button" @click=${() => { void this.#close(); }}>${msg('Cancel', {id: 'models.cancel'})}</button>
      <button type="submit" class="dl-btn dl-btn-primary" ?disabled=${this.pending}>${submit}</button>
    </div>`;
  }

  #nameField(value = ''): TemplateResult {
    return html`<div class="dl-field" data-field="name"><label class="dl-field-label" for="models-name">${msg('Name', {id: 'models.name'})}</label>
      <input id="models-name" name="name" class="dl-input ${styles.control}" required maxlength=${NAME_CHARS} autocomplete="off" .value=${value}></div>`;
  }

  #addForm(): TemplateResult {
    return html`<form class=${styles.form} data-form="add" @submit=${this.#submit(ADDING, async (data, signal) => {
      const name = fieldText(data, 'name');
      const url = fieldText(data, 'base_url');
      await createModelConnection({name, baseUrl: url === '' ? null : url, secret: secretOf(data)}, signal);
      return {toast: msg(str`Added ${name}.`, {id: 'models.added'})};
    })}>
      <div class=${styles.grid}>
        ${this.#nameField()}
        <div class="dl-field" data-field="base_url"><label class="dl-field-label" for="models-url">${msg('Endpoint URL', {id: 'models.endpoint'})}</label>
          <input id="models-url" name="base_url" class="dl-input ${styles.control}" type="url" autocomplete="off" placeholder="https://api.example.com/v1"></div>
      </div>
      <p class="dl-note">${msg('Leave the URL empty for the provider\'s own endpoint. It cannot change later: another endpoint is another Connection.', {id: 'models.endpointHint'})}</p>
      ${this.#secretFields()}
      ${this.#actions(msg('Add connection', {id: 'models.addConnection'}))}
    </form>`;
  }

  #testForm(connection: ModelConnection): TemplateResult {
    const env: FieldEnv = {scope: `models-test-${connection.connectionId}`, set: (key, value) => { this.use = {...this.use, [key]: value}; }};
    // The same wire-family rule as a role's model: only OpenAI's is offered, and another provider drops it.
    const {specs, env: fields} = forProvider(USE_FIELDS[this.useKind], this.use.provider, env);
    return html`<form class=${styles.form} data-form="test" @submit=${(event: SubmitEvent) => {
      event.preventDefault();
      const use = connectionUse(this.useKind, this.use);
      if (use === null) return;
      void this.#run(connection.connectionId, async (signal) => {
        const check = (await checkModelConnection(connection.connectionId, use, signal)).lastCheck;
        return check?.outcome === 'ok'
          ? {notice: {tone: 'result', text: msg(str`The call to ${connection.name} worked (${check.latencyMs} ms).`, {id: 'models.testPassed'})}}
          : {notice: {tone: 'problem', text: check?.errorClass
            ? msg(str`The call to ${connection.name} failed: ${errorWords(check.errorClass)}.`, {id: 'models.testFailed'})
            : msg(str`The call to ${connection.name} failed.`, {id: 'models.testFailedPlain'})}};
      });
    }}>
      <fieldset class="dl-field" data-field="kind">
        <legend class="dl-field-label">${msg('What to call', {id: 'models.callKind'})}</legend>
        <div class="dl-chips">${USE_KINDS.map((kind) => html`<label class="dl-chip"><input type="radio" name="models-use-${connection.connectionId}" value=${kind}
          .checked=${this.useKind === kind} @change=${() => { this.useKind = kind; this.use = startOf(kind); }}>${USE_LABEL[kind]()}</label>`)}</div>
      </fieldset>
      <div class=${styles.grid}>${renderFields(specs, this.use, fields)}</div>
      ${this.#actions(msg('Run test', {id: 'models.runTest'}))}
    </form>`;
  }

  #renameForm(connection: ModelConnection): TemplateResult {
    return html`<form class=${styles.form} data-form="rename" @submit=${this.#submit(connection.connectionId, async (data, signal) => {
      const name = fieldText(data, 'name');
      await renameModelConnection(connection.connectionId, name, signal);
      return {toast: msg(str`Renamed to ${name}.`, {id: 'models.renamed'})};
    })}>
      ${this.#nameField(connection.name)}
      ${this.#actions(msg('Rename', {id: 'models.rename'}))}
    </form>`;
  }

  #rotateForm(connection: ModelConnection): TemplateResult {
    return html`<form class=${styles.form} data-form="rotate" @submit=${this.#submit(connection.connectionId, async (data, signal) => {
      const payload = rotationSecretOf(data, this.keyRows, this.headerRows.length > 0);
      const {failures} = await rotateModelConnection(connection.connectionId, payload, signal);
      return failures.length === 0
        ? {toast: msg(str`Rotated the keys of ${connection.name}.`, {id: 'models.rotated'})}
        : {notice: {tone: 'problem', text: rotationFailureNote(failures)}};
    })}>
      <p class="dl-note">${msg('The new keys replace the old ones for every use of this Connection, including Runs already going.', {id: 'models.rotateHint'})}</p>
      ${this.#secretFields('rotate')}
      ${this.#actions(msg('Rotate keys', {id: 'models.rotateKeys'}))}
    </form>`;
  }

  /** The form of the action that is open at this Connection, if any. */
  #formOf(connection: ModelConnection): TemplateResult | typeof nothing {
    if (this.action?.id !== connection.connectionId) return nothing;
    switch (this.action.kind) {
      case 'test': return this.#testForm(connection);
      case 'rotate': return this.#rotateForm(connection);
      case 'rename': return this.#renameForm(connection);
      default: return unreachable(this.action.kind);
    }
  }

  async #revoke(connection: ModelConnection, trigger: HTMLElement): Promise<void> {
    const dialog = this.querySelector<HTMLDialogElement>('#models-revoke');
    if (!dialog || this.pending) return;
    this.revoking = connection;
    await this.updateComplete;
    const outcome = await modalResult(this, dialog, () => trigger.focus(), this.lifetime);
    this.revoking = null;
    if (outcome !== 'revoke') return;
    await this.#run(connection.connectionId, async (signal) => {
      await revokeModelConnection(connection.connectionId, signal);
      return {toast: msg(str`Revoked ${connection.name}.`, {id: 'models.revoked'})};
    }, 'heading');
  }

  #checkLine(connection: ModelConnection): string {
    const check = connection.lastCheck;
    if (check === null) return msg('Not tested yet', {id: 'models.untested'});
    const when = dateTime(check.at.toISOString(), getLocale());
    if (check.outcome === 'ok') return msg(str`Tested ${when}: worked (${check.latencyMs} ms)`, {id: 'models.checkOk'});
    return check.errorClass
      ? msg(str`Tested ${when}: failed (${errorWords(check.errorClass)})`, {id: 'models.checkFailed'})
      : msg(str`Tested ${when}: failed`, {id: 'models.checkFailedPlain'});
  }

  /** Where the published bindings call a Connection, as the server counts them, as one sentence. */
  #usedBy(places: readonly string[]): TemplateResult | string {
    if (places.length === 0) return msg('Not used by the published roles', {id: 'models.unused'});
    const parts = new Intl.ListFormat(getLocale(), {type: 'conjunction'}).formatToParts(places);
    return html`${msg('Used by', {id: 'models.usedBy'})} ${parts.map((part) => (part.type === 'element' ? placeText(part.value) : part.value))}`;
  }

  #card(connection: ModelConnection): TemplateResult {
    const {connectionId: id, name, state} = connection;
    const act = (action: {kind: Action['kind'] | 'retire' | 'revoke'; label: string; run: (button: HTMLElement) => void; off?: boolean; danger?: boolean}): TemplateResult => html`
      <button type="button" class="dl-btn ${action.danger ? 'dl-btn-danger-text' : ''}" data-act=${action.kind} ?disabled=${action.off || this.pending}
        aria-label=${msg(str`${action.label} ${name}`, {id: 'models.actionOn'})}
        @click=${(event: Event) => { if (event.currentTarget instanceof HTMLElement) action.run(event.currentTarget); }}>${action.label}</button>`;
    const open = (kind: Action['kind']) => (): void => { this.#open({id, kind}); };
    const endpoint = connection.host ?? msg('The provider\'s own endpoint', {id: 'models.ownEndpoint'});
    const endpointSummary = connection.keyTags.length === 0
      ? endpoint
      : connection.keyTags.length === 1
        ? msg(str`${endpoint} · Key ${connection.keyTags[0]}`, {id: 'models.endpointKey'})
        : msg(str`${endpoint} · ${connection.keyTags.length} keys (${connection.keyTags.join(', ')})`, {id: 'models.endpointKeys'});
    return html`<article class=${shared.card} data-connection=${id}><div class=${styles.body}>
      <div class=${styles.head}>
        <h4 class=${styles.title} tabindex="-1" data-heading>${name}</h4><span class="dl-tag">${STATE_LABEL[state]()}</span>
      </div>
      <p class="dl-note">${endpointSummary}</p>
      <p class="dl-note">${this.#checkLine(connection)}</p>
      <p class="dl-note">${this.#usedBy(this.head?.uses[id] ?? [])}</p>
      ${state === 'revoked' ? nothing : html`<div class=${styles.actions}>
        ${act({kind: 'test', label: msg('Test', {id: 'models.test'}), run: open('test'), off: state !== 'active'})}
        ${act({kind: 'rotate', label: msg('Rotate', {id: 'models.rotate'}), run: open('rotate'), off: state !== 'active'})}
        ${act({kind: 'rename', label: msg('Rename', {id: 'models.rename'}), run: open('rename')})}
        ${act({kind: 'retire', label: msg('Retire', {id: 'models.retire'}), off: state !== 'active', run: () => {
          void this.#run(id, async (signal) => {
            await retireModelConnection(id, signal);
            return {toast: msg(str`Retired ${name}.`, {id: 'models.retired'})};
          }, 'heading');
        }})}
        ${act({kind: 'revoke', label: msg('Revoke', {id: 'models.revoke'}), danger: true, run: (button) => { void this.#revoke(connection, button); }})}
      </div>`}
      ${this.#formOf(connection)}
      ${this.#noticeAt(id)}
    </div></article>`;
  }

  protected override render(): TemplateResult {
    return html`<div class=${styles.root}>
      ${this.connections.length === 0 ? html`<p class="dl-note">${msg('No Connections yet. Add the account of a model provider to start.', {id: 'models.noConnections'})}</p>` : nothing}
      ${repeat(this.connections, (connection) => connection.connectionId, (connection) => this.#card(connection))}
      <div class=${shared.card}><div class=${styles.body}>
        ${this.adding ? this.#addForm() : html`<button type="button" class="dl-btn ${styles.lone}" data-add ?disabled=${this.pending}
          @click=${() => { this.#open(null); }}>${msg('Add a Connection', {id: 'models.addRow'})}</button>`}
        ${this.#noticeAt(ADDING)}
      </div></div>
      <dialog id="models-revoke" class="confirm-dialog" aria-labelledby="models-revoke-title">
        <form method="dialog" novalidate>
          <h2 id="models-revoke-title">${this.revoking ? msg(str`Revoke ${this.revoking.name}?`, {id: 'models.revokeTitle'}) : msg('Revoke this Connection?', {id: 'models.revokeTitleEmpty'})}</h2>
          <p>${msg('Its keys are erased now, and this cannot be undone. Runs that use it will fail on their next call.', {id: 'models.revokeBody'})}</p>
          <div class="dl-dialog-actions">
            <button type="submit" value="cancel">${msg('Cancel', {id: 'models.cancel'})}</button>
            <button type="submit" value="revoke" class="dl-dialog-danger">${msg('Revoke', {id: 'models.revoke'})}</button>
          </div>
        </form>
      </dialog>
    </div>`;
  }
}

customElements.define('dl-settings-models-connections', DlSettingsModelsConnections);

declare global {
  interface HTMLElementTagNameMap {
    'dl-settings-models-connections': DlSettingsModelsConnections;
  }
}
