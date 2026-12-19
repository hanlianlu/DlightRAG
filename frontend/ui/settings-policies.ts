// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Settings → Runtime policies: the administrator's page for every policy the application knows (ADR 0042).
 *
 * A Runtime Policy is a setting that is read where it is used, so a change holds from the next request, for every
 * user. The page is drawn from what the server describes each policy with (its words in the reader's language, its
 * shape, its default, what a change does at once), so it names no policy and a newly registered one appears with a
 * form. Each policy is edited as a draft that is the JSON the server will be sent; Save sends it on the version
 * that was read, and the server refuses it, in its own words, if the document is wrong (422) or the policy was
 * written since (409), in which case the page shows what it holds now and lets the administrator choose.
 */

import {LOCALE_STATUS_EVENT, msg, str} from '@lit/localize';
import {html, nothing, type TemplateResult} from 'lit';
import {
  getRuntimePolicy,
  type Json,
  type JsonObject,
  listRuntimePolicies,
  listRuntimePolicyChanges,
  type PolicyField,
  type PolicyShape,
  putRuntimePolicy,
  restoreRuntimePolicy,
  type RuntimePolicy,
  type RuntimePolicyChange,
} from '../api/runtime-policies.ts';
import {ApiError} from '../api/wire.ts';
import {icon} from '../design-system/index.ts';
import {getLocale} from '../i18n/locale.ts';
import {dateTime} from '../lib/date-format.ts';
import {LightElement} from '../lib/lit-host.ts';
import {
  type ChangeLine,
  changeLines,
  cloneJson,
  editList,
  leaves,
  type Path,
  pathText,
  refusedPaths,
  type RuleView,
  sameJson,
  setAt,
  shapeAt,
} from '../lib/policy-draft.ts';
import shared from '../styles/settings-page.module.css';
import styles from '../styles/settings-policies.module.css';
import {modalResult} from './modal.ts';
import {type FormContext, policyForm} from './settings-policy-fields.ts';
import {loadState} from './settings-parts.ts';
import {reportSettingsSummary} from './settings-summary.ts';
import {requestToast} from './toast-request.ts';

/** How many changes of a policy's history one request reads; the rest is a press of Load more away. */
const HISTORY_PAGE = 10;

interface History {
  open: boolean;
  /** The first page: reading, read, or failed. */
  status: 'idle' | 'loading' | 'ready' | 'failed';
  changes: RuntimePolicyChange[];
  /** Where the next page starts, or null when everything kept has been read. */
  nextBefore: number | null;
  /** The page after the first: the press of Load more. */
  more: 'idle' | 'loading' | 'failed';
}

/** One policy as the page holds it: what the server last said, and what the administrator has done to it since. */
interface Item {
  policy: RuntimePolicy;
  draft: JsonObject;
  /** What a JSON control shows while its text is not yet JSON, and why, by the path of the control. */
  jsonText: Readonly<Record<string, string>>;
  jsonError: Readonly<Record<string, string>>;
  open: boolean;
  saving: boolean;
  /** The server's refusal of the last save, as it said it. */
  refusal: string | null;
  /** What the policy holds now, when it was written since this page read it. */
  conflict: RuntimePolicy | null;
  /** What the administrator was doing when the conflict came: saving their draft, or restoring the default. */
  conflictIntent: 'save' | 'restore';
  history: History;
}

function fresh(policy: RuntimePolicy): Item {
  return {
    policy,
    draft: cloneJson(policy.document ?? policy.default),
    jsonText: {},
    jsonError: {},
    open: false,
    saving: false,
    refusal: null,
    conflict: null,
    conflictIntent: 'save',
    history: {open: false, status: 'idle', changes: [], nextBefore: null, more: 'idle'},
  };
}

/** Whether the administrator holds something that is not saved: edits, or JSON they typed that does not parse yet. A
 *  document the policy cannot read holds nothing to differ from. */
function dirty(item: Item): boolean {
  if (Object.keys(item.jsonError).length > 0) return true;
  return item.policy.document === null ? false : !sameJson(item.draft, item.policy.document);
}

/** Whether the policy holds what the code's default says, whether it follows the code or stores a copy of it. */
function atDefault(policy: RuntimePolicy): boolean {
  return policy.document !== null && sameJson(policy.document, policy.default);
}

/** Whether the policy follows the code's default: nothing is stored for it (never written, or restored). */
function followsDefault(policy: RuntimePolicy): boolean {
  return policy.updatedAt === null && policy.document !== null;
}

/** A value as a person says it. Where the shape it was drawn from is a value that may be nothing, nothing is said in
 *  the policy's own word for it ("no limit"), which the server gives; the page names no policy. */
function formatValue(value: Json | undefined, shape?: PolicyShape): string {
  if (value === undefined) return msg('not set', {id: 'settings.policies.valueUnset'});
  if (value === null) {
    return (shape?.kind === 'nullable' && shape.noneLabel) || msg('none', {id: 'settings.policies.valueNone'});
  }
  if (value === true) return msg('on', {id: 'settings.policies.valueOn'});
  if (value === false) return msg('off', {id: 'settings.policies.valueOff'});
  if (value === '') return msg('empty', {id: 'settings.policies.valueEmpty'});
  return typeof value === 'object' ? JSON.stringify(value) : String(value);
}

/** What a place in a document is called: the field's title for a plain document, "Default" or "Rule 2: then" for a targeted one. */
function labelOf(shape: PolicyShape, path: Path): string {
  if (shape.kind === 'targeted') {
    if (path[0] === 'default') return msg('Default', {id: 'settings.policies.defaultLabel'});
    if (path[0] === 'rules' && typeof path[1] === 'number') {
      const rule = msg(str`Rule ${path[1] + 1}`, {id: 'settings.policies.ruleTitle'});
      const part = path[2] === 'claim'
        ? msg('claim', {id: 'settings.policies.partClaim'})
        : path[2] === 'value'
          ? msg('is or holds', {id: 'settings.policies.partValue'})
          : msg('then', {id: 'settings.policies.partThen'});
      return `${rule}: ${part}`;
    }
  }
  if (shape.kind === 'object') {
    const field = shape.fields.find((candidate) => candidate.name === path[0]);
    if (field) return [field.title, pathText(path.slice(1))].filter(Boolean).join(' ');
  }
  return pathText(path);
}

/** One line of what a policy holds, for its row while it is closed. */
function summaryOf(policy: RuntimePolicy): string {
  if (policy.document === null) return msg('Its stored document is unreadable', {id: 'settings.policies.summaryUnreadable'});
  const {shape, document} = policy;
  if (shape.kind === 'targeted') {
    const rules = Array.isArray(document.rules) ? document.rules.length : 0;
    const base = msg(str`Default: ${formatValue(document.default, shape.value)}`, {id: 'settings.policies.summaryDefault'});
    if (rules === 0) return msg(str`${base} · no rules`, {id: 'settings.policies.summaryNoRules'});
    return rules === 1
      ? msg(str`${base} · 1 rule`, {id: 'settings.policies.summaryOneRule'})
      : msg(str`${base} · ${rules} rules`, {id: 'settings.policies.summaryRules'});
  }
  if (shape.kind === 'object') {
    const shown = shape.fields.slice(0, 3).map((field: PolicyField) => `${field.title}: ${formatValue(document[field.name], field.shape)}`);
    return shape.fields.length > 3 ? `${shown.join(' · ')} …` : shown.join(' · ');
  }
  return leaves(document).slice(0, 3).map((leaf) => `${pathText(leaf.path)}: ${formatValue(leaf.value, shapeAt(shape, leaf.path))}`).join(' · ');
}

function pathKey(path: Path): string {
  return JSON.stringify(path);
}

export class DlSettingsPolicies extends LightElement {
  static properties = {
    items: {state: true},
    loading: {state: true},
    failure: {state: true},
    restoring: {state: true},
    accessNote: {state: true},
  };

  declare items: Item[];
  /** What the server says once, above every policy, where the deployment has no access rules: every signed-in user
   *  may change them. Null where rules decide who may. */
  declare accessNote: string | null;
  declare loading: boolean;
  /** The read failed: `denied` where the server says the reader may not manage policies, else `failed`. */
  declare failure: 'denied' | 'failed' | null;
  /** The policy the administrator asked to restore to its default, until they answer. */
  declare restoring: string | null;

  /** The language changes in three steps (loading, ready, and the page re-rendered), and only the last has the words:
   *  one request for them, and a slower answer to an earlier one never replaces a later one's. */
  readonly #onLocale = (event: WindowEventMap[typeof LOCALE_STATUS_EVENT]): void => {
    if (event.detail.status === 'ready') void this.#translate();
  };
  #translating: AbortController | null = null;

  constructor() {
    super();
    this.accessNote = null;
    this.items = [];
    this.loading = true;
    this.failure = null;
    this.restoring = null;
  }

  /** Whether any policy holds changes that were not saved: closing Settings would lose them. */
  get dirty(): boolean {
    return this.items.some(dirty);
  }

  override connectedCallback(): void {
    super.connectedCallback();
    window.addEventListener(LOCALE_STATUS_EVENT, this.#onLocale);
    void this.#load();
  }

  override disconnectedCallback(): void {
    window.removeEventListener(LOCALE_STATUS_EVENT, this.#onLocale);
    window.removeEventListener('beforeunload', this.#askBeforeLeaving);
    super.disconnectedCallback();
  }

  protected override updated(): void {
    this.#guardUnload();
  }

  /** Leaving the page (a reload, a closed tab) would lose what is not saved, so the browser asks first; Settings asks
   *  as it closes, by the same `dirty`. The same function is added and removed, so doing either twice changes nothing. */
  readonly #askBeforeLeaving = (event: BeforeUnloadEvent): void => {
    event.preventDefault();
    event.returnValue = '';
  };

  #guardUnload(): void {
    if (this.dirty) window.addEventListener('beforeunload', this.#askBeforeLeaving);
    else window.removeEventListener('beforeunload', this.#askBeforeLeaving);
  }

  async #load(): Promise<void> {
    const signal = this.lifetime;
    if (signal.aborted) return;
    this.loading = true;
    this.failure = null;
    try {
      const {policies, accessNote} = await listRuntimePolicies(getLocale(), signal);
      if (signal.aborted) return;
      this.items = policies.map(fresh);
      this.accessNote = accessNote;
      this.#report();
    } catch (error) {
      if (signal.aborted) return;
      this.failure = error instanceof ApiError && error.status === 403 ? 'denied' : 'failed';
    } finally {
      if (!signal.aborted) this.loading = false;
    }
  }

  /** The reader changed language: the server words each policy in the language it is asked in, so ask again for the
   *  words and keep what the administrator holds, drafts and versions alike. */
  async #translate(): Promise<void> {
    const lifetime = this.lifetime;
    if (lifetime.aborted || this.items.length === 0) return;
    this.#translating?.abort();
    const own = new AbortController();
    this.#translating = own;
    const signal = AbortSignal.any([lifetime, own.signal]);
    try {
      const {policies, accessNote} = await listRuntimePolicies(getLocale(), signal);
      if (signal.aborted) return;
      this.accessNote = accessNote;
      const worded = new Map(policies.map((policy) => [policy.key, policy]));
      this.items = this.items.map((item) => {
        const words = worded.get(item.policy.key);
        const conflict = item.conflict && worded.get(item.conflict.key);
        return words
          ? {
            ...item,
            policy: {...item.policy, title: words.title, description: words.description, consequence: words.consequence, shape: words.shape},
            conflict: conflict ? {...item.conflict as RuntimePolicy, shape: conflict.shape} : item.conflict,
          }
          : item;
      });
    } catch {
      // The words stay in the language they were read in; nothing the administrator holds is lost.
    }
  }

  #report(): void {
    reportSettingsSummary(this, {
      section: 'policies',
      changed: this.items.filter((item) => item.policy.updatedAt !== null && !atDefault(item.policy)).length,
    });
  }

  #patch(key: string, change: Partial<Item> | ((item: Item) => Partial<Item>)): void {
    this.items = this.items.map((item) =>
      item.policy.key === key ? {...item, ...(typeof change === 'function' ? change(item) : change)} : item
    );
  }

  #item(key: string): Item | undefined {
    return this.items.find((item) => item.policy.key === key);
  }

  #context(item: Item): FormContext {
    const key = item.policy.key;
    return {
      id: `policy-${key}`,
      disabled: item.saving,
      draft: item.draft,
      set: (path, value) => this.#patch(key, (current) => ({draft: setAt(current.draft, path, value), refusal: null})),
      edit: (path, edit) => this.#patch(key, (current) => ({draft: editList(current.draft, path, edit), refusal: null})),
      jsonText: (path) => item.jsonText[pathKey(path)],
      jsonError: (path) => item.jsonError[pathKey(path)],
      jsonInput: (path, text) => this.#jsonInput(key, path, text),
      refused: (path) => refusedPaths(item.refusal).some((place) => path.every((step, index) => place[index] === step)),
      refusalId: `policy-${key}-refusal`,
      focus: (id) => { void this.updateComplete.then(() => this.querySelector<HTMLElement>(`#${CSS.escape(id)}`)?.focus()); },
    };
  }

  /** Text in a JSON control reaches the draft only once it parses, and a document must be an object. */
  #jsonInput(key: string, path: Path, text: string): void {
    const where = pathKey(path);
    let parsed: Json;
    let problem: string | null = null;
    try {
      parsed = JSON.parse(text) as Json;
      if (path.length === 0 && (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed))) {
        problem = msg('A policy is a JSON object.', {id: 'settings.policies.jsonObject'});
      }
    } catch (error) {
      parsed = null;
      problem = msg(str`Not valid JSON: ${error instanceof Error ? error.message : String(error)}`, {
        id: 'settings.policies.jsonInvalid',
      });
    }
    this.#patch(key, (current) => {
      const error = {...current.jsonError};
      if (problem === null) delete error[where];
      else error[where] = problem;
      return {
        jsonText: {...current.jsonText, [where]: text},
        jsonError: error,
        draft: problem === null ? setAt(current.draft, path, parsed) : current.draft,
        refusal: null,
      };
    });
  }

  async #save(key: string): Promise<void> {
    const signal = this.lifetime;
    const item = this.#item(key);
    // Save says it cannot act (`aria-disabled`) and so stays where the keyboard is: a press that is not allowed lands here.
    if (!item || item.saving || signal.aborted || Object.keys(item.jsonError).length > 0) return;
    if (!dirty(item) && item.policy.document !== null) return;
    this.#patch(key, {saving: true, refusal: null, conflict: null, conflictIntent: 'save'});
    try {
      const saved = await putRuntimePolicy(key, item.draft, item.policy.version, getLocale(), signal);
      if (signal.aborted) return;
      this.#patch(key, (current) => ({
        ...fresh(saved),
        open: current.open,
        history: {...current.history, status: current.history.open ? 'loading' : 'idle'},
      }));
      this.#report();
      requestToast(this, {message: msg(str`Saved “${saved.title}”. It applies to every user from now on.`, {id: 'settings.policies.saved'})});
      if (this.#item(key)?.history.open) void this.#loadHistory(key);
    } catch (error) {
      if (signal.aborted) return;
      await this.#refused(key, error);
    } finally {
      if (!signal.aborted) this.#patch(key, {saving: false});
    }
  }

  /** What follows a save the server did not take: its own words for a document it refused, and, where the policy
   *  was written since, what it holds now. */
  async #refused(key: string, error: unknown, intent: 'save' | 'restore' = 'save'): Promise<void> {
    const signal = this.lifetime;
    if (error instanceof ApiError && error.status === 409) {
      try {
        const now = await getRuntimePolicy(key, getLocale(), signal);
        if (!signal.aborted) {
          this.#patch(key, {conflict: now, conflictIntent: intent, refusal: null});
          void this.#focusOn(key, '[data-conflict]');
        }
        return;
      } catch {
        // What it holds now could not be read: the refusal says what the server said.
      }
    }
    const reason = error instanceof ApiError
      ? error.status === 403
        ? msg('You may no longer change Runtime policies.', {id: 'settings.policies.forbidden'})
        : error.detail
      : null;
    this.#patch(key, {
      refusal: reason ?? msg('Could not save. Nothing was changed.', {id: 'settings.policies.saveFailed'}),
    });
    void this.#focusOn(key, '[data-refusal]');
  }

  /** Move keyboard focus to what has just appeared and asks to be read: the conflict or the refusal, which the
   *  administrator would otherwise have to hunt for from the button they pressed. */
  async #focusOn(key: string, selector: string): Promise<void> {
    await this.updateComplete;
    this.querySelector<HTMLElement>(`[data-policy="${key}"] ${selector}`)?.focus();
  }

  /** Keep what the administrator was doing over what someone else saved: write their draft, or restore the default,
   *  on the version they saved. */
  #overwrite(key: string): void {
    const item = this.#item(key);
    if (!item?.conflict) return;
    const restoring = item.conflictIntent === 'restore';
    this.#patch(key, {policy: item.conflict, conflict: null});
    void (restoring ? this.#restore(key) : this.#save(key));
  }

  /** Take what someone else saved, and give up the draft. */
  #takeTheirs(key: string): void {
    const item = this.#item(key);
    if (!item?.conflict) return;
    this.#patch(key, (current) => ({
      ...fresh(item.conflict as RuntimePolicy),
      open: true,
      history: {...current.history, status: current.history.open ? 'loading' : 'idle'},
    }));
    this.#report();
    if (this.#item(key)?.history.open) void this.#loadHistory(key);
  }

  #discard(key: string): void {
    this.#patch(key, (current) => ({
      ...fresh(current.policy),
      open: current.open,
      history: current.history,
    }));
  }

  async #askRestore(key: string, trigger: HTMLElement): Promise<void> {
    const dialog = this.querySelector<HTMLDialogElement>('#policies-restore');
    if (!dialog) return;
    this.restoring = key;
    await this.updateComplete;
    const answer = await modalResult(this, dialog, () => trigger.focus(), this.lifetime);
    this.restoring = null;
    if (answer !== 'restore') return;
    await this.#restore(key);
  }

  /** Return the policy to the code's default: what is stored for it is deleted, so it follows the code from then on. */
  async #restore(key: string): Promise<void> {
    const signal = this.lifetime;
    const item = this.#item(key);
    if (!item || item.saving || signal.aborted) return;
    this.#patch(key, {saving: true, refusal: null, conflict: null, conflictIntent: 'restore'});
    try {
      const restored = await restoreRuntimePolicy(key, item.policy.version, getLocale(), signal);
      if (signal.aborted) return;
      this.#patch(key, (current) => ({
        ...fresh(restored),
        open: current.open,
        history: {...current.history, status: current.history.open ? 'loading' : 'idle'},
      }));
      this.#report();
      requestToast(this, {message: msg(str`Restored “${restored.title}” to its default. It follows the default the application ships with.`, {id: 'settings.policies.restored'})});
      if (this.#item(key)?.history.open) void this.#loadHistory(key);
    } catch (error) {
      if (signal.aborted) return;
      await this.#refused(key, error, 'restore');
    } finally {
      if (!signal.aborted) this.#patch(key, {saving: false});
    }
  }

  #toggle(key: string): void {
    this.#patch(key, (item) => ({open: !item.open}));
  }

  async #toggleHistory(key: string): Promise<void> {
    const item = this.#item(key);
    if (!item) return;
    const open = !item.history.open;
    this.#patch(key, {history: {...item.history, open}});
    if (open && item.history.status !== 'ready') await this.#loadHistory(key);
  }

  /** The first page of the history: what is shown replaces what was. */
  async #loadHistory(key: string): Promise<void> {
    const signal = this.lifetime;
    this.#patch(key, (item) => ({history: {...item.history, status: 'loading', more: 'idle'}}));
    try {
      const page = await listRuntimePolicyChanges(key, HISTORY_PAGE, null, signal);
      if (!signal.aborted) {
        this.#patch(key, (item) => ({
          history: {...item.history, status: 'ready', changes: page.changes, nextBefore: page.nextBefore},
        }));
      }
    } catch {
      if (!signal.aborted) this.#patch(key, (item) => ({history: {...item.history, status: 'failed'}}));
    }
  }

  /** The page after the ones shown, added below them: the history is walked by the cursor, so a change written
   *  meanwhile neither shifts nor repeats one. */
  async #loadMoreHistory(key: string): Promise<void> {
    const signal = this.lifetime;
    const before = this.#item(key)?.history.nextBefore ?? null;
    if (before === null || this.#item(key)?.history.more === 'loading') return;
    this.#patch(key, (item) => ({history: {...item.history, more: 'loading'}}));
    try {
      const page = await listRuntimePolicyChanges(key, HISTORY_PAGE, before, signal);
      if (signal.aborted) return;
      this.#patch(key, (item) => {
        const shown = new Set(item.history.changes.map((change) => change.changeId));
        return {
          history: {
            ...item.history,
            more: 'idle',
            changes: [...item.history.changes, ...page.changes.filter((change) => !shown.has(change.changeId))],
            nextBefore: page.nextBefore,
          },
        };
      });
    } catch {
      if (!signal.aborted) this.#patch(key, (item) => ({history: {...item.history, more: 'failed'}}));
    }
  }

  #when(moment: Date | null): string {
    return moment === null ? '' : dateTime(moment.toISOString(), getLocale());
  }

  /** Who last wrote a policy and when, or that nobody has. */
  #lastChange(policy: RuntimePolicy): string {
    return policy.updatedAt === null
      ? msg('It follows the default the application ships with: nothing is stored for it.', {id: 'settings.policies.neverChanged'})
      : msg(str`Last changed by ${policy.updatedBy ?? ''} on ${this.#when(policy.updatedAt)}.`, {id: 'settings.policies.lastChanged'});
  }

  #tags(item: Item): TemplateResult {
    const {policy} = item;
    return html`
      <span class=${styles.tags}>
        ${policy.document === null ? html`<span class="dl-tag" data-tone="alert">${msg('Unreadable', {id: 'settings.policies.tagUnreadable'})}</span>` : nothing}
        ${dirty(item) ? html`<span class="dl-tag" data-tone="action">${msg('Unsaved', {id: 'settings.policies.tagUnsaved'})}</span>` : nothing}
        ${policy.document !== null
          ? atDefault(policy)
            ? html`<span class="dl-tag">${msg('Default', {id: 'settings.policies.tagDefault'})}</span>`
            : html`<span class="dl-tag" data-tone="active">${msg('Changed', {id: 'settings.policies.tagChanged'})}</span>`
          : nothing}
      </span>`;
  }

  #conflict(item: Item): TemplateResult | typeof nothing {
    const {conflict} = item;
    if (!conflict) return nothing;
    const by = conflict.updatedBy ?? '';
    return html`
      <div class="dl-callout ${styles.sentences}" data-tone="alert" role="alert" tabindex="-1" data-conflict>
        <p>${msg(str`${by} saved this policy on ${this.#when(conflict.updatedAt)}, after you opened it. Nothing of yours was saved.`, {id: 'settings.policies.conflict'})}</p>
        <p>${msg('It now holds:', {id: 'settings.policies.conflictNow'})}</p>
        <ul class=${styles.diff} role="list">
          ${conflict.document === null
            ? html`<li>${msg('A document that does not fit the policy.', {id: 'settings.policies.conflictUnreadable'})}</li>`
            : leaves(conflict.document).map((leaf) => html`<li><span>${labelOf(conflict.shape, leaf.path)}:</span> <strong>${formatValue(leaf.value, shapeAt(conflict.shape, leaf.path))}</strong></li>`)}
        </ul>
        <div class=${styles.actions}>
          <button type="button" class="dl-btn" data-take-theirs @click=${() => this.#takeTheirs(item.policy.key)}>
            ${msg('Use theirs', {id: 'settings.policies.useTheirs'})}
          </button>
          <button type="button" class="dl-btn" data-overwrite @click=${() => this.#overwrite(item.policy.key)}>
            ${item.conflictIntent === 'restore'
              ? msg('Restore the default over theirs', {id: 'settings.policies.overwriteRestore'})
              : msg('Save mine over theirs', {id: 'settings.policies.overwrite'})}
          </button>
        </div>
      </div>`;
  }

  #historyView(item: Item): TemplateResult {
    const key = item.policy.key;
    const {history} = item;
    const id = `policy-${key}-history`;
    return html`
      <div class=${styles.historyBlock}>
        <button type="button" class="dl-text-action dl-text-action--disclosure" data-history-toggle
          aria-expanded=${String(history.open)} aria-controls=${id}
          @click=${() => { void this.#toggleHistory(key); }}>
          ${msg('History', {id: 'settings.policies.history'})}${icon('chevron-down', {size: 'xs'})}
        </button>
        <div id=${id} ?hidden=${!history.open}>
          ${history.status === 'loading' || history.status === 'idle'
            ? html`<p class="dl-note" role="status">${msg('Loading history…', {id: 'settings.policies.historyLoading'})}</p>`
            : history.status === 'failed'
              ? html`
                <p class="dl-note" role="alert">${msg('Could not load the history.', {id: 'settings.policies.historyFailed'})}</p>
                <button type="button" class="dl-btn" @click=${() => { void this.#loadHistory(key); }}>${msg('Retry', {id: 'settings.policies.retry'})}</button>`
              : history.changes.length === 0
                ? html`<p class="dl-note">${msg('No changes recorded yet.', {id: 'settings.policies.historyEmpty'})}</p>`
                : html`
                  <ul class="dl-list-card" role="list" data-history>
                    ${history.changes.map((change) => this.#change(item, change))}
                  </ul>
                  ${history.more === 'failed'
                    ? html`<p class="dl-note" role="alert" data-history-more-failed>${msg('Could not load more.', {id: 'settings.policies.historyMoreFailed'})}</p>`
                    : nothing}
                  ${history.nextBefore === null ? nothing : html`
                    <div>
                      <button type="button" class="dl-btn" data-history-more ?disabled=${history.more === 'loading'}
                        @click=${() => { void this.#loadMoreHistory(key); }}>
                        ${history.more === 'loading'
                          ? msg('Loading…', {id: 'settings.policies.historyMoreLoading'})
                          : msg('Load more', {id: 'settings.policies.historyMore'})}
                      </button>
                    </div>`}`}
        </div>
      </div>`;
  }

  #change(item: Item, change: RuntimePolicyChange): TemplateResult {
    const lines = change.value === null ? [] : changeLines(item.policy.targeted, change.previous, change.value);
    const moment = change.changedAt;
    return html`
      <li class="dl-list-card-entry" data-change>
        <p class=${styles.changeHead}>
          <time datetime=${moment?.toISOString() ?? ''}>${this.#when(moment)}</time>
          <span>${msg(str`by ${change.changedBy}`, {id: 'settings.policies.by'})}</span>
        </p>
        ${change.value === null
          ? html`<p class="dl-note" data-restored>${msg('Restored the default: what was stored was deleted, and the policy follows the default the application ships with.', {id: 'settings.policies.changeRestored'})}</p>`
          : lines.length === 0
          ? html`<p class="dl-note">${msg('Saved with no difference.', {id: 'settings.policies.noDifference'})}</p>`
          : html`
            <ul class=${styles.diff} role="list">
              ${lines.map((line) => this.#line(item.policy.shape, line))}
            </ul>`}
      </li>`;
  }

  /** One thing a change did: a value, or a rule that was added, removed, changed, rewritten, or moved. */
  #line(shape: PolicyShape, line: ChangeLine): TemplateResult {
    const given = shape.kind === 'targeted' ? shape.value : undefined;
    const outcome = (value: Json | undefined): string => formatValue(value, given);
    const rule = (item: RuleView): string => `${item.claim} = ${item.value}`;
    const gives = (item: RuleView): string => msg(str`${rule(item)} gives ${outcome(item.outcome)}`, {id: 'settings.policies.ruleGives'});
    const inOrder = (rules: readonly RuleView[]): string => rules.length === 0
      ? msg('no rules', {id: 'settings.policies.noRulesList'})
      : rules.map((item, index) => `${index + 1}. ${rule(item)}`).join(', ');
    const becomes = (before: string, after: string): TemplateResult => html`
      <span>${before}</span>
      ${icon('becomes', {size: 'xs'})}<span class="dl-sr-only">${msg('becomes', {id: 'settings.policies.becomes'})}</span>
      <strong>${after}</strong>`;
    switch (line.kind) {
      case 'value':
        return html`<li><span>${labelOf(shape, line.path)}:</span>
          ${becomes(formatValue(line.before, shapeAt(shape, line.path)), formatValue(line.after, shapeAt(shape, line.path)))}</li>`;
      case 'rule-added':
        return html`<li data-rule-added>${msg(str`Rule ${line.position} added: ${rule(line.rule)} gives ${outcome(line.rule.outcome)}`, {id: 'settings.policies.ruleAdded'})}</li>`;
      case 'rule-removed':
        return html`<li data-rule-removed>${msg(str`Rule ${line.position} removed: ${rule(line.rule)}, which gave ${outcome(line.rule.outcome)}`, {id: 'settings.policies.ruleRemoved'})}</li>`;
      case 'rule-outcome':
        return html`<li data-rule-changed><span>${msg(str`Rule ${line.position}, ${rule(line.rule)}:`, {id: 'settings.policies.ruleChanged'})}</span>
          ${becomes(outcome(line.before), outcome(line.after))}</li>`;
      case 'rule-edited':
        return html`<li data-rule-edited><span>${msg(str`Rule ${line.position} rewritten:`, {id: 'settings.policies.ruleEdited'})}</span>
          ${becomes(gives(line.before), gives(line.after))}</li>`;
      case 'rules-order':
        return html`<li data-rules-order><span>${msg('Order of the rules:', {id: 'settings.policies.rulesReordered'})}</span>
          ${becomes(inOrder(line.before), inOrder(line.after))}</li>`;
    }
  }

  #body(item: Item): TemplateResult {
    const {policy} = item;
    const key = policy.key;
    const changed = dirty(item);
    const blocked = Object.keys(item.jsonError).length > 0;
    return html`
      <div id="policy-${key}-body" class=${styles.body} role="group" aria-labelledby="policy-${key}-title">
        <p class="dl-note">${policy.description}</p>
        ${policy.document === null ? html`
          <p class="dl-callout" data-tone="alert" role="alert">
            ${msg(str`The stored document no longer fits this policy, so it is not used. ${policy.unreadable ?? ''} Save a new document to replace it.`, {id: 'settings.policies.unreadable'})}
          </p>` : nothing}
        <form class=${styles.form} novalidate @submit=${(event: Event) => { event.preventDefault(); void this.#save(key); }}>
          ${policyForm(this.#context(item), policy.shape)}
          ${policy.consequence
            ? html`<p class="dl-callout" data-tone="action" role="status" data-consequence>${policy.consequence}</p>`
            : nothing}
          <div class=${styles.actions}>
            <button type="submit" class="dl-btn dl-btn-primary" data-save
              aria-disabled=${item.saving || blocked || (!changed && policy.document !== null) ? 'true' : nothing}
              aria-busy=${item.saving ? 'true' : nothing}>
              ${item.saving ? msg('Saving…', {id: 'settings.policies.saving'}) : msg('Save', {id: 'settings.policies.save'})}
            </button>
            <button type="button" class="dl-btn" data-discard ?disabled=${item.saving || !changed}
              @click=${() => this.#discard(key)}>${msg('Discard changes', {id: 'settings.policies.discard'})}</button>
            <button type="button" class="dl-btn" data-restore ?disabled=${item.saving || (followsDefault(policy) && !changed)}
              @click=${(event: Event) => { void this.#askRestore(key, event.currentTarget as HTMLElement); }}>
              ${msg('Restore default', {id: 'settings.policies.restore'})}
            </button>
          </div>
          ${item.refusal ? html`<p id="policy-${key}-refusal" class="dl-callout" data-tone="alert" role="alert" tabindex="-1" data-refusal>${item.refusal}</p>` : nothing}
          ${this.#conflict(item)}
        </form>
        <p class="dl-note" data-last-change>${this.#lastChange(policy)}</p>
        ${this.#historyView(item)}
      </div>`;
  }

  #entry(item: Item): TemplateResult {
    const {policy} = item;
    const key = policy.key;
    return html`
      <li class="dl-list-card-entry" data-policy=${key}>
        <div class=${styles.head}>
          <div class=${styles.headText}>
            <h4 id="policy-${key}-title" class=${styles.title}>${policy.title}</h4>
            <code class="dl-note">${key}</code>
          </div>
          ${this.#tags(item)}
        </div>
        <p class="dl-note ${styles.summary}" data-summary>${summaryOf(policy)}</p>
        <div>
          <button type="button" class="dl-text-action dl-text-action--disclosure" data-open
            aria-expanded=${String(item.open)} aria-controls="policy-${key}-body"
            @click=${() => this.#toggle(key)}>
            ${item.open ? msg('Close', {id: 'settings.policies.close'}) : msg('Edit', {id: 'settings.policies.edit'})}${icon('chevron-down', {size: 'xs'})}
          </button>
        </div>
        ${item.open ? this.#body(item) : nothing}
      </li>`;
  }

  #restoreDialog(): TemplateResult {
    const item = this.restoring === null ? undefined : this.#item(this.restoring);
    const policy = item?.policy;
    return html`
      <dialog id="policies-restore" class="confirm-dialog" aria-labelledby="policies-restore-title">
        <form method="dialog" novalidate>
          <h2 id="policies-restore-title">${msg(str`Restore the default of “${policy?.title ?? ''}”?`, {id: 'settings.policies.restoreTitle'})}</h2>
          ${policy ? html`
            <p>${msg(str`It will follow the default the application ships with, which is now: ${leaves(policy.default).map((leaf) => `${labelOf(policy.shape, leaf.path)}: ${formatValue(leaf.value, shapeAt(policy.shape, leaf.path))}`).join(' · ')}`, {id: 'settings.policies.restoreHolds'})}</p>
            ${policy.consequence ? html`<p>${policy.consequence}</p>` : nothing}
            ${item && dirty(item) ? html`<p>${msg('Your unsaved changes to it are discarded.', {id: 'settings.policies.restoreDiscards'})}</p>` : nothing}` : nothing}
          <div class="dl-dialog-actions">
            <button type="submit" value="cancel" class="dl-btn">${msg('Cancel', {id: 'settings.policies.cancel'})}</button>
            <button type="submit" value="restore" class="dl-btn dl-btn-primary">${msg('Restore default', {id: 'settings.policies.restore'})}</button>
          </div>
        </form>
      </dialog>`;
  }

  protected override render(): TemplateResult {
    if (this.failure === 'denied') {
      return html`
        <p class="dl-callout" data-tone="alert" role="alert" data-denied>
          ${msg('Only an administrator who may manage Runtime policies can open this page.', {id: 'settings.policies.denied'})}
        </p>`;
    }
    if (this.items.length === 0) {
      return loadState({
        host: this,
        failed: this.failure === 'failed',
        loading: msg('Loading Runtime policies…', {id: 'settings.policies.loading'}),
        failure: msg('Could not load Runtime policies.', {id: 'settings.policies.loadFailed'}),
        retry: msg('Retry', {id: 'settings.policies.retry'}),
        onRetry: () => this.#load(),
      });
    }
    return html`
      <div class=${shared.stack}>
        ${this.accessNote === null ? nothing : html`<p class="dl-callout" data-tone="action" role="status" data-access-note>${this.accessNote}</p>`}
        <p class="dl-callout" role="status">
          ${msg('A saved change applies at once, to every user, with no restart. Each change is kept with who made it and what it replaced.', {id: 'settings.policies.intro'})}
        </p>
        <ul class="dl-list-card" role="list" aria-label=${msg('Runtime policies', {id: 'settings.policies'})}>
          ${this.items.map((item) => this.#entry(item))}
        </ul>
        ${this.#restoreDialog()}
      </div>`;
  }
}

customElements.define('dl-settings-policies', DlSettingsPolicies);

declare global {
  interface HTMLElementTagNameMap {
    'dl-settings-policies': DlSettingsPolicies;
  }
}
