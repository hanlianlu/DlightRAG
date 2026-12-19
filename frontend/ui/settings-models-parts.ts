// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** What the Models panes draw and do alike: one field of a call, the list of what a publication changes, what a
 *  refused publication says, and the command that publishes.
 *
 * A field is described once, by its key in the document and the kind of control it takes, so the Roles pane and
 * the Connection test form edit the same options one way. A control states a key or, left blank, none at all: a
 * document that leaves an option out takes the engine's default.
 */

import {msg, str} from '@lit/localize';
import {html, nothing, type TemplateResult} from 'lit';
import {live} from 'lit/directives/live.js';
import {repeat} from 'lit/directives/repeat.js';
import {isRevisionConflict, type ModelConnection, PublicationRefused} from '../api/models.ts';
import {ApiError} from '../api/wire.ts';
import {icon, type PickerChangeDetail} from '../design-system/index.ts';
import {typedValue} from '../lib/dom.ts';
import {type Change, type Path, placeOf} from '../lib/model-bindings.ts';
import {unreachable} from '../lib/unreachable.ts';
import styles from '../styles/settings-models.module.css';
import shared from '../styles/settings-page.module.css';
import {
  BOOLEAN_CHOICES, type Choice, choiceWords, FIELD_WORDS, placeLabel, CHAT_PROVIDER_CHOICES, EMBEDDING_PROVIDER_CHOICES, INPUT_MODALITY_CHOICES, OFFERED_API_FAMILY_CHOICES, REASONING_CHOICES,
  RERANK_STRATEGY_CHOICES, STRUCTURED_OUTPUT_CHOICES, WEB_ADAPTER_CHOICES,
} from './settings-models-labels.ts';

/** A choice among a closed set. `blank` is the words of the choice that states nothing (a choice without one
 *  always states a value), `none` the words of the choice that states `null`, where that differs from
 *  stating nothing, `boolean` that the choices are `true` and `false`, which the field states as booleans, and
 *  `unstated` the choice a field that states nothing takes, which it shows chosen where stating nothing is one
 *  value for certain (a default the server fills in) and so needs no choice of its own. */
type ChoiceInput = {input: 'choice'; choices: readonly Choice[]; blank?: () => string; none?: () => string; boolean?: true; unstated?: string};
export type FieldSpec = {key: string; label: () => string; required?: boolean} & (
  | {input: 'text'}
  | {input: 'number'; min?: number; integer?: boolean}
  | {input: 'json'}
  | ChoiceInput
);

const DEFAULT = (): string => msg('Default', {id: 'models.default'});
const NOT_SET = (): string => msg('Not set', {id: 'models.notSet'});
const COUNT = {input: 'number', integer: true, min: 1} as const;
const TIMEOUT: FieldSpec = {key: 'timeout', label: FIELD_WORDS.timeout, input: 'number', min: 1};
const MODALITY: FieldSpec = {key: 'input_modality', label: FIELD_WORDS.input_modality, input: 'choice', choices: INPUT_MODALITY_CHOICES};
const CONCURRENCY: FieldSpec = {key: 'max_concurrency', label: FIELD_WORDS.max_concurrency, ...COUNT};
const BATCH: FieldSpec = {key: 'batch_size', label: FIELD_WORDS.batch_size, ...COUNT};
const provider = (choices: readonly Choice[]): FieldSpec => ({key: 'provider', label: FIELD_WORDS.provider, input: 'choice', choices});

export const CHAT_PROVIDER = provider(CHAT_PROVIDER_CHOICES);
export const EMBEDDING_PROVIDER = provider(EMBEDDING_PROVIDER_CHOICES);
export const WEB_ADAPTER: FieldSpec = {...provider(WEB_ADAPTER_CHOICES), key: 'adapter'};
export const MODEL: FieldSpec = {key: 'model', label: FIELD_WORDS.model, input: 'text', required: true};
export const DIMENSION: FieldSpec = {key: 'dim', label: FIELD_WORDS.dim, ...COUNT, required: true};
export const RERANK_STRATEGY: FieldSpec & ChoiceInput = {
  key: 'strategy', label: FIELD_WORDS.strategy, input: 'choice', choices: RERANK_STRATEGY_CHOICES,
};
export const API_FAMILY: FieldSpec = {
  key: 'api_family', label: FIELD_WORDS.api_family, input: 'choice', choices: OFFERED_API_FAMILY_CHOICES, blank: DEFAULT,
};
export const STRUCTURED_OUTPUT: FieldSpec = {
  key: 'structured_output', label: FIELD_WORDS.structured_output, input: 'choice', choices: STRUCTURED_OUTPUT_CHOICES, blank: DEFAULT,
};
const LEVELS = {input: 'choice', choices: REASONING_CHOICES, blank: NOT_SET} as const;
export const CHAT_OPTIONS: readonly FieldSpec[] = [
  API_FAMILY,
  STRUCTURED_OUTPUT,
  {key: 'temperature', label: FIELD_WORDS.temperature, input: 'number', min: 0},
  {key: 'reasoning', label: FIELD_WORDS.reasoning, ...LEVELS},
  {
    key: 'agentic_reasoning', label: FIELD_WORDS.agentic_reasoning, ...LEVELS,
    blank: () => msg('Same as reasoning', {id: 'models.sameAsReasoning'}), none: NOT_SET,
  },
  TIMEOUT,
  {key: 'max_retries', label: FIELD_WORDS.max_retries, input: 'number', integer: true, min: 0},
  {key: 'model_kwargs', label: FIELD_WORDS.model_kwargs, input: 'json'},
  {key: 'agentic_model_kwargs', label: FIELD_WORDS.agentic_model_kwargs, input: 'json'},
];
export const EMBEDDING_OPTIONS: readonly FieldSpec[] = [
  MODALITY,
  {key: 'max_token_size', label: FIELD_WORDS.max_token_size, ...COUNT},
  // Left unstated, the server probes, as the engine's setting defaults to: that is On, so the control shows it.
  {key: 'startup_probe', label: FIELD_WORDS.startup_probe, input: 'choice', choices: BOOLEAN_CHOICES, boolean: true, unstated: 'true'},
  CONCURRENCY,
  BATCH,
  TIMEOUT,
];
export const RERANK_OPTIONS: readonly FieldSpec[] = [
  MODALITY,
  {key: 'score_threshold', label: FIELD_WORDS.score_threshold, input: 'number', min: 0},
  CONCURRENCY,
  BATCH,
];

/** How the page lets the controls of one editor read and write the draft. */
export interface FieldEnv {
  /** Names the controls, and is unique on the page. */
  scope: string;
  /** State a key; `undefined` states none. */
  set: (key: string, value: unknown) => void;
  /** JSON the reader typed that does not parse yet, by control: the field keeps their words and says so. An
   *  editor that has JSON fields keeps it; one without (the connection test) has none to keep. */
  json?: {unparsed: ReadonlyMap<string, string>; set: (id: string, text: string | null) => void};
  /** The names a model field offers while the reader types. */
  suggestions?: readonly string[];
  /** The place of the document this editor edits, and the places a publication still lacks: a field there says so. */
  place?: Path;
  missing?: ReadonlySet<string>;
}

/** The id every control of one place of the draft starts from. */
export const scopeOf = (path: Path): string => `models-${path.join('-')}`;

/** A chat wire family belongs to one provider: only OpenAI's is offered, and choosing another provider drops it. */
export function forProvider(specs: readonly FieldSpec[], provider: unknown, env: FieldEnv): {specs: readonly FieldSpec[]; env: FieldEnv} {
  return {
    specs: specs.filter((spec) => spec.key !== 'api_family' || provider === 'openai'),
    env: {...env, set: (key, value) => { env.set(key, value); if (key === 'provider') env.set('api_family', undefined); }},
  };
}

/** Says a required control is empty, and so why Publish waits. */
function requiredNote(id: string, missing: boolean): TemplateResult | typeof nothing {
  return missing ? html`<p id="${id}-required" class="dl-field-error">${msg('Required before publishing.', {id: 'models.required'})}</p>` : nothing;
}

/** A choice as the document states it: the blank states nothing, `null` states `null`. */
const BLANK = '';
const NONE = 'null';
const fromChoice = (choice: string): unknown => (choice === BLANK ? undefined : choice === NONE ? null : choice);
const toChoice = (value: unknown): string => (value === undefined ? BLANK : value === null ? NONE : String(value));
const isEmpty = (value: unknown): boolean => value === undefined || (typeof value === 'object' && value !== null && Object.keys(value).length === 0);

/** A set of this many choices or fewer is a row of chips, and a longer one an anchored list. */
const CHIP_LIMIT = 5;

/** A field whose control is the anchored picker of a closed set, named by the label over it: the trigger shows
 *  the words of the choice made, else `placeholder`, and names the field and the choice together. `context` is
 *  the id of the element that names what the field belongs to (a row of a chain), which comes first in the name. */
export function pickerField(pick: {
  key: string; id: string; label: string; value: string; choices: readonly Choice[]; placeholder?: string; lacking?: boolean; context?: string;
  onChange: (value: string) => void;
}): TemplateResult {
  const chosen = pick.choices.find((choice) => choice.value === pick.value);
  const lacking = pick.lacking ?? false;
  const named = pick.context ? `${pick.context} ${pick.id}-label` : `${pick.id}-label`;
  return html`<div class="dl-field" data-field=${pick.key}><span id="${pick.id}-label" class="dl-field-label">${pick.label}</span>
    <dl-picker class=${styles.picker} value=${live(pick.value)}
        @dl-picker-change=${(event: CustomEvent<PickerChangeDetail>) => { pick.onChange(event.detail.value); }}>
      <button type="button" class="dl-btn ${styles.trigger}" id=${pick.id} data-picker-trigger aria-labelledby="${named} ${pick.id}"
        aria-describedby=${lacking ? `${pick.id}-required` : nothing}>
        <span class="${styles.triggerText} ${chosen ? '' : styles.placeholder}">${chosen?.label() ?? pick.placeholder ?? ''}</span>${icon('chevron-down', {size: 'xs'})}
      </button>
      <div class="dl-popover dl-anchored ${styles.pickerPanel}" data-picker-panel role="dialog" aria-labelledby=${named}>
        ${pick.choices.map((choice) => html`<button type="button" class="dl-popover-item" value=${choice.value}>
          <span class="dl-popover-radio" aria-hidden="true"></span><span>${choice.label()}</span></button>`)}
      </div>
    </dl-picker>${requiredNote(pick.id, lacking)}</div>`;
}

/** One field around its control: the name over it, and what it still needs under it. The field is named by
 *  `data-field`, its key, whatever kind of control it holds. */
function labelledField(spec: FieldSpec, id: string, lacking: boolean, control: TemplateResult, extra: TemplateResult | typeof nothing = nothing): TemplateResult {
  return html`<div class="dl-field" data-field=${spec.key}><label class="dl-field-label" for=${id}>${spec.label()}</label>${control}${extra}${requiredNote(id, lacking)}</div>`;
}

/** The choice a field shows chosen: its value's, the one a field that states nothing takes where it has one, else the blank.
 *  A document that states `null` where the field has no choice for it (a reasoning level left unset) reads as the blank. */
function pickedOf(spec: ChoiceInput, value: unknown): string {
  if (value === undefined && spec.unstated !== undefined) return spec.unstated;
  return value === null && !spec.none ? BLANK : toChoice(value);
}

function renderChoice(spec: FieldSpec & ChoiceInput, value: unknown, env: FieldEnv, id: string): TemplateResult {
  const choices: Choice[] = [
    ...(spec.blank ? [{value: BLANK, label: spec.blank}] : []),
    ...(spec.none ? [{value: NONE, label: spec.none}] : []),
    ...spec.choices,
  ];
  const picked = pickedOf(spec, value);
  const set = (choice: string): void => { env.set(spec.key, spec.boolean && choice !== BLANK ? choice === 'true' : fromChoice(choice)); };
  if (choices.length > CHIP_LIMIT) return pickerField({key: spec.key, id, label: spec.label(), value: picked, choices, onChange: set});
  return html`<fieldset class="dl-field" data-field=${spec.key}>
    <legend class="dl-field-label">${spec.label()}</legend>
    <div class="dl-chips">${choices.map((choice) => html`<label class="dl-chip"><input type="radio" name=${id} value=${choice.value}
      .checked=${picked === choice.value} @change=${() => { set(choice.value); }}>${choice.label()}</label>`)}</div>
  </fieldset>`;
}

function renderJson(spec: FieldSpec, value: unknown, env: FieldEnv, id: string): TemplateResult {
  const json = env.json;
  if (json === undefined) throw new TypeError(`${spec.key} is a JSON field, and this editor keeps no JSON the reader has not finished`);
  const typed = json.unparsed.get(id);
  const control = html`<textarea id=${id} class="dl-input ${styles.control} ${styles.json}" rows="3" spellcheck="false"
      aria-invalid=${typed === undefined ? 'false' : 'true'} aria-describedby=${typed === undefined ? nothing : `${id}-problem`}
      .value=${live(typed ?? (isEmpty(value) ? '' : JSON.stringify(value, null, 2)))}
      @change=${(event: Event) => {
        const text = typedValue(event).trim();
        try {
          const parsed: unknown = text === '' ? undefined : JSON.parse(text);
          if (parsed !== undefined && (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed))) throw new TypeError();
          json.set(id, null);
          env.set(spec.key, parsed);
        } catch {
          json.set(id, text);
        }
      }}></textarea>`;
  return labelledField(spec, id, false, control,
    typed === undefined ? nothing : html`<p id="${id}-problem" class="dl-field-error" role="alert">${msg('This is not a JSON object.', {id: 'models.notJson'})}</p>`);
}

/** One field: its name, and the control that states it. */
export function renderField(spec: FieldSpec, value: unknown, env: FieldEnv): TemplateResult {
  const id = `${env.scope}-${spec.key}`;
  const lacking = env.place !== undefined && (env.missing?.has(placeOf([...env.place, spec.key])) ?? false);
  const describedBy = lacking ? `${id}-required` : nothing;
  switch (spec.input) {
    case 'choice':
      return renderChoice(spec, value, env, id);
    case 'json':
      return renderJson(spec, value, env, id);
    case 'number':
      return labelledField(spec, id, lacking, html`<input id=${id} class="dl-input ${styles.control}" type="number" step=${spec.integer ? '1' : 'any'} min=${spec.min ?? nothing}
        aria-invalid=${String(lacking)} aria-describedby=${describedBy} ?required=${spec.required} .value=${live(value === undefined || value === null ? '' : String(value))}
        @change=${(event: Event) => { env.set(spec.key, typedValue(event) === '' ? undefined : Number(typedValue(event))); }}>`);
    case 'text': {
      const list = spec.key === 'model' && env.suggestions?.length ? `${id}-names` : undefined;
      return labelledField(spec, id, lacking, html`<input id=${id} class="dl-input ${styles.control}" autocomplete="off" list=${list ?? nothing}
        aria-invalid=${String(lacking)} aria-describedby=${describedBy} ?required=${spec.required} .value=${live(typeof value === 'string' ? value : '')}
        @change=${(event: Event) => { env.set(spec.key, typedValue(event).trim() || undefined); }}>`,
      list ? html`<datalist id=${list}>${env.suggestions?.map((name) => html`<option value=${name}></option>`)}</datalist>` : nothing);
    }
    default:
      return unreachable(spec);
  }
}

/** A list of fields, each kept by its key: one that comes and goes (a wire family) takes nothing of another's. */
export function renderFields(specs: readonly FieldSpec[], values: Readonly<Record<string, unknown>>, env: FieldEnv): TemplateResult {
  return html`${repeat(specs, (spec) => spec.key, (spec) => renderField(spec, values[spec.key], env))}`;
}

/** The control of a row that acts on its row (Remove, Move up, Move down), named for what it acts on. */
export function iconAction(name: 'remove' | 'move-up' | 'move-down', label: string, run: () => void, disabled = false): TemplateResult {
  return html`<dl-icon-button class=${shared.iconAction} name=${name} size="sm" data-action=${name} ?disabled=${disabled} aria-label=${label}
    @click=${run}></dl-icon-button>`;
}

/** A Connection as the page names it: by its name, or by its id where it is no longer listed. */
export const connectionName = (connections: readonly ModelConnection[], id: string): string => connections.find((connection) => connection.connectionId === id)?.name ?? id;

/** The key of the field a place of the document names: `provider` for `chat.default.provider`, `adapter` for `web.search[0].adapter`. */
const fieldOf = (where: string): string => /([^.[\]]+)(?:\[\d+\])?$/.exec(where)?.[1] ?? where;

/** One side of a change as a line says it; a Connection's id reads as its name, a choice as its words, and an
 *  option no longer stated, as its default. */
function shown(item: Change, side: 'before' | 'after', nameOf: (id: string) => string): string {
  const value = item[side];
  if (value === '') return msg('none', {id: 'models.noneShown'});
  if (value === undefined) return side === 'after' && item.fallsBack ? msg('default', {id: 'models.defaultShown'}) : msg('none', {id: 'models.noneShown'});
  if (value === null) return NOT_SET();
  if (typeof value === 'boolean') return value ? msg('On', {id: 'models.on'}) : msg('Off', {id: 'models.off'});
  if (typeof value === 'string') return choiceWords(fieldOf(item.where), value) ?? nameOf(value);
  return JSON.stringify(value);
}

/** A place of the document in the words a reader knows the page by, with the server's name for it a hover away;
 *  a place this page cannot put in words is shown as the server wrote it. */
export function placeText(place: string): TemplateResult {
  const label = placeLabel(place);
  return label === place ? html`<code>${place}</code>` : html`<span title=${place}>${label}</span>`;
}

/** What a publication would change, one place on each line. */
export function changeList(items: readonly Change[], nameOf: (id: string) => string): TemplateResult {
  return html`<ul class="${shared.list} ${styles.changes}" role="list" data-changes>
    ${items.map((item) => html`<li>${placeText(item.where)} <span>${shown(item, 'before', nameOf)}</span> ${icon('becomes', {size: 'xs'})}
      <span class="dl-sr-only">${msg('becomes', {id: 'models.becomes'})}</span> <span>${shown(item, 'after', nameOf)}</span></li>`)}
  </ul>`;
}

const STEP = new Map<string, () => string>([
  ['validation', () => msg('Validation', {id: 'models.stepValidation'})],
  ['catalogue', () => msg('Catalogue', {id: 'models.stepCatalogue'})],
  ['embedding', () => msg('Embedding check', {id: 'models.stepEmbedding'})],
  ['live_check', () => msg('Live check', {id: 'models.stepLiveCheck'})],
]);

/** The server's own words for a refusal (product copy it wrote to be read), else that the request failed. */
export function reasonOf(error: unknown): string {
  return error instanceof ApiError && error.detail ? error.detail : msg('The request failed. Try again.', {id: 'models.failed'});
}

/** What a publication that lost to another says, and the way out where the pane has one. */
export interface ConflictNote {
  note: string;
  action?: {label: string; run: () => void};
}

/** Why a publication did not happen: each place that failed, or that someone else published first. Any other
 *  refusal, a 409 that is not that included, says what the server says. */
export function failureNote(error: unknown, conflict: ConflictNote): TemplateResult {
  if (error instanceof PublicationRefused) {
    return html`<div class="dl-callout" data-tone="alert" role="alert" data-failure>
      <p class=${styles.lead}>${msg('Nothing was published. The first step that failed:', {id: 'models.refused'})}</p>
      <ul class="${shared.list} ${styles.results}" role="list">
        ${error.results.map((item) => html`<li>${placeText(item.where)}
          <span>${msg(str`${STEP.get(item.step)?.() ?? item.step}: ${item.reason}`, {id: 'models.refusedStep'})}</span></li>`)}
      </ul>
    </div>`;
  }
  if (isRevisionConflict(error)) {
    return html`<div class="dl-callout" data-tone="alert" role="alert" data-failure data-conflict>
      <p class=${styles.lead}>${conflict.note}</p>
      ${conflict.action ? html`<button type="button" class="dl-btn" @click=${conflict.action.run}>${conflict.action.label}</button>` : nothing}
    </div>`;
  }
  return html`<p class="dl-callout" data-tone="alert" role="alert" data-failure>${reasonOf(error)}</p>`;
}

/** What sending a command that publishes a revision (a draft, or an old one again) came to: what it answered, or
 *  what refused it. `null` where the pane's lifetime ended first, and nothing is left to tell. */
export async function publication<Result>(
  signal: AbortSignal, send: (signal: AbortSignal) => Promise<Result>,
): Promise<{result: Result} | {error: unknown} | null> {
  try {
    const result = await send(signal);
    return signal.aborted ? null : {result};
  } catch (error) {
    return signal.aborted ? null : {error};
  }
}

declare global {
  interface HTMLElementEventMap {
    /** A pane changed what the server holds, so the page reads it again. */
    'dl-models-changed': CustomEvent<undefined>;
  }
}
