// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The form of one Runtime Policy, drawn from the shape the server describes it with.
 *
 * Nothing here names a policy. A shape is a closed vocabulary (switch, number, text, choice, a value that may be
 * nothing, a list, an object of fields, a default with rules, or JSON as text), and each kind has one control, so
 * a policy the application adds is drawn the moment it is registered. A control edits one place in the draft
 * (its path) and says what it takes from the shape's own bounds; whether the document is right is the server's to
 * say, in its own words.
 */

import {msg, str} from '@lit/localize';
import {html, nothing, type TemplateResult} from 'lit';
import {live} from 'lit/directives/live.js';
import type {Json, JsonObject, PolicyField, PolicyShape} from '../api/runtime-policies.ts';
import {icon} from '../design-system/index.ts';
import {blankRules, cloneJson, newRule, numberDraft, type Path, pathText, shadowedRules} from '../lib/policy-draft.ts';
import styles from '../styles/settings-policies.module.css';

/** What the form needs of the page that holds the draft. */
export interface FormContext {
  /** Makes the ids of one policy's controls unique on the page. */
  id: string;
  disabled: boolean;
  /** The draft the controls show. */
  draft: JsonObject;
  set: (path: Path, value: Json) => void;
  /** Replace the list at `path` by what is made of it. */
  edit: (path: Path, edit: (items: Json[]) => Json[]) => void;
  /** The text a JSON control shows while it is being edited, and why that text is no JSON; both undefined at rest. */
  jsonText: (path: Path) => string | undefined;
  jsonError: (path: Path) => string | undefined;
  jsonInput: (path: Path, text: string) => void;
  /** Whether the server's refusal of the last save names this place (or a place inside it), and the id of the
   *  refusal that says why, for a control to point at. */
  refused: (path: Path) => boolean;
  refusalId: string;
  /** Move keyboard focus to the control with this id once the page has drawn what an action changed. */
  focus: (id: string) => void;
}

function at(draft: Json, path: Path): Json | undefined {
  let found: Json | undefined = draft;
  for (const step of path) {
    if (found === null || typeof found !== 'object') return undefined;
    found = Array.isArray(found) ? found[step as number] : (found as JsonObject)[step as string];
  }
  return found;
}

/** What a control says is wrong with it and where the reason is: the refusal that names its place, and the note
 *  it already points at. */
function invalidity(context: FormContext, path: Path, describedBy: string | undefined): {invalid: string | undefined; describedBy: string | undefined} {
  const refused = context.refused(path);
  return {
    invalid: refused ? 'true' : undefined,
    describedBy: [describedBy, refused ? context.refusalId : undefined].filter(Boolean).join(' ') || undefined,
  };
}

function domId(context: FormContext, path: Path, suffix = ''): string {
  const slug = pathText(path).replace(/[^A-Za-z0-9]+/g, '-').replace(/^-|-$/g, '');
  return `${context.id}-${slug || 'value'}${suffix}`;
}

/** The value a new list item or rule starts from: the plainest one the shape holds. */
export function blankValue(shape: PolicyShape): Json {
  switch (shape.kind) {
    case 'boolean':
      return false;
    case 'integer':
    case 'number':
      return shape.minimum ?? (shape.exclusiveMinimum === undefined ? 0 : shape.exclusiveMinimum + 1);
    case 'string':
      return '';
    case 'choice':
      return shape.options[0] ?? '';
    case 'nullable':
      return null;
    case 'list':
      return [];
    case 'object':
      return Object.fromEntries(shape.fields.map((field) => [field.name, field.default]));
    case 'targeted':
      return {default: blankValue(shape.value), rules: []};
    case 'json':
      return null;
  }
}

/** What a number field takes, said from the bounds the policy's model states; null where it states none. */
export function rangeHint(shape: Extract<PolicyShape, {kind: 'integer' | 'number'}>): string | null {
  const {minimum, maximum, exclusiveMinimum, exclusiveMaximum} = shape;
  const low = minimum !== undefined ? {at: minimum} : exclusiveMinimum !== undefined ? {over: exclusiveMinimum} : null;
  const high = maximum !== undefined ? {at: maximum} : exclusiveMaximum !== undefined ? {under: exclusiveMaximum} : null;
  if (low?.at !== undefined && high?.at !== undefined) {
    return msg(str`Between ${low.at} and ${high.at}`, {id: 'settings.policies.rangeBetween'});
  }
  if (low?.at !== undefined && high?.under !== undefined) {
    return msg(str`At least ${low.at}, below ${high.under}`, {id: 'settings.policies.rangeAtLeastBelow'});
  }
  if (low?.over !== undefined && high?.at !== undefined) {
    return msg(str`Above ${low.over}, at most ${high.at}`, {id: 'settings.policies.rangeAboveAtMost'});
  }
  if (low?.over !== undefined && high?.under !== undefined) {
    return msg(str`Above ${low.over}, below ${high.under}`, {id: 'settings.policies.rangeAboveBelow'});
  }
  if (low?.at !== undefined) return msg(str`At least ${low.at}`, {id: 'settings.policies.rangeAtLeast'});
  if (low?.over !== undefined) return msg(str`Above ${low.over}`, {id: 'settings.policies.rangeAbove'});
  if (high?.at !== undefined) return msg(str`At most ${high.at}`, {id: 'settings.policies.rangeAtMost'});
  if (high?.under !== undefined) return msg(str`Below ${high.under}`, {id: 'settings.policies.rangeBelow'});
  return null;
}

/** What a control takes, from its shape's own bounds and, where it may be nothing, the policy's word for that. */
function hintOf(shape: PolicyShape): string | null {
  const nullable = shape.kind === 'nullable' ? shape : null;
  const inner = nullable ? nullable.of : shape;
  const parts: string[] = [];
  if (inner.kind === 'integer' || inner.kind === 'number') {
    const range = rangeHint(inner);
    if (range) parts.push(range);
  } else if (inner.kind === 'string' && inner.maxLength !== undefined) {
    parts.push(msg(str`Up to ${inner.maxLength} characters`, {id: 'settings.policies.stringMax'}));
  }
  if (nullable) {
    parts.push(
      nullable.noneLabel
        ? msg(str`Leave empty for ${nullable.noneLabel}`, {id: 'settings.policies.emptyIsLabel'})
        : msg('Leave empty for none', {id: 'settings.policies.emptyIsNone'}),
    );
  }
  return parts.length === 0 ? null : parts.join('. ');
}

/** What a field holds, as text, where it is a number or a string. */
function textOf(value: Json | undefined): string {
  if (value === null || value === undefined) return '';
  return typeof value === 'string' ? value : String(value);
}

/** One control for a value of `shape` at `path`, named `label` for assistive technology. */
function control(
  context: FormContext,
  shape: PolicyShape,
  path: Path,
  label: string,
  describedBy: string | undefined,
  nullable: Extract<PolicyShape, {kind: 'nullable'}> | null = null,
): TemplateResult {
  const value = at(context.draft, path);
  const id = domId(context, path);
  const {invalid, describedBy: described} = invalidity(context, path, describedBy);
  switch (shape.kind) {
    case 'boolean':
      return html`
        <button id=${id} class="dl-switch dl-switch--dense" type="button" role="switch"
          aria-checked=${String(value === true)} aria-label=${label} aria-invalid=${invalid ?? nothing} aria-describedby=${described ?? nothing}
          ?disabled=${context.disabled}
          @click=${() => context.set(path, value !== true)}></button>`;
    case 'integer':
    case 'number':
      return html`
        <input id=${id} class="dl-input" type="number" inputmode=${shape.kind === 'integer' ? 'numeric' : 'decimal'}
          step=${shape.kind === 'integer' ? '1' : 'any'}
          min=${shape.minimum ?? nothing} max=${shape.maximum ?? nothing}
          aria-label=${label} aria-invalid=${invalid ?? nothing} aria-describedby=${described ?? nothing}
          placeholder=${nullable?.noneLabel ?? nothing}
          .value=${live(textOf(value))} ?disabled=${context.disabled}
          @input=${(event: Event) => context.set(path, numberDraft((event.target as HTMLInputElement).value, nullable !== null))}>`;
    case 'string':
      return html`
        <input id=${id} class="dl-input" type="text" autocomplete="off" spellcheck="false"
          maxlength=${shape.maxLength ?? nothing} aria-label=${label} aria-invalid=${invalid ?? nothing} aria-describedby=${described ?? nothing}
          placeholder=${nullable?.noneLabel ?? nothing}
          .value=${live(textOf(value))} ?disabled=${context.disabled}
          @input=${(event: Event) => {
            const text = (event.target as HTMLInputElement).value;
            context.set(path, nullable !== null && text === '' ? null : text);
          }}>`;
    case 'choice':
      return html`
        <div id=${id} class="dl-chips" role="radiogroup" aria-label=${label} aria-invalid=${invalid ?? nothing} aria-describedby=${described ?? nothing}>
          ${shape.options.map((option) => html`
            <label class="dl-chip">
              <input type="radio" name=${id} value=${option} .checked=${live(value === option)}
                ?disabled=${context.disabled} @change=${() => context.set(path, option)}>
              ${option}
            </label>`)}
        </div>`;
    case 'nullable':
      return shape.of.kind === 'integer' || shape.of.kind === 'number' || shape.of.kind === 'string'
        ? control(context, shape.of, path, label, describedBy, shape)
        : json(context, path, label);
    case 'list':
      return list(context, shape, path, label);
    case 'object':
      return html`<div class=${styles.fields}>${shape.fields.map((field) => fieldOf(context, field, [...path, field.name]))}</div>`;
    case 'targeted':
      return targeted(context, shape, path);
    case 'json':
      return json(context, path, label);
  }
}

/** A value no control draws is edited as JSON text, which is held back from the draft until it parses. */
function json(context: FormContext, path: Path, label: string): TemplateResult {
  const id = domId(context, path);
  const error = context.jsonError(path);
  const {invalid, describedBy} = invalidity(context, path, error ? `${id}-error` : undefined);
  const text = context.jsonText(path) ?? JSON.stringify(at(context.draft, path) ?? null, null, 2);
  return html`
    <div class="dl-field">
      <textarea id=${id} class="dl-input ${styles.json}" rows="6" spellcheck="false" autocomplete="off"
        aria-label=${label} aria-invalid=${error || invalid ? 'true' : 'false'}
        aria-describedby=${describedBy ?? nothing}
        .value=${live(text)} ?disabled=${context.disabled}
        @input=${(event: Event) => context.jsonInput(path, (event.target as HTMLTextAreaElement).value)}></textarea>
      ${error ? html`<p id="${id}-error" class="dl-field-error" role="alert">${error}</p>` : nothing}
    </div>`;
}

function move(items: Json[], from: number, to: number): Json[] {
  if (to < 0 || to >= items.length) return items;
  const moved = [...items];
  const [item] = moved.splice(from, 1);
  moved.splice(to, 0, item as Json);
  return moved;
}

/** The buttons that move a row of a list up or down and remove it. Where the keyboard is afterwards is the row, not the
 *  place: a moved row takes the focus with it, on the same button where that can still be pressed and on the other
 *  where the row is now at an end, and a removed row hands it to the one that took its place (the one before it
 *  where it was the last; the list's own add button where none is left). */
function rowActions(context: FormContext, listPath: Path, index: number, count: number, name: string): TemplateResult {
  const idOf = (position: number, button: 'up' | 'down' | 'remove'): string => domId(context, [...listPath, position], `-${button}`);
  const moved = (to: number, pressed: 'up' | 'down', other: 'up' | 'down'): void => {
    context.edit(listPath, (items) => move(items, index, to));
    const atEnd = pressed === 'up' ? to === 0 : to === count - 1;
    context.focus(idOf(to, atEnd ? other : pressed));
  };
  return html`
    <div class="dl-field-row-actions">
      <dl-icon-button id=${idOf(index, 'up')} name="move-up" size="sm" ?disabled=${context.disabled || index === 0}
        aria-label=${msg(str`Move ${name} up`, {id: 'settings.policies.moveUp'})}
        @click=${() => moved(index - 1, 'up', 'down')}></dl-icon-button>
      <dl-icon-button id=${idOf(index, 'down')} name="move-down" size="sm" ?disabled=${context.disabled || index === count - 1}
        aria-label=${msg(str`Move ${name} down`, {id: 'settings.policies.moveDown'})}
        @click=${() => moved(index + 1, 'down', 'up')}></dl-icon-button>
      <dl-icon-button id=${idOf(index, 'remove')} name="remove" size="sm" ?disabled=${context.disabled}
        aria-label=${msg(str`Remove ${name}`, {id: 'settings.policies.remove'})}
        @click=${() => {
          context.edit(listPath, (items) => items.filter((_, position) => position !== index));
          context.focus(count > 1 ? idOf(index === count - 1 ? index - 1 : index, 'remove') : domId(context, listPath, '-add'));
        }}></dl-icon-button>
    </div>`;
}

/** A list of values the shape's own control draws, each with the buttons that move and remove it. */
function list(
  context: FormContext,
  shape: Extract<PolicyShape, {kind: 'list'}>,
  path: Path,
  label: string,
): TemplateResult {
  const items = at(context.draft, path);
  const values = Array.isArray(items) ? items : [];
  const full = shape.maxItems !== undefined && values.length >= shape.maxItems;
  if (shape.item.kind === 'object' || shape.item.kind === 'list' || shape.item.kind === 'targeted') {
    return json(context, path, label);
  }
  return html`
    <div class=${styles.fields}>
      ${values.length === 0
        ? html`<p class="dl-note">${msg('Nothing listed yet.', {id: 'settings.policies.listEmpty'})}</p>`
        : html`
          <ul class="dl-list-card" role="list" aria-label=${label}>
            ${values.map((_, index) => {
              const name = msg(str`item ${index + 1}`, {id: 'settings.policies.itemName'});
              return html`
                <li class="dl-list-card-entry">
                  <div class="dl-field-row">
                    <div class="dl-field">
                      ${control(context, shape.item, [...path, index], `${label}: ${name}`, undefined)}
                    </div>
                    ${rowActions(context, path, index, values.length, name)}
                  </div>
                </li>`;
            })}
          </ul>`}
      <div class=${styles.actions}>
        <button id=${domId(context, path, '-add')} type="button" class="dl-btn" ?disabled=${context.disabled || full}
          @click=${() => context.edit(path, (current) => [...current, blankValue(shape.item)])}>
          ${msg('Add an item', {id: 'settings.policies.addItem'})}
        </button>
      </div>
    </div>`;
}

/** The two parts of a targeted policy: what everyone gets, and the ordered rules that give some people another value. */
function targeted(context: FormContext, shape: Extract<PolicyShape, {kind: 'targeted'}>, path: Path): TemplateResult {
  const rules = at(context.draft, [...path, 'rules']);
  const rulesList = Array.isArray(rules) ? rules : [];
  const document = at(context.draft, path);
  const shadowed = new Set(document !== null && typeof document === 'object' && !Array.isArray(document) ? shadowedRules(document) : []);
  const blank = new Set(document !== null && typeof document === 'object' && !Array.isArray(document) ? blankRules(document) : []);
  const full = rulesList.length >= shape.maxRules;
  const defaultPath = [...path, 'default'];
  const defaultNote = domId(context, defaultPath, '-note');
  return html`
    <div class=${styles.fields}>
      <fieldset class="dl-field">
        <legend class="dl-field-label">${msg('Default', {id: 'settings.policies.defaultLabel'})}</legend>
        ${control(context, shape.value, defaultPath, msg('Default value', {id: 'settings.policies.defaultAria'}), defaultNote)}
        <p id=${defaultNote} class="dl-note">${[
          hintOf(shape.value),
          msg('What everyone gets, unless a rule below matches them.', {id: 'settings.policies.defaultNote'}),
        ].filter(Boolean).join('. ')}</p>
      </fieldset>
      <fieldset class="dl-field">
        <legend class="dl-field-label">${msg('Rules', {id: 'settings.policies.rulesLabel'})}</legend>
        <p class="dl-note">${msg(
          'A rule gives the people whose sign-in has the claim set to, or holding, the value another setting. The first rule that matches a person decides; anyone no rule matches gets the default. Only a verified sign-in carries claims.',
          {id: 'settings.policies.rulesNote'},
        )}</p>
        <div class=${styles.fields}>
          ${rulesList.length === 0
            ? html`<p class="dl-note">${msg('No rules: everyone gets the default.', {id: 'settings.policies.rulesEmpty'})}</p>`
            : html`
              <ul class="dl-list-card" role="list" aria-label=${msg('Rules', {id: 'settings.policies.rulesLabel'})}>
                ${rulesList.map((_, index) => rule(context, shape, path, index, rulesList.length, {shadowed: shadowed.has(index), blank: blank.has(index)}))}
              </ul>`}
          <div class=${styles.actions}>
            <button id=${domId(context, [...path, 'rules'], '-add')} type="button" class="dl-btn" ?disabled=${context.disabled || full}
              @click=${() => context.edit([...path, 'rules'], (items) => [
                ...items,
                newRule('', '', cloneJson(at(context.draft, defaultPath) ?? blankValue(shape.value))),
              ])}>
              ${icon('add', {size: 'xs'})}${msg('Add a rule', {id: 'settings.policies.addRule'})}
            </button>
            ${full ? html`<span class="dl-note">${msg(str`At most ${shape.maxRules} rules`, {id: 'settings.policies.rulesFull'})}</span>` : nothing}
          </div>
        </div>
      </fieldset>
    </div>`;
}

function rule(
  context: FormContext,
  shape: Extract<PolicyShape, {kind: 'targeted'}>,
  path: Path,
  index: number,
  count: number,
  hint: {shadowed: boolean; blank: boolean},
): TemplateResult {
  const rulePath = [...path, 'rules', index];
  const name = msg(str`rule ${index + 1}`, {id: 'settings.policies.ruleName'});
  const claim = at(context.draft, [...rulePath, 'claim']);
  const value = at(context.draft, [...rulePath, 'value']);
  const thenPath = [...rulePath, 'then'];
  const hintId = domId(context, rulePath, '-hint');
  const hinted = hint.shadowed || hint.blank;
  const claimInvalid = invalidity(context, [...rulePath, 'claim'], hinted ? hintId : undefined);
  const valueInvalid = invalidity(context, [...rulePath, 'value'], hinted ? hintId : undefined);
  return html`
    <li class="dl-list-card-entry">
      <div class="dl-field-row" role="group" aria-label=${name}>
        <label class="dl-field">
          <span class="dl-field-label">${msg('Claim', {id: 'settings.policies.claim'})}</span>
          <input class="dl-input" type="text" autocomplete="off" spellcheck="false"
            maxlength=${shape.claimMaxLength} aria-label=${msg(str`${name}: claim`, {id: 'settings.policies.claimAria'})}
            aria-invalid=${claimInvalid.invalid ?? nothing} aria-describedby=${claimInvalid.describedBy ?? nothing}
            placeholder=${msg('email', {id: 'settings.policies.claimExample'})}
            .value=${live(textOf(claim))} ?disabled=${context.disabled}
            @input=${(event: Event) => context.set([...rulePath, 'claim'], (event.target as HTMLInputElement).value)}>
        </label>
        <label class="dl-field">
          <span class="dl-field-label">${msg('Is or holds', {id: 'settings.policies.claimValue'})}</span>
          <input class="dl-input" type="text" autocomplete="off" spellcheck="false"
            maxlength=${shape.matchMaxLength} aria-label=${msg(str`${name}: value`, {id: 'settings.policies.claimValueAria'})}
            aria-invalid=${valueInvalid.invalid ?? nothing} aria-describedby=${valueInvalid.describedBy ?? nothing}
            placeholder=${msg('person@example.com', {id: 'settings.policies.claimValueExample'})}
            .value=${live(textOf(value))} ?disabled=${context.disabled}
            @input=${(event: Event) => context.set([...rulePath, 'value'], (event.target as HTMLInputElement).value)}>
        </label>
        <div class="dl-field">
          <span class="dl-field-label">${msg('Then', {id: 'settings.policies.then'})}</span>
          ${control(context, shape.value, thenPath, msg(str`${name}: then`, {id: 'settings.policies.thenAria'}), undefined)}
        </div>
        ${rowActions(context, [...path, 'rules'], index, count, name)}
      </div>
      ${hint.blank
        ? html`<p id=${hintId} class="dl-note" data-rule-hint="blank">${msg('Name a claim and a value: a rule with either one empty is refused when you save.', {id: 'settings.policies.ruleBlank'})}</p>`
        : hint.shadowed
          ? html`<p id=${hintId} class="dl-note" data-rule-hint="shadowed">${msg('An earlier rule is for the same people, and the first rule that matches decides, so this one never applies.', {id: 'settings.policies.ruleShadowed'})}</p>`
          : nothing}
    </li>`;
}


/** One named field of an object: its title, what it decides, its control and what the control takes. */
function fieldOf(context: FormContext, field: PolicyField, path: Path): TemplateResult {
  const noteId = domId(context, path, '-note');
  const inner = field.shape.kind === 'nullable' ? field.shape.of : field.shape;
  const hint = hintOf(field.shape);
  const note = html`
    <p id=${noteId} class="dl-note">${hint ? html`<span class=${styles.hint}>${hint}.</span> ` : nothing}${field.description}</p>`;
  if (field.shape.kind === 'boolean') {
    return html`
      <div class=${styles.switchRow}>
        <div class=${styles.switchText}>
          <span class=${styles.fieldTitle}>${field.title}</span>
          ${note}
        </div>
        ${control(context, field.shape, path, field.title, noteId)}
      </div>`;
  }
  const grouped = field.shape.kind === 'choice' || field.shape.kind === 'list' || field.shape.kind === 'object'
    || field.shape.kind === 'targeted' || field.shape.kind === 'json'
    || (field.shape.kind === 'nullable' && inner.kind !== 'integer' && inner.kind !== 'number' && inner.kind !== 'string');
  return grouped
    ? html`
      <fieldset class="dl-field">
        <legend class="dl-field-label">${field.title}</legend>
        ${control(context, field.shape, path, field.title, noteId)}
        ${note}
      </fieldset>`
    : html`
      <label class="dl-field">
        <span class="dl-field-label">${field.title}</span>
        ${control(context, field.shape, path, field.title, noteId)}
        ${note}
      </label>`;
}

/** The whole form of a policy whose document is `context.draft`. */
export function policyForm(context: FormContext, shape: PolicyShape): TemplateResult {
  return control(context, shape, [], msg('Document', {id: 'settings.policies.documentAria'}), undefined);
}
