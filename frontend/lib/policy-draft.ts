// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The document an administrator is editing, as plain JSON, and what can be said of it without a screen.
 *
 * The page holds a policy's draft as the JSON the server will be sent, never as a second model of it: a form
 * field edits one place in it (a path), a list control adds, removes or moves an item, and whether anything
 * changed is whether the draft differs from what the server holds. The server is the one that judges the
 * document, so what a field cannot make into a number stays text in the draft and is refused by the server in
 * its own words.
 */

import type {Json, JsonObject, PolicyShape} from '../api/runtime-policies.ts';

/** A place in a document: the names of the fields and the positions in the lists on the way to it. */
export type Path = readonly (string | number)[];

export function cloneJson<T extends Json>(value: T): T {
  return structuredClone(value);
}

/** Whether two documents say the same, whatever order their fields were written in. */
export function sameJson(left: Json | undefined, right: Json | undefined): boolean {
  if (left === right) return true;
  if (left === null || right === null || left === undefined || right === undefined) return false;
  if (typeof left !== 'object' || typeof right !== 'object') return false;
  if (Array.isArray(left) || Array.isArray(right)) {
    return Array.isArray(left) && Array.isArray(right) && left.length === right.length
      && left.every((item, index) => sameJson(item, right[index]));
  }
  const keys = Object.keys(left);
  return keys.length === Object.keys(right).length && keys.every((key) => key in right && sameJson(left[key], right[key]));
}

/** What the document holds at `path`, or undefined where it holds nothing. */
export function getAt(root: Json, path: Path): Json | undefined {
  let at: Json | undefined = root;
  for (const step of path) {
    if (at === null || typeof at !== 'object') return undefined;
    at = Array.isArray(at) ? at[step as number] : (at as JsonObject)[step as string];
  }
  return at;
}

/** The document with `value` at `path`; the document given is left as it was. */
export function setAt(root: JsonObject, path: Path, value: Json): JsonObject {
  return path.length === 0 ? value as JsonObject : replaceAt(root, path, value) as JsonObject;
}

function replaceAt(at: Json | undefined, path: Path, value: Json): Json {
  if (path.length === 0) return value;
  const [step, ...rest] = path;
  if (Array.isArray(at)) {
    const copy = [...at];
    copy[step as number] = replaceAt(at[step as number], rest, value);
    return copy;
  }
  const object = (at !== null && typeof at === 'object' ? at : {}) as JsonObject;
  return {...object, [step as string]: replaceAt(object[step as string], rest, value)};
}

/** The document with the list at `path` replaced by what `edit` makes of it. */
export function editList(root: JsonObject, path: Path, edit: (items: Json[]) => Json[]): JsonObject {
  const items = getAt(root, path);
  return setAt(root, path, edit(Array.isArray(items) ? [...items] : []));
}

/** The items with the one at `from` put at `to`; positions outside the list change nothing. */
export function moveItem<T>(items: readonly T[], from: number, to: number): T[] {
  const moved = [...items];
  if (from < 0 || from >= moved.length || to < 0 || to >= moved.length || from === to) return moved;
  const [item] = moved.splice(from, 1);
  moved.splice(to, 0, item as T);
  return moved;
}

/** What a number field makes of its text: the number, or, where it is no number, the text itself, so the server
 *  refuses it in its own words. An empty field is nothing (`null`) where the value may be, and empty text where
 *  it may not. A whole number too large to be held exactly stays the text typed: turning it into the nearest number
 *  would send the server a value nobody wrote, and it judges the text as it was written. */
export function numberDraft(text: string, nullable: boolean): Json {
  const trimmed = text.trim();
  if (trimmed === '') return nullable ? null : '';
  const number = Number(trimmed);
  if (!Number.isFinite(number)) return trimmed;
  return /^[+-]?\d+$/.test(trimmed) && !Number.isSafeInteger(number) ? trimmed : number;
}

/** A rule of a targeted policy: the people whose sign-in has `claim` set to, or holding, `value` get `outcome`. */
export function newRule(claim: string, value: string, outcome: Json): JsonObject {
  // biome-ignore lint/suspicious/noThenProperty: the field is named "then" on the wire, and this object is never awaited.
  return {claim, value, then: outcome};
}

/** `rules[1].then`: a path as it is read. */
export function pathText(path: Path): string {
  return path.reduce<string>(
    (text, step) => typeof step === 'number' ? `${text}[${step}]` : text === '' ? step : `${text}.${step}`,
    '',
  );
}

export interface Leaf {
  path: Path;
  value: Json;
}

/** Every value of the document that holds no other: its leaves, in reading order. A list or object with nothing in
 *  it holds no value, so it is no leaf: a policy that goes from no rules to one differs by that rule's values and not
 *  by an empty list that went. */
export function leaves(value: Json, path: Path = []): Leaf[] {
  if (Array.isArray(value)) return value.flatMap((item, index) => leaves(item, [...path, index]));
  if (value !== null && typeof value === 'object') {
    return Object.entries(value).flatMap(([key, item]) => leaves(item, [...path, key]));
  }
  return [{path, value}];
}

export interface Difference {
  path: Path;
  /** Undefined where the earlier document held nothing there. */
  before: Json | undefined;
  /** Undefined where the later document holds nothing there. */
  after: Json | undefined;
}

/** Where two documents differ, leaf by leaf, in reading order of the later one and then of what the earlier alone held. */
export function differences(before: JsonObject | null, after: JsonObject): Difference[] {
  const earlier = new Map((before === null ? [] : leaves(before)).map((leaf) => [pathText(leaf.path), leaf]));
  const found: Difference[] = [];
  for (const leaf of leaves(after)) {
    const text = pathText(leaf.path);
    const other = earlier.get(text);
    earlier.delete(text);
    if (other === undefined) found.push({path: leaf.path, before: undefined, after: leaf.value});
    else if (!sameJson(other.value, leaf.value)) found.push({path: leaf.path, before: other.value, after: leaf.value});
  }
  for (const leaf of earlier.values()) found.push({path: leaf.path, before: leaf.value, after: undefined});
  return found;
}

/** The places in a document the server's refusal names. Its text is `place: reason` for each field it refused, the
 *  place being the path in the document with dots (`default`, `rules.1.claim`); a refusal of the document as a whole
 *  names none. */
export function refusedPaths(refusal: string | null): Path[] {
  if (refusal === null) return [];
  return refusal.split('; ').flatMap((part) => {
    const named = /^([A-Za-z_]\w*(?:\.\w+)*): /.exec(part);
    return named ? [(named[1] as string).split('.').map((step) => (/^\d+$/.test(step) ? Number(step) : step))] : [];
  });
}

/** The shape of the value at `path` in a document of `shape`: the one a control for it was drawn from. Undefined where
 *  the shape says nothing of that place (a value in JSON text, or a path the document does not have). */
export function shapeAt(shape: PolicyShape, path: Path): PolicyShape | undefined {
  if (path.length === 0) return shape;
  const [step, ...rest] = path;
  switch (shape.kind) {
    case 'targeted':
      if (step === 'default') return shapeAt(shape.value, rest);
      if (step === 'rules' && typeof rest[0] === 'number') {
        const [, part, ...after] = rest;
        if (part === 'then') return shapeAt(shape.value, after);
        return part === 'claim' || part === 'value' ? {kind: 'string'} : undefined;
      }
      return undefined;
    case 'object': {
      const field = shape.fields.find((candidate) => candidate.name === step);
      return field && shapeAt(field.shape, rest);
    }
    case 'list':
      return typeof step === 'number' ? shapeAt(shape.item, rest) : undefined;
    case 'nullable':
      return shapeAt(shape.of, path);
    default:
      return undefined;
  }
}

/** A rule of a targeted policy, read from its document: who it is for (the claim and what it is set to or holds) and
 *  what it gives them. */
export interface RuleView {
  claim: string;
  value: string;
  outcome: Json;
}

function rulesOf(document: JsonObject | null): RuleView[] {
  const rules = document?.rules;
  if (!Array.isArray(rules)) return [];
  return rules.map((rule) => {
    const fields = (rule !== null && typeof rule === 'object' && !Array.isArray(rule) ? rule : {}) as JsonObject;
    return {claim: String(fields.claim ?? ''), value: String(fields.value ?? ''), outcome: fields.then ?? null};
  });
}

/** What a change did to a targeted policy: its default as the leaves that differ, and its rules by the rule itself and
 *  not by the place it stood. The first rule that matches a person decides, so where a rule stands is what it means:
 *  a rule added or rewritten says its place in the order it now has, a rule removed the place it had, and a change
 *  that moved any rule that stayed says the whole order before and after. */
export type ChangeLine =
  | {kind: 'value'; path: Path; before: Json | undefined; after: Json | undefined}
  /** `position` counts from 1, in the order the rules have now. */
  | {kind: 'rule-added'; rule: RuleView; position: number}
  /** `position` counts from 1, in the order the rules had. */
  | {kind: 'rule-removed'; rule: RuleView; position: number}
  /** The same people, given something else; `position` is where the rule stands now. */
  | {kind: 'rule-outcome'; rule: RuleView; position: number; before: Json; after: Json}
  /** A rule that was kept in its place and rewritten (its claim or its value changed). */
  | {kind: 'rule-edited'; before: RuleView; after: RuleView; position: number}
  /** The rules, whole, in the order they had and the order they have: said where a rule that stayed stands elsewhere
   *  now, because another was added or removed before it, or because they were moved. */
  | {kind: 'rules-order'; before: RuleView[]; after: RuleView[]};

const sameTarget = (left: RuleView, right: RuleView): boolean => left.claim === right.claim && left.value === right.value;
const sameRule = (left: RuleView, right: RuleView): boolean => sameTarget(left, right) && sameJson(left.outcome, right.outcome);

/** Which rules of the earlier document are which of the later: a rule that says the same is the same rule, then
 *  one for the same people that gives something else, each in the order they stand. Taking identical rules first
 *  is what makes a duplicate the right one when one of two is removed. */
function pairRules(before: readonly RuleView[], after: readonly RuleView[]): {from: number; to: number}[] {
  const pairs: {from: number; to: number}[] = [];
  const taken = new Set<number>();
  const paired = new Set<number>();
  for (const matches of [sameRule, sameTarget]) {
    before.forEach((rule, from) => {
      if (paired.has(from)) return;
      const to = after.findIndex((candidate, index) => !taken.has(index) && matches(candidate, rule));
      if (to < 0) return;
      taken.add(to);
      paired.add(from);
      pairs.push({from, to});
    });
  }
  return pairs.sort((left, right) => left.from - right.from);
}

/** Compare two lists of rules by the rule: those for the same people are the same rule, whatever place they stand in
 *  and whether or not what they give changed. Of the rest, one that stands where another stood is that rule rewritten;
 *  the others were removed or added. A rule for people another rule is already for (a duplicate, which the first
 *  match makes dead weight) is matched by what it gives first, so the one removed is the one named. */
export function ruleChanges(before: readonly RuleView[], after: readonly RuleView[]): ChangeLine[] {
  const kept = pairRules(before, after);
  const keptFrom = new Set(kept.map((pair) => pair.from));
  const keptTo = new Set(kept.map((pair) => pair.to));
  const lines: ChangeLine[] = [];

  const loose = before.map((_, index) => index).filter((index) => !keptFrom.has(index));
  const added = after.map((_, index) => index).filter((index) => !keptTo.has(index));
  const rewritten = new Set<number>();
  for (const from of loose) {
    if (added.includes(from)) {
      lines.push({kind: 'rule-edited', before: before[from] as RuleView, after: after[from] as RuleView, position: from + 1});
      rewritten.add(from);
    }
  }
  for (const from of loose) {
    if (!rewritten.has(from)) lines.push({kind: 'rule-removed', rule: before[from] as RuleView, position: from + 1});
  }
  for (const to of added) {
    if (!rewritten.has(to)) lines.push({kind: 'rule-added', rule: after[to] as RuleView, position: to + 1});
  }
  for (const {from, to} of kept) {
    const was = before[from] as RuleView;
    const now = after[to] as RuleView;
    if (!sameJson(was.outcome, now.outcome)) {
      lines.push({kind: 'rule-outcome', rule: now, position: to + 1, before: was.outcome, after: now.outcome});
    }
  }
  if (kept.some((pair) => pair.from !== pair.to)) lines.push({kind: 'rules-order', before: [...before], after: [...after]});
  return lines;
}

/** The rules of a targeted document that no one will ever match: an earlier rule is for the same people, and the first
 *  match decides. Their places, counted from 0. */
export function shadowedRules(document: JsonObject): number[] {
  const seen: RuleView[] = [];
  const shadowed: number[] = [];
  rulesOf(document).forEach((rule, index) => {
    if (seen.some((earlier) => sameTarget(earlier, rule))) shadowed.push(index);
    else seen.push(rule);
  });
  return shadowed;
}

/** The rules of a targeted document that name no claim or no value: the server refuses a document that holds one. */
export function blankRules(document: JsonObject): number[] {
  return rulesOf(document).flatMap((rule, index) => (rule.claim.trim() === '' || rule.value.trim() === '' ? [index] : []));
}

/** What a change did, line by line. A targeted policy's rules are compared as rules (`ruleChanges`) and everything
 *  else by its leaves, so a rule removed from the middle is one line and not every rule after it. */
export function changeLines(targeted: boolean, previous: JsonObject | null, value: JsonObject): ChangeLine[] {
  const strip = (document: JsonObject | null): JsonObject | null => {
    if (document === null) return null;
    const {rules: _rules, ...rest} = document;
    return rest;
  };
  const leaf = (targeted ? differences(strip(previous), strip(value) as JsonObject) : differences(previous, value)).map(
    (found): ChangeLine => ({kind: 'value', path: found.path, before: found.before, after: found.after}),
  );
  return targeted ? [...leaf, ...ruleChanges(rulesOf(previous), rulesOf(value))] : leaf;
}
