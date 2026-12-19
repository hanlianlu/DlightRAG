// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import test from 'node:test';
import type {JsonObject, PolicyShape} from '../api/runtime-policies.ts';
import {blankRules, changeLines, differences, editList, getAt, leaves, moveItem, newRule, numberDraft, pathText, refusedPaths, type RuleView, ruleChanges, sameJson, setAt, shadowedRules, shapeAt} from './policy-draft.ts';

const document: JsonObject = {
  default: true,
  rules: [newRule('email', 'a@example.com', false), newRule('email', 'b@example.com', false)],
};

test('setting a value copies the path to it and leaves the document it was given alone', () => {
  const changed = setAt(document, ['rules', 1, 'then'], true);

  assert.equal(getAt(changed, ['rules', 1, 'then']), true);
  assert.equal(getAt(document, ['rules', 1, 'then']), false);
  assert.notEqual(changed.rules, document.rules);
  assert.equal(getAt(changed, ['rules', 0]), getAt(document, ['rules', 0]), 'what was not on the path is shared');
});

test('a value can be set where the document held nothing', () => {
  assert.deepEqual(setAt({}, ['a', 'b'], 1), {a: {b: 1}});
  assert.deepEqual(setAt({}, [], {x: 1}), {x: 1});
});

test('a list is edited by the function it is given and an absent list starts empty', () => {
  const added = editList(document, ['rules'], (items) => [...items, newRule('sub', 'c', true)]);
  const created = editList({}, ['rules'], (items) => [...items, 1]);

  assert.equal((added.rules as unknown[]).length, 3);
  assert.equal((document.rules as unknown[]).length, 2);
  assert.deepEqual(created, {rules: [1]});
});

test('an item moves to a place in the list, and a move that goes nowhere changes nothing', () => {
  assert.deepEqual(moveItem([1, 2, 3], 0, 2), [2, 3, 1]);
  assert.deepEqual(moveItem([1, 2, 3], 2, 1), [1, 3, 2]);
  assert.deepEqual(moveItem([1, 2, 3], 0, -1), [1, 2, 3]);
  assert.deepEqual(moveItem([1, 2, 3], 1, 3), [1, 2, 3]);
  assert.deepEqual(moveItem([1, 2, 3], 1, 1), [1, 2, 3]);
});

test('two documents are the same when they say the same, whatever the order they were written in', () => {
  assert.equal(sameJson({a: 1, b: [1, {c: 2}]}, {b: [1, {c: 2}], a: 1}), true);
  assert.equal(sameJson({a: 1}, {a: 1, b: null}), false);
  assert.equal(sameJson([1, 2], [2, 1]), false);
  assert.equal(sameJson(null, undefined), false);
  assert.equal(sameJson(0, ''), false);
  assert.equal(sameJson(1, 1), true);
});

test('a number field gives a number where its text is one, and its text where it is not, for the server to refuse', () => {
  assert.equal(numberDraft('30', false), 30);
  assert.equal(numberDraft(' 7.5 ', false), 7.5);
  assert.equal(numberDraft('abc', false), 'abc');
  assert.equal(numberDraft('', false), '', 'a value that may not be nothing is not made into nothing');
  assert.equal(numberDraft('', true), null, 'a value that may be nothing is');
  assert.equal(numberDraft('Infinity', true), 'Infinity');
});

test('a path is read as a person would write it', () => {
  assert.equal(pathText([]), '');
  assert.equal(pathText(['rules', 1, 'then']), 'rules[1].then');
  assert.equal(pathText(['max_age_days']), 'max_age_days');
  assert.equal(pathText([0, 'a']), '[0].a');
});

test('the leaves of a document are its values that hold no other, in reading order, and an empty list is none', () => {
  assert.deepEqual(
    leaves({default: true, rules: [newRule('email', 'x', false)], tags: [], empty: {}}).map((leaf) => [pathText(leaf.path), leaf.value]),
    [['default', true], ['rules[0].claim', 'email'], ['rules[0].value', 'x'], ['rules[0].then', false]],
  );
});

test('a policy that goes from no rules to one differs by the rule and not by an empty list that went', () => {
  const found = differences({default: true, rules: []}, {default: true, rules: [newRule('email', 'x', false)]});

  assert.deepEqual(found.map((entry) => pathText(entry.path)), ['rules[0].claim', 'rules[0].value', 'rules[0].then']);
});

test('two documents differ where a leaf changed, appeared or went', () => {
  const later = setAt(editList(document, ['rules'], (items) => [...items, newRule('sub', 'c', true)]), ['default'], false);
  const found = differences(document, later);

  assert.deepEqual(
    found.map((entry) => [pathText(entry.path), entry.before, entry.after]),
    [
      ['default', true, false],
      ['rules[2].claim', undefined, 'sub'],
      ['rules[2].value', undefined, 'c'],
      ['rules[2].then', undefined, true],
    ],
  );
  assert.deepEqual(
    differences(later, document).map((entry) => pathText(entry.path)),
    ['default', 'rules[2].claim', 'rules[2].value', 'rules[2].then'],
    'what the earlier alone held comes after',
  );
  assert.deepEqual(differences(document, document), []);
});

test('a first write differs from nothing everywhere', () => {
  assert.deepEqual(
    differences(null, {max_age_days: 7}).map((entry) => [pathText(entry.path), entry.before, entry.after]),
    [['max_age_days', undefined, 7]],
  );
});

const limit: PolicyShape = {kind: 'nullable', of: {kind: 'integer', minimum: 1}, noneLabel: 'no limit'};
const targeted: PolicyShape = {kind: 'targeted', value: limit, maxRules: 100, claimMaxLength: 64, matchMaxLength: 256};

test('the shape at a place of a targeted document is the one its control was drawn from', () => {
  assert.equal(shapeAt(targeted, ['default']), limit);
  assert.equal(shapeAt(targeted, ['rules', 3, 'then']), limit);
  assert.deepEqual(shapeAt(targeted, ['rules', 0, 'claim']), {kind: 'string'});
  assert.deepEqual(shapeAt(targeted, ['rules', 0, 'value']), {kind: 'string'});
  assert.equal(shapeAt(targeted, ['rules', 0, 'nothing']), undefined);
  assert.equal(shapeAt(targeted, ['elsewhere']), undefined);
});

test('the shape at a place of a plain document is its field\'s, and a value inside a list is the list\'s item', () => {
  const plain: PolicyShape = {
    kind: 'object',
    fields: [
      {name: 'days', title: 'Days', description: '', default: 1, shape: {kind: 'integer'}},
      {name: 'names', title: 'Names', description: '', default: [], shape: {kind: 'list', item: {kind: 'string'}}},
    ],
  };

  assert.deepEqual(shapeAt(plain, ['days']), {kind: 'integer'});
  assert.deepEqual(shapeAt(plain, ['names', 2]), {kind: 'string'});
  assert.equal(shapeAt(plain, ['missing']), undefined);
  assert.equal(shapeAt(plain, []), plain);
});

const rule = (claim: string, value: string, outcome: boolean): RuleView => ({claim, value, outcome});
const a = rule('email', 'a@x', false);
const b = rule('email', 'b@x', false);
const c = rule('groups', 'interns', false);

test('a rule removed says the place it had, and the ones after it that moved up are said once, as the order', () => {
  assert.deepEqual(ruleChanges([a, b, c], [a, c]), [
    {kind: 'rule-removed', rule: b, position: 2},
    {kind: 'rules-order', before: [a, b, c], after: [a, c]},
  ]);
  assert.deepEqual(ruleChanges([a, b, c], [a, b]), [{kind: 'rule-removed', rule: c, position: 3}]);
});

test('a rule added says the place it now has: the first match decides, so the place is what it means', () => {
  // The same rule added at the end, in the middle and at the front are three different changes.
  assert.deepEqual(ruleChanges([a, c], [a, c, b]), [{kind: 'rule-added', rule: b, position: 3}]);
  assert.deepEqual(ruleChanges([a, c], [a, b, c]), [
    {kind: 'rule-added', rule: b, position: 2},
    {kind: 'rules-order', before: [a, c], after: [a, b, c]},
  ]);
  assert.deepEqual(ruleChanges([a, c], [b, a, c]), [
    {kind: 'rule-added', rule: b, position: 1},
    {kind: 'rules-order', before: [a, c], after: [b, a, c]},
  ]);
});

test('a rule for the same people that gives something else is that rule changed, wherever it stands', () => {
  assert.deepEqual(ruleChanges([a, b], [a, rule('email', 'b@x', true)]), [
    {kind: 'rule-outcome', rule: rule('email', 'b@x', true), position: 2, before: false, after: true},
  ]);
  assert.deepEqual(ruleChanges([a, b], [rule('email', 'b@x', true), a]).map((line) => line.kind), ['rule-outcome', 'rules-order']);
});

test('a rule that stands where one stood but is for other people is that rule rewritten, not one removed and one added', () => {
  const rewritten = rule('email', 'a@y', false);

  assert.deepEqual(ruleChanges([a, b], [rewritten, b]), [{kind: 'rule-edited', before: a, after: rewritten, position: 1}]);
  // Where nothing stood before it, it is new; where it stood and its place is empty now, it is gone.
  assert.deepEqual(ruleChanges([a], [a, rewritten]), [{kind: 'rule-added', rule: rewritten, position: 2}]);
  assert.deepEqual(ruleChanges([a, b], [a]), [{kind: 'rule-removed', rule: b, position: 2}]);
});

test('the same rules in another order are said once, as the order, with every rule in each', () => {
  assert.deepEqual(ruleChanges([a, b, c], [c, a, b]), [{kind: 'rules-order', before: [a, b, c], after: [c, a, b]}]);
  assert.deepEqual(ruleChanges([a, b], [a, b]), []);
});

test('a rewrite that also moves what stays says so: the order is named, not left to be worked out', () => {
  const a2 = rule('email', 'a2@x', false);

  assert.deepEqual(ruleChanges([a, b], [b, a2]), [
    {kind: 'rule-removed', rule: a, position: 1},
    {kind: 'rule-added', rule: a2, position: 2},
    {kind: 'rules-order', before: [a, b], after: [b, a2]},
  ]);
  // The same people given the other outcome, and moved: the change of what it gives and the new order, both said.
  assert.deepEqual(ruleChanges([a, b], [b, rule('email', 'a@x', true)]).map((line) => line.kind), ['rule-outcome', 'rules-order']);
});

test('a removal that also moves what is left reports both, each once', () => {
  assert.deepEqual(ruleChanges([a, b, c], [c, a]), [
    {kind: 'rule-removed', rule: b, position: 2},
    {kind: 'rules-order', before: [a, b, c], after: [c, a]},
  ]);
});

test('of two rules for the same people the one that gave something else is the one named when one is removed', () => {
  const off = rule('email', 'a@x', false);
  const on = rule('email', 'a@x', true);

  // The first of the two is the one that decided, and it is the one that went: not "the first now gives on" and "the
  // second was removed".
  assert.deepEqual(ruleChanges([off, on], [on]), [
    {kind: 'rule-removed', rule: off, position: 1},
    {kind: 'rules-order', before: [off, on], after: [on]},
  ]);
  assert.deepEqual(ruleChanges([off, on], [off]), [{kind: 'rule-removed', rule: on, position: 2}]);
  assert.deepEqual(ruleChanges([off, on], [on, off]), [{kind: 'rules-order', before: [off, on], after: [on, off]}]);
  assert.deepEqual(ruleChanges([a, a], [a, a, a]), [{kind: 'rule-added', rule: a, position: 3}]);
  assert.deepEqual(ruleChanges([a, a], [a]), [{kind: 'rule-removed', rule: a, position: 2}]);
});

test('a rule for people an earlier rule is already for never applies, and a rule with no claim or value is blank', () => {
  const doc = {
    default: true,
    rules: [newRule('email', 'a@x', false), newRule('email', 'b@x', false), newRule('email', 'a@x', true), newRule('', 'x', true), newRule('email', ' ', true)],
  };

  assert.deepEqual(shadowedRules(doc), [2]);
  assert.deepEqual(blankRules(doc), [3, 4]);
  assert.deepEqual(shadowedRules({default: true, rules: []}), []);
  assert.deepEqual(blankRules({max_age_days: 7}), []);
});

test('the places a refusal names are read from its text, and a refusal of the document as a whole names none', () => {
  assert.deepEqual(refusedPaths('default: Input should be a valid boolean; rules.1.claim: String should have at least 1 character'), [
    ['default'],
    ['rules', 1, 'claim'],
  ]);
  assert.deepEqual(refusedPaths('Value error, takes no rules'), []);
  assert.deepEqual(refusedPaths(null), []);
});

test('a whole number too large to be held exactly stays the text typed, and the server judges it as written', () => {
  assert.equal(numberDraft('9007199254740991', false), 9007199254740991);
  assert.equal(numberDraft('9007199254740993', false), '9007199254740993');
  assert.equal(numberDraft('-9007199254740993', true), '-9007199254740993');
  assert.equal(numberDraft('12345678901234567890', false), '12345678901234567890');
  assert.equal(numberDraft('1e3', false), 1000);
  assert.equal(numberDraft('0.1', false), 0.1);
});

test('a targeted policy\'s change is its default as a leaf and its rules as rules; a first write is every rule added', () => {
  const lines = changeLines(true, {default: true, rules: [newRule('email', 'a@x', false)]}, {
    default: false,
    rules: [newRule('email', 'a@x', false), newRule('email', 'b@x', true)],
  });

  assert.deepEqual(lines.map((line) => line.kind), ['value', 'rule-added']);
  assert.deepEqual(lines[0], {kind: 'value', path: ['default'], before: true, after: false});
  assert.deepEqual(
    changeLines(true, null, {default: true, rules: [newRule('email', 'a@x', false)]}).map((line) => line.kind),
    ['value', 'rule-added'],
  );
  // Rules gone to none: each is removed, and there is no "empty list" line.
  assert.deepEqual(changeLines(true, {default: true, rules: [newRule('email', 'a@x', false)]}, {default: true, rules: []}).map((line) => line.kind), ['rule-removed']);
});

test('a plain document\'s change is its leaves, as before', () => {
  assert.deepEqual(changeLines(false, {max_age_days: 7}, {max_age_days: 14}), [
    {kind: 'value', path: ['max_age_days'], before: 7, after: 14},
  ]);
});
