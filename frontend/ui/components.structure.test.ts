// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Structural lock on the shared control layer.

 * Every <dialog> must carry one of the primitive dialog classes, every
 * checkbox must live inside the .dl-dialog-checkbox or .dl-chip primitive, and every menu
 * or popover opened from a trigger takes its placement from .dl-anchored, no feature draws a native select
 * or a retired primary button, every tab is a .dl-tab, every text field is a field primitive, and every list says it is one. New
 * UI that bypasses primitives fails here instead of shipping UA styling.
 */

import {readdirSync, readFileSync} from 'node:fs';
import {basename, join, dirname} from 'node:path';
import {fileURLToPath} from 'node:url';
import {test} from 'node:test';
import assert from 'node:assert/strict';

const FRONTEND_DIR = join(dirname(fileURLToPath(import.meta.url)), '..');
const UI_DIR = join(FRONTEND_DIR, 'ui');

function uiSourceFiles(): string[] {
  const files: string[] = [];
  for (const name of readdirSync(UI_DIR)) {
    if (name.endsWith('.ts') && !name.endsWith('.test.ts')) files.push(join(UI_DIR, name));
  }
  return files;
}

/** The feature sources, and the page entries (`index.html`, `login.html`, the catalog), which hold markup of
 *  their own: the rules about what markup may draw read both. */
function markupFiles(): string[] {
  const pages = readdirSync(FRONTEND_DIR).filter((name) => name.endsWith('.html'));
  return [...uiSourceFiles(), ...pages.map((name) => join(FRONTEND_DIR, name))];
}

const DIALOG_CLASSES = new Set(['confirm-dialog', 'settings-dialog', 'schedules-dialog', 'workspace-dialog']);

test('every dialog carries a primitive dialog class', () => {
  for (const file of uiSourceFiles()) {
    const source = readFileSync(file, 'utf8');
    const pattern = /<dialog([^>]*)>/g;
    for (const match of source.matchAll(pattern)) {
      const attributes = match[1];
      const classes = /class="([^"]*)"/.exec(attributes)?.[1]?.split(/\s+/) ?? [];
      assert.ok(
        classes.some((name) => DIALOG_CLASSES.has(name)),
        `${file}: <dialog> must carry one of ${[...DIALOG_CLASSES].join('/')}`,
      );
    }
  }
});

test('every checkbox lives inside .dl-dialog-checkbox, .dl-chip, or wears .dl-checkbox inside a label', () => {
  for (const file of uiSourceFiles()) {
    const source = readFileSync(file, 'utf8');
    // A checkbox is legal only when it wears .dl-checkbox inside a <label>, or sits inside a
    // .dl-dialog-checkbox / .dl-chip label that opened after the last </label>.
    for (const match of source.matchAll(/<input[^>]*type="checkbox"[^>]*>/g)) {
      const tag = match[0];
      const before = source.slice(0, match.index ?? 0);
      const lastClose = before.lastIndexOf('</label>');
      const inPrimitiveLabel = Math.max(
        before.lastIndexOf('dl-dialog-checkbox'),
        before.lastIndexOf('<label class="dl-chip"'),
      ) > lastClose;
      const inlinePrimitive = /\bclass="[^"]*\bdl-checkbox\b[^"]*"/.test(tag)
        && before.lastIndexOf('<label') > lastClose;
      assert.ok(
        inPrimitiveLabel || inlinePrimitive,
        `${file}: checkbox must sit inside a .dl-dialog-checkbox or .dl-chip label, or wear .dl-checkbox inside a <label>`,
      );
    }
  }
});

test('every menu and popover opened from a trigger takes its placement from .dl-anchored', () => {
  const surfaces: string[] = [];
  for (const file of uiSourceFiles()) {
    const source = readFileSync(file, 'utf8');
    // Each surface names its class before its event bindings, whose arrow
    // functions would end this tag match early.
    for (const match of source.matchAll(/<(dl-menu|div)\b([^>]*)>/g)) {
      const [, tag, attributes] = match;
      const classes = /class="([^"]*)"/.exec(attributes!)?.[1]?.split(/\s+/) ?? [];
      const popup = tag === 'dl-menu' || classes.includes('dl-popover') || /role="listbox"/.test(attributes!);
      if (!popup) continue;
      const name = `${file.split('/').at(-1)}: <${tag} class="${classes.join(' ')}">`;
      surfaces.push(name);
      assert.ok(classes.includes('dl-anchored'), `${name} must take its placement from .dl-anchored`);
    }
  }
  assert.ok(surfaces.length > 0, 'the scan found no menu or popover to lock');
});

test('a row parted by a hairline wears the action row primitive', () => {
  const list = readFileSync(join(UI_DIR, 'chat-message-list.ts'), 'utf8');
  const rows = [...list.matchAll(/<div class="([^"]*)"/g)].map((match) => match[1]!).filter((classes) => classes.includes('runActions'));
  // The row under an answer, both while a Run lives and once it is settled.
  assert.equal(rows.length, 2, 'the answer action row must be the two rows chat-message-list draws');
  for (const classes of rows) {
    assert.match(classes, /(?:^| )dl-action-row(?: |$)/,
      'the answer action row must wear .dl-action-row rather than draw its own dividers');
  }
});

test('feature UI draws no native select: a choice is a chip row, or the anchored picker', () => {
  for (const file of markupFiles()) {
    assert.doesNotMatch(readFileSync(file, 'utf8'), /<select\b/,
      `${file}: a native <select> draws the browser's own arrow and list; use .dl-chips or dl-picker`);
  }
});

test('no feature draws a retired primary button, and .dl-btn-primary always composes with .dl-btn', () => {
  for (const file of markupFiles()) {
    const source = readFileSync(file, 'utf8');
    assert.doesNotMatch(source, /primary-btn|dl-dialog-primary/, `${file} names a retired primary button class`);
    for (const match of source.matchAll(/class="([^"]*\bdl-btn-primary\b[^"]*)"/g)) {
      assert.ok(match[1]!.split(/\s+/).includes('dl-btn'),
        `${file}: .dl-btn-primary composes with .dl-btn, and "${match[1]}" does not carry it`);
    }
  }
});

/** The composer's message field is the composer's own control: it has no border of its own and shows focus on
 *  the form that holds it (`ui/geometry.browser.test.ts` measures that), so it is no `.dl-input`. */
const OWN_FIELD = new Set(['chat-composer.ts']);
const FIELD_CLASSES = ['dl-input', 'dl-dialog-input', 'dl-popover-input'];
const NOT_A_TEXT_FIELD = /\btype="(?:radio|checkbox|hidden|file|range|color|button|submit|reset|image)"/;

test('every text field wears .dl-input, .dl-dialog-input or .dl-popover-input: one face, one ring, one invalid state', () => {
  const fields: string[] = [];
  for (const file of markupFiles()) {
    if (OWN_FIELD.has(basename(file))) continue;
    // A tag runs to the first `>` that is not an arrow function's.
    for (const match of readFileSync(file, 'utf8').matchAll(/<(input|textarea)\b(?:[^>]|(?<==)>)*>/g)) {
      const tag = match[0];
      if (match[1] === 'input' && NOT_A_TEXT_FIELD.test(tag)) continue;
      fields.push(basename(file));
      const attribute = /\sclass="([^"]*)"/.exec(tag)?.[1] ?? /\sclass=(\$\{[^}]*\})/.exec(tag)?.[1] ?? '';
      // A class bound to a plain variable (`${classes}`) is built elsewhere in the file and cannot be read here;
      // one bound to a CSS Module class (`${styles.note}`) is a feature's own look and names no primitive.
      const wears = attribute.split(/\s+/).some((name) => FIELD_CLASSES.includes(name) || /^\$\{\w+\}$/.test(name));
      assert.ok(wears, `${basename(file)}: ${tag.replace(/\s+/g, ' ').slice(0, 90)} must wear ${FIELD_CLASSES.join(', ')}`);
    }
  }
  assert.ok(fields.length > 0, 'the scan found no text field to lock');
});

test('every role="tab" is a .dl-tab, and every tablist is a .dl-tabs', () => {
  const tabs: string[] = [];
  for (const file of markupFiles()) {
    const source = readFileSync(file, 'utf8');
    for (const match of source.matchAll(/<(\w+)\b([^>]*\brole="(tab|tablist)"[^>]*)>/g)) {
      const [, tag, attributes, role] = match;
      const classes = /class="([^"]*)"/.exec(attributes!)?.[1]?.split(/\s+/) ?? [];
      const name = `${basename(file)}: <${tag} role="${role}">`;
      tabs.push(name);
      assert.ok(classes.includes(role === 'tab' ? 'dl-tab' : 'dl-tabs'),
        `${name} must wear ${role === 'tab' ? '.dl-tab' : '.dl-tabs'}, the tablist primitive`);
    }
  }
  assert.ok(tabs.length > 0, 'the scan found no tab to lock');
});

test('every list says it is a list, because WebKit drops the list semantics of a list whose markers are removed', () => {
  const lists: string[] = [];
  for (const file of markupFiles()) {
    for (const match of readFileSync(file, 'utf8').matchAll(/<(ul|ol)\b([^>]*)>/g)) {
      lists.push(file);
      assert.match(match[2]!, /\brole="list"/,
        `${basename(file)}: <${match[1]}${match[2]}> needs role="list", which a .dl-list-card ul needs too`);
    }
  }
  assert.ok(lists.length > 0, 'the scan found no list to lock');
});
