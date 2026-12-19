// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Structural lock on how a browser test asserts about the page.
 *
 * When a chai assertion fails it writes the value it was given into its message, and for a DOM node that is the
 * whole subtree, formatted before the message is cut short. A Lit page is a big tree: `expect(element).to.equal(null)`
 * that fails does not say so for half a minute, and the runner reports "did not finish" and the real failure with
 * it. So a test never hands `expect` a node: it compares in the test, `expect(element === null).to.equal(true)`, and
 * a failure then says which comparison and nothing of the page. The same holds for a node that is asserted to exist
 * or to equal another node.
 *
 * A list of nodes is the same: `expect(list.querySelectorAll('li')).to.have.length(3)` formats the NodeList, and every
 * node of it with its subtree, when the count is wrong. So a test reads the count (`.length`) and hands that on.
 *
 * Biome has no rule that reads a chai chain, so this is the rule: it scans every `*.browser.test.ts` for an
 * `expect(` whose subject is a node or a list of nodes, however it is held: what a DOM lookup returns, or a name the
 * test gave such a value (`const details = list.querySelector('details')`, then `expect(details)`). Whatever the
 * assertion is (null, existence, identity, truthiness, an instance, a count, a deep comparison), the subject is
 * in its message. A subject that is read for a primitive (`.textContent`, `.value`, `.getAttribute(...)`, `.length`, a
 * comparison) is no node.
 */

import assert from 'node:assert/strict';
import {readdirSync, readFileSync} from 'node:fs';
import {dirname, join, relative} from 'node:path';
import {fileURLToPath} from 'node:url';
import {test} from 'node:test';

const FRONTEND = dirname(fileURLToPath(import.meta.url));

function browserTests(directory = FRONTEND): string[] {
  const found: string[] = [];
  for (const entry of readdirSync(directory, {withFileTypes: true})) {
    if (entry.name === 'node_modules' || entry.name.startsWith('.')) continue;
    const path = join(directory, entry.name);
    if (entry.isDirectory()) found.push(...browserTests(path));
    else if (entry.name.endsWith('.browser.test.ts')) found.push(path);
  }
  return found;
}

/** The index of the `)` that closes the `(` at `open`, reading strings and template literals as text. */
function closing(source: string, open: number): number {
  let depth = 0;
  let quote: string | null = null;
  for (let index = open; index < source.length; index += 1) {
    const character = source[index]!;
    if (quote !== null) {
      if (character === '\\') index += 1;
      else if (character === quote) quote = null;
    } else if (character === '\'' || character === '"' || character === '`') {
      quote = character;
    } else if (character === '(') {
      depth += 1;
    } else if (character === ')') {
      depth -= 1;
      if (depth === 0) return index;
    }
  }
  return -1;
}

/** The first argument of a call's text: what `expect` is given. */
function firstArgument(args: string): string {
  let depth = 0;
  let quote: string | null = null;
  for (let index = 0; index < args.length; index += 1) {
    const character = args[index]!;
    if (quote !== null) {
      if (character === '\\') index += 1;
      else if (character === quote) quote = null;
    } else if (character === '\'' || character === '"' || character === '`') {
      quote = character;
    } else if ('([{'.includes(character)) {
      depth += 1;
    } else if (')]}'.includes(character)) {
      depth -= 1;
    } else if (character === ',' && depth === 0) {
      return args.slice(0, index);
    }
  }
  return args;
}

const NODE_LOOKUP = /\b(querySelector|closest|getElementById|elementFromPoint|buttonNamed|fieldNamed|radioNamed|linkNamed)\s*(<[^>()]*>)?\(/g;
const NODE_PROPERTY = /\.(activeElement|parentElement|firstElementChild|lastElementChild|nextElementSibling|previousElementSibling|offsetParent|shadowRoot|parentNode|firstChild|lastChild|nextSibling|previousSibling)\s*$/;
const LIST_PROPERTY = /\.(children|childNodes|options|elements|rows|cells|attributes|selectedOptions|labels|styleSheets|adoptedStyleSheets)\s*$/;
const LIST_LOOKUP = /\.(querySelectorAll|getElementsByClassName|getElementsByTagName|getElementsByName|assignedNodes|assignedElements)\s*(<[^>()]*>)?\([^()]*\)\s*$/;
const PRIMITIVE_READ = /(\?\.|\.)(textContent|innerHTML|outerHTML|innerText|value|checked|disabled|hidden|length|id|className|tagName|nodeName|open|returnValue|name|type|href|src|title|inert|tabIndex|scrollTop|scrollHeight|clientHeight|dataset\.\w+|style\.\w+)\s*$/;
const PRIMITIVE_CALL = /\.(getAttribute|hasAttribute|getBoundingClientRect|matches|contains|trim|toString|map|some|every|join|indexOf|includes|reduce|getComputedStyle)\((?:[^()]|\([^()]*\))*\)\s*(\?\.\w+)?$/;
/** What an array method keeps of its receiver (the same sort of thing) or takes from it (one element of it). */
const KEEPS = /\.(filter|slice|toSorted|toReversed|concat)\(/;
const TAKES = /\.(find|at|pop|shift|findLast)\(/;

type Kind = 'node' | 'list';

/** The index where the last top-level `.method(...)` call of an expression begins, or -1. */
function lastCall(text: string, pattern: RegExp): number {
  let found = -1;
  for (const match of text.matchAll(new RegExp(pattern.source, 'g'))) {
    const index = match.index ?? 0;
    if (closing(text, index + match[0].length - 1) === text.length - 1) found = index;
  }
  return found;
}

/** What a subject evaluates to, read from its text and from the names the test has given nodes so far: a DOM node, a
 *  list of them, or neither (a primitive read, a comparison, anything else). */
function kindOf(subject: string, known: ReadonlyMap<string, Kind> = new Map()): Kind | null {
  let text = subject.trim().replace(/!+$/, '').replace(/\s+as\s+[\w<>[\]| .]+$/, '').trim();
  while (text.startsWith('(') && closing(text, 0) === text.length - 1) text = text.slice(1, -1).trim();
  if (/(===|!==|==|!=|&&|\|\||\binstanceof\b)/.test(text) || PRIMITIVE_READ.test(text) || PRIMITIVE_CALL.test(text)) return null;
  if (/^[\w$]+$/.test(text)) return known.get(text) ?? null;
  if (NODE_PROPERTY.test(text)) return 'node';
  if (LIST_PROPERTY.test(text) || LIST_LOOKUP.test(text)) return 'list';
  const spread = /^\[\.\.\.([\s\S]*)\]$/.exec(text);
  if (spread !== null) return kindOf(spread[1]!, known) === 'list' ? 'list' : null;
  const copy = /^Array\.from\(([\s\S]*)\)$/.exec(text);
  if (copy !== null) return kindOf(firstArgument(copy[1]!), known) === 'list' ? 'list' : null;
  const kept = lastCall(text, KEEPS);
  if (kept > 0) return kindOf(text.slice(0, kept), known) === 'list' ? 'list' : null;
  const taken = lastCall(text, TAKES);
  if (taken > 0) return kindOf(text.slice(0, taken), known) === 'list' ? 'node' : null;
  const calls = [...text.matchAll(NODE_LOOKUP)];
  const last = calls.at(-1);
  return last !== undefined && closing(text, (last.index ?? 0) + last[0].length - 1) === text.length - 1 ? 'node' : null;
}

/** Where a name is given a value or taken as a parameter, and what that makes it: `const x = <expression>;`,
 *  `const [a, b] = <list>;`, `for (const x of <list>)`, `(x) =>`, `function (x)`. A name that is given anything else
 *  stops being a node, which is how a test that reuses a name for a number is read. */
const DECLARATION = /\b(?:const|let|var)\s+(?:(\[[^\]=]*\])|([\w$]+))\s*(?::[^=;]+?)?=(?!=)\s*|\bfor\s*\(\s*(?:const|let|var)\s+([\w$]+)\s+of\s+|(?:\(|,)\s*([\w$]+)\s*(?::[^,()=]+)?\)\s*=>|\b([\w$]+)\s*=>|\bfunction\s*[\w$]*\s*\(([^)]*)\)/g;

interface Binding {
  index: number;
  names: string[];
  /** What the names are, given what is known of the others by then. */
  kind: (known: ReadonlyMap<string, Kind>) => Kind | null;
}

/** The text from `from` to the end of the statement or the bracket that holds it. */
function through(source: string, from: number): string {
  let depth = 0;
  let quote: string | null = null;
  for (let at = from; at < source.length; at += 1) {
    const character = source[at]!;
    if (quote !== null) {
      if (character === '\\') at += 1;
      else if (character === quote) quote = null;
    } else if (character === '\'' || character === '"' || character === '`') {
      quote = character;
    } else if ('([{'.includes(character)) {
      depth += 1;
    } else if (')]}'.includes(character)) {
      depth -= 1;
      if (depth < 0) return source.slice(from, at);
    } else if (character === ';' && depth === 0) {
      return source.slice(from, at);
    }
  }
  return source.slice(from);
}

function bindings(source: string): Binding[] {
  const found: Binding[] = [];
  for (const match of source.matchAll(DECLARATION)) {
    const index = (match.index ?? 0) + match[0].length;
    if (match[1] !== undefined) {
      const initializer = through(source, index).replace(/^await\s+/, '');
      const names = match[1].slice(1, -1).split(',').map((name) => name.trim().replace(/^\.\.\./, '')).filter(Boolean);
      found.push({index, names, kind: (known) => (kindOf(initializer, known) === 'list' ? 'node' : null)});
    } else if (match[2] !== undefined) {
      const initializer = through(source, index).replace(/^await\s+/, '');
      found.push({index, names: [match[2]], kind: (known) => kindOf(initializer, known)});
    } else if (match[3] !== undefined) {
      const iterable = through(source, index);
      found.push({index, names: [match[3]], kind: (known) => (kindOf(iterable, known) === 'list' ? 'node' : null)});
    } else {
      const names = (match[4] ?? match[5] ?? match[6] ?? '').split(',').map((name) => name.trim().replace(/[:=].*$/, '').trim()).filter(Boolean);
      found.push({index, names, kind: () => null});
    }
  }
  return found;
}

/** Every `expect(` whose subject is a node or a list of nodes: `file:line`, then the subject. */
function nodesAsserted(file: string): string[] {
  return nodesAssertedIn(readFileSync(file, 'utf8')).map((hit) => `${relative(FRONTEND, file)}:${hit}`);
}

function nodesAssertedIn(source: string): string[] {
  const events: Array<{index: number; binding?: Binding; subject?: string}> = bindings(source).map((binding) => ({index: binding.index, binding}));
  for (const match of source.matchAll(/\bexpect\(/g)) {
    const open = (match.index ?? 0) + match[0].length - 1;
    const close = closing(source, open);
    if (close >= 0) events.push({index: open, subject: firstArgument(source.slice(open + 1, close))});
  }
  events.sort((a, b) => a.index - b.index);
  const known = new Map<string, Kind>();
  const found: string[] = [];
  for (const event of events) {
    if (event.binding !== undefined) {
      const kind = event.binding.kind(known);
      for (const name of event.binding.names) {
        if (kind === null) known.delete(name);
        else known.set(name, kind);
      }
    } else if (kindOf(event.subject!, known) !== null) {
      const line = source.slice(0, event.index).split('\n').length;
      found.push(`${line}  expect(${event.subject!.trim().replace(/\s+/g, ' ').slice(0, 70)})`);
    }
  }
  return found;
}

test('no browser test hands a DOM node, or a list of them, to expect()', () => {
  const found = browserTests().flatMap(nodesAsserted);
  assert.deepEqual(found, [], 'compare in the test instead: expect(node === null).to.equal(true), expect(node === other).to.equal(true), expect(nodes.length).to.equal(3)');
});

test('the scan reads what a failing assertion would format: a node or a list of nodes, however it is held, and not a primitive read from one', () => {
  const scan = (...lines: string[]): number => nodesAssertedIn(lines.join('\n')).length;

  // A lookup in the subject itself.
  assert.equal(scan("expect(page.querySelector('[data-x]')).to.equal(null);"), 1);
  assert.equal(scan("expect(page.querySelector<HTMLElement>('[data-x]')!).to.not.equal(null);"), 1);
  assert.equal(scan("expect(document.activeElement).to.equal(trigger);"), 1);
  assert.equal(scan("expect(buttonNamed(page, 'Save'), 'a button').to.exist;"), 1);
  assert.equal(scan("expect(a.closest('dialog')).not.to.exist;"), 1);
  assert.equal(scan("expect([...list.querySelectorAll('li')]).to.equal(x);"), 1);
  // A list is a subject too, whatever is said of it.
  assert.equal(scan("expect(list.querySelectorAll('li')).to.have.length(3);"), 1);
  assert.equal(scan("expect(list.children).to.have.length(2);"), 1);
  assert.equal(scan("expect(Array.from(list.querySelectorAll('li'))).to.have.length(1);"), 1);
  assert.equal(scan("expect([...list.querySelectorAll('li')].filter((li) => li.hidden)).to.have.length(0);"), 1);
  assert.equal(scan("expect([...list.querySelectorAll('li')].find((li) => li.hidden)).to.be.ok;"), 1);
  assert.equal(scan("expect(list.querySelector('a')).to.be.instanceOf(HTMLAnchorElement);"), 1);
  assert.equal(scan("expect(list.querySelector('a')).to.deep.equal(other);"), 1);
  // A name given a node, or a list, is one.
  assert.equal(scan("const details = list.querySelector('details');", "expect(details).to.not.equal(null);"), 1);
  assert.equal(scan("const details = list.querySelector<HTMLDetailsElement>('details')!;", "expect(details, 'there').to.be.ok;"), 1);
  assert.equal(scan("const items = [...list.querySelectorAll('li')];", "expect(items).to.have.length(3);"), 1);
  assert.equal(scan("const items = list.querySelectorAll('li');", "expect(items).to.have.length(3);"), 1);
  assert.equal(scan("const [first, second] = [...list.querySelectorAll('li')];", "expect(second).to.equal(null);"), 1);
  assert.equal(scan("for (const row of list.querySelectorAll('tr')) {", "  expect(row).to.exist;", "}"), 1);
  assert.equal(scan("for (const row of [...list.querySelectorAll('tr')]) {", "  expect(row).to.exist;", "}"), 1);
  assert.equal(scan("for (const row of rows) {", "  expect(row).to.exist;", "}"), 0, 'a list the scan was not told of is no list');
  assert.equal(scan("const next = items.find((item) => item.hidden);", "const items = [...list.querySelectorAll('li')];", "const hidden = items.filter((item) => item.hidden);", "expect(hidden).to.have.length(0);"), 1);
  assert.equal(scan("const mark = list.querySelector('mark')!;", "const row = mark.closest('li');", "expect(row).to.equal(null);"), 1);
  // What is read of a node is no node, and a name reused for something else stops being one.
  assert.equal(scan("expect(page.querySelector('[data-x]') === null).to.equal(true);"), 0);
  assert.equal(scan("expect(page.querySelector('[data-x]')?.textContent).to.equal(null);"), 0);
  assert.equal(scan("expect(page.querySelector('input')!.value).to.equal('');"), 0);
  assert.equal(scan("expect(page.querySelector('a')!.getAttribute('href')).to.equal(null);"), 0);
  assert.equal(scan("expect(page.querySelectorAll('li').length).to.equal(2);"), 0);
  assert.equal(scan("expect([...page.querySelectorAll('li')].map((li) => li.textContent)).to.deep.equal(['a']);"), 0);
  assert.equal(scan("expect(localStorage.getItem('k')).to.equal(null);"), 0);
  assert.equal(scan("const items = [...list.querySelectorAll('li')];", "expect(items.length).to.equal(3);"), 0);
  assert.equal(scan("const items = [...list.querySelectorAll('li')];", "expect(items.map((item) => item.id)).to.deep.equal(['a']);"), 0);
  assert.equal(scan("const details = list.querySelector('details');", "const details2 = details === null;", "expect(details2).to.equal(true);"), 0);
  assert.equal(scan("let box = list.querySelector('div');", "box = null;", "const box2 = 3;", "expect(box2).to.equal(3);"), 0);
  assert.equal(scan("const row = list.querySelector('li');", "const check = (row: number) => expect(row).to.equal(1);"), 0, 'a parameter of the same name is another thing');
  assert.equal(scan("const text = list.querySelector('p')!;", "const text2 = text.textContent;", "expect(text2).to.equal('a');"), 0);
});
