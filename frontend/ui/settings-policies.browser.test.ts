// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {expect} from '@esm-bundle/chai';
import {setLanguagePreference} from '../i18n/locale.ts';
import {newRule} from '../lib/policy-draft.ts';
import {buttonNamed, waitFor} from '../testing/dom.ts';
import {
  ceilingPolicy,
  everythingPolicy,
  feedbackPolicy,
  limitPolicy,
  PolicyServer,
  standingPolicy,
  type Wire,
  wirePolicy,
} from '../testing/policies.ts';
import {mountSettings, openSettings, settingsClosed, wire} from '../testing/settings.ts';
import type {DlSettingsDialog} from './settings.ts';
import type {DlSettingsPolicies} from './settings-policies.ts';

const originalFetch = window.fetch;

afterEach(async () => {
  window.fetch = originalFetch;
  document.body.replaceChildren();
  document.body.className = '';
  await setLanguagePreference('en');
});

/** Settings as an administrator opens it, on Runtime policies, over `server`. */
async function openPolicies(server: PolicyServer, canManage = true): Promise<{settings: DlSettingsDialog; page: DlSettingsPolicies}> {
  window.fetch = wire(server.routes()).fetch;
  const {settings} = mountSettings();
  settings.canManagePolicies = canManage;
  await openSettings(settings, 'policies');
  const page = settings.querySelector<DlSettingsPolicies>('dl-settings-policies');
  if (!page) return {settings, page: undefined as unknown as DlSettingsPolicies};
  await waitFor(() => page.querySelector('[data-policy]') !== null || page.querySelector('[data-denied], [role=alert]') !== null);
  return {settings, page};
}

const entry = (page: ParentNode, key: string): HTMLElement => page.querySelector<HTMLElement>(`[data-policy="${key}"]`) as HTMLElement;

async function open(page: DlSettingsPolicies, key: string): Promise<HTMLElement> {
  entry(page, key).querySelector<HTMLButtonElement>('[data-open]')!.click();
  await waitFor(() => entry(page, key).querySelector('form') !== null);
  return entry(page, key);
}

/** Type into a field the way a reader does: its text, then an input event. */
function enter(field: Element | null, text: string): void {
  const input = field as HTMLInputElement | HTMLTextAreaElement;
  input.value = text;
  input.dispatchEvent(new Event('input', {bubbles: true}));
}

/** The save has come back and the page shows the policy as the server now holds it. */
async function saved(page: DlSettingsPolicies, key: string): Promise<void> {
  await waitFor(() => entry(page, key).querySelector('[data-last-change]')?.textContent?.includes('Last changed by admin@example.com') === true
    && text(save(entry(page, key))) === 'Save');
}

const control = (root: ParentNode, label: string): HTMLElement => root.querySelector<HTMLElement>(`[aria-label="${label}"]`) as HTMLElement;
const save = (root: ParentNode): HTMLButtonElement => root.querySelector<HTMLButtonElement>('[data-save]') as HTMLButtonElement;
/** Save says it cannot act by `aria-disabled`, so that it keeps the keyboard where it is. */
const cannotSave = (root: ParentNode): boolean => save(root).getAttribute('aria-disabled') === 'true';
const text = (node: Element | null): string => node?.textContent?.replace(/\s+/g, ' ').trim() ?? '';

describe('who is offered the page', () => {
  it('offers the entry only to a reader who holds the right, and mounts no page and reads nothing for anyone else', async () => {
    const server = new PolicyServer([standingPolicy()]);
    const {settings} = await openPolicies(server, false);

    expect(settings.querySelector('nav [data-section="policies"]') === null).to.equal(true);
    expect(settings.querySelector('dl-settings-policies') === null).to.equal(true);
    expect(server.reads, 'nothing was asked of the server').to.deep.equal([]);
    // Asked for by name, the page is no page to open on: the dialog opens where it opens for anyone.
    expect(settings.querySelector('nav [aria-current="page"]')?.getAttribute('data-section')).to.not.equal('policies');
  });

  it('offers it to a holder, among the deployment pages, with a line for what the page holds and no count beside the name', async () => {
    const server = new PolicyServer([standingPolicy({updated_at: '2026-10-09T08:00:00Z', updated_by: 'ops', policy: {max_age_days: 7}}), feedbackPolicy()]);
    const {settings} = await openPolicies(server);

    const row = settings.querySelector('nav [data-section="policies"]') as HTMLElement;
    expect(row.getAttribute('aria-current')).to.equal('page');
    expect(row.closest('[role=group]')?.querySelector('.dl-nav-group-label, [id^="settings-group"]')?.textContent).to.equal('Deployment');
    expect(row.querySelector('.dl-nav-item-status')!.textContent!.trim(), 'no number stands beside the name').to.equal('');
    await waitFor(() => text(document.getElementById(row.getAttribute('aria-describedby')!)) !== '');
    expect(text(document.getElementById(row.getAttribute('aria-describedby')!))).to.equal('1 changed from its default');
  });

  it('does not take the dialog away from a reader who asks, from inside Settings, for a page that is not theirs', async () => {
    const server = new PolicyServer([standingPolicy()]);
    const {settings} = await openPolicies(server, false);
    settings.querySelector<HTMLElement>('nav [data-section="privacy"]')!.click();
    await settings.updateComplete;

    await settings.open(null, 'policies');

    expect(settings.querySelector('nav [aria-current="page"]')?.getAttribute('data-section')).to.equal('privacy');
  });

  it('says plainly that the page is not theirs when the server refuses the read, with no Retry to press', async () => {
    const server = new PolicyServer([standingPolicy()]);
    server.denied = 403;
    const {page} = await openPolicies(server);

    expect(text(page.querySelector('[data-denied]'))).to.contain('Only an administrator who may manage Runtime policies');
    expect(buttonNamed(page, 'Retry') === null).to.equal(true);
    expect(page.querySelector('[data-policy]') === null).to.equal(true);
  });

  it('opens fail-closed when the read fails, and Retry reads again', async () => {
    const server = new PolicyServer([standingPolicy()]);
    server.denied = 503;
    const {page} = await openPolicies(server);
    expect(text(page.querySelector('[role=alert]'))).to.equal('Could not load Runtime policies.');

    server.denied = null;
    buttonNamed(page, 'Retry')!.click();
    await waitFor(() => page.querySelector('[data-policy]') !== null);
  });
});

describe('the list', () => {
  it('shows every policy the server sends, with its title and key, a line of what it holds in its own words, and whether it is at its default', async () => {
    const server = new PolicyServer([
      standingPolicy({policy: {max_age_days: 7}, updated_at: '2026-10-09T08:00:00Z', updated_by: 'ops'}),
      limitPolicy(),
      feedbackPolicy({policy: {default: true, rules: [newRule('email', 'a', false)]}}),
      wirePolicy('brand_new', {title: 'Brand new', shape: {kind: 'object', fields: []}}),
    ]);
    const {page} = await openPolicies(server);

    expect([...page.querySelectorAll('[data-policy]')].map((item) => item.getAttribute('data-policy')))
      .to.deep.equal(['standing', 'active_answer_runs', 'answer_feedback', 'brand_new']);
    const standing = entry(page, 'standing');
    expect(text(standing.querySelector('h4'))).to.equal('Trust in a kept identity');
    expect(text(standing.querySelector('code'))).to.equal('standing');
    expect(text(standing.querySelector('[data-summary]'))).to.equal('Days an identity is trusted: 7');
    expect(text(standing.querySelector('.dl-tag'))).to.equal('Changed');
    // A value that is nothing is said as the policy says it, which the page does not know of any key.
    expect(text(entry(page, 'active_answer_runs').querySelector('[data-summary]'))).to.equal('Default: no limit · no rules');
    expect(text(entry(page, 'active_answer_runs').querySelector('.dl-tag'))).to.equal('Default');
    expect(text(entry(page, 'answer_feedback').querySelector('[data-summary]'))).to.equal('Default: on · 1 rule');
  });

  it('draws a policy it has never heard of, from its shape alone', async () => {
    const server = new PolicyServer([wirePolicy('brand_new', {
      title: 'Brand new',
      shape: {kind: 'object', fields: [{name: 'burst', title: 'Burst', description: 'How many at once.', default: 3, shape: {kind: 'integer', minimum: 1, maximum: 9}}]},
      default: {burst: 3},
      policy: {burst: 3},
    })]);
    const {page} = await openPolicies(server);

    const item = await open(page, 'brand_new');

    const burst = control(item, 'Burst') as HTMLInputElement;
    expect([burst.type, burst.min, burst.max, burst.value]).to.deep.equal(['number', '1', '9', '3']);
    expect(text(item)).to.contain('Between 1 and 9. How many at once.');
  });

  it('is told what a language is by the server: a change of language asks for the words again and keeps what the reader typed', async () => {
    const server = new PolicyServer([standingPolicy()]);
    const {page} = await openPolicies(server);
    const item = await open(page, 'standing');
    enter(control(item, 'Days an identity is trusted'), '12');
    await page.updateComplete;

    await setLanguagePreference('zh');
    await waitFor(() => server.reads.includes('list?locale=zh'));

    expect(server.reads[0]).to.equal('list?locale=en');
    expect((control(entry(page, 'standing'), 'Days an identity is trusted') as HTMLInputElement).value, 'the draft stays').to.equal('12');
    expect(page.dirty).to.equal(true);
  });
});

describe('every shape of a form', () => {
  async function everything(): Promise<{page: DlSettingsPolicies; item: HTMLElement; server: PolicyServer}> {
    const server = new PolicyServer([everythingPolicy()]);
    const {page} = await openPolicies(server);
    return {page, item: await open(page, 'everything'), server};
  }

  it('draws a switch, a number with its bounds, a text with its length, a choice, a value that may be nothing, a list and JSON text, each with what it takes', async () => {
    const {item} = await everything();

    const toggle = control(item, 'Switch');
    expect([toggle.getAttribute('role'), toggle.getAttribute('aria-checked')]).to.deep.equal(['switch', 'true']);
    const days = control(item, 'Days') as HTMLInputElement;
    expect([days.type, days.min, days.max, days.step, days.value]).to.deep.equal(['number', '1', '10', '1', '3']);
    const ratio = control(item, 'Ratio') as HTMLInputElement;
    expect([ratio.step, ratio.max, ratio.hasAttribute('min')]).to.deep.equal(['any', '0.1', false]);
    expect(text(document.getElementById(ratio.getAttribute('aria-describedby')!))).to.equal('Above 0, at most 0.1. A ratio.');
    const name = control(item, 'Name') as HTMLInputElement;
    expect([name.type, name.maxLength, name.value]).to.deep.equal(['text', 8, 'abc']);
    expect(text(document.getElementById(name.getAttribute('aria-describedby')!))).to.equal('Up to 8 characters. A name.');
    const mode = control(item, 'Mode');
    expect(mode.getAttribute('role')).to.equal('radiogroup');
    expect([...mode.querySelectorAll<HTMLInputElement>('input')].map((radio) => [radio.value, radio.checked])).to.deep.equal([['open', true], ['allowlist', false]]);
    const limit = control(item, 'Limit') as HTMLInputElement;
    expect([limit.value, limit.placeholder]).to.deep.equal(['', 'no limit']);
    expect(text(document.getElementById(limit.getAttribute('aria-describedby')!))).to.equal('At least 1. Leave empty for no limit. A limit.');
    const names = item.querySelector('ul[aria-label="Names"]')!;
    expect(names.querySelectorAll('li').length).to.equal(1);
    const blob = control(item, 'Blob') as HTMLTextAreaElement;
    expect(JSON.parse(blob.value)).to.deep.equal({x: 1});
  });

  it('puts each edit into the document it sends, as the type the field is: a number as a number, an emptied optional as nothing', async () => {
    const {page, item, server} = await everything();
    control(item, 'Switch').click();
    enter(control(item, 'Days'), '7');
    enter(control(item, 'Ratio'), '0.02');
    enter(control(item, 'Name'), 'xyz');
    (control(item, 'Mode').querySelector('input[value="allowlist"]') as HTMLInputElement).click();
    enter(control(item, 'Limit'), '5');
    await page.updateComplete;
    save(item).click();
    await waitFor(() => server.writes.length === 1);

    expect(server.writes[0]?.body).to.deep.equal({
      switch: false, days: 7, ratio: 0.02, name: 'xyz', mode: 'allowlist', limit: 5, names: ['a'], blob: {x: 1},
    });

    await saved(page, 'everything');
    enter(control(entry(page, 'everything'), 'Limit'), '');
    await page.updateComplete;
    save(entry(page, 'everything')).click();
    await waitFor(() => server.writes.length === 2);
    expect((server.writes[1]!.body as Wire).limit, 'the field a person emptied is nothing, not an empty text').to.equal(null);
  });

  it('adds, moves and removes the items of a list, and stops adding at its largest size', async () => {
    const {page, item} = await everything();
    const names = () => [...item.querySelectorAll<HTMLInputElement>('ul[aria-label="Names"] input')].map((input) => input.value);
    buttonNamed(item, 'Add an item')!.click();
    await page.updateComplete;
    enter(item.querySelectorAll('ul[aria-label="Names"] input')[1] ?? null, 'b');
    buttonNamed(item, 'Add an item')!.click();
    await page.updateComplete;
    enter(item.querySelectorAll('ul[aria-label="Names"] input')[2] ?? null, 'c');
    await page.updateComplete;
    expect(names()).to.deep.equal(['a', 'b', 'c']);
    expect((buttonNamed(item, 'Add an item') as HTMLButtonElement).disabled, 'three is the most').to.equal(true);

    buttonNamed(item, 'Move item 3 up')!.click();
    await page.updateComplete;
    expect(names()).to.deep.equal(['a', 'c', 'b']);
    buttonNamed(item, 'Remove item 1')!.click();
    await page.updateComplete;
    expect(names()).to.deep.equal(['c', 'b']);
    expect((buttonNamed(item, 'Move item 1 up') as HTMLElement).hasAttribute('disabled')).to.equal(true);
  });

  it('holds JSON text back from the document until it parses, says why it does not, and will not save it', async () => {
    const {page, item, server} = await everything();
    const blob = control(item, 'Blob');
    enter(blob, '{"x":');
    await page.updateComplete;

    expect(text(item.querySelector('[role=alert].dl-field-error'))).to.match(/^Not valid JSON: /);
    expect(blob.getAttribute('aria-invalid')).to.equal('true');
    expect(cannotSave(item), 'nothing is sent while the text is no JSON').to.equal(true);
    expect(page.dirty, 'text that does not parse is the reader\'s and not the server\'s').to.equal(true);

    enter(blob, '{"x": 2}');
    await page.updateComplete;
    expect(item.querySelector('.dl-field-error') === null).to.equal(true);
    save(item).click();
    await waitFor(() => server.writes.length === 1);
    expect((server.writes[0]!.body as Wire).blob).to.deep.equal({x: 2});
  });

  it('draws a shape the page does not know as JSON text that is the whole document', async () => {
    const server = new PolicyServer([wirePolicy('odd', {title: 'Odd', shape: {kind: 'json'}, default: {a: 1}, policy: {a: 1}})]);
    const {page} = await openPolicies(server);
    const item = await open(page, 'odd');
    const document_ = control(item, 'Document') as HTMLTextAreaElement;
    expect(JSON.parse(document_.value)).to.deep.equal({a: 1});

    enter(document_, '[1]');
    await page.updateComplete;
    expect(text(item.querySelector('.dl-field-error'))).to.equal('A policy is a JSON object.');
    expect(cannotSave(item)).to.equal(true);
  });
});

describe('a targeted policy', () => {
  it('draws the default and a list of rules, each with a claim, a value and what it gives, and adds, moves and removes them', async () => {
    const server = new PolicyServer([feedbackPolicy()]);
    const {page} = await openPolicies(server);
    const item = await open(page, 'answer_feedback');
    expect(text(item.querySelector('[data-policy] p.dl-note, fieldset p.dl-note:last-of-type'))).to.be.a('string');
    expect(control(item, 'Default value').getAttribute('aria-checked')).to.equal('true');
    expect(text(item)).to.contain('No rules: everyone gets the default.');

    buttonNamed(item, 'Add a rule')!.click();
    await page.updateComplete;
    enter(control(item, 'rule 1: claim'), 'email');
    enter(control(item, 'rule 1: value'), 'a@example.com');
    buttonNamed(item, 'Add a rule')!.click();
    await page.updateComplete;
    enter(control(item, 'rule 2: claim'), 'groups');
    enter(control(item, 'rule 2: value'), 'interns');
    control(item, 'rule 2: then').click();
    await page.updateComplete;

    expect(control(item, 'rule 1: then').getAttribute('aria-checked'), 'a new rule starts from the default').to.equal('true');
    expect(control(item, 'rule 2: then').getAttribute('aria-checked')).to.equal('false');
    buttonNamed(item, 'Move rule 2 up')!.click();
    await page.updateComplete;
    expect((control(item, 'rule 1: claim') as HTMLInputElement).value).to.equal('groups');
    expect((buttonNamed(item, 'Move rule 1 up') as HTMLElement).hasAttribute('disabled')).to.equal(true);
    expect((buttonNamed(item, 'Move rule 2 down') as HTMLElement).hasAttribute('disabled')).to.equal(true);
    save(item).click();
    await waitFor(() => server.writes.length === 1);

    expect(server.writes[0]?.body).to.deep.equal({
      default: true,
      rules: [newRule('groups', 'interns', false), newRule('email', 'a@example.com', true)],
    });

    await waitFor(() => !page.dirty && buttonNamed(entry(page, 'answer_feedback'), 'Remove rule 1') !== null);
    buttonNamed(entry(page, 'answer_feedback'), 'Remove rule 1')!.click();
    await page.updateComplete;
    expect(entry(page, 'answer_feedback').querySelectorAll('ul[aria-label="Rules"] > li').length).to.equal(1);
  });

  it('limits the claim and the value to the lengths the policy takes, and the number of rules to the most it holds', async () => {
    const server = new PolicyServer([feedbackPolicy()]);
    const {page} = await openPolicies(server);
    const item = await open(page, 'answer_feedback');
    for (let count = 0; count < 3; count += 1) {
      buttonNamed(item, 'Add a rule')!.click();
      await page.updateComplete;
    }

    expect((buttonNamed(item, 'Add a rule') as HTMLButtonElement).disabled).to.equal(true);
    expect(text(item)).to.contain('At most 3 rules');
    expect([(control(item, 'rule 1: claim') as HTMLInputElement).maxLength, (control(item, 'rule 1: value') as HTMLInputElement).maxLength]).to.deep.equal([64, 256]);
  });

  it('takes a number or nothing for a value that may be nothing, says nothing in the policy\'s own word, and sends nothing as null', async () => {
    const server = new PolicyServer([limitPolicy()]);
    const {page} = await openPolicies(server);
    const item = await open(page, 'active_answer_runs');
    const value = control(item, 'Default value') as HTMLInputElement;

    expect([value.value, value.placeholder]).to.deep.equal(['', 'no limit']);
    expect(text(document.getElementById(value.getAttribute('aria-describedby')!))).to.equal('At least 1. Leave empty for no limit. What everyone gets, unless a rule below matches them.');
    enter(value, '4');
    await page.updateComplete;
    save(item).click();
    await waitFor(() => server.writes.length === 1);
    expect(server.writes[0]?.body).to.deep.equal({default: 4, rules: []});
    await saved(page, 'active_answer_runs');
    expect(text(entry(page, 'active_answer_runs').querySelector('[data-summary]'))).to.equal('Default: 4 · no rules');

    enter(control(entry(page, 'active_answer_runs'), 'Default value'), '');
    await page.updateComplete;
    save(entry(page, 'active_answer_runs')).click();
    await waitFor(() => server.writes.length === 2);
    expect(server.writes[1]?.body).to.deep.equal({default: null, rules: []});
    await waitFor(() => text(entry(page, 'active_answer_runs').querySelector('[data-summary]')) === 'Default: no limit · no rules');
  });

  it('draws a choice as the values it holds, and writes the one chosen', async () => {
    const server = new PolicyServer([ceilingPolicy()]);
    const {page} = await openPolicies(server);
    const item = await open(page, 'agent_effort_ceiling');

    const choice = control(item, 'Default value');
    expect([...choice.querySelectorAll<HTMLInputElement>('input')].map((radio) => [radio.value, radio.checked])).to.deep.equal([['low', false], ['high', false], ['max', true]]);
    (choice.querySelector('input[value="low"]') as HTMLInputElement).click();
    await page.updateComplete;
    save(item).click();
    await waitFor(() => server.writes.length === 1);
    expect(server.writes[0]?.body).to.deep.equal({default: 'low', rules: []});
  });
});

describe('saving', () => {
  it('saves on the version it read, and then shows the policy as the server now holds it, with no change left to save', async () => {
    const server = new PolicyServer([standingPolicy({version: 'v0'})]);
    const {page, settings} = await openPolicies(server);
    const item = await open(page, 'standing');
    expect(cannotSave(item), 'nothing to save yet').to.equal(true);

    enter(control(item, 'Days an identity is trusted'), '7');
    await page.updateComplete;
    expect(text(entry(page, 'standing').querySelector('.dl-tag[data-tone="action"]'))).to.equal('Unsaved');
    save(item).click();
    await waitFor(() => server.writes.length === 1);

    expect(server.writes[0]).to.deep.equal({key: 'standing', body: {max_age_days: 7}, ifMatch: 'v0', search: '?locale=en'});
    await waitFor(() => text(entry(page, 'standing').querySelector('[data-last-change]')).startsWith('Last changed by admin@example.com'));
    expect(cannotSave(entry(page, 'standing'))).to.equal(true);
    expect(text(entry(page, 'standing').querySelector('[data-summary]'))).to.equal('Days an identity is trusted: 7');
    expect(entry(page, 'standing').querySelector('.dl-tag[data-tone="action"]') === null, 'no longer unsaved').to.equal(true);
    expect(page.dirty).to.equal(false);
    // What the page tells the navigation: one policy now differs from its default.
    const row = settings.querySelector('nav [data-section="policies"]') as HTMLElement;
    expect(text(document.getElementById(row.getAttribute('aria-describedby')!))).to.equal('1 changed from its default');
  });

  it('shows the server\'s own words next to the item when it refuses the document, and keeps the draft and the version', async () => {
    const server = new PolicyServer([standingPolicy({version: 'v0'})]);
    server.refuse.set('standing', 'max_age_days: Input should be greater than or equal to 1');
    const {page} = await openPolicies(server);
    const item = await open(page, 'standing');
    enter(control(item, 'Days an identity is trusted'), '0');
    await page.updateComplete;
    save(item).click();
    await waitFor(() => entry(page, 'standing').querySelector('[data-refusal]') !== null);

    const refusal = entry(page, 'standing').querySelector('[data-refusal]')!;
    expect(refusal.textContent).to.equal('max_age_days: Input should be greater than or equal to 1');
    expect(refusal.getAttribute('role')).to.equal('alert');
    expect((control(entry(page, 'standing'), 'Days an identity is trusted') as HTMLInputElement).value, 'the draft is the reader\'s').to.equal('0');
    expect(cannotSave(entry(page, 'standing')), 'it can be mended and saved again').to.equal(false);

    // An edit takes the refusal away: it was about the document that is no longer there.
    enter(control(entry(page, 'standing'), 'Days an identity is trusted'), '5');
    await page.updateComplete;
    expect(entry(page, 'standing').querySelector('[data-refusal]') === null).to.equal(true);
  });

  it('sends a number field that was emptied as text the server refuses, never as a number it made up', async () => {
    const server = new PolicyServer([standingPolicy()]);
    const {page} = await openPolicies(server);
    const item = await open(page, 'standing');

    enter(control(item, 'Days an identity is trusted'), '');
    await page.updateComplete;
    save(item).click();
    await waitFor(() => server.writes.length === 1);

    expect(server.writes[0]?.body).to.deep.equal({max_age_days: ''});
  });

  it('cannot be pressed twice while it is under way', async () => {
    const server = new PolicyServer([standingPolicy()]);
    const routes = server.routes();
    let release!: () => void;
    const held = new Promise<void>((resolve) => { release = resolve; });
    window.fetch = wire({
      ...routes,
      'PUT /web/api/runtime-policies/standing': async (request) => {
        await held;
        return await routes['PUT /web/api/runtime-policies/standing']!(request);
      },
    }).fetch;
    const {settings} = mountSettings();
    settings.canManagePolicies = true;
    await openSettings(settings, 'policies');
    const page = settings.querySelector<DlSettingsPolicies>('dl-settings-policies')!;
    await waitFor(() => page.querySelector('[data-policy]') !== null);
    const item = await open(page, 'standing');
    enter(control(item, 'Days an identity is trusted'), '7');
    await page.updateComplete;

    save(item).click();
    await waitFor(() => cannotSave(entry(page, 'standing')));
    expect(text(save(entry(page, 'standing'))), 'it says what it is doing').to.equal('Saving…');
    expect((control(entry(page, 'standing'), 'Days an identity is trusted') as HTMLInputElement).disabled).to.equal(true);
    release();

    await waitFor(() => text(save(entry(page, 'standing'))) === 'Save');
    expect(server.writes).to.have.length(1);
  });

  it('keeps a change made while another is pending out of the page it is not made on', async () => {
    const server = new PolicyServer([standingPolicy(), feedbackPolicy()]);
    const {page} = await openPolicies(server);
    const first = await open(page, 'standing');
    const second = await open(page, 'answer_feedback');
    enter(control(first, 'Days an identity is trusted'), '9');
    await page.updateComplete;

    expect(text(entry(page, 'standing').querySelector('.dl-tag[data-tone="action"]'))).to.equal('Unsaved');
    expect(second.querySelector('.dl-tag[data-tone="action"]') === null, 'the other policy has nothing unsaved').to.equal(true);
  });
});

describe('two administrators', () => {
  async function editedWhileSomeoneWrites() {
    const server = new PolicyServer([standingPolicy({version: 'v0'})]);
    const {page, settings} = await openPolicies(server);
    const item = await open(page, 'standing');
    enter(control(item, 'Days an identity is trusted'), '21');
    await page.updateComplete;
    server.writeElsewhere('standing', {max_age_days: 9});
    save(item).click();
    await waitFor(() => entry(page, 'standing').querySelector('[data-conflict]') !== null);
    return {server, page, settings, item: entry(page, 'standing')};
  }

  it('is told, when the policy was written since it was read, who wrote what it holds now, and nothing is saved', async () => {
    const {server, item} = await editedWhileSomeoneWrites();

    const conflict = item.querySelector('[data-conflict]')!;
    expect(conflict.getAttribute('role')).to.equal('alert');
    expect(text(conflict)).to.contain('ops@example.com saved this policy on');
    expect(text(conflict)).to.contain('Nothing of yours was saved.');
    expect(text(conflict)).to.contain('Days an identity is trusted: 9');
    expect(server.policies.get('standing')!.policy, 'their document stands').to.deep.equal({max_age_days: 9});
    expect((control(item, 'Days an identity is trusted') as HTMLInputElement).value, 'the draft stays').to.equal('21');
  });

  it('can take theirs, which gives up the draft and shows what they saved', async () => {
    const {page, item} = await editedWhileSomeoneWrites();

    item.querySelector<HTMLButtonElement>('[data-take-theirs]')!.click();
    await waitFor(() => entry(page, 'standing').querySelector('[data-conflict]') === null);

    expect((control(entry(page, 'standing'), 'Days an identity is trusted') as HTMLInputElement).value).to.equal('9');
    expect(page.dirty).to.equal(false);
    expect(text(entry(page, 'standing').querySelector('[data-last-change]'))).to.contain('ops@example.com');
  });

  it('can save its own over theirs, on the version it now knows, and the history keeps both', async () => {
    const {server, page, item} = await editedWhileSomeoneWrites();

    item.querySelector<HTMLButtonElement>('[data-overwrite]')!.click();
    await waitFor(() => server.writes.length === 2);

    expect(server.writes[1]).to.deep.equal({key: 'standing', body: {max_age_days: 21}, ifMatch: 'v1', search: '?locale=en'});
    await waitFor(() => entry(page, 'standing').querySelector('[data-conflict]') === null && !page.dirty);
    expect(server.changes.get('standing')!.map((change) => change.changed_by)).to.deep.equal(['admin@example.com', 'ops@example.com']);
  });
});

describe('restoring the default', () => {
  it('is not offered while the policy follows its default, and asks before it deletes what is stored', async () => {
    const server = new PolicyServer([standingPolicy({version: 'v0', policy: {max_age_days: 7}, updated_at: '2026-10-09T08:00:00Z', updated_by: 'ops'})]);
    const {page, settings} = await openPolicies(server);
    const item = await open(page, 'standing');
    const restore = item.querySelector<HTMLButtonElement>('[data-restore]')!;
    const dialog = settings.querySelector<HTMLDialogElement>('#policies-restore')!;

    restore.click();
    await waitFor(() => dialog.open);
    expect(text(dialog.querySelector('h2'))).to.equal('Restore the default of “Trust in a kept identity”?');
    expect(text(dialog)).to.contain('It will follow the default the application ships with, which is now: Days an identity is trusted: 30');
    expect(text(dialog)).to.contain('Lowering it stops Schedules at once.');
    expect(text(dialog), 'what applies to every policy is said once, on the page').to.not.contain('applies at once');
    dialog.querySelector<HTMLButtonElement>('[value="cancel"]')!.click();
    await waitFor(() => !dialog.open);
    // Give a request that a cancelled question should not make the time it would take to be sent.
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(server.writes, 'a cancelled question writes nothing').to.deep.equal([]);
    expect(server.restores, 'nor restores').to.deep.equal([]);

    restore.click();
    await waitFor(() => dialog.open);
    dialog.querySelector<HTMLButtonElement>('[value="restore"]')!.click();
    await waitFor(() => server.restores.length === 1);
    // Not a write of a copy of the default: the document stored is deleted, so a default the code changes reaches it.
    expect(server.restores[0]).to.deep.equal({key: 'standing', ifMatch: 'v0', search: '?locale=en'});
    expect(server.writes).to.deep.equal([]);
    await waitFor(() => text(entry(page, 'standing').querySelector('.dl-tag')) === 'Default');
    expect(text(entry(page, 'standing').querySelector('[data-last-change]'))).to.equal('It follows the default the application ships with: nothing is stored for it.');
    // It follows the default now, so there is nothing to restore until something is typed.
    expect((entry(page, 'standing').querySelector('[data-restore]') as HTMLButtonElement).disabled).to.equal(true);
  });

  it('is offered for a stored document that holds the very default: restoring it deletes what is kept', async () => {
    const server = new PolicyServer([standingPolicy({version: 'v3', updated_at: '2026-10-09T08:00:00Z', updated_by: 'ops'})]);
    const {page, settings} = await openPolicies(server);
    const item = await open(page, 'standing');
    const restore = item.querySelector<HTMLButtonElement>('[data-restore]')!;
    expect(restore.disabled, 'a copy of the default is stored: following the code is still a change').to.equal(false);
    const dialog = settings.querySelector<HTMLDialogElement>('#policies-restore')!;

    restore.click();
    await waitFor(() => dialog.open);
    dialog.querySelector<HTMLButtonElement>('[value="restore"]')!.click();
    await waitFor(() => server.restores.length === 1);

    expect(server.restores[0]?.ifMatch).to.equal('v3');
  });

  it('says so when it will drop what the reader has typed, and does', async () => {
    const server = new PolicyServer([standingPolicy({version: 'v0', policy: {max_age_days: 7}, updated_at: '2026-10-09T08:00:00Z', updated_by: 'ops'})]);
    const {page, settings} = await openPolicies(server);
    const item = await open(page, 'standing');
    enter(control(item, 'Days an identity is trusted'), '99');
    await page.updateComplete;
    const dialog = settings.querySelector<HTMLDialogElement>('#policies-restore')!;

    item.querySelector<HTMLButtonElement>('[data-restore]')!.click();
    await waitFor(() => dialog.open);
    expect(text(dialog)).to.contain('Your unsaved changes to it are discarded.');
    dialog.querySelector<HTMLButtonElement>('[value="restore"]')!.click();
    await waitFor(() => server.restores.length === 1);

    await waitFor(() => !page.dirty);
    expect((control(entry(page, 'standing'), 'Days an identity is trusted') as HTMLInputElement).value).to.equal('30');
  });

  it('keeps the history of a restore: what it replaced and no document after it', async () => {
    const server = new PolicyServer([standingPolicy({version: 'v0', policy: {max_age_days: 7}, updated_at: '2026-10-09T08:00:00Z', updated_by: 'ops'})]);
    const {page, settings} = await openPolicies(server);
    const item = await open(page, 'standing');
    const dialog = settings.querySelector<HTMLDialogElement>('#policies-restore')!;
    item.querySelector<HTMLButtonElement>('[data-restore]')!.click();
    await waitFor(() => dialog.open);
    dialog.querySelector<HTMLButtonElement>('[value="restore"]')!.click();
    await waitFor(() => server.restores.length === 1);
    await waitFor(() => text(entry(page, 'standing').querySelector('.dl-tag')) === 'Default');

    entry(page, 'standing').querySelector<HTMLButtonElement>('[data-history-toggle]')!.click();
    await waitFor(() => entry(page, 'standing').querySelector('[data-change]') !== null);

    expect(text(entry(page, 'standing').querySelector('[data-restored]'))).to.contain('Restored the default');
  });

  it('is told, when someone saved since it was read, who did, and can restore over theirs on the version it now knows', async () => {
    const server = new PolicyServer([standingPolicy({version: 'v0', policy: {max_age_days: 7}, updated_at: '2026-10-09T08:00:00Z', updated_by: 'ops'})]);
    const {page, settings} = await openPolicies(server);
    const item = await open(page, 'standing');
    server.writeElsewhere('standing', {max_age_days: 9});
    const dialog = settings.querySelector<HTMLDialogElement>('#policies-restore')!;

    item.querySelector<HTMLButtonElement>('[data-restore]')!.click();
    await waitFor(() => dialog.open);
    dialog.querySelector<HTMLButtonElement>('[value="restore"]')!.click();
    await waitFor(() => entry(page, 'standing').querySelector('[data-conflict]') !== null);

    const overwrite = entry(page, 'standing').querySelector<HTMLButtonElement>('[data-overwrite]')!;
    expect(text(overwrite)).to.equal('Restore the default over theirs');
    expect(document.activeElement === entry(page, 'standing').querySelector('[data-conflict]'), 'what asks to be read has the keyboard').to.equal(true);
    overwrite.click();
    await waitFor(() => server.restores.length === 2);
    expect(server.restores[1]?.ifMatch, 'on the version theirs left').to.equal('v1');
    expect(server.writes, 'it restored; it did not save the draft').to.deep.equal([]);
  });

  it('discards the draft on request and leaves what the server holds', async () => {
    const server = new PolicyServer([standingPolicy()]);
    const {page} = await openPolicies(server);
    const item = await open(page, 'standing');
    enter(control(item, 'Days an identity is trusted'), '88');
    await page.updateComplete;

    item.querySelector<HTMLButtonElement>('[data-discard]')!.click();
    await page.updateComplete;

    expect((control(entry(page, 'standing'), 'Days an identity is trusted') as HTMLInputElement).value).to.equal('30');
    expect(page.dirty).to.equal(false);
    expect(server.writes).to.deep.equal([]);
  });
});

describe('what a change does', () => {
  it('says what this policy\'s change does to what is there, from the server, and says nothing where the policy has none', async () => {
    const server = new PolicyServer([standingPolicy(), wirePolicy('quiet', {title: 'Quiet', shape: {kind: 'object', fields: []}})]);
    const {page} = await openPolicies(server);

    const standing = await open(page, 'standing');
    const quiet = await open(page, 'quiet');

    expect(text(standing.querySelector('[data-consequence]'))).to.equal('Lowering it stops Schedules at once.');
    expect(quiet.querySelector('[data-consequence]') === null).to.equal(true);
    // The sentence that holds for every policy is said once, on the page, and in no item.
    expect(text(page.querySelector('.dl-callout[role=status]'))).to.contain('A saved change applies at once, to every user, with no restart.');
    expect(text(standing)).to.not.contain('applies at once');
  });
});

describe('history', () => {
  it('is read when it is opened, with who and when, and what each change did in the policy\'s own words', async () => {
    const server = new PolicyServer([limitPolicy({version: 'v0'})]);
    const {page} = await openPolicies(server);
    const item = await open(page, 'active_answer_runs');
    enter(control(item, 'Default value'), '5');
    await page.updateComplete;
    save(item).click();
    await waitFor(() => server.writes.length === 1);
    await waitFor(() => !page.dirty && cannotSave(entry(page, 'active_answer_runs')));
    const toggle = entry(page, 'active_answer_runs').querySelector<HTMLButtonElement>('[data-history-toggle]')!;
    expect(toggle.getAttribute('aria-expanded')).to.equal('false');

    toggle.click();
    await waitFor(() => entry(page, 'active_answer_runs').querySelector('[data-change]') !== null);

    expect(toggle.getAttribute('aria-expanded')).to.equal('true');
    const change = entry(page, 'active_answer_runs').querySelector('[data-change]')!;
    expect(text(change)).to.contain('by admin@example.com');
    expect(text(change)).to.contain('Default: no limit becomes 5');
  });

  it('is read again after a save while it is open, so the change just made is the first line', async () => {
    const server = new PolicyServer([standingPolicy({version: 'v0'})]);
    const {page} = await openPolicies(server);
    const item = await open(page, 'standing');
    item.querySelector<HTMLButtonElement>('[data-history-toggle]')!.click();
    await waitFor(() => text(entry(page, 'standing').querySelector('[id$="-history"]')) === 'No changes recorded yet.');

    enter(control(entry(page, 'standing'), 'Days an identity is trusted'), '4');
    await page.updateComplete;
    save(entry(page, 'standing')).click();
    await waitFor(() => entry(page, 'standing').querySelector('[data-change]') !== null);

    expect(text(entry(page, 'standing').querySelector('[data-change]'))).to.contain('Days an identity is trusted: 30 becomes 4');
  });

  it('says when it could not be read and reads again on Retry', async () => {
    const server = new PolicyServer([standingPolicy()]);
    const routes = server.routes();
    let failing = true;
    window.fetch = wire({
      ...routes,
      'GET /web/api/runtime-policies/standing/changes': (request) => failing
        ? new Response('unavailable', {status: 503})
        : routes['GET /web/api/runtime-policies/standing/changes']!(request),
    }).fetch;
    const {settings} = mountSettings();
    settings.canManagePolicies = true;
    await openSettings(settings, 'policies');
    const page = settings.querySelector<DlSettingsPolicies>('dl-settings-policies')!;
    await waitFor(() => page.querySelector('[data-policy]') !== null);
    const item = await open(page, 'standing');

    item.querySelector<HTMLButtonElement>('[data-history-toggle]')!.click();
    await waitFor(() => text(entry(page, 'standing').querySelector('[id$="-history"] [role=alert]')) === 'Could not load the history.');
    failing = false;
    buttonNamed(entry(page, 'standing'), 'Retry')!.click();

    await waitFor(() => text(entry(page, 'standing').querySelector('[id$="-history"]')) === 'No changes recorded yet.');
  });
});

describe('history, a page at a time', () => {
  /** A standing policy that has been written `count` times, the nth to n + 1 days. */
  async function written(count: number): Promise<{page: DlSettingsPolicies; server: PolicyServer}> {
    const server = new PolicyServer([standingPolicy({version: 'v0'})]);
    for (let days = 1; days <= count; days += 1) server.writeElsewhere('standing', {max_age_days: days});
    const {page} = await openPolicies(server);
    const item = await open(page, 'standing');
    item.querySelector<HTMLButtonElement>('[data-history-toggle]')!.click();
    await waitFor(() => entry(page, 'standing').querySelector('[data-change]') !== null);
    return {page, server};
  }

  const shown = (page: DlSettingsPolicies): number => entry(page, 'standing').querySelectorAll('[data-change]').length;
  const more = (page: DlSettingsPolicies): HTMLButtonElement | null => entry(page, 'standing').querySelector<HTMLButtonElement>('[data-history-more]');

  it('shows the newest ten, then ten more at each press of Load more, to the oldest change kept, and no button after it', async () => {
    const {page, server} = await written(25);

    expect(shown(page)).to.equal(10);
    expect(text(more(page))).to.equal('Load more');
    more(page)!.click();
    await waitFor(() => shown(page) === 20);
    more(page)!.click();
    await waitFor(() => shown(page) === 25);

    expect(more(page) === null, 'nothing is left to load').to.equal(true);
    expect(server.historyReads).to.deep.equal(['?limit=10', '?limit=10&before=16', '?limit=10&before=6']);
    // Newest first, every change once, from the 25th write to the first.
    const days = [...entry(page, 'standing').querySelectorAll('[data-change]')]
      .map((change) => Number(/Days an identity is trusted: \d+ becomes (\d+)/.exec(text(change))?.[1]));
    expect(days).to.deep.equal(Array.from({length: 25}, (_, index) => 25 - index));
  });

  it('has no Load more where the whole history fits the first page', async () => {
    const {page} = await written(3);

    expect(shown(page)).to.equal(3);
    expect(more(page) === null).to.equal(true);
  });

  it('cannot be pressed twice while a page is on its way', async () => {
    const {page, server} = await written(25);
    const release = server.holdHistory();

    more(page)!.click();
    await waitFor(() => more(page)?.disabled === true);
    more(page)!.click();
    more(page)!.click();

    expect(text(more(page))).to.equal('Loading…');
    expect(server.historyReads, 'one request for the page, however often it is pressed').to.deep.equal(['?limit=10', '?limit=10&before=16']);
    release();
    await waitFor(() => shown(page) === 20 && more(page)?.disabled === false);
  });

  it('reads a page that failed again from the same place, keeping what it had', async () => {
    const {page, server} = await written(15);
    server.historyRefused = 503;

    more(page)!.click();
    await waitFor(() => entry(page, 'standing').querySelector('[data-history-more-failed]') !== null);

    expect(text(entry(page, 'standing').querySelector('[data-history-more-failed]'))).to.equal('Could not load more.');
    expect(shown(page), 'what was read stays').to.equal(10);
    server.historyRefused = null;
    more(page)!.click();
    await waitFor(() => shown(page) === 15);
    expect(server.historyReads.at(-1), 'it asks for the page after the ten, as the first press did').to.equal('?limit=10&before=6');
    expect(entry(page, 'standing').querySelector('[data-history-more-failed]') === null).to.equal(true);
  });

  it('starts from the newest again after a save, so the change just made is the first line', async () => {
    const {page, server} = await written(15);
    more(page)!.click();
    await waitFor(() => shown(page) === 15);

    enter(control(entry(page, 'standing'), 'Days an identity is trusted'), '99');
    await page.updateComplete;
    save(entry(page, 'standing')).click();
    await waitFor(() => shown(page) === 10 && text(entry(page, 'standing').querySelector('[data-change]')).includes('becomes 99'));

    expect(text(more(page))).to.equal('Load more');
    expect(server.historyReads.at(-1)).to.equal('?limit=10');
  });
});

describe('history of a policy with rules, read as rules', () => {
  const rules = (...made: [string, string, boolean][]): Wire => ({default: true, rules: made.map(([claim, value, outcome]) => newRule(claim, value, outcome))});
  const A: [string, string, boolean] = ['email', 'a@x', false];
  const B: [string, string, boolean] = ['email', 'b@x', false];
  const C: [string, string, boolean] = ['groups', 'interns', false];

  /** The lines of the newest change after the policy goes from one set of rules to the other. */
  async function newestChange(from: [string, string, boolean][], to: [string, string, boolean][]): Promise<string[]> {
    const server = new PolicyServer([feedbackPolicy({version: 'v0'})]);
    server.writeElsewhere('answer_feedback', rules(...from));
    server.writeElsewhere('answer_feedback', rules(...to));
    const {page} = await openPolicies(server);
    const item = await open(page, 'answer_feedback');
    item.querySelector<HTMLButtonElement>('[data-history-toggle]')!.click();
    await waitFor(() => entry(page, 'answer_feedback').querySelector('[data-change]') !== null);
    return [...entry(page, 'answer_feedback').querySelector('[data-change]')!.querySelectorAll('ul > li')].map((line) => text(line));
  }

  it('says a rule removed from the middle is that rule removed, with the place it had, and the order after it', async () => {
    expect(await newestChange([A, B, C], [A, C])).to.deep.equal([
      'Rule 2 removed: email = b@x, which gave off',
      'Order of the rules: 1. email = a@x, 2. email = b@x, 3. groups = interns becomes 1. email = a@x, 2. groups = interns',
    ]);
  });

  it('says a rule added is that rule added, where it was put', async () => {
    // The first rule that matches decides, so the place it was put in is what the change means.
    expect(await newestChange([A, C], [A, C, B])).to.deep.equal(['Rule 3 added: email = b@x gives off']);
    expect(await newestChange([A, C], [A, B, C])).to.deep.equal([
      'Rule 2 added: email = b@x gives off',
      'Order of the rules: 1. email = a@x, 2. groups = interns becomes 1. email = a@x, 2. email = b@x, 3. groups = interns',
    ]);
    expect(await newestChange([A, C], [B, A, C])).to.deep.equal([
      'Rule 1 added: email = b@x gives off',
      'Order of the rules: 1. email = a@x, 2. groups = interns becomes 1. email = b@x, 2. email = a@x, 3. groups = interns',
    ]);
  });

  it('says what a rule for the same people gave before and gives now', async () => {
    expect(await newestChange([A, B], [A, ['email', 'b@x', true]])).to.deep.equal(['Rule 2, email = b@x: off becomes on']);
  });

  it('says a rule rewritten in its place is that rule rewritten', async () => {
    expect(await newestChange([A, B], [['email', 'a@y', false], B])).to.deep.equal(['Rule 1 rewritten: email = a@x gives off becomes email = a@y gives off']);
  });

  it('says the same rules in another order once, as the order', async () => {
    expect(await newestChange([A, B, C], [C, A, B])).to.deep.equal([
      'Order of the rules: 1. email = a@x, 2. email = b@x, 3. groups = interns becomes 1. groups = interns, 2. email = a@x, 3. email = b@x',
    ]);
  });

  it('names the rule removed when two are for the same people, and a rule rewritten that also moved', async () => {
    const on: [string, string, boolean] = ['email', 'a@x', true];
    expect(await newestChange([A, on], [on])).to.deep.equal([
      'Rule 1 removed: email = a@x, which gave off',
      'Order of the rules: 1. email = a@x, 2. email = a@x becomes 1. email = a@x',
    ]);
    expect(await newestChange([A, B], [B, ['email', 'a2@x', false]])).to.deep.equal([
      'Rule 1 removed: email = a@x, which gave off',
      'Rule 2 added: email = a2@x gives off',
      'Order of the rules: 1. email = a@x, 2. email = b@x becomes 1. email = b@x, 2. email = a2@x',
    ]);
  });

  it('says the default as it did, and the first rules ever written as rules added', async () => {
    const server = new PolicyServer([feedbackPolicy({version: 'v0'})]);
    server.writeElsewhere('answer_feedback', {...rules(A), default: false});
    const {page} = await openPolicies(server);
    const item = await open(page, 'answer_feedback');
    item.querySelector<HTMLButtonElement>('[data-history-toggle]')!.click();
    await waitFor(() => entry(page, 'answer_feedback').querySelector('[data-change]') !== null);

    expect([...entry(page, 'answer_feedback').querySelectorAll('[data-change] ul > li')].map((line) => text(line))).to.deep.equal([
      'Default: on becomes off',
      'Rule 1 added: email = a@x gives off',
    ]);
  });
});

describe('a document the policy cannot read', () => {
  it('is shown with the reason, is never read as the default, and is replaced by saving', async () => {
    const server = new PolicyServer([standingPolicy({policy: null, unreadable: 'standing: max_age_days: wrong', updated_at: '2026-10-09T08:00:00Z', updated_by: 'ops', version: 'v0'})]);
    const {page} = await openPolicies(server);

    const item = await open(page, 'standing');

    expect(text(entry(page, 'standing').querySelector('.dl-tag'))).to.equal('Unreadable');
    expect(text(entry(page, 'standing').querySelector('[data-summary]'))).to.equal('Its stored document is unreadable');
    expect(text(item.querySelector('[role=alert]'))).to.contain('standing: max_age_days: wrong');
    expect(cannotSave(item), 'a document nobody can read is replaced, whether or not the form was touched').to.equal(false);
    save(item).click();
    await waitFor(() => server.writes.length === 1);
    expect(server.writes[0]?.body).to.deep.equal({max_age_days: 30});
    await waitFor(() => text(entry(page, 'standing').querySelector('.dl-tag')) === 'Default');
  });
});

describe('leaving Settings', () => {
  it('asks before closing over changes that are not saved, in words for the policies, and closes at once when there are none', async () => {
    const server = new PolicyServer([standingPolicy()]);
    const {page, settings} = await openPolicies(server);
    const close = settings.querySelector<HTMLElement>('dl-icon-button[name="close"]')!;
    const confirm = settings.querySelector<HTMLDialogElement>('#settings-discard')!;
    const item = await open(page, 'standing');
    enter(control(item, 'Days an identity is trusted'), '8');
    await page.updateComplete;
    close.click();
    await waitFor(() => confirm.open);
    expect(text(confirm.querySelector('h2'))).to.equal('Discard unsaved policy changes?');
    expect(text(confirm.querySelector('p'))).to.equal('Your changes to Runtime policies have not been saved. Closing Settings discards them.');
    confirm.querySelector<HTMLButtonElement>('[value="cancel"]')!.click();
    await waitFor(() => !confirm.open);
    expect(settingsClosed(), 'Keep editing leaves Settings open').to.equal(false);
    close.click();
    await waitFor(() => confirm.open);
    confirm.querySelector<HTMLButtonElement>('[value="discard"]')!.click();
    await waitFor(settingsClosed);

    const reopened = await openPolicies(new PolicyServer([standingPolicy()]));
    reopened.settings.querySelector<HTMLElement>('dl-icon-button[name="close"]')!.click();
    await waitFor(settingsClosed);
  });

  /** What the browser would do as the tab reloads or closes: whether the page asked it to stop and ask the reader. */
  const asks = (): boolean => {
    const leaving = new Event('beforeunload', {cancelable: true}) as BeforeUnloadEvent;
    window.dispatchEvent(leaving);
    return leaving.defaultPrevented;
  };

  it('asks the browser before a reload or a closed tab while something is unsaved, and stops once it is saved, dropped, or Settings is closed', async () => {
    const server = new PolicyServer([standingPolicy({version: 'v0'})]);
    const {page, settings} = await openPolicies(server);
    const item = await open(page, 'standing');
    expect(asks(), 'nothing to lose').to.equal(false);

    enter(control(item, 'Days an identity is trusted'), '8');
    await page.updateComplete;
    expect(asks(), 'an edit').to.equal(true);
    save(item).click();
    await waitFor(() => !page.dirty);
    await page.updateComplete;
    expect(asks(), 'saved').to.equal(false);

    enter(control(entry(page, 'standing'), 'Days an identity is trusted'), '9');
    await page.updateComplete;
    entry(page, 'standing').querySelector<HTMLButtonElement>('[data-discard]')!.click();
    await page.updateComplete;
    expect(asks(), 'dropped').to.equal(false);

    enter(control(entry(page, 'standing'), 'Days an identity is trusted'), '10');
    await page.updateComplete;
    expect(asks()).to.equal(true);
    settings.querySelector<HTMLElement>('dl-icon-button[name="close"]')!.click();
    const confirm = settings.querySelector<HTMLDialogElement>('#settings-discard')!;
    await waitFor(() => confirm.open);
    confirm.querySelector<HTMLButtonElement>('[value="discard"]')!.click();
    await waitFor(settingsClosed);
    expect(asks(), 'Settings is gone').to.equal(false);
  });
});

describe('what language the page speaks to the server', () => {
  /** The server answers each locale in its words; `slow` holds the answer in a language for a while. */
  function localized(server: PolicyServer, slow: {en: number; zh: number}): {requests: string[]} {
    const inner = wire(server.routes()).fetch;
    const requests: string[] = [];
    window.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(String(input instanceof Request ? input.url : input), location.href);
      requests.push(`${init?.method ?? 'GET'} ${url.pathname}${url.search}`);
      if (url.pathname === '/web/api/runtime-policies' && url.searchParams.has('locale')) {
        const locale = url.searchParams.get('locale') as 'en' | 'zh';
        const body = await (await inner(input as never, init as never)).json();
        for (const policy of body.policies) policy.title = locale === 'zh' ? 'ZH 标题' : 'EN title';
        await new Promise((resolve) => setTimeout(resolve, slow[locale]));
        return Response.json(body);
      }
      return inner(input as never, init as never);
    }) as typeof window.fetch;
    return {requests};
  }

  it('asks for the words once when the language changes, and a slow answer for the old language never replaces the new', async () => {
    const server = new PolicyServer([standingPolicy()]);
    const {requests} = localized(server, {en: 400, zh: 10});
    const {settings} = mountSettings();
    settings.canManagePolicies = true;
    await openSettings(settings, 'policies');
    const page = settings.querySelector<DlSettingsPolicies>('dl-settings-policies')!;
    await waitFor(() => page.querySelector('[data-policy] h4')?.textContent === 'EN title');
    requests.length = 0;

    await setLanguagePreference('zh');
    await waitFor(() => page.querySelector('[data-policy] h4')?.textContent === 'ZH 标题');
    await new Promise((resolve) => setTimeout(resolve, 600));

    // One look at the list for the new language (not one for each step of the change), and the words are the new ones.
    expect(requests.filter((request) => request.startsWith('GET /web/api/runtime-policies?'))).to.deep.equal(['GET /web/api/runtime-policies?locale=zh']);
    expect(page.querySelector('[data-policy] h4')?.textContent).to.equal('ZH 标题');
  });

  it('goes back to the first language in the order asked: the answer of the request made last stands, however late the first arrives', async () => {
    const server = new PolicyServer([standingPolicy()]);
    localized(server, {en: 300, zh: 10});
    const {settings} = mountSettings();
    settings.canManagePolicies = true;
    await openSettings(settings, 'policies');
    const page = settings.querySelector<DlSettingsPolicies>('dl-settings-policies')!;
    await waitFor(() => page.querySelector('[data-policy] h4')?.textContent === 'EN title');

    await setLanguagePreference('zh');
    await setLanguagePreference('en'); // asked again for English while the first request for Chinese is under way
    await new Promise((resolve) => setTimeout(resolve, 700));

    expect(page.querySelector('[data-policy] h4')?.textContent).to.equal('EN title');
  });

  it('saves and re-reads what it is told changed in the language it is shown in', async () => {
    const server = new PolicyServer([standingPolicy({version: 'v0'})]);
    const {requests} = localized(server, {en: 0, zh: 0});
    const {settings} = mountSettings();
    settings.canManagePolicies = true;
    await openSettings(settings, 'policies');
    const page = settings.querySelector<DlSettingsPolicies>('dl-settings-policies')!;
    await waitFor(() => page.querySelector('[data-policy]') !== null);
    await setLanguagePreference('zh');
    await waitFor(() => page.querySelector('[data-policy] h4')?.textContent === 'ZH 标题');
    const item = await open(page, 'standing');
    enter(control(item, '身份的信任天数') ?? control(item, 'Days an identity is trusted'), '7');
    await page.updateComplete;

    save(item).click();
    await waitFor(() => server.writes.length === 1);
    expect(server.writes[0]?.search, 'the write answers in the language shown').to.equal('?locale=zh');
    await waitFor(() => !page.dirty && cannotSave(entry(page, 'standing')) && save(entry(page, 'standing')).getAttribute('aria-busy') === null);
    server.writeElsewhere('standing', {max_age_days: 3});
    enter(control(entry(page, 'standing'), '身份的信任天数') ?? control(entry(page, 'standing'), 'Days an identity is trusted'), '21');
    await page.updateComplete;
    save(entry(page, 'standing')).click();
    await waitFor(() => entry(page, 'standing').querySelector('[data-conflict]') !== null);

    // The conflict reads what the policy holds now, in the language shown too.
    expect(requests.filter((request) => request === 'GET /web/api/runtime-policies/standing?locale=zh')).to.have.length(1);
  });
});

describe('what language a restore speaks', () => {
  it('asks to restore the default in the language the page is shown in', async () => {
    const server = new PolicyServer([standingPolicy({version: 'v0', policy: {max_age_days: 7}, updated_at: '2026-10-09T08:00:00Z', updated_by: 'ops'})]);
    const {page, settings} = await openPolicies(server);
    const item = await open(page, 'standing');
    await setLanguagePreference('zh');
    await waitFor(() => text(item.querySelector('[data-restore]')) === '恢复默认值');
    const dialog = settings.querySelector<HTMLDialogElement>('#policies-restore')!;

    (item.querySelector('[data-restore]') as HTMLButtonElement).click();
    await waitFor(() => dialog.open);
    (dialog.querySelector('[value="restore"]') as HTMLButtonElement).click();
    await waitFor(() => server.restores.length === 1);

    expect(server.restores[0]?.search).to.equal('?locale=zh');
  });
});

describe('where the keyboard is', () => {
  const inner = (button: Element | null): HTMLButtonElement => (button as HTMLElement).shadowRoot!.querySelector('button') as HTMLButtonElement;
  const named = (item: HTMLElement, label: string): HTMLElement => item.querySelector<HTMLElement>(`dl-icon-button[aria-label="${label}"]`) as HTMLElement;
  const ruleClaims = (item: HTMLElement): string[] => [...item.querySelectorAll<HTMLInputElement>('ul[aria-label=Rules] > li input[type=text]')]
    .filter((_, index) => index % 2 === 0).map((input) => input.value);
  const focused = (): string => (document.activeElement as HTMLElement | null)?.getAttribute('aria-label') ?? document.activeElement?.tagName.toLowerCase() ?? 'none';

  async function threeRules(): Promise<{page: DlSettingsPolicies; item: HTMLElement; server: PolicyServer}> {
    const rules = [newRule('email', 'a@x', false), newRule('groups', 'g', false), newRule('email', 'c@x', true)];
    const server = new PolicyServer([feedbackPolicy({policy: {default: true, rules}, default: {default: true, rules: []}})]);
    const {page} = await openPolicies(server);
    return {page, item: await open(page, 'answer_feedback'), server};
  }

  it('goes with a rule that is moved: it stays on the same button of the same rule, and on the other where the rule is at an end', async () => {
    const {page, item} = await threeRules();

    inner(named(item, 'Move rule 1 down')).focus();
    inner(named(item, 'Move rule 1 down')).click();
    await page.updateComplete;
    await waitFor(() => focused() === 'Move rule 2 down');
    expect(ruleClaims(item)).to.deep.equal(['groups', 'email', 'email']);

    // Pressed again where it stands, it moves the same rule on, to the end, where it can only go up.
    inner(document.activeElement as HTMLElement).click();
    await waitFor(() => focused() === 'Move rule 3 up');
    expect(ruleClaims(item)).to.deep.equal(['groups', 'email', 'email']);
    expect(item.querySelectorAll<HTMLInputElement>('ul[aria-label=Rules] > li input[type=text]')[5]?.value).to.equal('a@x');
  });

  it('goes to the rule that takes the place of one removed, or to the one before it, or to Add a rule when none is left', async () => {
    const {page, item} = await threeRules();

    inner(named(item, 'Remove rule 3')).click();
    await waitFor(() => focused() === 'Remove rule 2');
    inner(named(item, 'Remove rule 1')).click();
    await waitFor(() => focused() === 'Remove rule 1');
    inner(named(item, 'Remove rule 1')).click();
    await page.updateComplete;
    await waitFor(() => document.activeElement === buttonNamed(item, 'Add a rule'));
  });

  it('stays on Save while the save is under way, which says it is busy instead of being taken away', async () => {
    const server = new PolicyServer([standingPolicy({version: 'v0'})]);
    let release!: () => void;
    const held = new Promise<void>((resolve) => { release = resolve; });
    const inner_ = wire(server.routes()).fetch;
    window.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      if (init?.method === 'PUT') await held;
      return inner_(input as never, init as never);
    }) as typeof window.fetch;
    const {settings} = mountSettings();
    settings.canManagePolicies = true;
    await openSettings(settings, 'policies');
    const page = settings.querySelector<DlSettingsPolicies>('dl-settings-policies')!;
    await waitFor(() => page.querySelector('[data-policy]') !== null);
    const item = await open(page, 'standing');
    enter(control(item, 'Days an identity is trusted'), '7');
    await page.updateComplete;

    save(item).focus();
    save(item).click();
    await waitFor(() => save(entry(page, 'standing')).getAttribute('aria-busy') === 'true');
    expect(document.activeElement === save(entry(page, 'standing')), 'the keyboard did not drop to the page').to.equal(true);
    expect(save(entry(page, 'standing')).disabled, 'it says it is busy; it is not a disabled control').to.equal(false);
    save(entry(page, 'standing')).click(); // a press while it is under way changes nothing
    release();

    await waitFor(() => save(entry(page, 'standing')).getAttribute('aria-busy') === null);
    expect(server.writes).to.have.length(1);
    expect(document.activeElement === save(entry(page, 'standing')), 'nor after it, when there is nothing left to save').to.equal(true);
  });

  it('goes to what a conflict says, which is there to be read', async () => {
    const {page, item, server} = await threeRules();
    server.writeElsewhere('answer_feedback', {default: false, rules: []});

    save(item).focus();
    enter(item.querySelector('ul[aria-label=Rules] > li input[type=text]'), 'z');
    await page.updateComplete;
    save(item).click();
    await waitFor(() => entry(page, 'answer_feedback').querySelector('[data-conflict]') !== null);

    expect(document.activeElement === entry(page, 'answer_feedback').querySelector('[data-conflict]')).to.equal(true);
  });

  it('goes to what the server refused, which points at the controls it names and says they are invalid', async () => {
    const server = new PolicyServer([standingPolicy({version: 'v0'})]);
    server.refuse.set('standing', 'max_age_days: Input should be greater than or equal to 1');
    const {page} = await openPolicies(server);
    const item = await open(page, 'standing');
    enter(control(item, 'Days an identity is trusted'), '0');
    await page.updateComplete;

    save(item).click();
    await waitFor(() => entry(page, 'standing').querySelector('[data-refusal]') !== null);

    const refusal = entry(page, 'standing').querySelector<HTMLElement>('[data-refusal]')!;
    expect(document.activeElement === refusal).to.equal(true);
    const field = control(entry(page, 'standing'), 'Days an identity is trusted');
    expect(field.getAttribute('aria-invalid')).to.equal('true');
    expect(field.getAttribute('aria-describedby')).to.contain(refusal.id);
    enter(field, '5'); // an edit takes the refusal, and the mark of it, away
    await page.updateComplete;
    expect(field.getAttribute('aria-invalid')).to.equal(null);
  });
});

describe('what the page tells of rules and numbers', () => {
  it('says where no access rules exist that every signed-in user may change the policies, in the server\'s words', async () => {
    const server = new PolicyServer([standingPolicy()]);
    server.accessNote = 'This deployment has no access rules, so every signed-in user can read and change these settings.';
    const {page} = await openPolicies(server);

    expect(text(page.querySelector('[data-access-note]'))).to.equal(server.accessNote);
    const withRules = new PolicyServer([standingPolicy()]);
    const {page: ruled} = await openPolicies(withRules);
    expect(ruled.querySelector('[data-access-note]') === null).to.equal(true);
  });

  it('says a rule with no claim or value is refused, and one an earlier rule covers never applies', async () => {
    const rules = [newRule('email', 'a@x', false), newRule('email', 'a@x', true), newRule('', '', true)];
    const server = new PolicyServer([feedbackPolicy({policy: {default: true, rules}})]);
    const {page} = await openPolicies(server);
    const item = await open(page, 'answer_feedback');

    const hints = [...item.querySelectorAll<HTMLElement>('[data-rule-hint]')].map((hint) => [hint.dataset.ruleHint, text(hint)]);

    expect(hints).to.deep.equal([
      ['shadowed', 'An earlier rule is for the same people, and the first rule that matches decides, so this one never applies.'],
      ['blank', 'Name a claim and a value: a rule with either one empty is refused when you save.'],
    ]);
    const second = item.querySelectorAll<HTMLInputElement>('ul[aria-label=Rules] > li')[1]!.querySelector('input')!;
    expect(second.getAttribute('aria-describedby')).to.equal(item.querySelectorAll('[data-rule-hint]')[0]!.id);
    enter(item.querySelectorAll<HTMLInputElement>('ul[aria-label=Rules] > li')[1]!.querySelectorAll('input')[1] ?? null, 'a2@x');
    await page.updateComplete;
    expect(item.querySelectorAll('[data-rule-hint="shadowed"]').length).to.equal(0);
  });

  it('keeps a whole number it cannot hold exactly as the text typed, and sends it so the server judges it as written', async () => {
    const server = new PolicyServer([standingPolicy()]);
    const {page} = await openPolicies(server);
    const item = await open(page, 'standing');

    enter(control(item, 'Days an identity is trusted'), '9007199254740993');
    await page.updateComplete;
    save(item).click();
    await waitFor(() => server.writes.length === 1);

    expect((server.writes[0]!.body as Wire).max_age_days).to.equal('9007199254740993');
  });

  it('sends nothing while JSON text does not parse, pressed or submitted', async () => {
    const server = new PolicyServer([everythingPolicy()]);
    const {page} = await openPolicies(server);
    const item = await open(page, 'everything');
    enter(control(item, 'Blob'), '{"x":');
    await page.updateComplete;

    save(item).click();
    item.querySelector('form')!.requestSubmit();
    await new Promise((resolve) => setTimeout(resolve, 50));

    expect(server.writes).to.deep.equal([]);
  });
});
