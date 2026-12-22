// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {expect} from '@esm-bundle/chai';
import {sendKeys} from '@web/test-runner-commands';
import type {DlPicker} from '../design-system/index.ts';
import {buttonNamed, waitFor} from '../testing/dom.ts';
import {
  modelsRoutes, OLDER, OPENROUTER, REVISION, VOYAGE, wireChat, wireConnection, wireDocument, wireHead, wirePublication, wireRevision,
} from '../testing/models.ts';
import {type Handler, mountSettings, nameOf, openSettings, row, rows, settingsClosed, wire} from '../testing/settings.ts';
import {toastRegionOf} from './toast.ts';

const originalFetch = window.fetch;
const NEWER = `sha256:${'c'.repeat(64)}`;
const LATEST = `sha256:${'d'.repeat(64)}`;
const OPENROUTER_PATH = `/web/api/models/connections/${OPENROUTER}`;
const PUBLISH = 'POST /web/api/models/bindings/publish';

afterEach(() => {
  window.fetch = originalFetch;
  document.body.replaceChildren();
  document.body.className = '';
});

/** State a value the way a reader does: the control takes it and reports the change. */
function enter(field: Element | null, value: string): void {
  const control = field as HTMLInputElement;
  control.value = value;
  control.dispatchEvent(new Event('change', {bubbles: true}));
}

/** A field of the page by its key, whatever kind of control it holds. */
const field = (root: ParentNode, key: string): HTMLElement => root.querySelector<HTMLElement>(`[data-field="${key}"]`)!;

/** Choose a value of a field that offers choices, as a reader does: press its chip, or its choice in the picker. */
function choose(root: ParentNode, key: string, value: string): void {
  field(root, key).querySelector<HTMLElement>(`input[type="radio"][value="${value}"], .dl-popover-item[value="${value}"]`)!.click();
}

/** What a field shows of its choice: the checked chip's words, or the picker trigger's. */
const chosen = (root: ParentNode, key: string): string => {
  const chip = field(root, key).querySelector('input:checked');
  return (chip?.closest('label') ?? field(root, key).querySelector('[data-picker-trigger]'))!.textContent!.trim();
};

/** The press of a key on the control that has focus, as the browser delivers it. */
const press = async (key: string): Promise<void> => { await sendKeys({press: key}); };

/** The published document with its default model named `model`. */
const documentAs = (model: string): Record<string, unknown> => {
  const document = wireDocument() as {chat: {default: Record<string, unknown>}};
  document.chat.default = wireChat(OPENROUTER, model);
  return document;
};
/** The head another writer published, as a read of it answers; and as a publication of it answers. */
const headAs = (model: string, revision = NEWER): Response => Response.json(wireHead(revision, documentAs(model)));
const publishedAs = (model: string, revision = NEWER): Response => Response.json(wirePublication(true, revision, documentAs(model)));
const MOVED = {detail: 'Model Bindings revision changed; current=x', error_type: 'conflict', error_kind: 'bindings_revision_conflict'};

async function openModels(routes: Record<string, Handler> = {}) {
  const served = wire({...modelsRoutes(), ...routes});
  window.fetch = served.fetch;
  const {settings} = mountSettings();
  settings.canManageModels = true;
  await openSettings(settings, 'models');
  // Settings shows its own toasts, since the shell's would sit under the scrim.
  const toast = toastRegionOf(settings)!;
  const page = settings.querySelector('dl-settings-models')!;
  await waitFor(() => page.querySelector('[role="tablist"]') !== null);
  const sent = (method: string, suffix: string) => served.requests.filter((request) => request.method === method && request.path.endsWith(suffix));
  return {settings, toast, page, sent, connections: page.querySelector('dl-settings-models-connections')!, roles: page.querySelector('dl-settings-models-roles')!};
}

async function openRoles(routes: Record<string, Handler> = {}) {
  const opened = await openModels(routes);
  opened.page.querySelector<HTMLElement>('#models-tab-roles')!.click();
  await opened.page.updateComplete;
  return {...opened, publish: opened.roles.querySelector<HTMLButtonElement>('[data-publish]')!};
}

describe('the page', () => {
  it('is offered only to a reader who holds models.manage, and opens nothing else in its place', async () => {
    window.fetch = wire(modelsRoutes()).fetch;
    const {settings} = mountSettings();
    await openSettings(settings, 'models');
    expect([row(settings, 'models'), settings.querySelector('dl-settings-models')]).to.deep.equal([null, null]);
    expect([...settings.querySelectorAll('nav [aria-current="page"]')].map(nameOf)).to.deep.equal(['Connections']);
    expect([...settings.querySelectorAll('nav [role="group"]')].map(nameOf)).to.deep.equal(['Agent', 'Data', 'General']);
  });

  it('is a section of its own whose status counts its Connections, and whose three panes are tabs', async () => {
    const {settings, page} = await openModels();
    const models = row(settings, 'models');
    expect([...settings.querySelectorAll('nav [role="group"]')].map(nameOf).at(-1)).to.equal('Deployment');
    expect(rows(settings).at(-1) === models).to.equal(true);
    await waitFor(() => models.querySelector('.dl-nav-item-status')!.textContent!.trim() === '2');
    expect(document.getElementById(models.getAttribute('aria-describedby')!)!.textContent).to.equal('2 Connections');

    expect([...page.querySelectorAll<HTMLElement>('[role="tab"]')].map((tab) => tab.textContent)).to.deep.equal(['Connections', 'Roles', 'History']);
  });

  it('moves among its tabs with the arrows, Home and End, wrapping at both ends, and shows the tab that focus lands on', async () => {
    const {page} = await openModels();
    const tabs = [...page.querySelectorAll<HTMLElement>('[role="tab"]')];
    const panels = [...page.querySelectorAll<HTMLElement>('[role="tabpanel"]')];
    /** Where focus is, which tab is selected and in the tab order, and which panel shows. */
    const state = async () => {
      await page.updateComplete;
      return {
        focused: tabs.indexOf(document.activeElement as HTMLElement),
        selected: tabs.map((tab) => tab.getAttribute('aria-selected')).indexOf('true'),
        tabbable: tabs.map((tab) => tab.tabIndex).indexOf(0),
        showing: panels.findIndex((panel) => !panel.hidden),
      };
    };
    const at = (index: number) => ({focused: index, selected: index, tabbable: index, showing: index});
    tabs[0]!.focus();
    expect(await state()).to.deep.equal(at(0));
    for (const [key, index] of [['ArrowRight', 1], ['ArrowRight', 2], ['ArrowRight', 0], ['ArrowLeft', 2], ['ArrowLeft', 1], ['End', 2], ['Home', 0], ['ArrowLeft', 2]] as const) {
      await press(key);
      expect(await state(), key).to.deep.equal(at(index));
    }
    expect(panels.map((panel) => panel.getAttribute('aria-labelledby')), 'each panel is named by its tab').to.deep.equal(tabs.map((tab) => tab.id));
    expect(tabs.map((tab) => tab.getAttribute('aria-controls')), 'each tab names its panel').to.deep.equal(panels.map((panel) => panel.id));
  });

  it('shows the pane of a tab that is pressed, as a pointer does where the engine gives a pressed button no focus', async () => {
    const {page} = await openModels();
    page.querySelector<HTMLElement>('#models-tab-history')!.click();
    await page.updateComplete;
    expect([...page.querySelectorAll<HTMLElement>('[role="tabpanel"]')].map((panel) => panel.hidden)).to.deep.equal([true, true, false]);
  });

  it('says Not configured yet before anything is published', async () => {
    const {settings} = await openModels({'GET /web/api/models/bindings': () => Response.json(wireHead(null, null))});
    await waitFor(() => document.getElementById(row(settings, 'models').getAttribute('aria-describedby')!)?.textContent === 'Not configured yet');
  });
});

describe('Connections', () => {
  it('lists each with its host, key tag, last check and the places that call it, and holds no secret', async () => {
    const {connections} = await openModels({'GET /web/api/models/connections': () => Response.json({connections: [
      wireConnection(OPENROUTER, 'OpenRouter', {last_check: {at: '2026-12-04T10:05:00Z', outcome: 'failed', latency_ms: 80, error_class: 'unauthorized'}}),
      wireConnection(VOYAGE, 'Voyage', {host: null}),
    ]})});
    await waitFor(() => connections.querySelectorAll('article').length === 2);
    const [first, second] = [...connections.querySelectorAll('article')].map((card) => card.textContent!.replace(/\s+/g, ' '));
    expect(first).to.contain('openrouter.example.test').and.to.contain('Key a1b2c3').and.to.contain('failed (the key was refused)')
      .and.to.contain('Used by Chat and Web search #1');
    expect(second).to.contain('The provider\'s own endpoint').and.to.contain('Not tested yet').and.to.contain('Used by Embedding');
    expect(connections.querySelectorAll('input[type="password"]').length).to.equal(0);
  });

  it('says where a Connection is used as the head says, which is the server\'s count and not the page\'s', async () => {
    const {connections} = await openModels({'GET /web/api/models/bindings': () => Response.json(wireHead(REVISION, wireDocument(), {[OPENROUTER]: ['chat.default']}))});
    await waitFor(() => connections.querySelectorAll('article').length === 2);
    const [first, second] = [...connections.querySelectorAll('article')].map((card) => card.textContent!.replace(/\s+/g, ' '));
    expect(first).to.contain('Used by Chat').and.not.to.contain('Web search');
    expect(second).to.contain('Not used by the published roles');
  });

  it('adds one from a name, an optional URL, and keys and headers that are write-only, tells it as a toast, then reads the list again', async () => {
    const {connections, sent, toast} = await openModels({'POST /web/api/models/connections': () => Response.json(wireConnection('c3', 'DeepSeek'), {status: 201})});
    connections.querySelector<HTMLElement>('[data-add]')!.click();
    await connections.updateComplete;
    const form = connections.querySelector<HTMLFormElement>('form[data-form="add"]')!;
    buttonNamed(form, 'Add another key')!.click();
    buttonNamed(form, 'Add a header')!.click();
    await connections.updateComplete;
    expect([...form.querySelectorAll<HTMLInputElement>('input[type="password"]')].map((input) => input.value)).to.deep.equal(['', '', '']);
    enter(form.querySelector('[name="name"]'), 'DeepSeek');
    const keys = form.querySelectorAll<HTMLInputElement>('[name="key"]');
    [keys[0]!.value, keys[1]!.value] = ['sk-one', 'sk-two'];
    form.querySelector<HTMLInputElement>('[name="header-name"]')!.value = 'X-Org';
    form.querySelector<HTMLInputElement>('[name="header-value"]')!.value = 'acme';
    form.requestSubmit();
    await waitFor(() => sent('POST', '/models/connections').length === 1);

    expect(sent('POST', '/models/connections')[0]!.body).to.deep.equal({name: 'DeepSeek', base_url: null, keys: ['sk-one', 'sk-two'], headers: {'X-Org': 'acme'}});
    await waitFor(() => connections.querySelector('form[data-form]') === null);
    expect([toast.request?.message, connections.querySelector('[data-notice]')], 'it went through, so the toast says so and nothing stays at the form').to.deep.equal(['Added DeepSeek.', null]);
    await waitFor(() => sent('GET', '/models/connections').length === 2);
    expect(document.activeElement === connections.querySelector('[data-add]'), 'focus returns to the Add button').to.equal(true);
    expect(connections.querySelectorAll('input[type="password"]').length).to.equal(0);
  });

  it('removes a key or a header row without touching what is typed in the others, and keeps password managers away', async () => {
    const {connections} = await openModels();
    connections.querySelector<HTMLElement>('[data-add]')!.click();
    await connections.updateComplete;
    const form = connections.querySelector<HTMLFormElement>('form[data-form="add"]')!;
    for (let added = 0; added < 2; added += 1) buttonNamed(form, 'Add another key')!.click();
    buttonNamed(form, 'Add a header')!.click();
    await connections.updateComplete;
    const typed = (kind: string) => [...form.querySelectorAll<HTMLInputElement>(`[name="${kind}"]`)];
    typed('key').forEach((input, index) => { input.value = `sk-${index + 1}`; });
    buttonNamed(form, 'Remove key 2')!.click();
    await connections.updateComplete;
    expect(typed('key').map((input) => input.value)).to.deep.equal(['sk-1', 'sk-3']);
    // The row that stood after the removed one is where the reader is.
    expect(document.activeElement === buttonNamed(form, 'Remove key 2'), 'focus goes to the key that took its place').to.equal(true);
    buttonNamed(form, 'Remove key 2')!.click();
    await connections.updateComplete;
    expect(buttonNamed<HTMLButtonElement>(form, 'Remove key 1')!.disabled, 'the last key stays').to.equal(true);
    expect(document.activeElement === form.querySelector('[data-add-row="key"]'), 'and with no key after it, focus goes to Add').to.equal(true);
    buttonNamed(form, 'Remove header 1')!.click();
    await connections.updateComplete;
    expect([typed('key').map((input) => input.value), typed('header-value').length]).to.deep.equal([['sk-1'], 0]);
    expect(document.activeElement === form.querySelector('[data-add-row="header"]'), 'no header is left, so focus goes to Add').to.equal(true);
    buttonNamed(form, 'Add a header')!.click();
    await connections.updateComplete;
    expect(document.activeElement === typed('header-name')[0], 'a row that is added takes the reader to what it asks for').to.equal(true);
    for (const input of [...typed('key'), ...typed('header-value')]) {
      expect([input.autocomplete, input.hasAttribute('data-1p-ignore'), input.getAttribute('data-lpignore'), input.hasAttribute('data-bwignore')])
        .to.deep.equal(['off', true, 'true', true]);
    }
    expect([typed('key')[0]!.maxLength, typed('header-value')[0]!.maxLength]).to.deep.equal([4096, 1024]);
  });

  it('rotates keys and says in its own words which calls the new key did not pass, as the server counts them', async () => {
    const failures = [
      {where: 'chat.default', error_class: 'unauthorized'}, {where: 'chat.roles.extract', error_class: 'unauthorized'}, {where: 'embedding', error_class: 'timeout'},
    ];
    const {connections, sent} = await openModels({[`POST ${OPENROUTER_PATH}/rotate`]: () => Response.json({connection: wireConnection(OPENROUTER, 'OpenRouter'), failures})});
    buttonNamed(connections, 'Rotate OpenRouter')!.click();
    await connections.updateComplete;
    connections.querySelector<HTMLInputElement>('[name="key"]')!.value = 'sk-new';
    connections.querySelector<HTMLFormElement>('form[data-form="rotate"]')!.requestSubmit();
    await waitFor(() => connections.querySelector('[data-notice]') !== null);

    expect(sent('POST', '/rotate')[0]!.body).to.deep.equal({keys: ['sk-new'], headers: {}});
    const notice = connections.querySelector('[data-notice]')!;
    expect([notice.textContent, notice.getAttribute('role'), notice.className]).to.deep.equal([
      'The new key was saved, but its check failed (Chat and Chat · Extract: the key was refused, Embedding: it timed out).', 'alert', 'dl-field-error',
    ]);
    expect(connections.querySelector('form[data-form]') === null).to.equal(true);
  });

  it('shows every key tag on a multi-key Connection and lets the administrator replace, remove, or append one key without re-entering the rest', async () => {
    const exa = wireConnection(OPENROUTER, 'Exa', {
      host: null,
      key_tag: '5f1f93',
      key_tags: ['5f1f93', 'a1b2c3', 'd4e5f6'],
    });
    const {connections, sent, toast} = await openModels({
      'GET /web/api/models/connections': () => Response.json({connections: [exa]}),
      [`POST ${OPENROUTER_PATH}/rotate`]: () => Response.json({
        connection: wireConnection(OPENROUTER, 'Exa', {
          host: null,
          key_tag: '5f1f93',
          key_tags: ['5f1f93', '999999', '888888'],
        }),
        failures: [],
      }),
    });
    await waitFor(() => connections.querySelectorAll('article').length === 1);
    const cardText = connections.querySelector('article')!.textContent!.replace(/\s+/g, ' ');
    expect(cardText).to.contain('3 keys (5f1f93, a1b2c3, d4e5f6)');

    buttonNamed(connections, 'Rotate Exa')!.click();
    await connections.updateComplete;
    const form = connections.querySelector<HTMLFormElement>('form[data-form="rotate"]')!;
    const rowsBefore = [...form.querySelectorAll<HTMLElement>('[data-row="key"]')];
    expect(rowsBefore.map((item) => item.getAttribute('data-existing-tag'))).to.deep.equal(['5f1f93', 'a1b2c3', 'd4e5f6']);

    // Replace only key 2, remove key 3, and append key 4; leave key 1 blank to keep it.
    form.querySelectorAll<HTMLInputElement>('[name="key"]')[1]!.value = 'sk-exa-second-new';
    buttonNamed(form, 'Remove key 3')!.click();
    await connections.updateComplete;
    buttonNamed(form, 'Add another key')!.click();
    await connections.updateComplete;
    const inputs = [...form.querySelectorAll<HTMLInputElement>('[name="key"]')];
    expect(inputs.length).to.equal(3);
    inputs[2]!.value = 'sk-exa-fourth-new';

    form.requestSubmit();
    await waitFor(() => sent('POST', '/rotate').length === 1);
    expect(sent('POST', '/rotate')[0]!.body).to.deep.equal({
      key_slots: [
        {keep: '5f1f93'},
        {replace: 'sk-exa-second-new'},
        {replace: 'sk-exa-fourth-new'},
      ],
      keep_headers: true,
    });
    await waitFor(() => toast.request?.message === 'Rotated the keys of Exa.');
  });

  it('tests a Connection for the use the reader names, and says how the call went', async () => {
    const {connections, sent} = await openModels({
      [`POST ${OPENROUTER_PATH}/check`]: () => Response.json(wireConnection(OPENROUTER, 'OpenRouter', {last_check: {at: '2026-12-04T10:05:00Z', outcome: 'ok', latency_ms: 120, error_class: null}})),
    });
    buttonNamed(connections, 'Test OpenRouter')!.click();
    await connections.updateComplete;
    const form = connections.querySelector<HTMLFormElement>('form[data-form="test"]')!;
    // The words a reader is shown are the names of the choices, never the values the document states.
    expect([chosen(form, 'provider'), chosen(form, 'api_family'), chosen(form, 'structured_output')]).to.deep.equal(['OpenAI', 'Default', 'Default']);
    // A wire family is OpenAI's alone, as on a role: another provider takes the field away, and the choice with it.
    choose(form, 'api_family', 'response');
    choose(form, 'provider', 'anthropic');
    await connections.updateComplete;
    expect(field(form, 'api_family')).to.equal(null);
    choose(form, 'provider', 'openai');
    await connections.updateComplete;
    expect(chosen(form, 'api_family')).to.equal('Default');
    enter(form.querySelector(`#models-test-${OPENROUTER}-model`), 'm-1');
    choose(form, 'structured_output', 'json_schema');
    form.requestSubmit();
    await waitFor(() => connections.querySelector('[data-notice]') !== null);

    expect(sent('POST', '/check')[0]!.body).to.deep.equal({use: {kind: 'chat', provider: 'openai', model: 'm-1', structured_output: 'json_schema'}});
    // A result stays where the test was run, as a quiet line.
    const result = connections.querySelector('[data-notice]')!;
    expect([result.textContent, result.className]).to.deep.equal(['The call to OpenRouter worked (120 ms).', 'dl-note']);
    form.querySelector<HTMLInputElement>('input[value="web"]')!.click();
    await connections.updateComplete;
    expect([...form.querySelectorAll('[data-field]')].map((field) => field.getAttribute('data-field'))).to.deep.equal(['kind', 'adapter']);
  });

  it('shows the refusal when the head still uses a Connection, and revokes only after a confirmation about failing Runs', async () => {
    const {connections, sent, toast} = await openModels({
      [`POST ${OPENROUTER_PATH}/retire`]: () => Response.json({detail: 'The published Model Bindings still call this Connection: publish bindings without it first', error_type: 'conflict'}, {status: 409}),
      [`POST ${OPENROUTER_PATH}/revoke`]: () => Response.json(wireConnection(OPENROUTER, 'OpenRouter', {state: 'revoked', key_tag: null})),
    });
    buttonNamed(connections, 'Retire OpenRouter')!.click();
    await waitFor(() => connections.querySelector('[data-notice]') !== null);
    // The refusal shows at the card that asked, not at the top of the pane.
    const notice = connections.querySelector(`[data-connection="${OPENROUTER}"] [data-notice]`)!;
    expect([notice.textContent!.includes('still call this Connection'), notice.getAttribute('role'), notice.className]).to.deep.equal([true, 'alert', 'dl-field-error']);

    const dialog = connections.querySelector<HTMLDialogElement>('#models-revoke')!;
    const trigger = buttonNamed<HTMLButtonElement>(connections, 'Revoke OpenRouter')!;
    trigger.click();
    await waitFor(() => dialog.open);
    expect(dialog.querySelector('h2')!.textContent).to.equal('Revoke OpenRouter?');
    expect(dialog.textContent).to.contain('Runs that use it will fail on their next call');
    dialog.querySelector<HTMLButtonElement>('[value="cancel"]')!.click();
    // The dialog reports its close in a task of its own, and focus goes back to the button after it.
    await waitFor(() => document.activeElement === trigger);
    expect(sent('POST', '/revoke')).to.have.length(0);
    trigger.click();
    await waitFor(() => dialog.open);
    dialog.querySelector<HTMLButtonElement>('[value="revoke"]')!.click();
    await waitFor(() => toast.request?.message === 'Revoked OpenRouter.');
    expect(sent('POST', '/revoke')).to.have.length(1);
    expect(connections.querySelector('[data-notice]') === null, 'the refusal that came before is gone with the next command').to.equal(true);
    // The Revoke button goes with the key, so focus waits on the card's heading.
    expect(document.activeElement === connections.querySelector(`[data-connection="${OPENROUTER}"] [data-heading]`)).to.equal(true);
  });
});

describe('Roles', () => {
  it('edits the published models, offers the catalogue\'s names but takes any, and publishes over the revision it read', async () => {
    const {roles, publish, sent} = await openRoles({[PUBLISH]: () => publishedAs('my-own-name', REVISION)});
    const model = roles.querySelector<HTMLInputElement>('#models-chat-default-model')!;
    expect(model.value).to.equal('gpt-test');
    expect([...roles.querySelectorAll('#models-chat-default-model-names option')].map((option) => option.getAttribute('value'))).to.deep.equal(['known-model']);
    expect([...roles.querySelectorAll('[data-role]')].map((role) => role.querySelector<HTMLInputElement>('input[value="inherit"]')!.checked)).to.deep.equal([true, true, true, true]);
    expect(roles.querySelector<HTMLInputElement>('#models-embedding-dim')!.value).to.equal('1024');
    expect(publish.disabled).to.equal(true);
    expect(roles.textContent).to.contain('Nothing differs from the published version.');

    enter(model, 'my-own-name');
    enter(roles.querySelector('#models-chat-default-temperature'), '0.5');
    await roles.updateComplete;
    expect(roles.querySelector('[data-changes]')!.textContent!.replace(/\s+/g, ' ')).to.contain('Chat · Model gpt-test becomes my-own-name');
    publish.click();
    await waitFor(() => sent('POST', '/publish').length === 1);
    const body = sent('POST', '/publish')[0]!.body as {expected_revision: string; document: {chat: {default: Record<string, unknown>}}};
    expect(body.expected_revision).to.equal(REVISION);
    expect(body.document.chat.default).to.include({model: 'my-own-name', temperature: 0.5, provider: 'openai'});
    await waitFor(() => roles.textContent!.includes('Nothing differs from the published version.'));
    expect(roles.querySelector<HTMLInputElement>('#models-chat-default-temperature')!.value).to.equal('1');
  });

  it('names each place a publication was refused, in the words of its step, and keeps the draft', async () => {
    const {roles, publish} = await openRoles({[PUBLISH]: () => Response.json({detail: 'refused', error_type: 'validation', results: [
      {where: 'embedding', step: 'embedding', reason: 'the corpus holds vectors of another model'},
      {where: 'chat.default', step: 'live_check', reason: 'unauthorized'},
      {where: 'rerank', step: 'something_new', reason: 'a step this page does not know'},
    ]}, {status: 422})});
    enter(roles.querySelector('#models-chat-default-model'), 'other');
    await roles.updateComplete;
    publish.click();
    await waitFor(() => roles.querySelector('[data-failure]') !== null);

    const failure = roles.querySelector('[data-failure]')!;
    expect([failure.getAttribute('role'), failure.closest('[aria-live]')], 'an alert is not inside a polite region').to.deep.equal(['alert', null]);
    expect([...failure.querySelectorAll('li')].map((item) => item.textContent!.replace(/\s+/g, ' ').trim())).to.deep.equal([
      'Embedding Embedding check: the corpus holds vectors of another model', 'Chat Live check: unauthorized', 'Rerank something_new: a step this page does not know',
    ]);
    expect([roles.querySelector<HTMLInputElement>('#models-chat-default-model')!.value, publish.disabled]).to.deep.equal(['other', false]);
  });

  /** Roles with a draft of its own over a head that another writer moves while the reader's publication is refused. */
  async function conflicted(afterwards: Handler = () => publishedAs('mine', LATEST)) {
    let head: Response | null = null;
    let attempts = 0;
    const opened = await openRoles({
      'GET /web/api/models/bindings': () => head?.clone() ?? Response.json(wireHead()),
      [PUBLISH]: (request) => {
        attempts += 1;
        if (attempts > 1) return afterwards(request);
        head = headAs('theirs');
        return Response.json(MOVED, {status: 409});
      },
    });
    enter(opened.roles.querySelector('#models-chat-default-model'), 'mine');
    await opened.roles.updateComplete;
    opened.publish.click();
    await waitFor(() => opened.roles.querySelector('[data-conflict]') !== null && opened.roles.head?.revision === NEWER);
    await opened.roles.updateComplete;
    return opened;
  }

  it('says someone else published first, keeps the draft against their version, and publishes it over theirs', async () => {
    const {roles, publish, sent} = await conflicted();
    expect([roles.querySelector<HTMLInputElement>('#models-chat-default-model')!.value, publish.disabled]).to.deep.equal(['mine', false]);
    expect(roles.querySelector('[data-changes]')!.textContent!.replace(/\s+/g, ' ')).to.contain('Chat · Model theirs becomes mine');
    publish.click();
    await waitFor(() => sent('POST', '/publish').length === 2);
    expect((sent('POST', '/publish')[1]!.body as {expected_revision: string}).expected_revision).to.equal(NEWER);
    await waitFor(() => roles.querySelector('[data-failure]') === null && roles.textContent!.includes('Nothing differs from the published version.'));
  });

  it('lets the reader drop their changes for the version that was published first', async () => {
    const {roles} = await conflicted();
    buttonNamed(roles, 'Discard my changes and load the published version')!.click();
    await roles.updateComplete;
    expect(roles.querySelector<HTMLInputElement>('#models-chat-default-model')!.value).to.equal('theirs');
    expect(document.activeElement === roles.querySelector('#models-publish-title'), 'the button that was pressed is gone, so focus waits on the Publish card').to.equal(true);
    expect(roles.querySelector('[data-failure]') === null).to.equal(true);
  });

  it('shows the reason of any other 409, and is not told a head moved; and takes publishing what is published as done', async () => {
    const {roles, publish} = await openRoles({[PUBLISH]: () => Response.json({detail: 'something else is in the way', error_type: 'conflict'}, {status: 409})});
    enter(roles.querySelector('#models-chat-default-model'), 'other');
    await roles.updateComplete;
    publish.click();
    await waitFor(() => roles.querySelector('[data-failure]') !== null);
    expect([roles.querySelector('[data-failure]')!.textContent, roles.querySelector('[data-conflict]')]).to.deep.equal(['something else is in the way', null]);

    window.fetch = wire({...modelsRoutes(), [PUBLISH]: () => Response.json(wirePublication(false))}).fetch;
    publish.click();
    await waitFor(() => roles.querySelector('[data-failure]') === null && !roles.pending);
    expect(roles.querySelector<HTMLInputElement>('#models-chat-default-model')!.value, 'the draft is the head again').to.equal('gpt-test');
  });

  it('says which required field is empty, and keeps Publish off until every one is stated', async () => {
    const {roles, publish} = await openRoles({'GET /web/api/models/bindings': () => Response.json(wireHead(null, null))});
    roles.querySelector<HTMLButtonElement>('[data-start="chat"]')!.click();
    roles.querySelector<HTMLButtonElement>('[data-start="embedding"]')!.click();
    await roles.updateComplete;
    const lacking = () => [...roles.querySelectorAll('[id$="-required"]')].map((note) => note.id);
    expect(lacking()).to.deep.equal(['models-chat-default-model-required', 'models-embedding-model-required']);
    expect(roles.querySelector('#models-chat-default-model')!.getAttribute('aria-describedby')).to.equal('models-chat-default-model-required');
    // The field says it is refused as the design system's fields do, which is also what draws its border.
    expect(roles.querySelector('#models-chat-default-model')!.getAttribute('aria-invalid')).to.equal('true');
    enter(roles.querySelector('#models-chat-default-model'), 'm1');
    enter(roles.querySelector('#models-embedding-model'), 'e1');
    enter(roles.querySelector('#models-embedding-dim'), '');
    await roles.updateComplete;
    expect([lacking(), publish.disabled]).to.deep.equal([['models-embedding-dim-required'], true]);
    enter(roles.querySelector('#models-embedding-dim'), '1024');
    await roles.updateComplete;
    expect([lacking(), publish.disabled, roles.querySelector('#models-embedding-dim')!.getAttribute('aria-invalid')]).to.deep.equal([[], false, 'false']);
  });

  it('reads an option that is cleared as falling back to its default', async () => {
    const {roles} = await openRoles();
    enter(roles.querySelector('#models-chat-default-temperature'), '');
    await roles.updateComplete;
    expect(roles.querySelector('[data-changes]')!.textContent!.replace(/\s+/g, ' ')).to.contain('Chat · Temperature 1 becomes default');
  });

  it('shows no change, and offers nothing to publish, for options the server holds with a whole number written 1.0', async () => {
    const written = (): Response => new Response(
      JSON.stringify(wireHead()).replace('"model_kwargs":{}', '"model_kwargs":{"top_p":1.0}'), {headers: {'Content-Type': 'application/json'}},
    );
    const {roles, publish, sent} = await openRoles({'GET /web/api/models/bindings': written});
    const options = roles.querySelector<HTMLTextAreaElement>('#models-chat-default-model_kwargs')!;
    // The page reads 1.0 as 1, and the server reads what it sends as the same number, so it is one revision: retyping it is no change.
    expect(JSON.parse(options.value)).to.deep.equal({top_p: 1});
    for (const text of ['{"top_p": 1}', '{"top_p": 1.0}']) {
      enter(options, text);
      await roles.updateComplete;
      expect([roles.querySelector('[data-changes]'), publish.disabled, roles.dirty]).to.deep.equal([null, true, false]);
    }
    expect(roles.textContent).to.contain('Nothing differs from the published version.');
    publish.click();
    expect(sent('POST', '/publish')).to.deep.equal([]);
  });

  it('edits the embedding\'s token limit and startup check among its other options, tells each change in words, and states a boolean', async () => {
    const {roles, publish, sent} = await openRoles({[PUBLISH]: () => publishedAs('gpt-test')});
    const options = roles.querySelector('#models-embedding-options')!;
    expect([...options.querySelectorAll('[data-field]')].map((each) => each.getAttribute('data-field')))
      .to.deep.equal(['input_modality', 'max_token_size', 'startup_probe', 'max_concurrency', 'batch_size', 'timeout']);
    const limit = roles.querySelector<HTMLInputElement>('#models-embedding-max_token_size')!;
    expect([limit.type, limit.classList.contains('dl-input'), limit.value, chosen(options, 'startup_probe')]).to.deep.equal(['number', true, '8192', 'On']);

    enter(limit, '4096');
    choose(options, 'startup_probe', 'false');
    await roles.updateComplete;
    const changes = roles.querySelector('[data-changes]')!.textContent!.replace(/\s+/g, ' ');
    expect(changes).to.contain('Embedding · Token limit 8192 becomes 4096').and.to.contain('Embedding · Startup check On becomes Off');
    publish.click();
    await waitFor(() => sent('POST', '/publish').length === 1);
    const body = sent('POST', '/publish')[0]!.body as {document: {embedding: Record<string, unknown>}};
    expect(body.document.embedding).to.include({max_token_size: 4096, startup_probe: false, dim: 1024});
  });

  it('shows the startup check as On for an embedding that states nothing, since the server probes unless told not to, and states only what is chosen', async () => {
    const {roles, publish, sent} = await openRoles({'GET /web/api/models/bindings': () => Response.json(wireHead(null, null)), [PUBLISH]: () => Response.json(wirePublication())});
    roles.querySelector<HTMLButtonElement>('[data-start="chat"]')!.click();
    roles.querySelector<HTMLButtonElement>('[data-start="embedding"]')!.click();
    await roles.updateComplete;
    const options = roles.querySelector('#models-embedding-options')!;
    expect([...options.querySelectorAll('[data-field="startup_probe"] label')].map((chip) => chip.textContent!.trim()), 'two choices, and no Default beside them').to.deep.equal(['On', 'Off']);
    expect(chosen(options, 'startup_probe')).to.equal('On');
    enter(roles.querySelector('#models-chat-default-model'), 'm1');
    enter(roles.querySelector('#models-embedding-model'), 'e1');
    await roles.updateComplete;
    publish.click();
    await waitFor(() => sent('POST', '/publish').length === 1);
    expect((sent('POST', '/publish')[0]!.body as {document: {embedding: object}}).document.embedding).to.not.have.property('startup_probe');
  });

  it('drops the hidden JSON of the scorer when the reranker is turned off, so it cannot hold back Publish', async () => {
    const {roles, publish} = await openRoles();
    roles.querySelector<HTMLInputElement>('input[name="models-rerank-enabled"][value="on"]')!.click();
    await roles.updateComplete;
    roles.querySelector<HTMLInputElement>('[data-role="scorer"] input[value="own"]')!.click();
    await roles.updateComplete;
    enter(roles.querySelector('#models-rerank-scorer-model_kwargs'), '{');
    await roles.updateComplete;
    expect(publish.disabled).to.equal(true);
    roles.querySelector<HTMLInputElement>('input[name="models-rerank-enabled"][value="off"]')!.click();
    await roles.updateComplete;
    expect([roles.querySelector('[data-role="scorer"]'), publish.disabled]).to.deep.equal([null, false]);
  });

  for (const [name, head, expected] of [['unconfigured', wireHead(null, null), null], ['unreadable', wireHead(OLDER, null), OLDER]] as const) {
    it(`starts from an empty draft when the head is ${name}, and two models make it publishable over that revision`, async () => {
      const {roles, publish, sent} = await openRoles({'GET /web/api/models/bindings': () => Response.json(head), [PUBLISH]: () => Response.json(wirePublication())});
      expect(roles.querySelector('[data-unreadable]') !== null).to.equal(name === 'unreadable');
      expect(publish.disabled).to.equal(true);
      roles.querySelector<HTMLButtonElement>('[data-start="chat"]')!.click();
      roles.querySelector<HTMLButtonElement>('[data-start="embedding"]')!.click();
      await roles.updateComplete;
      enter(roles.querySelector('#models-chat-default-model'), 'm1');
      enter(roles.querySelector('#models-embedding-model'), 'e1');
      await roles.updateComplete;
      expect(roles.querySelector('#models-chat-default-connection')!.closest<DlPicker>('dl-picker')!.value).to.equal(OPENROUTER);
      publish.click();
      await waitFor(() => sent('POST', '/publish').length === 1);

      const body = sent('POST', '/publish')[0]!.body as {expected_revision: string | null; document: Record<string, unknown>};
      expect(body.expected_revision).to.equal(expected);
      expect(body.document).to.deep.include({
        embedding: {connection: OPENROUTER, provider: 'voyage', model: 'e1', dim: 1024},
        rerank: {enabled: false, strategy: 'chat_llm_reranker'},
        web: {search: [], extract: []},
      });
    });
  }

  it('gives a role its own model, a copy of the default to start from, and takes it back', async () => {
    const {roles, publish, sent} = await openRoles({[PUBLISH]: () => Response.json(wirePublication())});
    const extract = roles.querySelector('[data-role="extract"]')!;
    extract.querySelector<HTMLInputElement>('input[value="own"]')!.click();
    await roles.updateComplete;
    expect(extract.querySelector<HTMLInputElement>('#models-chat-roles-extract-model')!.value).to.equal('gpt-test');
    enter(extract.querySelector('#models-chat-roles-extract-model'), 'cheap');
    choose(extract, 'reasoning', 'off');
    await roles.updateComplete;
    publish.click();
    await waitFor(() => sent('POST', '/publish').length === 1);
    const published = (sent('POST', '/publish')[0]!.body as {document: {chat: {roles: Record<string, Record<string, unknown>>}}}).document.chat.roles;
    expect(published.extract).to.include({model: 'cheap', reasoning: 'off', connection: OPENROUTER});
    expect(published.keyword).to.equal('inherit');
    // Taking it back takes the options typed into it too: JSON that never parsed blocks nothing afterwards.
    await waitFor(() => roles.textContent!.includes('Nothing differs from the published version.'));
    extract.querySelector<HTMLInputElement>('input[value="own"]')!.click();
    await roles.updateComplete;
    enter(extract.querySelector('#models-chat-roles-extract-model_kwargs'), '{');
    extract.querySelector<HTMLInputElement>('input[value="inherit"]')!.click();
    await roles.updateComplete;
    expect(roles.querySelector('[data-changes]') === null).to.equal(true);
    enter(roles.querySelector('#models-chat-default-model'), 'other');
    await roles.updateComplete;
    expect(publish.disabled).to.equal(false);
  });

  it('keeps JSON options that do not parse, says so, and publishes nothing until they do', async () => {
    const {roles, publish} = await openRoles();
    enter(roles.querySelector('#models-chat-default-model'), 'other');
    const options = roles.querySelector<HTMLTextAreaElement>('#models-chat-default-model_kwargs')!;
    enter(options, '{"top_p":');
    await roles.updateComplete;
    expect(roles.querySelector('#models-chat-default-model_kwargs-problem')!.textContent).to.equal('This is not a JSON object.');
    expect([options.getAttribute('aria-invalid'), options.value, publish.disabled]).to.deep.equal(['true', '{"top_p":', true]);
    enter(options, '{"top_p": 0.9}');
    await roles.updateComplete;
    expect([roles.querySelector('#models-chat-default-model_kwargs-problem'), publish.disabled]).to.deep.equal([null, false]);
    expect(roles.querySelector('[data-changes]')!.textContent).to.contain('Chat · Model options (JSON) · top_p');
  });

  it('switches the reranker between a hosted wire and a chat model that scores, and orders the Web chains', async () => {
    const {roles, publish, sent} = await openRoles({[PUBLISH]: () => Response.json(wirePublication())});
    roles.querySelector<HTMLInputElement>('input[name="models-rerank-enabled"][value="on"]')!.click();
    await roles.updateComplete;
    expect(roles.querySelector<HTMLInputElement>('[data-role="scorer"] input[value="inherit"]')!.checked).to.equal(true);
    const rerankCard = roles.querySelector('[data-card="rerank"]')!;
    choose(rerankCard, 'strategy', 'voyage_reranker');
    await roles.updateComplete;
    expect(roles.querySelector('[data-role="scorer"]') === null).to.equal(true);
    enter(roles.querySelector('#models-rerank-model'), 'rerank-test');
    choose(rerankCard, 'connection', VOYAGE);

    const search = roles.querySelector('[data-card="web-search"]')!;
    search.querySelector<HTMLElement>('[data-add-adapter="tavily"]')!.click();
    await roles.updateComplete;
    buttonNamed(search, 'Move Tavily up')!.click();
    await roles.updateComplete;
    expect([...search.querySelectorAll('[data-entry]')].map((entry) => entry.getAttribute('data-entry'))).to.deep.equal(['tavily', 'exa']);
    const extract = roles.querySelector('[data-card="web-extract"]')!;
    expect([...extract.querySelectorAll('[data-add-adapter]')].map((button) => button.textContent!.trim()), 'each is named, not stated').to.deep.equal(['Exa', 'Tavily', 'DeepSeek']);
    buttonNamed(extract, 'Remove Agent Browser')!.click();
    await roles.updateComplete;
    publish.click();
    await waitFor(() => sent('POST', '/publish').length === 1);
    const {rerank, web} = (sent('POST', '/publish')[0]!.body as {document: {rerank: Record<string, unknown>; web: {search: {adapter: string}[]; extract: unknown[]}}}).document;
    expect(rerank).to.include({enabled: true, strategy: 'voyage_reranker', model: 'rerank-test', connection: VOYAGE, scorer: null});
    expect([web.search.map((entry) => entry.adapter), web.extract]).to.deep.equal([['tavily', 'exa'], []]);
  });
});

describe('Roles, choices', () => {
  it('writes the choice a reader makes on a chip, and on a picker, into the draft, and names it by its words, never its value', async () => {
    const {roles} = await openRoles();
    const changes = () => roles.querySelector('[data-changes]')!.textContent!.replace(/\s+/g, ' ');
    // A short set is a row of chips: one radio group, named by the label over it.
    const chat = roles.querySelector('[data-card="chat"]')!;
    const provider = field(chat, 'provider');
    expect([provider.tagName, provider.querySelector('legend')!.textContent, provider.querySelectorAll('input[type="radio"]').length]).to.deep.equal(['FIELDSET', 'Provider', 3]);
    expect(chosen(chat, 'provider')).to.equal('OpenAI');
    choose(chat, 'provider', 'anthropic');
    await roles.updateComplete;
    expect(chosen(chat, 'provider')).to.equal('Anthropic');
    expect(changes()).to.contain('Chat · Provider OpenAI becomes Anthropic');

    // A long one is the picker, which the keyboard opens and the choice closes.
    const embedding = roles.querySelector('[data-card="embedding"]')!;
    const picker = field(embedding, 'provider').querySelector<DlPicker>('dl-picker')!;
    const trigger = picker.querySelector<HTMLElement>('[data-picker-trigger]')!;
    expect([field(embedding, 'provider').tagName, picker.querySelectorAll('.dl-popover-item').length, trigger.textContent!.trim()]).to.deep.equal(['DIV', 7, 'Voyage']);
    expect(trigger.getAttribute('aria-labelledby')!.split(' ').map((id) => document.getElementById(id)!.textContent!.trim()), 'the trigger is named by the label and the choice').to.deep.equal(['Provider', 'Voyage']);
    trigger.focus();
    await press('Enter');
    expect([picker.open, trigger.getAttribute('aria-expanded')]).to.deep.equal([true, 'true']);
    picker.querySelector<HTMLElement>('.dl-popover-item[value="openai_compatible"]')!.click();
    await roles.updateComplete;
    expect([picker.open, picker.value, trigger.textContent!.trim(), document.activeElement === trigger]).to.deep.equal([false, 'openai_compatible', 'OpenAI-compatible', true]);
    expect(changes()).to.contain('Embedding · Provider Voyage becomes OpenAI-compatible').and.not.to.contain('openai_compatible');
  });

  it('offers a blank as the choice that states nothing, and reads a stated null as that blank', async () => {
    const {roles, publish, sent} = await openRoles({[PUBLISH]: () => Response.json(wirePublication())});
    const model = roles.querySelector('[data-card="chat"]')!;
    // The published document states `reasoning: null`, which is the choice named Not set.
    expect([chosen(model, 'reasoning'), chosen(model, 'agentic_reasoning'), field(model, 'reasoning').querySelectorAll('.dl-popover-item').length]).to.deep.equal(['Not set', 'Not set', 8]);
    choose(model, 'reasoning', 'xhigh');
    choose(model, 'agentic_reasoning', '');
    await roles.updateComplete;
    expect([chosen(model, 'reasoning'), chosen(model, 'agentic_reasoning')]).to.deep.equal(['Extra high', 'Same as reasoning']);
    expect(roles.querySelector('[data-changes]')!.textContent!.replace(/\s+/g, ' ')).to.contain('Chat · Reasoning Not set becomes Extra high').and.to.contain('Chat · Agentic reasoning Not set becomes default');
    publish.click();
    await waitFor(() => sent('POST', '/publish').length === 1);
    const stated = (sent('POST', '/publish')[0]!.body as {document: {chat: {default: Record<string, unknown>}}}).document.chat.default;
    expect([stated.reasoning, 'agentic_reasoning' in stated]).to.deep.equal(['xhigh', false]);
  });

  it('tells a change in words: a role on the default, a reranker turned on, a Connection by its name', async () => {
    const {roles} = await openRoles();
    roles.querySelector<HTMLInputElement>('input[name="models-rerank-enabled"][value="on"]')!.click();
    roles.querySelector<HTMLInputElement>('[data-role="extract"] input[value="own"]')!.click();
    await roles.updateComplete;
    const lines = [...roles.querySelectorAll('[data-changes] li')].map((line) => line.textContent!.replace(/\s+/g, ' ').trim());
    expect(lines).to.include.members(['Rerank · Enabled Off becomes On', 'Rerank · Scoring model Not set becomes Same as default', 'Chat · Extract Same as default becomes default', 'Chat · Extract · Connection none becomes OpenRouter']);
  });

  it('gives a Connection that was retired its state in words, and a Connection that is chosen only from those that can still be', async () => {
    const retired = wireConnection(VOYAGE, 'Voyage', {host: null, state: 'retired'});
    const {roles} = await openRoles({
      'GET /web/api/models/connections': () => Response.json({connections: [wireConnection(OPENROUTER, 'OpenRouter'), retired]}),
    });
    const embedding = roles.querySelector('[data-card="embedding"]')!;
    expect([chosen(embedding, 'connection'), [...field(embedding, 'connection').querySelectorAll('.dl-popover-item')].map((item) => item.textContent!.trim())])
      .to.deep.equal(['Voyage (Retired)', ['OpenRouter', 'Voyage (Retired)']]);
    const chat = roles.querySelector('[data-card="chat"]')!;
    expect([...field(chat, 'connection').querySelectorAll('.dl-popover-item')].map((item) => item.textContent!.trim()), 'a retired Connection is not offered where it is not held').to.deep.equal(['OpenRouter']);
  });
});

describe('Roles, Web chains', () => {
  async function openChains() {
    const opened = await openRoles();
    const chain = (operation: string) => opened.roles.querySelector<HTMLElement>(`[data-card="web-${operation}"]`)!;
    const order = (operation: string) => [...chain(operation).querySelectorAll('[data-entry]')].map((entry) => entry.getAttribute('data-entry'));
    /** The control that has focus, as a row of a chain names it: `tavily move-up`. */
    const focus = () => {
      const active = document.activeElement as HTMLElement;
      const row = active.closest('[data-entry]');
      return `${row?.getAttribute('data-entry') ?? '-'} ${active.getAttribute('data-action') ?? (active.hasAttribute('data-picker-trigger') ? 'connection' : active.getAttribute('data-add-adapter') ?? '-')}`;
    };
    return {...opened, chain, order, focus};
  }

  it('names each provider as a product, and the one that holds no key as the Agent Browser', async () => {
    const {chain} = await openChains();
    expect(chain('search').querySelector('[data-entry="exa"]')!.firstElementChild!.textContent!.trim()).to.equal('Exa');
    expect(chain('extract').querySelector('[data-entry="browser"]')!.textContent).to.contain('Agent Browser').and.to.contain('The Agent Browser holds no key.');
  });

  it('takes the reader to what a new provider needs, which is its Connection', async () => {
    const {roles, chain, order, focus} = await openChains();
    chain('search').querySelector<HTMLElement>('[data-add-adapter="tavily"]')!.click();
    await roles.updateComplete;
    expect([order('search'), focus()]).to.deep.equal([['exa', 'tavily'], 'tavily connection']);
    chain('extract').querySelector<HTMLElement>('[data-add-adapter="exa"]')!.click();
    await roles.updateComplete;
    expect(focus()).to.equal('exa connection');
  });

  it('keeps focus on the control that moved a provider, and passes it to the opposite one where that control is spent', async () => {
    const {roles, chain, order, focus} = await openChains();
    const search = chain('search');
    for (const adapter of ['tavily', 'deepseek'] as const) {
      search.querySelector<HTMLElement>(`[data-add-adapter="${adapter}"]`)!.click();
      await roles.updateComplete;
    }
    expect(order('search')).to.deep.equal(['exa', 'tavily', 'deepseek']);
    const grab = (adapter: string, action: string) => { search.querySelector<HTMLElement>(`[data-entry="${adapter}"] [data-action="${action}"]`)!.focus(); };

    // From the last place to the middle: up goes on being a step it can take, so focus stays on it.
    grab('deepseek', 'move-up');
    await press('Enter');
    await roles.updateComplete;
    expect([order('search'), focus()]).to.deep.equal([['exa', 'deepseek', 'tavily'], 'deepseek move-up']);
    // To the first place: Up has nothing left to do, so focus goes to Down.
    await press('Enter');
    await roles.updateComplete;
    expect([order('search'), focus()]).to.deep.equal([['deepseek', 'exa', 'tavily'], 'deepseek move-down']);
    // To the last: Down has nothing left, so focus goes to Up.
    grab('deepseek', 'move-down');
    for (const _ of [1, 2]) {
      await press('Enter');
      await roles.updateComplete;
    }
    expect([order('search'), focus()]).to.deep.equal([['exa', 'tavily', 'deepseek'], 'deepseek move-up']);
  });

  it('takes the reader to the provider that stood after a removed one, and to Add where none does', async () => {
    const {roles, chain, order, focus} = await openChains();
    const search = chain('search');
    for (const adapter of ['tavily', 'deepseek'] as const) {
      search.querySelector<HTMLElement>(`[data-add-adapter="${adapter}"]`)!.click();
      await roles.updateComplete;
    }
    const remove = async (adapter: string) => {
      search.querySelector<HTMLElement>(`[data-entry="${adapter}"] [data-action="remove"]`)!.focus();
      await press('Enter');
      await roles.updateComplete;
    };
    await remove('exa');
    expect([order('search'), focus()]).to.deep.equal([['tavily', 'deepseek'], 'tavily remove']);
    await remove('deepseek');
    expect([order('search'), focus()], 'the last one has none after it, so the reader lands on Add').to.deep.equal([['tavily'], '- exa']);
  });
});

describe('History', () => {
  const pathOf = (revision: string): string => `/web/api/models/bindings/revisions/${encodeURIComponent(revision)}`;

  async function openHistory(routes: Record<string, Handler> = {}, expectedCount = 2) {
    const opened = await openModels({
      'GET /web/api/models/bindings/revisions': () => Response.json({revisions: [wireRevision(REVISION, 'alice', '2026-12-04T10:05:00Z'), wireRevision(OLDER, 'bob')]}),
      [`GET ${pathOf(REVISION)}`]: () => Response.json({...wireRevision(REVISION), document: wireDocument()}),
      [`GET ${pathOf(OLDER)}`]: () => Response.json({...wireRevision(OLDER, 'bob'), document: documentAs('older-model')}),
      ...routes,
    });
    opened.page.querySelector<HTMLElement>('#models-tab-history')!.click();
    const history = opened.page.querySelector('dl-settings-models-history')!;
    await waitFor(() => history.querySelectorAll('[data-revision]').length === expectedCount);
    return {...opened, history, older: history.querySelector(`[data-revision="${OLDER}"]`)!};
  }

  it('lists who published each revision and when, shows one against the head, and restores it over the head it read', async () => {
    const {history, older, sent} = await openHistory({'POST /web/api/models/bindings/restore': () => Response.json(wirePublication(true, OLDER, documentAs('older-model')))});
    const [newest, oldest] = [...history.querySelectorAll('[data-revision]')].map((item) => item.textContent!.replace(/\s+/g, ' '));
    expect(newest).to.contain('sha256:aaaaaaaa').and.to.contain('Published').and.to.contain('by alice');
    expect(oldest).to.contain('sha256:bbbbbbbb').and.to.contain('by bob');
    // The head is what is published: it has nothing to restore.
    history.querySelector<HTMLElement>(`[data-revision="${REVISION}"] [data-view]`)!.click();
    await waitFor(() => history.querySelector('[data-revision] [data-changes], [data-revision] .dl-note') !== null);
    expect(history.querySelector('[data-restore]') === null).to.equal(true);

    older.querySelector<HTMLElement>('[data-view]')!.click();
    await waitFor(() => older.querySelector('[data-changes]') !== null);
    expect(older.querySelector('[data-changes]')!.textContent!.replace(/\s+/g, ' ')).to.contain('Chat · Model gpt-test becomes older-model');
    older.querySelector<HTMLElement>('[data-restore]')!.click();
    await waitFor(() => sent('POST', '/restore').length === 1);
    expect(sent('POST', '/restore')[0]!.body).to.deep.equal({revision: OLDER, expected_revision: REVISION});
    await waitFor(() => document.activeElement === older.querySelector('[data-view]'));
  });

  it('opens a revision from a disclosure that is named by what it says, says it is open, and names what it opens', async () => {
    const {history, older} = await openHistory();
    const view = older.querySelector<HTMLButtonElement>('[data-view]')!;
    // The name begins with the visible word, so a reader who speaks the label is understood (WCAG 2.5.3).
    expect([view.textContent!.trim(), view.getAttribute('aria-label'), view.getAttribute('aria-expanded')]).to.deep.equal(['View', 'View sha256:bbbbbbbb', 'false']);
    const controlled = () => document.getElementById(view.getAttribute('aria-controls')!)!;
    expect(controlled().hidden, 'it names an element even while that is shut').to.equal(true);
    view.click();
    await waitFor(() => older.querySelector('[data-changes]') !== null);
    expect([view.getAttribute('aria-expanded'), controlled().hidden, controlled().contains(older.querySelector('[data-changes]'))]).to.deep.equal(['true', false, true]);
    view.click();
    await history.updateComplete;
    expect([view.getAttribute('aria-expanded'), controlled().hidden]).to.deep.equal(['false', true]);
    expect(history.querySelector('ul')!.className, 'a list of rows is the design system\'s').to.equal('dl-list-card');
  });

  it('names each place a restore was refused, and says when someone else published first', async () => {
    let refuse = true;
    const {older} = await openHistory({'POST /web/api/models/bindings/restore': () => (refuse
      ? Response.json({detail: 'refused', error_type: 'validation', results: [{where: 'chat.default', step: 'validation', reason: 'this Connection is retired'}]}, {status: 422})
      : Response.json(MOVED, {status: 409}))});
    older.querySelector<HTMLElement>('[data-view]')!.click();
    await waitFor(() => older.querySelector('[data-restore]') !== null);
    older.querySelector<HTMLElement>('[data-restore]')!.click();
    await waitFor(() => older.querySelector('[data-failure]') !== null);
    expect(older.querySelector('[data-failure]')!.textContent!.replace(/\s+/g, ' ')).to.contain('Chat Validation: this Connection is retired');
    refuse = false;
    older.querySelector<HTMLElement>('[data-restore]')!.click();
    await waitFor(() => older.querySelector('[data-conflict]') !== null);
    expect(older.querySelector('[data-conflict]')!.textContent).to.contain('nothing was restored');
  });

  it('deletes an unused revision only after confirmation, and surfaces in-use refusals inline', async () => {
    let list = [wireRevision(REVISION, 'alice', '2026-12-04T10:05:00Z'), wireRevision(OLDER, 'bob')];
    let refuseInUse = true;
    const {history, older, sent} = await openHistory({
      'GET /web/api/models/bindings/revisions': () => Response.json({revisions: list}),
      [`DELETE ${pathOf(OLDER)}`]: () => {
        if (refuseInUse) {
          return Response.json(
            {detail: 'pinned by an in-flight Run', error_type: 'conflict', error_kind: 'bindings_revision_in_use'},
            {status: 409},
          );
        }
        list = list.filter((item) => item.revision !== OLDER);
        return Response.json({deleted: OLDER});
      },
    });
    expect(history.querySelector(`[data-revision="${REVISION}"] [data-delete]`) === null).to.equal(true);
    const del = older.querySelector<HTMLButtonElement>('[data-delete]')!;
    expect([del.textContent!.trim(), del.getAttribute('aria-label')]).to.deep.equal(['Delete', 'Delete sha256:bbbbbbbb']);
    const confirm = history.querySelector<HTMLDialogElement>('#models-history-confirm')!;

    // Cancel leaves the revision untouched and sends nothing.
    del.click();
    await waitFor(() => confirm.open);
    confirm.querySelector<HTMLButtonElement>('[value="cancel"]')!.click();
    await waitFor(() => !confirm.open);
    expect(sent('DELETE', pathOf(OLDER))).to.have.length(0);

    // An in-use 409 shows an inline refusal on that row without removing it.
    del.click();
    await waitFor(() => confirm.open);
    confirm.querySelector<HTMLButtonElement>('[value="confirm"]')!.click();
    await waitFor(() => older.querySelector('[data-in-use]') !== null);
    expect(older.querySelector('[data-in-use]')!.textContent).to.contain('in-flight Run');

    // Once free, confirming deletes the revision and reloads the list.
    refuseInUse = false;
    del.click();
    await waitFor(() => confirm.open);
    confirm.querySelector<HTMLButtonElement>('[value="confirm"]')!.click();
    await waitFor(() => history.querySelectorAll('[data-revision]').length === 1);
    expect(history.querySelector('[data-prune]') === null).to.equal(true);
  });

  it('prunes all unused revisions in one step after confirmation and reports any kept for in-flight Runs', async () => {
    const THIRD = `sha256:${'c'.repeat(64)}`;
    let list = [
      wireRevision(REVISION, 'alice', '2026-12-04T10:05:00Z'),
      wireRevision(OLDER, 'bob', '2026-12-04T09:05:00Z'),
      wireRevision(THIRD, 'carol', '2026-12-04T08:05:00Z'),
    ];
    const toasts: string[] = [];
    const {history, sent} = await openHistory({
      'GET /web/api/models/bindings/revisions': () => Response.json({revisions: list}),
      'POST /web/api/models/bindings/revisions/prune': () => {
        list = [list[0]!, list[1]!];
        return Response.json({deleted: [THIRD], kept_in_use: 1});
      },
    }, 3);
    history.addEventListener('dl-toast-request', (event) => {
      toasts.push((event as CustomEvent<{message: string}>).detail.message);
    });
    const prune = history.querySelector<HTMLButtonElement>('[data-prune]')!;
    const confirm = history.querySelector<HTMLDialogElement>('#models-history-confirm')!;
    prune.click();
    await waitFor(() => confirm.open);
    confirm.querySelector<HTMLButtonElement>('[value="confirm"]')!.click();
    await waitFor(() => sent('POST', '/revisions/prune').length === 1);
    await waitFor(() => history.querySelectorAll('[data-revision]').length === 2);
    expect(toasts.at(-1)).to.contain('1 kept for in-flight Runs');
  });
});

describe('Leaving Settings', () => {
  it('asks before closing over changes that are not published, and closes at once when there are none', async () => {
    const {settings, roles} = await openRoles();
    const close = settings.querySelector<HTMLElement>('dl-icon-button[name="close"]')!;
    const confirm = settings.querySelector<HTMLDialogElement>('#settings-discard')!;
    enter(roles.querySelector('#models-chat-default-model'), 'unsaved');
    await roles.updateComplete;
    close.click();
    await waitFor(() => confirm.open);
    expect(confirm.querySelector('h2')!.textContent).to.equal('Discard unpublished model changes?');
    confirm.querySelector<HTMLButtonElement>('[value="cancel"]')!.click();
    await waitFor(() => !confirm.open);
    expect(settingsClosed(), 'Keep editing leaves Settings open').to.equal(false);
    close.click();
    await waitFor(() => confirm.open);
    confirm.querySelector<HTMLButtonElement>('[value="discard"]')!.click();
    await waitFor(settingsClosed);

    const reopened = await openRoles();
    reopened.settings.querySelector<HTMLElement>('dl-icon-button[name="close"]')!.click();
    await waitFor(settingsClosed);
  });

  /** What the browser would do as the tab reloads or closes: whether the page asked it to stop and ask the reader. */
  const asks = (): boolean => {
    const leaving = new Event('beforeunload', {cancelable: true}) as BeforeUnloadEvent;
    window.dispatchEvent(leaving);
    return leaving.defaultPrevented;
  };

  it('asks the browser before a reload or a closed tab while changes are not published, and stops when they are published, dropped, or Settings is closed', async () => {
    const {settings, roles, publish} = await openRoles({[PUBLISH]: () => publishedAs('unsaved')});
    expect(asks(), 'nothing to lose').to.equal(false);

    enter(roles.querySelector('#models-chat-default-model'), 'unsaved');
    await roles.updateComplete;
    expect(asks(), 'an edit').to.equal(true);
    publish.click();
    await waitFor(() => !roles.dirty);
    await roles.updateComplete;
    expect(asks(), 'published').to.equal(false);

    // JSON that does not parse yet is as unpublished as an edit: it is the reader's, and not the server's.
    enter(roles.querySelector('#models-chat-default-model_kwargs'), '{');
    await roles.updateComplete;
    expect(asks(), 'unfinished JSON').to.equal(true);
    enter(roles.querySelector('#models-chat-default-model_kwargs'), '{}');
    await roles.updateComplete;
    expect(asks(), 'JSON finished as it was published').to.equal(false);

    enter(roles.querySelector('#models-chat-default-model'), 'again');
    await roles.updateComplete;
    expect(asks()).to.equal(true);
    settings.querySelector<HTMLElement>('dl-icon-button[name="close"]')!.click();
    const confirm = settings.querySelector<HTMLDialogElement>('#settings-discard')!;
    await waitFor(() => confirm.open);
    confirm.querySelector<HTMLButtonElement>('[value="discard"]')!.click();
    await waitFor(settingsClosed);
    expect(asks(), 'Settings is gone').to.equal(false);
  });
});

describe('Roles, Publish', () => {
  const places = (root: ParentNode) => [...root.querySelectorAll('[data-blockers] button')].map((button) => button.textContent!.trim());

  it('leaves focus on the Publish card where the control that held it is gone or off, and on the Publish that failed', async () => {
    const {roles, publish} = await openRoles({[PUBLISH]: () => Response.json(wirePublication())});
    enter(roles.querySelector('#models-chat-default-model'), 'other');
    await roles.updateComplete;
    publish.focus();
    await press('Enter');
    await waitFor(() => roles.textContent!.includes('Nothing differs from the published version.') && !roles.pending);
    expect(document.activeElement === roles.querySelector('#models-publish-title'), 'after a publication').to.equal(true);

    window.fetch = wire({...modelsRoutes(), [PUBLISH]: () => Response.json({detail: 'refused', error_type: 'validation', results: [{where: 'embedding', step: 'embedding', reason: 'no'}]}, {status: 422})}).fetch;
    enter(roles.querySelector('#models-chat-default-model'), 'again');
    await roles.updateComplete;
    publish.focus();
    await press('Enter');
    await waitFor(() => roles.querySelector('[data-failure]') !== null && !roles.pending);
    await roles.updateComplete;
    expect(document.activeElement === publish, 'a publication that failed leaves the reader on Publish').to.equal(true);
  });

  it('says what Publish waits on, takes the reader to each place, and ends the note when nothing is left', async () => {
    const {roles, publish} = await openRoles({'GET /web/api/models/bindings': () => Response.json(wireHead(null, null))});
    expect([places(roles), publish.hasAttribute('aria-describedby')], 'before anything is chosen: the two models').to.deep.equal([['Chat', 'Embedding'], true]);
    roles.querySelector<HTMLButtonElement>('[data-start="chat"]')!.click();
    roles.querySelector<HTMLButtonElement>('[data-start="embedding"]')!.click();
    await roles.updateComplete;
    expect(places(roles)).to.deep.equal(['Chat · Model', 'Embedding · Model']);
    expect(publish.getAttribute('aria-describedby')).to.equal(roles.querySelector('[data-blockers]')!.id);
    // A field started and not yet filled in has not changed, and a container that was nothing says what it holds below it.
    const changes = roles.querySelector('[data-changes]')!.textContent!.replace(/\s+/g, ' ');
    expect([changes.includes('Chat · Model'), changes.includes('Chat · Connection none becomes OpenRouter'), /Chat (none|Not set)/.test(changes)]).to.deep.equal([false, true, false]);

    roles.querySelector<HTMLElement>('[data-blockers] button')!.click();
    expect(document.activeElement === roles.querySelector('#models-chat-default-model'), 'the place is the model field').to.equal(true);
    enter(roles.querySelector('#models-chat-default-model'), 'm1');
    enter(roles.querySelector('#models-embedding-model'), 'e1');
    await roles.updateComplete;
    expect([roles.querySelector('[data-blockers]'), publish.hasAttribute('aria-describedby'), publish.disabled]).to.deep.equal([null, false, false]);
  });

  it('lists JSON that does not parse as a place to go to, and keeps the Options that hold it open', async () => {
    const {roles} = await openRoles();
    const options = roles.querySelector<HTMLElement>('[aria-controls="models-chat-default-options"]')!;
    expect(options.getAttribute('aria-expanded')).to.equal('false');
    enter(roles.querySelector('#models-chat-default-model_kwargs'), '{');
    await roles.updateComplete;
    expect([places(roles), options.getAttribute('aria-expanded'), options.getAttribute('aria-disabled')]).to.deep.equal([['Chat · Model options (JSON)'], 'true', 'true']);
    options.click();
    await roles.updateComplete;
    expect(options.getAttribute('aria-expanded'), 'it cannot be shut over a problem the reader cannot then see').to.equal('true');
    roles.querySelector<HTMLElement>('[data-blockers] button')!.click();
    expect(document.activeElement === roles.querySelector('#models-chat-default-model_kwargs')).to.equal(true);
    enter(roles.querySelector('#models-chat-default-model_kwargs'), '{}');
    await roles.updateComplete;
    expect([options.getAttribute('aria-disabled'), roles.querySelector('[data-blockers]')]).to.deep.equal(['false', null]);
  });

  it('names what a screen reader meets: each Add by its provider, each Options by its model, a chain row\'s Connection by its provider', async () => {
    const {roles} = await openRoles();
    roles.querySelector<HTMLInputElement>('[data-role="extract"] input[value="own"]')!.click();
    await roles.updateComplete;
    const names = [...roles.querySelectorAll('[aria-controls$="-options"]')].map((button) => button.getAttribute('aria-label'));
    expect(names).to.deep.equal(['Options for Default model', 'Options for Extract', 'Options for Embedding']);
    expect([...roles.querySelectorAll('[data-add-adapter]')].map((button) => button.getAttribute('aria-label'))).to.deep.equal(['Add Tavily', 'Add DeepSeek', 'Add Exa', 'Add Tavily', 'Add DeepSeek']);
    const trigger = roles.querySelector('[data-entry="exa"] [data-picker-trigger]')!;
    const name = (ids: string) => ids.split(' ').map((id) => document.getElementById(id)!.textContent!.trim()).join(' ');
    expect([name(trigger.getAttribute('aria-labelledby')!), name(trigger.nextElementSibling!.getAttribute('aria-labelledby')!)]).to.deep.equal(['Exa Connection OpenRouter', 'Exa Connection']);
  });
});

describe('Connections, what a reader meets', () => {
  it('gives each header a visible name and value, and a name that tells it from the next', async () => {
    const {connections} = await openModels();
    connections.querySelector<HTMLElement>('[data-add]')!.click();
    await connections.updateComplete;
    for (let added = 0; added < 2; added += 1) connections.querySelector<HTMLElement>('[data-add-row="header"]')!.click();
    await connections.updateComplete;
    const rows = [...connections.querySelectorAll('[data-row="header"]')];
    expect(rows.map((row) => [...row.querySelectorAll('label')].map((label) => label.textContent))).to.deep.equal([['Header name', 'Header value'], ['Header name', 'Header value']]);
    expect(rows.map((row) => [...row.querySelectorAll('input')].map((input) => [input.labels![0]!.textContent, input.getAttribute('aria-label')])))
      .to.deep.equal([[['Header name', 'Header name 1'], ['Header value', 'Header value 1']], [['Header name', 'Header name 2'], ['Header value', 'Header value 2']]]);
  });

  it('says why a test failed in words, and a reason it does not know as an unexpected one, never as the server wrote it', async () => {
    let reason = 'rate_limited';
    const {connections} = await openModels({
      [`POST ${OPENROUTER_PATH}/check`]: () => Response.json(wireConnection(OPENROUTER, 'OpenRouter', {last_check: {at: '2026-12-04T10:05:00Z', outcome: 'failed', latency_ms: 80, error_class: reason}})),
    });
    buttonNamed(connections, 'Test OpenRouter')!.click();
    await connections.updateComplete;
    const form = connections.querySelector<HTMLFormElement>('form[data-form="test"]')!;
    enter(form.querySelector(`#models-test-${OPENROUTER}-model`), 'm-1');
    for (const [wired, words] of [['rate_limited', 'it was rate limited'], ['quota+timeout', 'an unexpected error and it timed out']] as const) {
      reason = wired;
      form.requestSubmit();
      await waitFor(() => connections.querySelector('[data-notice]')?.textContent === `The call to OpenRouter failed: ${words}.`);
      expect(connections.querySelector('[data-notice]')!.className).to.equal('dl-field-error');
      await waitFor(() => !connections.pending);
    }
  });
});
