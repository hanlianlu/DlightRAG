// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {expect} from '@esm-bundle/chai';
import {getLocale} from '../i18n/locale.ts';
import {dateTime} from '../lib/date-format.ts';
import {conversationRoute, newChatRoute} from '../lib/router.ts';
import {waitFor} from '../testing/dom.ts';
import {
  asked,
  detailOpen,
  formOpen,
  listOpen,
  mountSidebar,
  noticeOf,
  rowButton,
  rowsShown,
  serving,
  wireFire,
  wireSchedule,
} from '../testing/schedules.ts';
import {webRouter} from './router.ts';

const originalFetch = window.fetch;

afterEach(async () => {
  window.fetch = originalFetch;
  document.body.replaceChildren();
  document.body.className = '';
  await webRouter.navigate(newChatRoute(), {replace: true, notify: false, bypassGuard: true});
});

const WEEKLY = wireSchedule('Weekly review', {prompt: 'Summarize the week.'});
const PAUSED = wireSchedule('Filing watch', {
  state: 'paused',
  pause_reason: 'paused by its owner',
  next_fire_at: null,
  cron: '30 7 * * 1-5',
});
const FIRES = '/web/api/schedules/schedule-weekly-review/fires';

function firesWire(): Record<string, (request: {search: string}) => Response> {
  return {
    [`GET ${FIRES}`]: (request) => Response.json(
      new URLSearchParams(request.search).get('cursor') === null
        ? {
          fires: [
            wireFire('f3', '2099-01-12T07:00:00.000000Z', 'succeeded', {conversation_id: 'conversation-3'}),
            wireFire('f2', '2099-01-11T07:00:00.000000Z', 'skipped_busy', {reason: 'its previous run is still working'}),
            wireFire('f4', '2099-01-10T07:00:00.000000Z', 'failed', {reason: 'the model refused', conversation_id: 'conversation-4'}),
          ],
          next_cursor: '2099-01-10T07:00:00.000000Z',
        }
        : {fires: [wireFire('f1', '2099-01-05T07:00:00.000000Z', 'missed', {missed_count: 3})], next_cursor: null},
    ),
  };
}

/** Open a Schedule's detail inside the unified workspace dialog. */
async function openDetail(name = 'weekly-review', count = 1) {
  const mounted = await mountSidebar();
  await listOpen(mounted.sidebar);
  await rowsShown(mounted.sidebar, count);
  rowButton(mounted.sidebar, `schedule-${name}`).click();
  const dialog = await detailOpen(mounted.sidebar, `schedule-${name}`);
  return {...mounted, dialog};
}

function action(dialog: HTMLElement, name: string): HTMLButtonElement | null {
  return dialog.querySelector<HTMLButtonElement>(`dl-schedule-detail [data-action="${name}"]`);
}

it('says what the Schedule is, when it runs next, what it asks, and what it can be told to do', async () => {
  serving(firesWire(), [WEEKLY]);
  const {dialog} = await openDetail();

  expect(dialog.querySelector('#schedule-pane-title')!.textContent).to.equal('Weekly review');
  expect(dialog.querySelector('[data-pane-state-badge]')!.textContent).to.equal('Active');
  expect(dialog.querySelector('[data-cadence]')!.textContent).to.equal('Mondays at 08:00 · Europe/Stockholm');
  expect(dialog.querySelector('[data-when]')!.textContent!.trim()).to.match(/^Next run: Mon, Jan 5, 2099, 08:00/);
  expect(dialog.querySelector('[data-prompt]')!.textContent).to.equal('Summarize the week.');
  expect(dialog.querySelector('[data-expand]')).to.equal(null);
  expect(['run', 'pause', 'edit', 'delete'].map((name) => action(dialog, name)?.textContent?.trim())).to.deep.equal(['Run now', 'Pause', 'Edit', 'Delete']);
});

it('says under the cadence when the Agent last changed the Schedule, in one quiet line, and says nothing when its owner did', async () => {
  serving(firesWire(), [wireSchedule('Weekly review', {changed_by: 'agent'})]);
  const byAgent = await openDetail();
  const note = byAgent.dialog.querySelector<HTMLElement>('[data-changed-by]')!;

  expect(note.textContent).to.equal('Last changed by the Agent.');
  expect([note.tagName, note.className], 'a note and no new class').to.deep.equal(['P', 'dl-note']);
  expect(byAgent.dialog.querySelector('[data-cadence] ~ [data-changed-by]'), 'it follows the cadence and when it runs next').not.to.equal(null);
  document.body.replaceChildren();

  serving(firesWire(), [wireSchedule('Weekly review', {changed_by: 'owner'})]);
  const byOwner = await openDetail();
  expect(byOwner.dialog.querySelector('[data-changed-by]')).to.equal(null);
  expect(byOwner.dialog.textContent).not.to.contain('Last changed by');
});

it('folds a long prompt to a few lines until it is asked for in full', async () => {
  const long = Array.from({length: 8}, (_, index) => `Line ${index + 1} of what to ask.`).join('\n');
  serving(firesWire(), [wireSchedule('Weekly review', {prompt: long})]);
  const {dialog} = await openDetail();
  const prompt = dialog.querySelector<HTMLElement>('[data-prompt]')!;
  const expand = dialog.querySelector<HTMLButtonElement>('[data-expand]')!;

  expect(prompt.classList.contains('folded')).to.equal(true);
  expect([expand.textContent!.trim(), expand.getAttribute('aria-expanded')]).to.deep.equal(['Show more', 'false']);
  expand.click();
  await waitFor(() => !prompt.classList.contains('folded'));
  expect([expand.textContent!.trim(), expand.getAttribute('aria-expanded')]).to.deep.equal(['Show less', 'true']);
  expect(prompt.textContent).to.equal(long);
});

it('lists the recent runs with their local time, state and reason, an Open for the ones that wrote a conversation, and pages to older ones', async () => {
  const api = serving(firesWire(), [WEEKLY]);
  const {dialog} = await openDetail();
  await waitFor(() => dialog.querySelectorAll('[data-fire]').length === 3);

  const fires = [...dialog.querySelectorAll<HTMLElement>('[data-fire]')];
  expect(fires.map((item) => item.dataset.fire)).to.deep.equal(['succeeded', 'skipped_busy', 'failed']);
  expect(fires[0]!.textContent).to.contain(dateTime('2099-01-12T07:00:00.000000Z', getLocale()));
  expect(fires.map((item) => item.querySelector('[data-tone]')!.getAttribute('data-tone'))).to.deep.equal(['good', 'quiet', 'bad']);
  expect(fires[1]!.textContent).to.contain('Skipped, still busy');
  expect(fires[1]!.textContent).to.contain('its previous run is still working');
  expect(fires.map((item) => item.querySelector('[data-open]')?.getAttribute('data-open') ?? null)).to.deep.equal(['conversation-3', null, 'conversation-4']);

  dialog.querySelector<HTMLButtonElement>('[data-older]')!.click();
  await waitFor(() => dialog.querySelectorAll('[data-fire]').length === 4);
  expect(dialog.querySelector('[data-fire=missed]')!.textContent).to.contain('Missed 3 times');
  expect(dialog.querySelector('[data-older]')).to.equal(null);
  expect(asked(api, 'GET', FIRES).map((request) => new URLSearchParams(request.search).get('cursor'))).to.deep.equal([null, '2099-01-10T07:00:00.000000Z']);
});

it('reloads recent runs cleanly when switching between Schedules and drops stale in-flight replies', async () => {
  let releaseFirst: (response: Response) => void = () => {};
  serving({
    [`GET ${FIRES}`]: () => new Promise<Response>((resolve) => { releaseFirst = resolve; }),
    'GET /web/api/schedules/schedule-filing-watch/fires': () => Response.json({
      fires: [wireFire('fp1', '2099-02-01T07:00:00.000000Z', 'succeeded', {schedule_id: 'schedule-filing-watch'})],
      next_cursor: null,
    }),
  }, [WEEKLY, PAUSED]);
  const {sidebar, dialog} = await openDetail('weekly-review', 2);

  // Switch immediately to Filing watch before Weekly review's fires resolve.
  rowButton(sidebar, 'schedule-filing-watch').click();
  await detailOpen(sidebar, 'schedule-filing-watch');
  await waitFor(() => dialog.querySelectorAll('[data-fire]').length === 1);
  expect(dialog.querySelector('[data-fire]')!.textContent).to.contain(dateTime('2099-02-01T07:00:00.000000Z', getLocale()));

  // Late response from Weekly review must not overwrite Filing watch's runs.
  releaseFirst(Response.json({
    fires: [wireFire('fw1', '2099-01-12T07:00:00.000000Z', 'failed', {reason: 'stale'})],
    next_cursor: null,
  }));
  await dialog.querySelector('dl-schedule-detail')!.updateComplete;
  expect(dialog.querySelectorAll('[data-fire]')).to.have.length(1);
  expect(dialog.querySelector('[data-fire="failed"]')).to.equal(null);
});

it('says so when a Schedule has not run yet, and offers a retry when its history cannot be read', async () => {
  let answers = 0;
  serving({
    [`GET ${FIRES}`]: () => {
      answers += 1;
      return answers === 1 ? new Response('unavailable', {status: 503}) : Response.json({fires: [], next_cursor: null});
    },
  }, [WEEKLY]);
  const {dialog} = await openDetail();

  await waitFor(() => dialog.querySelector('dl-schedule-detail [role=alert]') !== null);
  expect(dialog.querySelector('dl-schedule-detail [role=alert]')!.textContent).to.contain('Could not load the history.');
  dialog.querySelector<HTMLButtonElement>('dl-schedule-detail [role=alert] button')!.click();

  await waitFor(() => dialog.textContent!.includes('It has not run yet.'));
});

it('opens the conversation a run wrote through the sidebar\'s own path, and closes the workspace', async () => {
  serving(firesWire(), [WEEKLY]);
  const {dialog} = await openDetail();
  await waitFor(() => dialog.querySelector('[data-open]') !== null);

  dialog.querySelector<HTMLButtonElement>('[data-open="conversation-3"]')!.click();

  await waitFor(() => !dialog.open);
  await waitFor(() => webRouter.current.kind === 'conversation');
  expect(webRouter.current).to.deep.equal(conversationRoute('conversation-3'));
});

it('runs the Schedule now from its detail, shows a toast inside the workspace dialog, and reads the history again', async () => {
  const api = serving({
    ...firesWire(),
    'POST /web/api/schedules/schedule-weekly-review/run': () => Response.json(wireFire('f9', '2099-01-13T07:00:00.000000Z', 'started', {manual: true})),
  }, [WEEKLY]);
  const {dialog, shell} = await openDetail();
  await waitFor(() => dialog.querySelector('[data-fire]') !== null);

  action(dialog, 'run')!.click();

  await waitFor(() => noticeOf(shell) === 'Started Weekly review.');
  // The toast renders inside #schedules-dialog so it floats above the dialog scrim.
  expect(dialog.querySelector('dl-toast-region')!.textContent!.trim()).to.equal('Started Weekly review.');
  await waitFor(() => asked(api, 'GET', FIRES).length === 2);
});

it('pauses and resumes from its detail, and shows why a paused Schedule is paused', async () => {
  serving({
    ...firesWire(),
    'POST /web/api/schedules/schedule-weekly-review/pause': () => Response.json({
      ...WEEKLY, state: 'paused', pause_reason: null, next_fire_at: null,
    }),
    'POST /web/api/schedules/schedule-weekly-review/resume': () => Response.json(WEEKLY),
  }, [WEEKLY]);
  const {dialog} = await openDetail();

  action(dialog, 'pause')!.click();
  await waitFor(() => action(dialog, 'resume') !== null);
  expect(dialog.querySelector('[data-when]')!.textContent!.replace(/\s+/g, ' ').trim()).to.equal('Paused');
  expect(dialog.querySelector('[data-pane-state-badge]')!.textContent).to.equal('Paused');
  expect(action(dialog, 'resume')!.textContent!.trim()).to.equal('Resume');
  action(dialog, 'resume')!.click();
  await waitFor(() => action(dialog, 'pause') !== null);
  expect(dialog.querySelector('[data-when]')!.textContent).to.contain('Next run');
  expect(dialog.querySelector('[data-pane-state-badge]')!.textContent).to.equal('Active');
});

it('offers a finished Schedule only its deletion', async () => {
  const done = wireSchedule('Weekly review', {state: 'completed', cron: null, at: '2099-01-05T07:00:00Z', next_fire_at: null});
  serving(firesWire(), [done]);
  const {dialog} = await openDetail();

  expect(dialog.querySelector('[data-cadence]')!.textContent).to.match(/^Once on Jan 5, 2099, 08:00 · Europe\/Stockholm$/);
  expect(dialog.querySelector('[data-when]')!.textContent).to.equal('Done');
  expect([...dialog.querySelectorAll('dl-schedule-detail [data-action]')].map((button) => button.getAttribute('data-action'))).to.deep.equal(['delete']);
});

it('hands over inline to the edit form inside the same dialog, and Cancel returns to Detail with focus on Edit', async () => {
  serving({
    ...firesWire(),
    'POST /web/api/schedules/preview': () => Response.json({zone: 'Europe/Stockholm', slots: []}),
  }, [WEEKLY]);
  const {sidebar, dialog} = await openDetail();

  action(dialog, 'edit')!.click();
  const form = await formOpen(sidebar);
  expect(form).to.equal(dialog);
  expect(sidebar.querySelectorAll('dl-schedule-dialogs dialog[open]')).to.have.length(1);
  expect(dialog.querySelector('#schedule-pane-title')!.textContent).to.equal('Edit schedule');
  expect(form.querySelector<HTMLInputElement>('[data-field="name"]')!.value).to.equal('Weekly review');
  form.querySelector<HTMLButtonElement>('[data-form-cancel]')!.click();

  await detailOpen(sidebar, 'schedule-weekly-review');
  await waitFor(() => document.activeElement === action(dialog, 'edit'));
  expect(dialog.open).to.equal(true);
});

it('closes the entire workspace on one Close click and returns focus to #scheduled-btn', async () => {
  serving(firesWire(), [WEEKLY]);
  const {sidebar, dialog} = await openDetail();

  dialog.querySelector<HTMLElement>('[data-close]')!.click();

  await waitFor(() => !dialog.open && document.activeElement === sidebar.querySelector('#scheduled-btn'));
});

it('deletes the last Schedule after a confirmation, shows empty state in the workspace, and focuses New schedule', async () => {
  const api = serving({
    ...firesWire(),
    'DELETE /web/api/schedules/schedule-weekly-review': () => new Response(null, {status: 204}),
  }, [WEEKLY]);
  const {sidebar, shell, dialog} = await openDetail();
  const confirm = sidebar.querySelector<HTMLDialogElement>('#schedule-delete-dialog')!;

  action(dialog, 'delete')!.click();
  await waitFor(() => confirm.open);
  confirm.querySelector<HTMLButtonElement>('button[value=delete]')!.click();

  await waitFor(() => !confirm.open);
  await waitFor(() => asked(api, 'DELETE', '/web/api/schedules/schedule-weekly-review').length === 1);
  await waitFor(() => noticeOf(shell).includes('Deleted Weekly review.'));
  // The workspace stays open, now empty, and focus moves to New schedule.
  expect(dialog.open).to.equal(true);
  expect(sidebar.querySelector('dl-schedule-list [data-schedule-id]')).to.equal(null);
  expect(sidebar.querySelector('dl-schedule-list [data-empty]')).not.to.equal(null);
  expect(dialog.querySelector('[data-pane-empty]')).not.to.equal(null);
  await waitFor(() => document.activeElement === sidebar.querySelector('dl-schedule-list [data-new]'));
});

it('auto-selects the next remaining Schedule when the active one is deleted or dropped remotely', async () => {
  serving({
    ...firesWire(),
    'GET /web/api/schedules/schedule-filing-watch/fires': () => Response.json({fires: [], next_cursor: null}),
  }, [WEEKLY, PAUSED]);
  const {sidebar, dialog, handles} = await openDetail('weekly-review', 2);

  action(dialog, 'pause')!.focus();
  handles.schedules.drop('schedule-weekly-review');

  await detailOpen(sidebar, 'schedule-filing-watch');
  expect(dialog.querySelector('#schedule-pane-title')!.textContent).to.equal('Filing watch');
  await waitFor(() => document.activeElement === rowButton(sidebar, 'schedule-filing-watch'));

  // Dropping the last remaining Schedule enters empty state and focuses New schedule.
  handles.schedules.drop('schedule-filing-watch');
  await waitFor(() => dialog.querySelector('[data-pane-empty]') !== null);
  await waitFor(() => document.activeElement === sidebar.querySelector('dl-schedule-list [data-new]'));
});

it('selects the next item in displayed order after deleting when completed schedules preceded active ones on the wire', async () => {
  const done = wireSchedule('Old launch', {state: 'completed', cron: null, at: '2026-12-01T07:00:00Z', next_fire_at: null});
  serving({
    ...firesWire(),
    'GET /web/api/schedules/schedule-filing-watch/fires': () => Response.json({fires: [], next_cursor: null}),
    'GET /web/api/schedules/schedule-old-launch/fires': () => Response.json({fires: [], next_cursor: null}),
    'DELETE /web/api/schedules/schedule-weekly-review': () => new Response(null, {status: 204}),
  }, [done, WEEKLY, PAUSED]);
  const {sidebar} = await mountSidebar();
  const dialog = await listOpen(sidebar);
  await rowsShown(sidebar, 3);
  await detailOpen(sidebar, 'schedule-weekly-review');

  const confirm = sidebar.querySelector<HTMLDialogElement>('#schedule-delete-dialog')!;
  action(dialog, 'delete')!.click();
  await waitFor(() => confirm.open);
  confirm.querySelector<HTMLButtonElement>('button[value=delete]')!.click();
  await waitFor(() => !confirm.open);

  await detailOpen(sidebar, 'schedule-filing-watch');
  expect(dialog.querySelector('#schedule-pane-title')!.textContent).to.equal('Filing watch');
});
