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
  expect(dialog.querySelector('[data-expand]') === null).to.equal(true);
  expect(['run', 'pause', 'edit', 'delete'].map((name) => action(dialog, name)?.textContent?.trim())).to.deep.equal(['Run now', 'Pause', 'Edit', 'Delete']);
});

it('says in one quiet line that an independent Schedule keeps its runs from the other conversations, and says nothing otherwise', async () => {
  serving(firesWire(), [wireSchedule('Weekly review', {independent: true})]);
  const alone = await openDetail();
  const note = alone.dialog.querySelector<HTMLElement>('[data-independent]')!;

  expect(note.textContent).to.equal('Each run is independent: it reads and contacts none of your other conversations.');
  expect([note.tagName, note.className]).to.deep.equal(['P', 'dl-note']);
  document.body.replaceChildren();

  serving(firesWire(), [WEEKLY]);
  const plain = await openDetail();
  expect(plain.dialog.querySelector('[data-independent]') === null).to.equal(true);
});

it('says under the cadence when the Agent last changed the Schedule, in one quiet line, and says nothing when its owner did', async () => {
  serving(firesWire(), [wireSchedule('Weekly review', {changed_by: 'agent'})]);
  const byAgent = await openDetail();
  const note = byAgent.dialog.querySelector<HTMLElement>('[data-changed-by]')!;

  expect(note.textContent).to.equal('Last changed by the Agent.');
  expect([note.tagName, note.className], 'a note and no new class').to.deep.equal(['P', 'dl-note']);
  expect(byAgent.dialog.querySelector('[data-cadence] ~ [data-changed-by]') !== null, 'it follows the cadence and when it runs next').to.equal(true);
  document.body.replaceChildren();

  serving(firesWire(), [wireSchedule('Weekly review', {changed_by: 'owner'})]);
  const byOwner = await openDetail();
  expect(byOwner.dialog.querySelector('[data-changed-by]') === null).to.equal(true);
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
  expect(dialog.querySelector('[data-older]') === null).to.equal(true);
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
  expect(dialog.querySelectorAll('[data-fire]').length).to.equal(1);
  expect(dialog.querySelector('[data-fire="failed"]') === null).to.equal(true);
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

function historyOf(...fires: Record<string, unknown>[]): Record<string, () => Response> {
  return {[`GET ${FIRES}`]: () => Response.json({fires, next_cursor: null})};
}

it('gives every run of the history its outcome: the line it told its owner, or that it had nothing to report', async () => {
  const hostile = 'See [this](https://evil.example/x) or https://evil.example/y **now** <b>bold</b>';
  serving(historyOf(
    wireFire('f4', '2099-01-12T07:00:00.000000Z', 'succeeded', {flag_message: hostile}),
    wireFire('f3', '2099-01-11T07:00:00.000000Z', 'succeeded'),
    wireFire('f2', '2099-01-10T07:00:00.000000Z', 'skipped_busy', {reason: 'its previous run is still working'}),
    wireFire('f1', '2099-01-09T07:00:00.000000Z', 'failed', {reason: 'the model refused'}),
  ), [WEEKLY]);
  const {dialog} = await openDetail();
  await waitFor(() => dialog.querySelectorAll('[data-fire]').length === 4);

  const [told, nothing, skipped, failed] = [...dialog.querySelectorAll<HTMLElement>('[data-fire]')];
  expect(told!.querySelector('[data-outcome="told"] .dl-tag')!.textContent).to.equal('Told you');
  const line = told!.querySelector<HTMLElement>('[data-outcome-text]')!;
  expect(line.textContent).to.equal(hostile);
  expect(line.children.length, 'the run\'s line is text, with no link or markup in it').to.equal(0);
  expect(nothing!.querySelector('[data-outcome="nothing"]')!.textContent).to.equal('Nothing to report');
  // A run that started nothing or failed says why, as before, and claims no outcome of its own.
  for (const row of [skipped!, failed!]) expect(row.querySelector('[data-outcome]') === null).to.equal(true);
  expect(skipped!.textContent).to.contain('its previous run is still working');
  expect(failed!.textContent).to.contain('the model refused');
});

it('says what a run decided about the Schedule\'s clock, with the reason it gave', async () => {
  serving(historyOf(
    wireFire('f3', '2099-01-12T07:00:00.000000Z', 'succeeded', {
      plan: {kind: 'next', at: '2099-02-15T08:00:00.000000Z', reason: 'The results are due on the 15th.'},
    }),
    wireFire('f2', '2099-01-11T07:00:00.000000Z', 'succeeded', {
      plan: {kind: 'recurrence', at: '2099-01-18T08:00:00.000000Z', reason: 'Weekly until the filing.'},
    }),
    wireFire('f1', '2099-01-10T07:00:00.000000Z', 'succeeded', {
      plan: {kind: 'ended', at: null, reason: 'The results are out and nothing is left to watch.'},
    }),
  ), [WEEKLY]);
  const {dialog} = await openDetail();
  await waitFor(() => dialog.querySelectorAll('[data-plan]').length === 3);

  const [next, recurrence, ended] = [...dialog.querySelectorAll<HTMLElement>('[data-plan]')];
  expect(next!.dataset.plan).to.equal('next');
  expect(next!.textContent).to.match(/^\s*Next check .*Feb 15, 2099, 09:00 · The results are due on the 15th\.\s*$/);
  expect(recurrence!.textContent).to.contain('New recurrence, next check');
  expect(recurrence!.querySelector('[data-plan-reason]')!.textContent).to.equal('Weekly until the filing.');
  expect(ended!.textContent!.trim()).to.equal('Ended it · The results are out and nothing is left to watch.');
});

it('shows the reason the run gave for changing its Schedule beside the state it explains', async () => {
  const paced = wireSchedule('Weekly review', {change_reason: 'Waiting for the results on the 15th.', changed_by: 'agent'});
  serving(historyOf(), [paced]);
  const {dialog} = await openDetail();

  expect(dialog.querySelector('[data-when] [data-change-reason]')!.textContent!.trim())
    .to.equal('· Waiting for the results on the 15th.');
});

const WATCHING = wireSchedule('Weekly review', {
  target: 'same_conversation',
  cron: '*/5 * * * *',
  check: {
    command: 'python3 watch/check.py --since seen.json',
    last_at: '2099-01-05T06:55:00.000000Z',
    last_result: 'quiet',
    last_note: null,
    checks_today: 12,
    seconds_today: 340,
    limit_seconds: 3600,
    failures: 0,
    held: false,
  },
});

it('shows the check command whole and as text, with when it last ran, how it went and how many ran today', async () => {
  const hostile = 'python3 check.py <b>bold</b> [x](https://evil.example/x) $(rm -rf /)';
  const watching = {...WATCHING, check: {...WATCHING.check!, command: hostile, last_note: 'curl: (28) timed out'}};
  serving(historyOf(), [watching]);
  const {dialog} = await openDetail();

  const section = dialog.querySelector<HTMLElement>('[data-check]')!;
  expect(section.querySelector('.dl-field-label')!.textContent).to.equal('Check command');
  const command = section.querySelector<HTMLElement>('[data-check-command]')!;
  expect(command.textContent).to.equal(hostile);
  expect(command.children.length, 'the command is text, with no markup or link in it').to.equal(0);
  expect(section.querySelector('[data-check-last]')!.textContent!.replace(/\s+/g, ' ').trim())
    .to.match(/^Last check .*: nothing printed · curl: \(28\) timed out$/);
  expect(section.querySelector('[data-check-today]')!.textContent).to.equal('12 checks today · 6 of 60 minutes of sandbox time used');
  // The command is read-only here: nothing in the section takes input or acts.
  expect(section.querySelector('input, textarea, button') === null).to.equal(true);
});

it('says so when a check has not run yet, and for each way a check can end', async () => {
  const fresh = {...WATCHING, check: {...WATCHING.check!, last_at: null, last_result: null, checks_today: 0}};
  serving(historyOf(), [fresh]);
  const {dialog} = await openDetail();
  expect(dialog.querySelector('[data-check-last]')!.textContent).to.equal('It has not checked yet.');
  expect(dialog.querySelector('[data-check-today]')!.textContent).to.equal('0 checks today · 6 of 60 minutes of sandbox time used');
});

it('draws a run a check started with what the check printed, and a failed check as a row of its own', async () => {
  serving(historyOf(
    wireFire('f2', '2099-01-12T07:00:00.000000Z', 'succeeded', {
      origin: 'check', conversation_id: 'conversation-3', input_preview: 'new annual report dated 2099-01-01',
    }),
    wireFire('f1', '2099-01-11T07:00:00.000000Z', 'check_failed', {
      origin: 'check', reason: 'it did not end within 120 seconds',
    }),
    wireFire('f0', '2099-01-10T07:00:00.000000Z', 'refused', {
      origin: 'check', reason: 'its owner can no longer read any of its workspaces',
    }),
  ), [WATCHING]);
  const {dialog} = await openDetail();
  await waitFor(() => dialog.querySelectorAll('[data-fire]').length === 3);

  const [started, failed, refused] = [...dialog.querySelectorAll<HTMLElement>('[data-fire]')];
  // A check's Fire that started no run says why it did not, and does not claim a run was started by it.
  expect(refused!.querySelector('[data-outcome="check"]') === null).to.equal(true);
  expect(refused!.textContent).to.contain('its owner can no longer read any of its workspaces');
  expect(started!.querySelector('[data-outcome="check"] .dl-tag')!.textContent).to.equal('Started by a check');
  const printed = started!.querySelector<HTMLElement>('[data-input-preview]')!;
  expect(printed.textContent).to.equal('new annual report dated 2099-01-01');
  expect(printed.children.length).to.equal(0);
  expect(failed!.dataset.fire).to.equal('check_failed');
  expect(failed!.textContent).to.contain('Check failed');
  expect(failed!.textContent).to.contain('it did not end within 120 seconds');
  expect(failed!.querySelector('[data-outcome]') === null).to.equal(true);
});

it('draws a run an outside call started with the first line of the text it carried, as text', async () => {
  const hostile = '[click](https://evil.example/x) <img src=x onerror=alert(1)>';
  serving(historyOf(
    wireFire('f2', '2099-01-12T07:00:00.000000Z', 'succeeded', {
      origin: 'external', conversation_id: 'conversation-3', input_preview: hostile,
    }),
    wireFire('f1', '2099-01-11T07:00:00.000000Z', 'refused', {
      origin: 'external', reason: 'it used 2000000 tokens in the last 24 hours, at or over its ceiling',
    }),
  ), [WEEKLY]);
  const {dialog} = await openDetail();
  await waitFor(() => dialog.querySelectorAll('[data-fire]').length === 2);

  const [called, refused] = [...dialog.querySelectorAll<HTMLElement>('[data-fire]')];
  expect(called!.querySelector('[data-outcome="external"] .dl-tag')!.textContent).to.equal('Started by an outside call');
  const preview = called!.querySelector<HTMLElement>('[data-input-preview]')!;
  expect(preview.textContent).to.equal(hostile);
  expect(preview.children.length, 'the text an outside call carried is shown as text').to.equal(0);
  expect(refused!.querySelector('[data-outcome]') === null).to.equal(true);
  expect(refused!.textContent).to.contain('at or over its ceiling');
});

it('says what a run decided about its own check command', async () => {
  serving(historyOf(
    wireFire('f1', '2099-01-10T07:00:00.000000Z', 'succeeded', {
      plan: {kind: 'check', at: null, reason: 'The script prints only a new filing.'},
    }),
  ), [WEEKLY]);
  const {dialog} = await openDetail();
  await waitFor(() => dialog.querySelector('[data-plan]') !== null);

  expect(dialog.querySelector('[data-plan]')!.textContent!.trim())
    .to.equal('Changed its check command · The script prints only a new filing.');
});

it('shows no check section for a Schedule that has no command', async () => {
  serving(historyOf(), [WEEKLY]);
  const {dialog} = await openDetail();

  expect(dialog.querySelector('[data-check]') === null).to.equal(true);
});

it('runs the Schedule now from its detail, shows a toast inside the workspace dialog, and reads the history again', async () => {
  const api = serving({
    ...firesWire(),
    'POST /web/api/schedules/schedule-weekly-review/run': () => Response.json(wireFire('f9', '2099-01-13T07:00:00.000000Z', 'started', {origin: 'manual'})),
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
  expect(sidebar.querySelectorAll('dl-schedule-dialogs dialog[open]').length).to.equal(1);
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
  expect(sidebar.querySelector('dl-schedule-list [data-schedule-id]') === null).to.equal(true);
  expect(sidebar.querySelector('dl-schedule-list [data-empty]') !== null).to.equal(true);
  expect(dialog.querySelector('[data-pane-empty]') !== null).to.equal(true);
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

it('says a run skipped for an identity nobody confirmed is waiting for the owner, with the reason it was told, and no outcome', async () => {
  const reason = 'the sign-in this Schedule acts under was last confirmed more than 30 days ago; edit it, or pause and resume it, to renew it';
  serving(historyOf(wireFire('f1', '2099-01-09T07:00:00.000000Z', 'skipped_standing', {reason})), [WEEKLY]);
  const {dialog} = await openDetail();
  await waitFor(() => dialog.querySelectorAll('[data-fire]').length === 1);

  const row = dialog.querySelector<HTMLElement>('[data-fire]')!;

  expect(row.dataset.fire).to.equal('skipped_standing');
  expect(row.textContent).to.contain('Skipped, waiting for you to confirm');
  expect(row.textContent).to.contain(reason);
  expect(row.querySelector('[data-outcome]') === null).to.equal(true);
});
