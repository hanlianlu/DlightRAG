// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {expect} from '@esm-bundle/chai';
import {sendKeys, sendMouse} from '@web/test-runner-commands';
import {createAppHandles} from '../stores/app-handles.ts';
import {buttonNamed, waitFor} from '../testing/dom.ts';
import {
  asked,
  detailOpen,
  formOpen,
  listOpen,
  mountSidebar,
  noticeOf,
  rowButton,
  rowsShown,
  scheduleList,
  serving,
  wireSchedule,
} from '../testing/schedules.ts';
import './schedule-dialogs.ts';
import type {DlScheduleDialogs} from './schedule-dialogs.ts';
import type {ScheduleIntentDetail} from './schedule-section.ts';

const originalFetch = window.fetch;

afterEach(() => {
  window.fetch = originalFetch;
  document.body.replaceChildren();
  document.body.className = '';
});

const WEEKLY = wireSchedule('Weekly review');
const PAUSED = wireSchedule('Filing watch', {
  state: 'paused',
  pause_reason: 'its owner can no longer read any of its workspaces',
  next_fire_at: null,
  cron: '30 7 * * 1-5',
});
const DONE = wireSchedule('Launch', {state: 'completed', cron: null, at: '2026-12-01T07:00:00Z', next_fire_at: null});

/** A press the browser takes for a person's: Escape then reaches the open modal as a real press does. */
async function press(element: Element): Promise<void> {
  const box = element.getBoundingClientRect();
  await sendMouse({type: 'click', position: [Math.round(box.left + box.width / 2), Math.round(box.top + box.height / 2)]});
}

const text = (element: Element | null): string => element?.textContent?.replace(/\s+/g, ' ').trim() ?? '';

const emptyFires = {
  'GET /web/api/schedules/schedule-weekly-review/fires': () => Response.json({fires: [], next_cursor: null}),
  'GET /web/api/schedules/schedule-filing-watch/fires': () => Response.json({fires: [], next_cursor: null}),
  'GET /web/api/schedules/schedule-launch/fires': () => Response.json({fires: [], next_cursor: null}),
};

it('titles itself Scheduled, draws each Schedule as one button row, and auto-selects the first Schedule in the single workspace modal', async () => {
  serving(emptyFires, [WEEKLY, PAUSED, DONE]);
  const {sidebar} = await mountSidebar();
  const dialog = await listOpen(sidebar);
  const rows = await rowsShown(sidebar, 3);
  await detailOpen(sidebar, 'schedule-weekly-review');

  // Single primary workspace dialog — no stacked list+detail dialogs.
  expect(sidebar.querySelectorAll('dl-schedule-dialogs dialog[open]').length).to.equal(1);
  expect(dialog.querySelector('h2')!.textContent).to.equal('Scheduled');
  expect(dialog.querySelector('#schedule-pane-title')!.textContent).to.equal('Weekly review');
  expect(rows.map((item) => item.dataset.scheduleId)).to.deep.equal(['schedule-weekly-review', 'schedule-filing-watch', 'schedule-launch']);
  expect(rows.map((item) => item.dataset.state)).to.deep.equal(['active', 'paused', 'completed']);
  // One real button a row, in the design system's navigation-list form, in its list card.
  const card = dialog.querySelector('dl-schedule-list ul')!;
  expect(card.classList.contains('dl-list-card')).to.equal(true);
  expect(card.getAttribute('role'), 'its list semantics survive a list-style of none').to.equal('list');
  for (const item of rows) {
    const button = item.querySelector('button')!;
    expect(item.tagName).to.equal('LI');
    expect(button.classList.contains('dl-nav-item') && button.classList.contains('dl-nav-item--list')).to.equal(true);
    expect(item.querySelectorAll('button').length).to.equal(1);
    // Named by both lines it shows (axe holds a name to the words on the row), so it carries no name of its own.
    expect(button.hasAttribute('aria-label') || button.hasAttribute('aria-labelledby')).to.equal(false);
  }
  expect(rowButton(sidebar, 'schedule-weekly-review').getAttribute('aria-current')).to.equal('page');
  expect(rowButton(sidebar, 'schedule-filing-watch').hasAttribute('aria-current')).to.equal(false);
  expect(rows.map((item) => text(item.querySelector('[data-name]')))).to.deep.equal(['Weekly review', 'Filing watch', 'Launch']);
  expect(text(rows[0]!.querySelector('[data-meta]'))).to.match(/^Mondays at 08:00 · Next: Mon, Jan 5, 2099, 08:00$/);
  expect(text(rows[1]!.querySelector('[data-meta]'))).to.equal('Weekdays at 07:30 · Paused');
  expect(text(rows[2]!.querySelector('[data-meta]'))).to.match(/^Once on .* · Done$/);
  // The list column carries no per-row actions, only the pinned New schedule primary CTA.
  expect(dialog.querySelector('dl-schedule-list [data-action], dl-schedule-list dl-menu') === null).to.equal(true);
  expect(text(dialog.querySelector('dl-schedule-list [data-new]'))).to.equal('New schedule');
  expect(dialog.querySelector('dl-schedule-list [data-new]')!.classList.contains('dl-btn-primary')).to.equal(true);
});

it('switches the right pane in place on a single click without stacking dialogs, and supports arrow-key roving focus', async () => {
  serving(emptyFires, [WEEKLY, PAUSED, DONE]);
  const {sidebar} = await mountSidebar();
  const dialog = await listOpen(sidebar);
  await rowsShown(sidebar, 3);
  await detailOpen(sidebar, 'schedule-weekly-review');

  const asks: ScheduleIntentDetail[] = [];
  sidebar.querySelector('dl-schedule-list')!.addEventListener('dl-schedule-intent', (event) => { asks.push(event.detail); });

  rowButton(sidebar, 'schedule-filing-watch').click();
  await detailOpen(sidebar, 'schedule-filing-watch');

  expect(asks).to.deep.equal([{intent: 'open', scheduleId: 'schedule-filing-watch', trigger: rowButton(sidebar, 'schedule-filing-watch')}]);
  expect(sidebar.querySelectorAll('dl-schedule-dialogs dialog[open]').length).to.equal(1);
  expect(dialog.querySelector('#schedule-pane-title')!.textContent).to.equal('Filing watch');
  expect(rowButton(sidebar, 'schedule-filing-watch').getAttribute('aria-current')).to.equal('page');
  expect(rowButton(sidebar, 'schedule-weekly-review').hasAttribute('aria-current')).to.equal(false);

  // Roving keyboard navigation across the left list rows.
  rowButton(sidebar, 'schedule-weekly-review').focus();
  await sendKeys({press: 'ArrowDown'});
  expect(document.activeElement === rowButton(sidebar, 'schedule-filing-watch')).to.equal(true);
  await sendKeys({press: 'End'});
  expect(document.activeElement === rowButton(sidebar, 'schedule-launch')).to.equal(true);
  await sendKeys({press: 'ArrowDown'});
  expect(document.activeElement === rowButton(sidebar, 'schedule-weekly-review')).to.equal(true);
  await sendKeys({press: 'Home'});
  expect(document.activeElement === rowButton(sidebar, 'schedule-weekly-review')).to.equal(true);
});

it('names the cadence alone for an active Schedule the server has no next slot for', async () => {
  serving(emptyFires, [wireSchedule('Weekly review', {next_fire_at: null})]);
  const {sidebar} = await mountSidebar();
  await listOpen(sidebar);
  const [row] = await rowsShown(sidebar, 1);

  expect(text(row!.querySelector('[data-meta]'))).to.equal('Mondays at 08:00');
});

it('says in one quiet sentence that nothing is scheduled, and still offers New schedule', async () => {
  serving({}, []);
  const {sidebar} = await mountSidebar();
  const dialog = await listOpen(sidebar);
  await waitFor(() => dialog.querySelector('[data-empty]') !== null);

  const note = dialog.querySelector('[data-empty]')!;
  expect([note.tagName, note.classList.contains('dl-note')]).to.deep.equal(['P', true]);
  expect(text(note)).to.equal('Nothing is scheduled yet. Ask the Agent in a chat, or add one here.');
  expect(dialog.querySelector('dl-schedule-list ul') === null).to.equal(true);
  expect(dialog.querySelector<HTMLButtonElement>('[data-new]')!.disabled).to.equal(false);
  expect(dialog.querySelector('[data-pane-empty]') !== null).to.equal(true);
});

it('says it is loading while the list is being read, with no New schedule until it has been', async () => {
  let release: (response: Response) => void = () => {};
  serving({
    'GET /web/api/schedules': () => new Promise<Response>((resolve) => { release = resolve; }),
    ...emptyFires,
  });
  const {sidebar} = await mountSidebar();
  const dialog = await listOpen(sidebar);

  expect(text(dialog.querySelector('[data-body]'))).to.equal('Loading schedules…');
  expect(dialog.querySelector('[data-empty]') === null, 'not "nothing is scheduled" before it is known').to.equal(true);
  expect(dialog.querySelector<HTMLButtonElement>('[data-new]')!.disabled).to.equal(true);
  release(scheduleList([WEEKLY]));

  await rowsShown(sidebar, 1);
  await detailOpen(sidebar, 'schedule-weekly-review');
  expect(dialog.querySelector<HTMLButtonElement>('[data-new]')!.disabled).to.equal(false);
});

it('says so when the list cannot be read and offers a retry, which reads it again', async () => {
  // The page reads it once, the dialog reads it again as it opens, and Retry is the third.
  let answers = 0;
  const api = serving({
    'GET /web/api/schedules': () => {
      answers += 1;
      return answers < 3 ? new Response('unavailable', {status: 503}) : scheduleList([WEEKLY]);
    },
    ...emptyFires,
  });
  const {sidebar, handles} = await mountSidebar();
  await waitFor(() => handles.schedules.listState === 'error');
  const dialog = await listOpen(sidebar);
  await waitFor(() => answers === 2 && dialog.querySelector('[data-failed]') !== null);

  const failed = dialog.querySelector('[data-failed]')!;
  expect([failed.tagName, failed.classList.contains('dl-note')]).to.deep.equal(['P', true]);
  expect(text(failed)).to.equal('Could not load schedules. Retry');
  expect(dialog.querySelector<HTMLButtonElement>('[data-new]')!.disabled).to.equal(true);
  const retry = buttonNamed(failed as HTMLElement, 'Retry')!;
  expect(retry.classList.contains('dl-text-action')).to.equal(true);
  retry.click();

  await rowsShown(sidebar, 1);
  await detailOpen(sidebar, 'schedule-weekly-review');
  expect(answers).to.equal(3);
  expect(api.unexpected).to.deep.equal([]);
});

it('reads the list itself when the workspace opens before anything has', async () => {
  serving(emptyFires, [WEEKLY, PAUSED]);
  const dialogs = document.createElement('dl-schedule-dialogs') as DlScheduleDialogs;
  dialogs.handles = createAppHandles();
  document.body.append(dialogs);
  expect(dialogs.handles.schedules.listState).to.equal('idle');

  void dialogs.handle({intent: 'list', scheduleId: null, trigger: null});

  await waitFor(() => dialogs.querySelectorAll('dl-schedule-list [data-schedule-id]').length === 2);
  expect(dialogs.handles.schedules.listState).to.equal('ready');
});

it('opens directly on a named Schedule when asked from outside (such as Notices)', async () => {
  serving(emptyFires, [WEEKLY, PAUSED]);
  const {sidebar} = await mountSidebar();
  const dialogs = sidebar.querySelector<DlScheduleDialogs>('dl-schedule-dialogs')!;

  await dialogs.handle({intent: 'open', scheduleId: 'schedule-filing-watch', trigger: null});
  const dialog = await detailOpen(sidebar, 'schedule-filing-watch');

  expect(dialog.querySelector('#schedule-pane-title')!.textContent).to.equal('Filing watch');
  expect(dialog.querySelector('[data-level]')!.getAttribute('data-level')).to.equal('pane');
  expect(rowButton(sidebar, 'schedule-filing-watch').getAttribute('aria-current')).to.equal('page');
});

it('follows the store while it is open: a Schedule the Agent adds appears at once, one that is deleted goes, and the rows that stay are the same buttons', async () => {
  let current = [WEEKLY];
  serving({'GET /web/api/schedules': () => scheduleList(current), ...emptyFires});
  const {sidebar, handles} = await mountSidebar();
  const dialog = await listOpen(sidebar);
  const [first] = await rowsShown(sidebar, 1);
  const button = first!.querySelector('button')!;
  button.focus();
  const count = () => text(sidebar.querySelector('#scheduled-btn'));
  await waitFor(() => count() === 'Scheduled 1');

  current = [WEEKLY, PAUSED];
  await handles.schedules.refresh();
  const rows = await rowsShown(sidebar, 2);
  expect(rows.map((item) => item.dataset.scheduleId)).to.deep.equal(['schedule-weekly-review', 'schedule-filing-watch']);
  expect(rows[0]!.querySelector('button') === button, 'the row that was there is still its own button').to.equal(true);
  expect(document.activeElement === button, 'and keeps focus').to.equal(true);
  await waitFor(() => count() === 'Scheduled 2');

  current = [PAUSED];
  await handles.schedules.refresh();
  const left = await rowsShown(sidebar, 1);
  expect(left[0]!.dataset.scheduleId).to.equal('schedule-filing-watch');
  await detailOpen(sidebar, 'schedule-filing-watch');

  current = [];
  await handles.schedules.refresh();
  await waitFor(() => dialog.querySelector('[data-empty]') !== null);
  expect(dialog.open).to.equal(true);
});

it('tells a reader who is not looking how many there are, and tells them again when the count changes under them', async () => {
  let current = [WEEKLY, PAUSED];
  serving({'GET /web/api/schedules': () => scheduleList(current), ...emptyFires});
  const {sidebar, handles} = await mountSidebar();
  const dialog = await listOpen(sidebar);
  await rowsShown(sidebar, 2);
  const line = dialog.querySelector<HTMLElement>('[data-count-status]')!;

  expect([line.getAttribute('role'), line.classList.contains('dl-sr-only')]).to.deep.equal(['status', true]);
  expect(text(line)).to.equal('2 schedules');
  current = [WEEKLY, PAUSED, DONE];
  await handles.schedules.refresh();
  await waitFor(() => text(line) === '3 schedules');
  current = [DONE];
  await handles.schedules.refresh();
  await waitFor(() => text(line) === '1 schedule');
  current = [];
  await handles.schedules.refresh();
  await waitFor(() => text(line) === 'No schedules');
  expect(line === dialog.querySelector('[data-count-status]'), 'one line, updated in place, which is what a screen reader listens for').to.equal(true);
});

it('keeps focus in the list when the row that had it goes: on the first row left, or on New schedule when none is', async () => {
  serving(emptyFires, [WEEKLY, PAUSED]);
  const {sidebar, handles} = await mountSidebar();
  const dialog = await listOpen(sidebar);
  await rowsShown(sidebar, 2);

  rowButton(sidebar, 'schedule-filing-watch').focus();
  handles.schedules.drop('schedule-filing-watch');
  await waitFor(() => document.activeElement === rowButton(sidebar, 'schedule-weekly-review'));

  handles.schedules.drop('schedule-weekly-review');
  await waitFor(() => document.activeElement === dialog.querySelector('[data-new]'));
});

it('leaves focus alone when a row that is not the one it is on goes', async () => {
  serving(emptyFires, [WEEKLY, PAUSED]);
  const {sidebar, handles} = await mountSidebar();
  await listOpen(sidebar);
  await rowsShown(sidebar, 2);

  rowButton(sidebar, 'schedule-weekly-review').focus();
  handles.schedules.drop('schedule-filing-watch');
  await rowsShown(sidebar, 1);

  expect(document.activeElement === rowButton(sidebar, 'schedule-weekly-review')).to.equal(true);
});

it('reads the list again each time it opens, so a tab left open shows what the Agent has made since', async () => {
  let current = [WEEKLY];
  serving({'GET /web/api/schedules': () => scheduleList(current), ...emptyFires});
  const {sidebar} = await mountSidebar();
  const dialog = await listOpen(sidebar);
  await rowsShown(sidebar, 1);
  dialog.querySelector<HTMLElement>('[data-close]')!.click();
  await waitFor(() => !dialog.open && document.activeElement === sidebar.querySelector('#scheduled-btn'));

  current = [WEEKLY, PAUSED];
  await listOpen(sidebar);

  await rowsShown(sidebar, 2);
});

it('closes the whole Scheduled workspace on one Close click or Escape in Detail, and cancels inline Form on Escape without closing the workspace', async () => {
  serving({
    ...emptyFires,
    'POST /web/api/schedules/preview': () => Response.json({zone: 'Europe/Stockholm', slots: []}),
  }, [WEEKLY, PAUSED]);
  const {sidebar} = await mountSidebar();
  const dialog = sidebar.querySelector<HTMLDialogElement>('#schedules-dialog')!;
  await press(sidebar.querySelector('#scheduled-btn')!);
  await waitFor(() => dialog.open);
  await rowsShown(sidebar, 2);
  await detailOpen(sidebar, 'schedule-weekly-review');

  // Open inline New schedule form in the right pane; still only one dialog open.
  const add = dialog.querySelector<HTMLButtonElement>('[data-new]')!;
  add.scrollIntoView({block: 'center'});
  await press(add);
  await formOpen(sidebar);
  expect(sidebar.querySelectorAll('dl-schedule-dialogs dialog[open]').length).to.equal(1);
  expect(dialog.querySelector('#schedule-pane-title')!.textContent).to.equal('New schedule');

  // Escape in Form mode cancels the form and keeps the workspace open, returning focus to New schedule.
  await sendKeys({press: 'Escape'});
  await waitFor(() => dialog.querySelector('dl-schedule-form') === null);
  expect(dialog.open).to.equal(true);
  await waitFor(() => document.activeElement === add);

  // Escape in Detail mode closes the entire workspace and returns focus to #scheduled-btn.
  await sendKeys({press: 'Escape'});
  await waitFor(() => !dialog.open && document.activeElement === sidebar.querySelector('#scheduled-btn'));

  // One Close click also closes the entire workspace even while in Form mode.
  await press(sidebar.querySelector('#scheduled-btn')!);
  await waitFor(() => dialog.open);
  await detailOpen(sidebar, 'schedule-weekly-review');
  dialog.querySelector<HTMLButtonElement>('dl-schedule-detail [data-action="edit"]')!.click();
  await formOpen(sidebar);
  dialog.querySelector<HTMLElement>('[data-close]')!.click();
  await waitFor(() => !dialog.open && document.activeElement === sidebar.querySelector('#scheduled-btn'));
});

it('orders non-completed schedules ahead of completed ones while preserving relative server order and auto-selecting the first displayed row', async () => {
  const doneFirst = wireSchedule('Old release', {state: 'completed', cron: null, at: '2026-11-01T07:00:00Z', next_fire_at: null});
  const doneSecond = wireSchedule('Launch', {state: 'completed', cron: null, at: '2026-12-01T07:00:00Z', next_fire_at: null});
  serving({
    ...emptyFires,
    'GET /web/api/schedules/schedule-old-release/fires': () => Response.json({fires: [], next_cursor: null}),
  }, [doneFirst, PAUSED, doneSecond, WEEKLY]);
  const {sidebar, handles} = await mountSidebar();
  const dialog = await listOpen(sidebar);
  const rows = await rowsShown(sidebar, 4);

  expect(rows.map((item) => item.dataset.scheduleId)).to.deep.equal([
    'schedule-filing-watch',
    'schedule-weekly-review',
    'schedule-old-release',
    'schedule-launch',
  ]);
  await detailOpen(sidebar, 'schedule-filing-watch');
  expect(dialog.querySelector('#schedule-pane-title')!.textContent).to.equal('Filing watch');

  // Dropping the selected row advances to the next item in displayed order (Weekly review, then Old release).
  handles.schedules.drop('schedule-filing-watch');
  await detailOpen(sidebar, 'schedule-weekly-review');
  handles.schedules.drop('schedule-weekly-review');
  await detailOpen(sidebar, 'schedule-old-release');
});

it('offers Clear done when completed schedules exist, confirms with count, deletes them, and reports one toast (including partial failures)', async () => {
  const doneOne = wireSchedule('Old release', {state: 'completed', cron: null, at: '2026-11-01T07:00:00Z', next_fire_at: null});
  const doneTwo = wireSchedule('Launch', {state: 'completed', cron: null, at: '2026-12-01T07:00:00Z', next_fire_at: null});
  const api = serving({
    ...emptyFires,
    'GET /web/api/schedules/schedule-old-release/fires': () => Response.json({fires: [], next_cursor: null}),
    'DELETE /web/api/schedules/schedule-old-release': () => new Response(null, {status: 204}),
    'DELETE /web/api/schedules/schedule-launch': () => new Response(null, {status: 204}),
  }, [WEEKLY, doneOne, doneTwo]);
  const {sidebar, shell} = await mountSidebar();
  const dialog = await listOpen(sidebar);
  await rowsShown(sidebar, 3);

  const clearBtn = dialog.querySelector<HTMLButtonElement>('dl-schedule-list [data-clear-done]')!;
  expect(clearBtn.classList.contains('dl-text-action')).to.equal(true);
  expect(text(clearBtn)).to.equal('Clear done');

  // Cancel leaves completed schedules intact.
  const confirm = dialog.querySelector<HTMLDialogElement>('#schedule-delete-dialog')!;
  clearBtn.click();
  await waitFor(() => confirm.open);
  expect(text(confirm.querySelector('#schedule-delete-title'))).to.equal('Clear 2 completed schedules?');
  expect(text(confirm.querySelector('p'))).to.equal('This deletes their schedule records and run logs. The conversations their runs wrote stay.');
  confirm.querySelector<HTMLButtonElement>('button[value=cancel]')!.click();
  await waitFor(() => !confirm.open);
  expect(dialog.querySelectorAll('dl-schedule-list [data-schedule-id]').length).to.equal(3);

  // Confirm clears all completed schedules and hides Clear done.
  clearBtn.click();
  await waitFor(() => confirm.open);
  confirm.querySelector<HTMLButtonElement>('button[value=delete]')!.click();
  await waitFor(() => !confirm.open);
  await rowsShown(sidebar, 1);
  expect(asked(api, 'DELETE', '/web/api/schedules/schedule-old-release')).to.have.length(1);
  expect(asked(api, 'DELETE', '/web/api/schedules/schedule-launch')).to.have.length(1);
  expect(dialog.querySelector('dl-schedule-list [data-clear-done]') === null).to.equal(true);
  await waitFor(() => noticeOf(shell) === 'Cleared 2 completed schedules.');
  document.body.replaceChildren();

  // Partial failure reports cleared and failed counts as an error toast.
  serving({
    ...emptyFires,
    'GET /web/api/schedules/schedule-old-release/fires': () => Response.json({fires: [], next_cursor: null}),
    'DELETE /web/api/schedules/schedule-old-release': () => new Response(null, {status: 204}),
    'DELETE /web/api/schedules/schedule-launch': () => new Response('boom', {status: 500}),
  }, [WEEKLY, doneOne, doneTwo]);
  const partial = await mountSidebar();
  const partialDialog = await listOpen(partial.sidebar);
  await rowsShown(partial.sidebar, 3);
  partialDialog.querySelector<HTMLButtonElement>('dl-schedule-list [data-clear-done]')!.click();
  const partialConfirm = partialDialog.querySelector<HTMLDialogElement>('#schedule-delete-dialog')!;
  await waitFor(() => partialConfirm.open);
  partialConfirm.querySelector<HTMLButtonElement>('button[value=delete]')!.click();
  await waitFor(() => !partialConfirm.open);
  await rowsShown(partial.sidebar, 2);
  await waitFor(() => noticeOf(partial.shell, 'error') === 'Cleared 1 completed; 1 failed.');
});

it('supports Select mode with label+checkbox rows, Select all/Deselect all, pruning, bulk Pause/Resume/Delete, and reset on close', async () => {
  const secondActive = wireSchedule('Daily digest', {cron: '0 9 * * *'});
  const secondPaused = wireSchedule('Nightly check', {state: 'paused', next_fire_at: null, cron: '0 22 * * *'});
  let current = [WEEKLY, secondActive, PAUSED, secondPaused, DONE];
  let failSecondActivePause = false;
  const api = serving({
    ...emptyFires,
    'GET /web/api/schedules': () => scheduleList(current),
    'GET /web/api/schedules/schedule-daily-digest/fires': () => Response.json({fires: [], next_cursor: null}),
    'GET /web/api/schedules/schedule-nightly-check/fires': () => Response.json({fires: [], next_cursor: null}),
    'POST /web/api/schedules/schedule-weekly-review/pause': () => Response.json({...WEEKLY, state: 'paused', next_fire_at: null}),
    'POST /web/api/schedules/schedule-daily-digest/pause': () => (
      failSecondActivePause
        ? new Response('server error', {status: 500})
        : Response.json({...secondActive, state: 'paused', next_fire_at: null})
    ),
    'POST /web/api/schedules/schedule-filing-watch/resume': () => Response.json({...PAUSED, state: 'active'}),
    'POST /web/api/schedules/schedule-nightly-check/resume': () => Response.json({...secondPaused, state: 'active'}),
    'DELETE /web/api/schedules/schedule-weekly-review': () => {
      current = current.filter((item) => item.schedule_id !== 'schedule-weekly-review');
      return new Response(null, {status: 204});
    },
    'DELETE /web/api/schedules/schedule-launch': () => {
      current = current.filter((item) => item.schedule_id !== 'schedule-launch');
      return new Response(null, {status: 204});
    },
  });
  const {sidebar, shell, handles} = await mountSidebar();
  const dialog = await listOpen(sidebar);
  await rowsShown(sidebar, 5);

  const selectToggle = dialog.querySelector<HTMLButtonElement>('dl-schedule-list [data-select-toggle]')!;
  expect(selectToggle.classList.contains('dl-text-action')).to.equal(true);
  expect(text(selectToggle)).to.equal('Select');
  selectToggle.click();

  // Header swaps to Select all + Cancel, Clear done is hidden, footer swaps to .dl-bulk-bar, rows become labels with checkboxes.
  await waitFor(() => dialog.querySelector('dl-schedule-list [data-bulk-bar]') !== null);
  expect(dialog.querySelector('dl-schedule-list [data-clear-done]') === null).to.equal(true);
  expect(dialog.querySelector('dl-schedule-list [data-select-toggle]') === null).to.equal(true);
  expect(dialog.querySelector('dl-schedule-list [data-new]') === null).to.equal(true);
  expect(text(dialog.querySelector('dl-schedule-list [data-select-all]'))).to.equal('Select all');
  expect(text(dialog.querySelector('dl-schedule-list [data-select-cancel]'))).to.equal('Cancel');
  expect(text(dialog.querySelector('dl-schedule-list [data-bulk-count]'))).to.equal('0 selected');
  expect(dialog.querySelector('dl-schedule-list [data-bulk-pause]') === null).to.equal(true);
  expect(dialog.querySelector('dl-schedule-list [data-bulk-resume]') === null).to.equal(true);
  expect(dialog.querySelector<HTMLButtonElement>('dl-schedule-list [data-bulk-delete]')!.disabled).to.equal(true);

  const rows = [...dialog.querySelectorAll<HTMLElement>('dl-schedule-list [data-schedule-id]')];
  for (const item of rows) {
    const label = item.querySelector('label')!;
    const checkbox = label.querySelector<HTMLInputElement>('input[type="checkbox"]')!;
    expect(item.querySelector('button') === null, 'no button wrapping checkbox in select mode').to.equal(true);
    expect(label.classList.contains('dl-nav-item') && label.classList.contains('dl-nav-item--list')).to.equal(true);
    expect(checkbox.classList.contains('dl-checkbox')).to.equal(true);
  }

  // Select all -> Deselect all.
  const selectAll = dialog.querySelector<HTMLButtonElement>('dl-schedule-list [data-select-all]')!;
  selectAll.click();
  await waitFor(() => text(dialog.querySelector('dl-schedule-list [data-bulk-count]')) === '5 selected');
  expect(text(selectAll)).to.equal('Deselect all');
  expect(dialog.querySelector('dl-schedule-list [data-bulk-pause]') !== null).to.equal(true);
  expect(dialog.querySelector('dl-schedule-list [data-bulk-resume]') !== null).to.equal(true);
  expect(dialog.querySelector<HTMLButtonElement>('dl-schedule-list [data-bulk-delete]')!.disabled).to.equal(false);
  selectAll.click();
  await waitFor(() => text(dialog.querySelector('dl-schedule-list [data-bulk-count]')) === '0 selected');
  expect(text(selectAll)).to.equal('Select all');

  const check = (id: string): void => {
    dialog.querySelector<HTMLInputElement>(`dl-schedule-list [data-schedule-id="${id}"] input[type="checkbox"]`)!.click();
  };

  // Partial failure on bulk Pause keeps only the failed item selected.
  failSecondActivePause = true;
  check('schedule-weekly-review');
  check('schedule-daily-digest');
  await waitFor(() => text(dialog.querySelector('dl-schedule-list [data-bulk-count]')) === '2 selected');
  expect(dialog.querySelector('dl-schedule-list [data-bulk-resume]') === null).to.equal(true);
  dialog.querySelector<HTMLButtonElement>('dl-schedule-list [data-bulk-pause]')!.click();
  await waitFor(() => noticeOf(shell, 'error') === 'Paused 1; 1 failed.');
  await waitFor(() => text(dialog.querySelector('dl-schedule-list [data-bulk-count]')) === '1 selected');
  expect(dialog.querySelector<HTMLInputElement>('dl-schedule-list [data-schedule-id="schedule-daily-digest"] input[type="checkbox"]')!.checked).to.equal(true);
  expect(dialog.querySelector<HTMLInputElement>('dl-schedule-list [data-schedule-id="schedule-weekly-review"] input[type="checkbox"]')!.checked).to.equal(false);

  // Retry bulk Pause now succeeds and exits select mode cleanly.
  failSecondActivePause = false;
  dialog.querySelector<HTMLButtonElement>('dl-schedule-list [data-bulk-pause]')!.click();
  await waitFor(() => noticeOf(shell) === 'Paused 1 schedule.');
  await waitFor(() => dialog.querySelector('dl-schedule-list [data-bulk-bar]') === null);
  expect(dialog.querySelector('dl-schedule-list [data-new]') !== null).to.equal(true);

  // Bulk Resume across 2 paused schedules.
  dialog.querySelector<HTMLButtonElement>('dl-schedule-list [data-select-toggle]')!.click();
  await waitFor(() => dialog.querySelector('dl-schedule-list [data-bulk-bar]') !== null);
  check('schedule-filing-watch');
  check('schedule-nightly-check');
  await waitFor(() => dialog.querySelector('dl-schedule-list [data-bulk-resume]') !== null);
  dialog.querySelector<HTMLButtonElement>('dl-schedule-list [data-bulk-resume]')!.click();
  await waitFor(() => noticeOf(shell) === 'Resumed 2 schedules.');
  await waitFor(() => dialog.querySelector('dl-schedule-list [data-bulk-bar]') === null);

  // Automatic pruning when a checked schedule disappears from store, then Bulk Delete with one confirmation.
  dialog.querySelector<HTMLButtonElement>('dl-schedule-list [data-select-toggle]')!.click();
  await waitFor(() => dialog.querySelector('dl-schedule-list [data-bulk-bar]') !== null);
  check('schedule-weekly-review');
  check('schedule-daily-digest');
  check('schedule-launch');
  await waitFor(() => text(dialog.querySelector('dl-schedule-list [data-bulk-count]')) === '3 selected');
  current = current.filter((item) => item.schedule_id !== 'schedule-daily-digest');
  handles.schedules.drop('schedule-daily-digest');
  await waitFor(() => text(dialog.querySelector('dl-schedule-list [data-bulk-count]')) === '2 selected');

  dialog.querySelector<HTMLButtonElement>('dl-schedule-list [data-bulk-delete]')!.click();
  const confirm = dialog.querySelector<HTMLDialogElement>('#schedule-delete-dialog')!;
  await waitFor(() => confirm.open);
  expect(text(confirm.querySelector('#schedule-delete-title'))).to.equal('Delete 2 schedules?');
  confirm.querySelector<HTMLButtonElement>('button[value=delete]')!.click();
  await waitFor(() => !confirm.open);
  await waitFor(() => noticeOf(shell) === 'Deleted 2 schedules.');
  await waitFor(() => dialog.querySelector('dl-schedule-list [data-bulk-bar]') === null);
  expect(asked(api, 'DELETE', '/web/api/schedules/schedule-weekly-review')).to.have.length(1);
  expect(asked(api, 'DELETE', '/web/api/schedules/schedule-launch')).to.have.length(1);

  // Closing the Scheduled dialog while in select mode resets select mode cleanly.
  dialog.querySelector<HTMLButtonElement>('dl-schedule-list [data-select-toggle]')!.click();
  await waitFor(() => dialog.querySelector('dl-schedule-list [data-bulk-bar]') !== null);
  dialog.querySelector<HTMLElement>('[data-close]')!.click();
  await waitFor(() => !dialog.open);
  await listOpen(sidebar);
  await rowsShown(sidebar, 2);
  expect(dialog.querySelector('dl-schedule-list [data-bulk-bar]') === null).to.equal(true);
  expect(dialog.querySelector('dl-schedule-list [data-new]') !== null).to.equal(true);
});
