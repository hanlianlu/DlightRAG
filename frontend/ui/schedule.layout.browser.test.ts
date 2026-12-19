// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** What the shipped stylesheets do with the Scheduled row and the single-modal Master-Detail Scheduled workspace:
 * the row stands on the nav column with New chat and Settings; on desktop the list and detail/form sit side by side
 * inside the Settings-sized modal with independent scrolling and pinned footers; on a phone the same dialog becomes
 * a full-screen two-level flow (list, then pane with Back). */

import {expect} from '@esm-bundle/chai';
import {sendMouse, setViewport} from '@web/test-runner-commands';
import dialogStyles from '../styles/schedule-dialogs.module.css';
import {seriousViolations} from '../testing/axe.ts';
import {waitFor} from '../testing/dom.ts';
import {
  choose,
  detailOpen,
  field,
  listOpen,
  mountSidebar,
  newFormOpen,
  rowButton,
  rowsShown,
  serving,
  useWorkspaces,
  wireFire,
  wireSchedule,
} from '../testing/schedules.ts';

const originalFetch = window.fetch;

afterEach(() => {
  window.fetch = originalFetch;
  document.body.replaceChildren();
  document.body.className = '';
});

const LONG = 'Quarterly review of the supplier portal, its delivery commitments and the open contract disputes';
const visible = (element: Element): boolean => element.getClientRects().length > 0;

it('stands the Scheduled row on the column of New chat and Settings, pill and icon alike, as tall as they are, with its count at the end', async () => {
  await setViewport({width: 1400, height: 900});
  serving({
    'GET /web/api/conversations': () => Response.json({items: [{
      conversation_id: 'c1', title: 'Research notes', created_at: '2026-01-01T00:00:00Z', updated_at: '2026-01-01T00:00:00Z',
    }], next_cursor: null}),
  }, [wireSchedule('Weekly review'), wireSchedule('Filing watch')]);
  const column = document.createElement('div');
  column.style.cssText = 'height: 640px; position: relative; width: 280px;';
  document.body.append(column);
  const {sidebar, handles} = await mountSidebar(column);
  await handles.conversations.loadList();
  await waitFor(() => sidebar.querySelector('#scheduled-btn [data-count]') !== null);
  await waitFor(() => sidebar.querySelector('dl-conversation-list .conversation-select') !== null);
  const scheduled = sidebar.querySelector<HTMLElement>('#scheduled-btn')!;

  const textLeft = (element: Element): number => {
    const range = document.createRange();
    range.selectNodeContents(element);
    return range.getBoundingClientRect().left;
  };
  // The pills start on one edge, and a row's control starts on its tint's edge, not inside it.
  const conversationRow = sidebar.querySelector('dl-conversation-list .conversation-row')!.getBoundingClientRect().left;
  for (const [name, left] of [
    ['New chat', sidebar.querySelector('#new-conversation-btn')!.getBoundingClientRect().left],
    ['Scheduled', scheduled.getBoundingClientRect().left],
    ['Settings', sidebar.querySelector('#settings-btn')!.getBoundingClientRect().left],
    ['a conversation\'s control', sidebar.querySelector('dl-conversation-list .conversation-select')!.getBoundingClientRect().left],
  ] as const) {
    expect(left, `${name} starts at a conversation row's edge`).to.be.closeTo(conversationRow, 0.5);
  }
  // It and Settings are the column's two nav rows, so they end on one edge too, and stand one control high.
  expect(scheduled.getBoundingClientRect().right, 'Scheduled ends where Settings does')
    .to.be.closeTo(sidebar.querySelector('#settings-btn')!.getBoundingClientRect().right, 0.5);
  expect(scheduled.getBoundingClientRect().height, 'as tall as Settings')
    .to.be.closeTo(sidebar.querySelector('#settings-btn')!.getBoundingClientRect().height, 0.5);

  const title = textLeft(sidebar.querySelector('dl-conversation-list .conversation-select')!);
  for (const [name, left] of [
    ['New chat icon', sidebar.querySelector('#new-conversation-btn .dl-icon')!.getBoundingClientRect().left],
    ['Scheduled icon', scheduled.querySelector('.dl-icon')!.getBoundingClientRect().left],
    ['Settings icon', sidebar.querySelector('#settings-btn .dl-icon')!.getBoundingClientRect().left],
    ['Recents label', textLeft(sidebar.querySelector('.dl-nav-group-label')!)],
  ] as const) {
    expect(left, `${name} starts where a conversation's title does`).to.be.closeTo(title, 0.5);
  }

  // The count stands inside the pill at its end, and the marks are drawn, not text glyphs.
  const count = scheduled.querySelector('[data-count]')!.getBoundingClientRect();
  expect(count.right).to.be.at.most(scheduled.getBoundingClientRect().right + 0.5);
  expect(count.left).to.be.greaterThan(textLeft(scheduled.querySelector('.dl-nav-item-label')!));
  expect(sidebar.textContent).not.to.contain('•••');
});

it('lays the Schedules workspace as a Settings-sized Master-Detail dialog on desktop, with rows at least a control high and long names wrapping inside', async () => {
  await setViewport({width: 1400, height: 900});
  const first = wireSchedule(LONG);
  serving({
    [`GET /web/api/schedules/${first.schedule_id}/fires`]: () => Response.json({fires: [], next_cursor: null}),
  }, [first, wireSchedule('Filing watch', {state: 'paused', next_fire_at: null}), wireSchedule('Launch')]);
  const {sidebar} = await mountSidebar();
  const dialog = await listOpen(sidebar);
  const rows = await rowsShown(sidebar, 3);
  await detailOpen(sidebar, first.schedule_id);
  const control = dialog.querySelector('[data-new]')!.getBoundingClientRect().height;
  const listCol = dialog.querySelector('dl-schedule-list')!.getBoundingClientRect();
  const pane = dialog.querySelector('[role="region"]')!.getBoundingClientRect();
  const list = dialog.querySelector('.dl-list-card')!.getBoundingClientRect();

  // Matches .settings-dialog width (55rem = 880px) with left list and right pane side by side.
  expect(dialog.getBoundingClientRect().width, 'a workspace dialog of 55rem (880px), matching Settings').to.be.closeTo(880, 1);
  expect(listCol.right, 'list column sits beside the right pane').to.be.closeTo(pane.left, 1);
  expect(visible(dialog.querySelector('[data-back]')!), 'Back is hidden on desktop').to.equal(false);
  expect(visible(rows[0]!.querySelector('.dl-nav-item-disclosure')!), 'disclosure chevron is hidden on desktop').to.equal(false);

  for (const row of rows) {
    const box = row.getBoundingClientRect();
    expect(box.height, 'at least the control height').to.be.at.least(control - 0.5);
    expect(box.width, 'a row fills the list').to.be.closeTo(list.width - 2, 1.5);
    expect(row.querySelector('button')!.scrollWidth, 'nothing spills out of the row').to.be.at.most(row.clientWidth + 1);
  }
  // A hairline between rows, none above the first or under the last, and the list clips its rows' corners.
  expect(rows.map((row) => getComputedStyle(row).borderTopWidth)).to.deep.equal(['0px', '1px', '1px']);
  expect(getComputedStyle(dialog.querySelector('.dl-list-card')!).overflow).to.equal('clip');
  // The name is the first line and the cadence the second, under it.
  const name = rows[0]!.querySelector('[data-name]')!.getBoundingClientRect();
  const meta = rows[0]!.querySelector('[data-meta]')!.getBoundingClientRect();
  expect(meta.top).to.be.at.least(name.bottom - 0.5);
  expect(rows[0]!.getBoundingClientRect().height, 'a long name makes its row taller, not wider').to.be.greaterThan(rows[2]!.getBoundingClientRect().height);
  // First row is auto-selected; hover tints an unselected row, and keyboard focus draws the ring on it.
  expect(getComputedStyle(rows[0]!.querySelector('button')!).backgroundColor).not.to.equal('rgba(0, 0, 0, 0)');
  const button = rows[1]!.querySelector('button')!;
  const box = button.getBoundingClientRect();
  expect(getComputedStyle(button).backgroundColor).to.equal('rgba(0, 0, 0, 0)');
  await sendMouse({type: 'move', position: [Math.round(box.left + box.width / 2), Math.round(box.top + box.height / 2)]});
  await waitFor(() => getComputedStyle(button).backgroundColor !== 'rgba(0, 0, 0, 0)');
  button.focus();
  expect(getComputedStyle(button).outlineStyle).to.equal('solid');

  // Top-right Close button stays clear of the pane title.
  const titleBox = dialog.querySelector('#schedule-pane-title')!.getBoundingClientRect();
  const closeBox = dialog.querySelector('[data-close]')!.getBoundingClientRect();
  expect(titleBox.right, 'pane title clears the pinned Close button').to.be.at.most(closeBox.left + 0.5);
});

it('scrolls 30 schedules in the left list with New schedule pinned, and scrolls a long detail independently in the right pane', async () => {
  await setViewport({width: 1400, height: 520});
  const schedules = Array.from({length: 30}, (_, index) => wireSchedule(`Schedule number ${index + 1}`, {
    prompt: Array.from({length: 10}, (_, line) => `Instruction line ${line + 1} for review.`).join('\n'),
  }));
  const manyFires = Array.from({length: 15}, (_, index) => wireFire(`f-${index}`, `2099-01-${String(index + 1).padStart(2, '0')}T07:00:00Z`, 'succeeded'));
  serving({
    'GET /web/api/schedules/schedule-schedule-number-1/fires': () => Response.json({fires: manyFires, next_cursor: null}),
  }, schedules);
  const {sidebar} = await mountSidebar();
  const dialog = await listOpen(sidebar);
  await rowsShown(sidebar, 30);
  await detailOpen(sidebar, 'schedule-schedule-number-1');
  await waitFor(() => dialog.querySelectorAll('[data-fire]').length === 15);

  const listBody = dialog.querySelector<HTMLElement>('dl-schedule-list [data-body]')!;
  const listFooter = dialog.querySelector<HTMLElement>('[data-list-footer]')!;
  const paneBody = dialog.querySelector<HTMLElement>('[data-pane-body]')!;
  const paneHeader = dialog.querySelector<HTMLElement>('#schedule-pane-title')!;
  const closeBtn = dialog.querySelector<HTMLElement>('[data-close]')!;
  const box = dialog.getBoundingClientRect();

  expect(box.top).to.be.at.least(0);
  expect(box.bottom).to.be.at.most(window.innerHeight);
  expect(getComputedStyle(listBody).overflowY).to.equal('auto');
  expect(listBody.scrollHeight, 'the list is taller than its window').to.be.greaterThan(listBody.clientHeight);
  expect(listBody.scrollWidth).to.be.at.most(listBody.clientWidth + 1);
  const footerBefore = listFooter.getBoundingClientRect();
  expect(footerBefore.bottom).to.be.at.most(box.bottom + 0.5);
  listBody.scrollTop = listBody.scrollHeight;
  expect(listBody.scrollTop, 'the left list body scrolled').to.be.greaterThan(0);
  expect(listFooter.getBoundingClientRect().top, 'the left footer stayed pinned').to.be.closeTo(footerBefore.top, 0.5);
  expect(paneBody.scrollTop, 'scrolling the left list did not scroll the right pane').to.equal(0);

  // Right pane scrolls independently while pane header and Close stay pinned.
  expect(paneBody.scrollHeight, 'the detail pane is taller than its window').to.be.greaterThan(paneBody.clientHeight);
  const headerBefore = paneHeader.getBoundingClientRect();
  const closeBefore = closeBtn.getBoundingClientRect();
  paneBody.scrollTop = paneBody.scrollHeight;
  expect(paneBody.scrollTop, 'the right pane body scrolled').to.be.greaterThan(0);
  expect(paneHeader.getBoundingClientRect().top, 'pane header stayed pinned').to.be.closeTo(headerBefore.top, 0.5);
  expect(closeBtn.getBoundingClientRect().top, 'Close button stayed pinned').to.be.closeTo(closeBefore.top, 0.5);
  expect(dialog.scrollTop).to.equal(0);
});

it('fits a phone as a full-screen two-level flow: opens at list, taps a row into pane with Back, Back returns to list, and Close exits', async () => {
  await setViewport({width: 360, height: 640});
  const first = wireSchedule(LONG);
  const second = wireSchedule('Filing watch', {state: 'paused', next_fire_at: null});
  serving({
    [`GET /web/api/schedules/${first.schedule_id}/fires`]: () => Response.json({fires: [], next_cursor: null}),
    [`GET /web/api/schedules/${second.schedule_id}/fires`]: () => Response.json({fires: [], next_cursor: null}),
  }, [first, second]);
  const {sidebar} = await mountSidebar();
  const dialog = await listOpen(sidebar);
  const rows = await rowsShown(sidebar, 2);

  const box = dialog.getBoundingClientRect();
  expect(box.left).to.be.closeTo(0, 0.5);
  expect(box.width).to.be.closeTo(window.innerWidth, 1);
  expect(box.height).to.be.closeTo(window.innerHeight, 1);

  const frame = dialog.querySelector('[data-level]')!;
  const listCol = dialog.querySelector('dl-schedule-list')!;
  const pane = dialog.querySelector('[role="region"]')!;
  expect(frame.getAttribute('data-level')).to.equal('list');
  expect(visible(listCol)).to.equal(true);
  expect(visible(pane)).to.equal(false);
  expect(rows.some((row) => row.querySelector('button')!.hasAttribute('aria-current'))).to.equal(false);
  expect(visible(rows[0]!.querySelector('.dl-nav-item-disclosure')!), 'disclosure chevron shows on mobile').to.equal(true);

  const body = dialog.querySelector<HTMLElement>('dl-schedule-list [data-body]')!;
  expect(body.scrollWidth).to.be.at.most(body.clientWidth + 1);

  // Tap row -> transitions to data-level="pane" with Back visible and pane title focused.
  rowButton(sidebar, second.schedule_id).click();
  await detailOpen(sidebar, second.schedule_id);
  expect(frame.getAttribute('data-level')).to.equal('pane');
  expect(visible(listCol)).to.equal(false);
  expect(visible(pane)).to.equal(true);
  const back = dialog.querySelector<HTMLElement>('[data-back]')!;
  expect(visible(back)).to.equal(true);
  await waitFor(() => document.activeElement === dialog.querySelector('#schedule-pane-title'));

  // Tap Back -> returns to data-level="list" and focuses the row we left.
  back.click();
  await waitFor(() => frame.getAttribute('data-level') === 'list');
  expect(visible(listCol)).to.equal(true);
  expect(visible(pane)).to.equal(false);
  await waitFor(() => document.activeElement === rowButton(sidebar, second.schedule_id));

  // Tap row again, then one click on Close exits the workspace completely.
  rowButton(sidebar, first.schedule_id).click();
  await detailOpen(sidebar, first.schedule_id);
  dialog.querySelector<HTMLElement>('[data-close]')!.click();
  await waitFor(() => !dialog.open);
});

it('lays the frequency as a row of chips, and the controls it needs on a line under it at the one control height', async () => {
  await setViewport({width: 1400, height: 900});
  serving({'POST /web/api/schedules/preview': () => Response.json({zone: 'UTC', slots: []})}, []);
  const {sidebar, handles} = await mountSidebar();
  useWorkspaces(handles, ['alpha'], ['alpha']);
  const dialog = await newFormOpen(sidebar);
  const plain = field(dialog, 'name').getBoundingClientRect().height;
  const chips = field<HTMLElement>(dialog, 'frequency');

  const row = [...chips.querySelectorAll<HTMLElement>('.dl-chip')].map((chip) => chip.getBoundingClientRect());
  expect(row, 'one chip for each frequency').to.have.length(7);
  expect(row.every((box) => Math.abs(box.top - row[0]!.top) < 0.5), 'the chips share one row').to.equal(true);
  for (const frequency of ['once', 'hourly', 'daily', 'weekdays', 'weekly', 'monthly']) {
    choose(chips, frequency);
    await dialog.querySelector('dl-schedule-form')!.updateComplete;
    const line = chips.parentElement!.nextElementSibling!;
    if (frequency === 'weekly') {
      const days = chips.nextElementSibling!;
      expect(days.getBoundingClientRect().top - chips.getBoundingClientRect().bottom, 'the rows are parted, not one wrapped run')
        .to.be.closeTo(Number.parseFloat(getComputedStyle(chips.parentElement!).rowGap), 0.5);
      expect(Number.parseFloat(getComputedStyle(chips.parentElement!).rowGap)).to.be.greaterThan(4);
    }
    expect(line.className, `${frequency}: its controls stand on a line of their own`).to.equal(dialogStyles.line);
    const controls = [...line.querySelectorAll<HTMLElement>('input')].map((control) => control.getBoundingClientRect());
    expect(controls.length, frequency).to.be.greaterThan(0);
    for (const box of controls) {
      expect(box.height, `${frequency}: one control height`).to.be.closeTo(plain, 0.5);
      expect(box.top, `${frequency}: one line`).to.be.closeTo(controls[0]!.top, 0.5);
      expect(box.top, `${frequency}: under the chips`).to.be.at.least(chips.getBoundingClientRect().bottom - 0.5);
    }
  }
  choose(chips, 'custom');
  await dialog.querySelector('dl-schedule-form')!.updateComplete;
  expect(dialog.querySelector(`.${dialogStyles.line}`) === null, 'a frequency with no controls leaves no empty line').to.equal(true);
});

it('fits the inline form on a phone: stays inside the screen, footer pinned within reach, and nothing scrolls sideways', async () => {
  await setViewport({width: 360, height: 640});
  serving({'POST /web/api/schedules/preview': () => Response.json({zone: 'UTC', slots: []})}, []);
  const {sidebar, handles} = await mountSidebar();
  useWorkspaces(handles, ['alpha', 'beta'], ['alpha']);
  const dialog = await newFormOpen(sidebar);
  choose(field<HTMLElement>(dialog, 'frequency'), 'monthly');
  dialog.querySelector<HTMLButtonElement>('[data-advanced]')!.click();
  await waitFor(() => field(dialog, 'ceiling') !== null);

  const box = dialog.getBoundingClientRect();
  expect(box.left).to.be.at.least(0);
  expect(box.right).to.be.at.most(window.innerWidth);
  expect(box.bottom).to.be.at.most(window.innerHeight);
  const body = dialog.querySelector<HTMLElement>('[data-form-body]')!;
  expect(body.scrollWidth).to.be.at.most(body.clientWidth + 1);
  const submit = dialog.querySelector<HTMLElement>('dl-schedule-form button[type=submit]')!.getBoundingClientRect();
  const cancel = dialog.querySelector<HTMLElement>('[data-form-cancel]')!.getBoundingClientRect();
  expect(submit.bottom).to.be.at.most(window.innerHeight + 0.5);
  expect(submit.right).to.be.at.most(window.innerWidth + 0.5);
  expect(cancel.right, 'Cancel and Create do not overlap').to.be.at.most(submit.left);
});

it('fits Clear done, Select mode checkboxes, and the bulk bar cleanly on desktop and phone with zero serious axe violations', async () => {
  const active = wireSchedule('Weekly review');
  const paused = wireSchedule('Filing watch', {state: 'paused', next_fire_at: null});
  const done = wireSchedule('Launch', {state: 'completed', cron: null, at: '2026-12-01T07:00:00Z', next_fire_at: null});
  const routes = {
    [`GET /web/api/schedules/${active.schedule_id}/fires`]: () => Response.json({fires: [], next_cursor: null}),
    [`GET /web/api/schedules/${paused.schedule_id}/fires`]: () => Response.json({fires: [], next_cursor: null}),
    [`GET /web/api/schedules/${done.schedule_id}/fires`]: () => Response.json({fires: [], next_cursor: null}),
  };

  for (const viewport of [{width: 1400, height: 900}, {width: 360, height: 640}]) {
    await setViewport(viewport);
    serving(routes, [done, active, paused]);
    const {sidebar} = await mountSidebar();
    const dialog = await listOpen(sidebar);
    await rowsShown(sidebar, 3);

    // Header actions sit inside the list header without clipping or overlapping the Close button.
    const listCol = dialog.querySelector<HTMLElement>('dl-schedule-list')!;
    const clearBtn = dialog.querySelector<HTMLElement>('dl-schedule-list [data-clear-done]')!;
    const selectBtn = dialog.querySelector<HTMLElement>('dl-schedule-list [data-select-toggle]')!;
    expect(clearBtn.getBoundingClientRect().right).to.be.at.most(selectBtn.getBoundingClientRect().left + 0.5);
    expect(selectBtn.getBoundingClientRect().right).to.be.at.most(listCol.getBoundingClientRect().right + 0.5);
    if (viewport.width <= 720) {
      const closeBtn = dialog.querySelector<HTMLElement>('[data-close]')!;
      expect(selectBtn.getBoundingClientRect().right, 'Select clears the phone Close button')
        .to.be.at.most(closeBtn.getBoundingClientRect().left + 0.5);
    }

    // Enter select mode and select all rows so Pause, Resume, and Delete all render inside .dl-bulk-bar.
    selectBtn.click();
    await waitFor(() => dialog.querySelector('dl-schedule-list [data-bulk-bar]') !== null);
    dialog.querySelector<HTMLButtonElement>('dl-schedule-list [data-select-all]')!.click();
    await waitFor(() => dialog.querySelector('dl-schedule-list [data-bulk-pause]') !== null);

    const listBody = dialog.querySelector<HTMLElement>('dl-schedule-list [data-body]')!;
    const footer = dialog.querySelector<HTMLElement>('[data-list-footer]')!;
    expect(listBody.scrollWidth, `no horizontal overflow in list body at ${viewport.width}px`).to.be.at.most(listBody.clientWidth + 1);
    expect(footer.scrollWidth, `no horizontal overflow in bulk bar at ${viewport.width}px`).to.be.at.most(footer.clientWidth + 1);
    expect(footer.getBoundingClientRect().bottom).to.be.at.most(dialog.getBoundingClientRect().bottom + 0.5);

    const violations = await seriousViolations(dialog);
    expect(violations, `no serious axe violations in select mode at ${viewport.width}px`).to.deep.equal([]);
    document.body.replaceChildren();
  }
});
