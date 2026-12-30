// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {expect} from '@esm-bundle/chai';
import {modalResult, showOwnedModal, topOpenDialog} from './modal.ts';
import type {DlContinuationDialog} from './run-dialogs.ts';
import './run-dialogs.ts';

afterEach(() => {
  document.body.replaceChildren();
});

/** A question as the features draw one: a native dialog whose buttons close it with their value. */
function question(): {owner: HTMLElement; dialog: HTMLDialogElement; answer: (value: string) => void} {
  const owner = document.createElement('div');
  owner.innerHTML = '<dialog class="confirm-dialog"><form method="dialog">'
    + '<button type="submit" value="cancel">Cancel</button><button type="submit" value="discard">Discard</button></form></dialog>';
  document.body.append(owner);
  const dialog = owner.querySelector('dialog')!;
  return {owner, dialog, answer: (value) => { dialog.querySelector<HTMLButtonElement>(`[value="${value}"]`)!.click(); }};
}

const later = async (milliseconds = 60): Promise<void> => { await new Promise((resolve) => setTimeout(resolve, milliseconds)); };

it('resolves with the button that closed the dialog', async () => {
  const {owner, dialog, answer} = question();
  const asked = modalResult(owner, dialog, () => undefined);

  expect(dialog.open).to.equal(true);
  answer('discard');

  expect(await asked).to.equal('discard');
});

it('is not answered by the close of the question before it, which the browser delivers after the dialog was opened again', async () => {
  const {owner, dialog, answer} = question();
  const first = modalResult(owner, dialog, () => undefined);
  answer('cancel');
  // Asked again at once, before the browser has told anyone of the close that just happened.
  const second = modalResult(owner, dialog, () => undefined);
  let settled = false;
  void second.then(() => { settled = true; });

  await later();

  expect(dialog.open, 'the second question is on the screen').to.equal(true);
  expect(settled, 'and unanswered, as no one has answered it').to.equal(false);
  answer('discard');
  expect(await second).to.equal('discard');
  expect(await first).to.equal('cancel');
});

it('is answered by the close it was asked for, even when the browser delivers an earlier one first', async () => {
  const {owner, dialog, answer} = question();
  void modalResult(owner, dialog, () => undefined);
  answer('cancel');
  answer('cancel');
  const second = modalResult(owner, dialog, () => undefined);

  await later();
  answer('discard');

  expect(await second).to.equal('discard');
});

it('dismisses on a direct scrim click when opted in, but ignores clicks inside and drag-out selections', async () => {
  const {owner, dialog} = question();
  const form = dialog.querySelector('form')!;
  const asked = modalResult(owner, dialog, () => undefined, undefined, {onScrimDismiss: true});

  // Dragging from inside the frame out onto the backdrop must not close the dialog.
  form.dispatchEvent(new PointerEvent('pointerdown', {bubbles: true}));
  dialog.dispatchEvent(new MouseEvent('click', {bubbles: true}));
  expect(dialog.open).to.equal(true);

  // Clicking directly on the scrim closes and settles the modal.
  dialog.dispatchEvent(new PointerEvent('pointerdown', {bubbles: true}));
  dialog.dispatchEvent(new MouseEvent('click', {bubbles: true}));
  expect(await asked).to.equal('');
  expect(dialog.open).to.equal(false);
});

it('supports a guarded onScrimDismiss callback on showOwnedModal without leaking listeners', () => {
  const {owner, dialog} = question();
  let calls = 0;
  showOwnedModal(owner, dialog, {
    onScrimDismiss: () => {
      calls += 1;
      if (calls >= 2) dialog.close();
    },
  });

  dialog.click();
  expect(calls).to.equal(1);
  expect(dialog.open).to.equal(true);

  dialog.click();
  expect(calls).to.equal(2);
  expect(dialog.open).to.equal(false);

  // Reopening without onScrimDismiss must not retain the prior listener.
  showOwnedModal(owner, dialog);
  dialog.click();
  expect(calls).to.equal(2);
  expect(dialog.open).to.equal(true);
  dialog.close();
});

it('tracks open modal dialogs in open order via topOpenDialog and prunes closed ones', () => {
  const host = document.createElement('div');
  const first = question();
  const second = question();
  host.append(first.owner, second.owner);
  document.body.append(host);

  showOwnedModal(first.owner, first.dialog);
  showOwnedModal(second.owner, second.dialog);
  expect(topOpenDialog(host)).to.equal(second.dialog);

  second.dialog.close();
  expect(topOpenDialog(host)).to.equal(first.dialog);

  first.dialog.close();
  expect(topOpenDialog(host)).to.equal(null);
});

it('restores focus to its opener when DlContinuationDialog closes', async () => {
  const trigger = document.createElement('button');
  trigger.textContent = 'Fork';
  const dialogHost = document.createElement('dl-continuation-dialog') as DlContinuationDialog;
  document.body.append(trigger, dialogHost);
  await dialogHost.updateComplete;

  trigger.focus();
  dialogHost.open();
  await new Promise((resolve) => setTimeout(resolve, 0));
  const dialog = dialogHost.querySelector<HTMLDialogElement>('dialog')!;
  expect(dialog.open).to.equal(true);

  dialog.close('cancel');
  await new Promise((resolve) => setTimeout(resolve, 0));
  expect(document.activeElement === trigger).to.equal(true);
});
