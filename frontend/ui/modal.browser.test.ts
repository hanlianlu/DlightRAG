// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {expect} from '@esm-bundle/chai';
import {modalResult} from './modal.ts';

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
