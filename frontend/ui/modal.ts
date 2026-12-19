// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {raise} from '../lib/dom.ts';

export type FocusRestorer = () => void | Promise<void>;

export interface ModalStateDetail {
  open: boolean;
}

/** Publish whether any native modal owned by this Feature is open. */
export function publishModalState(owner: HTMLElement): void {
  raise(owner, 'dl-modal-state-change', {open: Boolean(owner.querySelector('dialog[open]'))});
}

/** Open one native modal and publish its owning Feature's aggregate state. */
export function showOwnedModal(owner: HTMLElement, dialog: HTMLDialogElement): void {
  dialog.showModal();
  publishModalState(owner);
}

/** The question each dialog is being asked, as what settles it: asking one again settles the one before it. */
const asking = new WeakMap<HTMLDialogElement, (result: string) => void>();

/** Opens a native modal and resolves after focus restore or lifecycle cancellation.
 *
 * The answer is the `returnValue` the dialog was closed with. The browser tells of a close in an event of its own,
 * delivered on a later frame, so a dialog can be closed, asked again, and only then be told of the first close. That
 * event is not the second question's: it is ignored while the dialog is open, and the question before is settled, by
 * what the dialog was closed with, the moment the next one is asked.
 */
export function modalResult(
  owner: HTMLElement,
  dialog: HTMLDialogElement,
  restoreFocus: FocusRestorer,
  signal?: AbortSignal,
): Promise<string> {
  if (signal?.aborted) return Promise.resolve('');
  if (!dialog.open) asking.get(dialog)?.(dialog.returnValue);
  dialog.returnValue = '';
  showOwnedModal(owner, dialog);
  return new Promise((resolve) => {
    let settled = false;
    const cleanup = (): void => {
      dialog.removeEventListener('close', onClose);
      signal?.removeEventListener('abort', onAbort);
      if (asking.get(dialog) === settle) asking.delete(dialog);
    };
    const settle = (result: string): void => {
      if (settled) return;
      settled = true;
      cleanup();
      publishModalState(owner);
      void (async () => {
        try {
          await restoreFocus();
        } catch {
          // Focus restoration must never leave the owning action unsettled.
        }
        resolve(result);
      })();
    };
    const onClose = (): void => {
      // A close the browser reports after the dialog was opened again is the one before's, not this question's.
      if (dialog.open) return;
      settle(dialog.returnValue);
    };
    const onAbort = (): void => {
      if (settled) return;
      settled = true;
      cleanup();
      if (dialog.open) dialog.close();
      publishModalState(owner);
      resolve('');
    };
    asking.set(dialog, settle);
    dialog.addEventListener('close', onClose);
    signal?.addEventListener('abort', onAbort, {once: true});
  });
}

declare global {
  interface HTMLElementEventMap {
    'dl-modal-state-change': CustomEvent<ModalStateDetail>;
  }
}
