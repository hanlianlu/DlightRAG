// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {raise} from '../lib/dom.ts';

export type FocusRestorer = () => void | Promise<void>;

export interface ModalStateDetail {
  open: boolean;
}

export interface OwnedModalOptions {
  /** Dismiss when the reader clicks the backdrop scrim outside the dialog frame, ignoring
   *  drag-out selections that started inside the frame. Pass `true` to call `dialog.close()`,
   *  or a callback for a guarded close (e.g., an unsaved-changes check). */
  readonly onScrimDismiss?: true | (() => void);
}

/** Active backdrop-dismiss teardown per dialog, replaced cleanly if reopened. */
const scrimCleanups = new WeakMap<HTMLDialogElement, () => void>();

/** Open modal dialogs registered via `showOwnedModal`, in ascending open order (topmost last). */
const openDialogs: HTMLDialogElement[] = [];
const openCleanups = new WeakMap<HTMLDialogElement, () => void>();

function pruneClosedDialogs(): void {
  for (let index = openDialogs.length - 1; index >= 0; index -= 1) {
    const candidate = openDialogs[index];
    if (!candidate?.open || !candidate.isConnected) {
      if (candidate) {
        openCleanups.get(candidate)?.();
        openCleanups.delete(candidate);
      }
      openDialogs.splice(index, 1);
    }
  }
}

function trackOpenDialog(dialog: HTMLDialogElement): void {
  pruneClosedDialogs();
  openCleanups.get(dialog)?.();
  const existing = openDialogs.indexOf(dialog);
  if (existing !== -1) openDialogs.splice(existing, 1);
  openDialogs.push(dialog);
  const onClose = (): void => {
    if (dialog.open) return;
    const index = openDialogs.indexOf(dialog);
    if (index !== -1) openDialogs.splice(index, 1);
    openCleanups.delete(dialog);
    dialog.removeEventListener('close', onClose);
  };
  openCleanups.set(dialog, () => { dialog.removeEventListener('close', onClose); });
  dialog.addEventListener('close', onClose);
}

/** The topmost open modal dialog inside `root` registered via `showOwnedModal`, optionally matching `predicate`. */
export function topOpenDialog(
  root: ParentNode,
  predicate?: (dialog: HTMLDialogElement) => boolean,
): HTMLDialogElement | null {
  pruneClosedDialogs();
  for (let index = openDialogs.length - 1; index >= 0; index -= 1) {
    const dialog = openDialogs[index];
    if (!dialog || !root.contains(dialog)) continue;
    if (!predicate || predicate(dialog)) return dialog;
  }
  return null;
}

function detachScrimDismiss(dialog: HTMLDialogElement): void {
  scrimCleanups.get(dialog)?.();
  scrimCleanups.delete(dialog);
}

function attachScrimDismiss(dialog: HTMLDialogElement, onDismiss: () => void): void {
  detachScrimDismiss(dialog);
  let startedInside = false;
  const onPointerDown = (event: PointerEvent): void => {
    startedInside = event.target !== dialog;
  };
  const onClick = (event: MouseEvent): void => {
    const fromInside = startedInside;
    startedInside = false;
    if (!fromInside && event.target === dialog && dialog.open) onDismiss();
  };
  const onClose = (): void => {
    if (dialog.open) return;
    detachScrimDismiss(dialog);
  };
  const cleanup = (): void => {
    dialog.removeEventListener('pointerdown', onPointerDown);
    dialog.removeEventListener('click', onClick);
    dialog.removeEventListener('close', onClose);
  };
  scrimCleanups.set(dialog, cleanup);
  dialog.addEventListener('pointerdown', onPointerDown);
  dialog.addEventListener('click', onClick);
  dialog.addEventListener('close', onClose);
}

/** Publish whether any native modal owned by this Feature is open. */
export function publishModalState(owner: HTMLElement): void {
  raise(owner, 'dl-modal-state-change', {open: Boolean(owner.querySelector('dialog[open]'))});
}

/** Open one native modal and publish its owning Feature's aggregate state. */
export function showOwnedModal(
  owner: HTMLElement,
  dialog: HTMLDialogElement,
  options?: OwnedModalOptions,
): void {
  detachScrimDismiss(dialog);
  dialog.showModal();
  trackOpenDialog(dialog);
  if (options?.onScrimDismiss) {
    const onDismiss = options.onScrimDismiss === true
      ? () => { dialog.close(); }
      : options.onScrimDismiss;
    attachScrimDismiss(dialog, onDismiss);
  }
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
  options?: OwnedModalOptions,
): Promise<string> {
  if (signal?.aborted) return Promise.resolve('');
  if (!dialog.open) asking.get(dialog)?.(dialog.returnValue);
  dialog.returnValue = '';
  showOwnedModal(owner, dialog, options);
  return new Promise((resolve) => {
    let settled = false;
    const cleanup = (): void => {
      detachScrimDismiss(dialog);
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
