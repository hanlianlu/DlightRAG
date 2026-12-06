// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The one dismissal contract of an anchored popover that opens from a trigger.
 *
 *  `dl-picker` and the product's `TriggerPopover` (the search scope, the memory notice, the theme menu) close
 *  the same way, so a reader meets one behaviour:
 *
 *  - A click outside the popover's root closes it, and focus stays where the click put it. The listener is
 *    armed on the next task, so the click that opened it does not close it again, and it listens in the
 *    capture phase, so a page handler that stops the click does not keep it open.
 *  - Focus moving to an element outside the root closes it, and focus stays where it went. Focus that lands on
 *    no element (a press WebKit does not focus, the window losing focus) is the outside click's to decide.
 *  - Escape closes it and asks for focus back on the trigger. It is taken in the capture phase, before the page
 *    sees it, and that holds inside a dialog too: an open popover is the first thing Escape closes, and the
 *    dialog closes on the next. The Escape that cancels an IME composition is the composition's.
 *
 *  A dismissal listens only while armed, so a closed popover holds no document listener.
 */

import {isImeKey} from './ime.ts';

export interface DismissalOptions {
  /** The element the popover lives in: its trigger and its panel are inside it. */
  readonly root: () => Element | null;
  /** The reader dismissed the popover; `restoreFocus` is true for Escape and false for the other two. */
  readonly dismiss: (restoreFocus: boolean) => void;
}

/** Whether focus is still the popover's to give back: it is inside the root, or on nothing at all. */
export function holdsFocus(root: Element): boolean {
  const active = document.activeElement;
  return active === document.body || (active !== null && root.contains(active));
}

export class Dismissal {
  readonly #options: DismissalOptions;
  #armed = false;
  #arming: ReturnType<typeof setTimeout> | undefined;

  constructor(options: DismissalOptions) {
    this.#options = options;
  }

  /** Listen, for a popover that has just opened. Idempotent. */
  arm(): void {
    if (this.#armed) return;
    this.#armed = true;
    document.addEventListener('keydown', this.#onEscape, true);
    document.addEventListener('focusout', this.#onFocusout, true);
    this.#arming = setTimeout(() => { document.addEventListener('click', this.#onClick, true); }, 0);
  }

  /** Stop listening, for a popover that has closed. Idempotent. */
  disarm(): void {
    if (!this.#armed) return;
    this.#armed = false;
    clearTimeout(this.#arming);
    document.removeEventListener('click', this.#onClick, true);
    document.removeEventListener('focusout', this.#onFocusout, true);
    document.removeEventListener('keydown', this.#onEscape, true);
  }

  #inside(target: EventTarget | null): boolean {
    const root = this.#options.root();
    return root !== null && target instanceof Node && root.contains(target);
  }

  readonly #onClick = (event: MouseEvent): void => {
    if (event.target instanceof Node && !this.#inside(event.target)) this.#options.dismiss(false);
  };

  readonly #onFocusout = (event: FocusEvent): void => {
    const next = event.relatedTarget;
    if (this.#inside(event.target) && next instanceof Node && !this.#inside(next)) this.#options.dismiss(false);
  };

  readonly #onEscape = (event: KeyboardEvent): void => {
    // This sees the key before the popover's own fields do, so an Escape that cancels a composition in one of
    // them is let through to it, not taken as the dismissal.
    if (event.key !== 'Escape' || isImeKey(event)) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    this.#options.dismiss(true);
  };
}
