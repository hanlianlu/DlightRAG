// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The one keyboard contract for menus, and the element that applies it.

 *  A menu button opens its menu with ArrowDown, Enter, or Space on the first
 *  item and with ArrowUp on the last. Inside, ArrowDown and ArrowUp move with
 *  wrapping, Home and End jump to the ends, a printable character moves to
 *  the next item whose label starts with it, and Enter and Space stay with
 *  each item's own activation. An aria-disabled item still takes focus but
 *  never activates. The menu asks its owner to close it with
 *  dl-menu-dismiss: Escape asks for focus back on the menu button, while Tab,
 *  or focus moving to an element other than the menu or the button that
 *  controls it (aria-controls), leaves focus where it went. Focus that lands
 *  on no element stays the owner's to handle with its outside-click
 *  dismissal: WebKit does not focus a pressed button, so a press on the
 *  menu's own button reports none. Pickers that are not menus reuse the same
 *  roving step through rovingFocusKeydown(), which leaves the keys of an IME
 *  composition to the composition.
 *
 *  The step passes over a natively disabled item and lands on an aria-disabled one. A tablist takes the horizontal form, `rovingFocusKeydown(event, tabs, {orientation: 'horizontal'})`:
 *  ArrowRight and ArrowLeft move focus to the next and previous tab (the other way under right-to-left
 *  text), Home and End to the first and last, and each step wraps. Only the selected tab is in the tab
 *  order (`tabindex="0"`, the rest `-1`), and Tab leaves the tablist for the panel. Whether focus also
 *  selects is the owner's: a tablist whose panes cost nothing to show selects on focus (automatic
 *  activation), and one whose panes are costly waits for the Enter or Space that clicks a native button
 *  (manual activation).
 *
 *  Slotted items stay Light DOM; the host is the menu chrome and keyboard.
 */

import {isImeKey} from './ime.ts';

const template = document.createElement('template');
template.innerHTML = `
  <style>
    :host { display: block; }
    slot { display: contents; }
  </style>
  <slot></slot>
`;

const MENU_ITEMS = '[role="menuitem"], [role="menuitemradio"], [role="menuitemcheckbox"]';

export type MenuFocus = 'first' | 'last';

/** Why a menu asks to close: only Escape returns focus to its button. */
export interface MenuDismissDetail {
  readonly restoreFocus: boolean;
}

/** Which item a key on a menu button opens its menu on; null when the key is not the button's. */
export function menuButtonFocus(event: KeyboardEvent): MenuFocus | null {
  if (event.key === 'ArrowUp') return 'last';
  if (event.key === 'ArrowDown' || event.key === 'Enter' || event.key === ' ') return 'first';
  return null;
}

function itemLabel(item: HTMLElement): string {
  return (item.getAttribute('aria-label') ?? item.textContent ?? '').trim().toLocaleLowerCase();
}

/** The next item whose label starts with a typed character, searching on from the current one. */
function typeaheadIndex(event: KeyboardEvent, items: readonly HTMLElement[], current: number): number | null {
  const typed = event.key;
  if (typed.length !== 1 || typed === ' ' || event.altKey || event.ctrlKey || event.metaKey) return null;
  // A field inside a picker keeps its own typing.
  if (!items.includes(event.target as HTMLElement)) return null;
  const letter = typed.toLocaleLowerCase();
  for (let step = 1; step <= items.length; step += 1) {
    const index = (current + step + items.length) % items.length;
    const item = items[index];
    if (item !== undefined && itemLabel(item).startsWith(letter)) return index;
  }
  return null;
}

/** The axis a roving step travels: a list's arrows are vertical, a tablist's horizontal. */
export type RovingOrientation = 'vertical' | 'horizontal';

export interface RovingOptions {
  /** Which arrows move focus. `vertical` (the default) is a list or menu: ArrowDown and ArrowUp, and a typed
   *  letter that moves to the next label starting with it. `horizontal` is a tablist or a toolbar:
   *  ArrowRight and ArrowLeft (reversed under right-to-left text), and no typeahead, since the ARIA pattern
   *  for those has none. Home and End jump to the ends of either, and each step wraps. */
  readonly orientation?: RovingOrientation;
}

/** Whether the items run right to left, so that "next" is the arrow that points left. */
function isRtl(item: HTMLElement | undefined): boolean {
  return item !== undefined && getComputedStyle(item).direction === 'rtl';
}

/** The index a key moves to, or null when the key is not one of this orientation's. */
function rovingIndex(
  event: KeyboardEvent,
  items: readonly HTMLElement[],
  current: number,
  orientation: RovingOrientation,
): number | null {
  if (event.key === 'Home') return 0;
  if (event.key === 'End') return items.length - 1;
  const horizontal = orientation === 'horizontal';
  const rtl = horizontal && isRtl(items[0]);
  const forward = horizontal ? (rtl ? 'ArrowLeft' : 'ArrowRight') : 'ArrowDown';
  const backward = horizontal ? (rtl ? 'ArrowRight' : 'ArrowLeft') : 'ArrowUp';
  if (event.key === forward) return current < 0 ? 0 : (current + 1) % items.length;
  if (event.key === backward) return current < 0 ? items.length - 1 : (current - 1 + items.length) % items.length;
  return horizontal ? null : typeaheadIndex(event, items, current);
}

/** Apply the roving step for one key; true when the key moved focus. */
export function rovingFocusKeydown(
  event: KeyboardEvent,
  candidates: readonly HTMLElement[],
  {orientation = 'vertical'}: RovingOptions = {},
): boolean {
  // The arrows that pick a candidate are the composition's: they must not carry focus out of a field.
  if (isImeKey(event)) return false;
  // A natively disabled item cannot take focus, so the step passes over it: an arrow, Home and End never land
  // on one, and a list of nothing else moves nothing. An `aria-disabled` item still takes focus and never
  // activates, as the menu contract has it.
  const items = candidates.filter((item) => !item.matches(':disabled'));
  if (items.length === 0) return false;
  const current = items.indexOf(document.activeElement as HTMLElement);
  const inField = event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement;
  // A field keeps its own caret keys: Home and End always, and the left and right arrows of a horizontal
  // step. Only a vertical list's up and down arrows leave it for the items.
  if (inField && (orientation === 'horizontal' || event.key === 'Home' || event.key === 'End')) return false;
  const next = rovingIndex(event, items, current, orientation);
  if (next === null) return false;
  event.preventDefault();
  const item = items[next];
  // Engines scroll focus differently (Firefox leaves a partly visible item where it is), so
  // the step owns the scroll: the item lands wholly in view, with any scroll-margin it sets.
  item?.focus({preventScroll: true});
  item?.scrollIntoView({block: 'nearest'});
  return true;
}

export class DlMenu extends HTMLElement {
  constructor() {
    super();
    const shadow = this.attachShadow({mode: 'open'});
    shadow.append(template.content.cloneNode(true));
    this.addEventListener('keydown', this.#onKeydown);
    this.addEventListener('focusout', this.#onFocusout);
    // Capture runs before an item's own click handler, so a disabled item never activates.
    this.addEventListener('click', this.#onClick, {capture: true});
  }

  connectedCallback(): void {
    if (!this.hasAttribute('role')) this.setAttribute('role', 'menu');
    // A press on the menu's own chrome keeps focus inside it instead of leaving it.
    if (!this.hasAttribute('tabindex')) this.tabIndex = -1;
  }

  /** Focus the first or last item, as the menu button's key asked. */
  focusItem(which: MenuFocus): void {
    const items = this.#items();
    (which === 'first' ? items[0] : items.at(-1))?.focus();
  }

  /** The items focus moves among: aria-disabled ones included, natively disabled ones cannot take it. */
  #items(): HTMLElement[] {
    return [...this.querySelectorAll<HTMLElement>(MENU_ITEMS)]
      .filter((item) => !item.hasAttribute('disabled'));
  }

  #dismiss(restoreFocus: boolean): void {
    this.dispatchEvent(new CustomEvent<MenuDismissDetail>('dl-menu-dismiss', {
      bubbles: true,
      composed: true,
      detail: {restoreFocus},
    }));
  }

  #onKeydown = (event: KeyboardEvent): void => {
    if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      this.#dismiss(true);
      return;
    }
    // Tab leaves the menu: the browser moves focus on and the menu closes behind it.
    if (event.key === 'Tab') {
      this.#dismiss(false);
      return;
    }
    rovingFocusKeydown(event, this.#items());
  };

  #onFocusout = (event: FocusEvent): void => {
    if (this.hidden || !this.isConnected) return;
    const next = event.relatedTarget;
    // No element: a press WebKit does not focus (the menu's own button among
    // them) or the window losing focus. Closing here would let that button's
    // click reopen the menu; the owner's outside-click dismissal decides.
    if (!(next instanceof Node) || this.contains(next)) return;
    // The menu's own button closes it on its click; closing here would reopen it there.
    if (next instanceof Element && this.id
        && (next.getAttribute('aria-controls') ?? '').split(/\s+/).includes(this.id)) return;
    this.#dismiss(false);
  };

  #onClick = (event: MouseEvent): void => {
    const item = event.target instanceof Element ? event.target.closest(MENU_ITEMS) : null;
    if (!item || !this.contains(item) || item.getAttribute('aria-disabled') !== 'true') return;
    event.preventDefault();
    event.stopImmediatePropagation();
  };
}

declare global {
  interface HTMLElementEventMap {
    'dl-menu-dismiss': CustomEvent<MenuDismissDetail>;
  }
}
