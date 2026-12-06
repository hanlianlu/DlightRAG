// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The anchored single-choice popover, and the element that owns its behaviour.
 *
 *  The owner writes the markup from primitives and the element makes it a picker:
 *
 *    <dl-picker value="b">
 *      <button type="button" data-picker-trigger>…</button>
 *      <div class="dl-popover dl-anchored" data-picker-panel role="dialog" aria-label="…">
 *        <button type="button" class="dl-popover-item" value="a"><span class="dl-popover-radio"></span>A</button>
 *        <button type="button" class="dl-popover-item" value="b"><span class="dl-popover-radio"></span>B</button>
 *        …anything else the panel holds (a field that adds a choice) rides along…
 *      </div>
 *    </dl-picker>
 *
 *  The element owns what a reader and a screen reader both depend on, so no owner repeats it: the trigger's
 *  `aria-haspopup`, `aria-expanded` and `aria-controls` (the panel gets an id if it has none), the panel's
 *  `hidden`, the `aria-current="true"` of the chosen choice (the one choice of a single-choice list, which a
 *  toggle's `aria-pressed` would misname; the `.dl-popover-radio` marker draws from it), and an `open`
 *  attribute on itself for a stylesheet to read. An owner never binds those.
 *
 *  Placement: the panel opens below its trigger, or above it (`dl-anchored--above`, which the element adds and
 *  removes) when the space below, in the nearest scroll container (else the viewport), cannot hold it and the
 *  space above has more. Its height is bounded to the space it opens into and it scrolls itself, so a long
 *  list is never cut by an ancestor: the element scrolls its own panel to the chosen choice and nothing else.
 *
 *  Keyboard: Enter or Space on the trigger (its native click) toggles the panel; ArrowDown or ArrowUp on the
 *  trigger opens it on the selected choice (ArrowUp: on the last). Inside, the roving step of
 *  `rovingFocusKeydown` moves among the choices (arrows, Home, End, typeahead; a field inside the panel
 *  keeps its caret keys). Dismissal is the design system's one contract (`Dismissal`): Escape, a click outside
 *  and focus leaving close it. Choosing a choice closes it, returns focus to the trigger and, when the value
 *  differs, raises `dl-picker-change`.
 *
 *  The value is the picker's own, as a native select's is: a choice sets the `value` attribute, and the owner
 *  may set `value` back (or on) from its own state. An owner that draws with Lit binds it with `live()`
 *  (`value=${live(state)}`): Lit remembers the value it last wrote, not the attribute, so a plain binding
 *  would not write a state the picker has since moved off.
 */

import {Dismissal, holdsFocus} from './dismissal.ts';
import {isImeKey} from './ime.ts';
import {rovingFocusKeydown} from './menu.ts';

/** What `dl-picker-change` says: the `value` of the choice the reader picked. */
export interface PickerChangeDetail {
  readonly value: string;
}

const CHOICE = 'button.dl-popover-item[value]';
/** The air the panel leaves between itself and the edge of the space it opens into. */
const EDGE = 8;
let panelCount = 0;

/** The nearest ancestor that scrolls (the box a panel must fit in), else the viewport. */
function boundsOf(element: Element): {top: number; bottom: number} {
  for (let ancestor = element.parentElement; ancestor; ancestor = ancestor.parentElement) {
    if (/^(auto|scroll)$/.test(getComputedStyle(ancestor).overflowY)) {
      const {top, bottom} = ancestor.getBoundingClientRect();
      return {top, bottom};
    }
  }
  return {top: 0, bottom: document.documentElement.clientHeight};
}

export class DlPicker extends HTMLElement {
  static readonly observedAttributes = ['value'];

  #open = false;
  readonly #dismissal = new Dismissal({root: () => this, dismiss: (restoreFocus) => { this.close(restoreFocus); }});
  // The owner draws the choices (and redraws them when its state changes), so the picker follows its own
  // subtree rather than waiting to be told: a choice added later still states whether it is chosen.
  readonly #observer = new MutationObserver(() => { this.#sync(); });

  constructor() {
    super();
    this.addEventListener('click', this.#onClick);
    this.addEventListener('keydown', this.#onKeydown);
  }

  connectedCallback(): void {
    this.#observer.observe(this, {childList: true, subtree: true});
    this.#sync();
  }

  disconnectedCallback(): void {
    this.#observer.disconnect();
    // A picker that leaves the page comes back closed: open is a state its surface shows, not one it keeps.
    this.close();
  }

  attributeChangedCallback(): void {
    this.#sync();
  }

  get value(): string {
    return this.getAttribute('value') ?? '';
  }
  set value(value: string) {
    this.setAttribute('value', value);
  }

  get open(): boolean {
    return this.#open;
  }

  /** Open the panel and move focus in: to the chosen choice (the last for `'last'`), else the first. */
  show(which: 'first' | 'last' = 'first'): void {
    if (!this.#panel) return;
    this.#setOpen(true);
    this.#place(this.#panel);
    const choices = this.#choices;
    const target = which === 'last'
      ? choices.at(-1)
      : choices.find((choice) => choice.getAttribute('aria-current') === 'true') ?? choices[0];
    (target ?? this.#panel.querySelector<HTMLElement>('input, button'))?.focus({preventScroll: true});
    if (target) this.#reveal(this.#panel, target);
  }

  /** Open below or above, whichever the space allows, and no taller than that space. */
  #place(panel: HTMLElement): void {
    panel.classList.remove('dl-anchored--above');
    panel.style.removeProperty('max-block-size');
    const bounds = boundsOf(this);
    const box = this.getBoundingClientRect();
    const [below, above] = [bounds.bottom - box.bottom - EDGE, box.top - bounds.top - EDGE];
    const up = panel.offsetHeight > below && above > below;
    const room = Math.max(0, Math.floor(up ? above : below));
    panel.classList.toggle('dl-anchored--above', up);
    if (panel.offsetHeight > room) panel.style.maxBlockSize = `${room}px`;
  }

  /** Scroll the panel, and only the panel, so that a choice is wholly in it. */
  #reveal(panel: HTMLElement, choice: HTMLElement): void {
    const [within, box] = [panel.getBoundingClientRect(), choice.getBoundingClientRect()];
    if (box.top < within.top) panel.scrollTop += box.top - within.top;
    else if (box.bottom > within.bottom) panel.scrollTop += box.bottom - within.bottom;
  }

  /** Close the panel; with `restoreFocus` the trigger takes focus back, unless the reader has moved on. */
  close(restoreFocus = false): void {
    if (!this.#open) return;
    const held = holdsFocus(this);
    this.#setOpen(false);
    if (restoreFocus && held) this.#trigger?.focus();
  }

  toggle(): void {
    if (this.#open) this.close();
    else this.show();
  }

  get #trigger(): HTMLElement | null {
    return this.querySelector<HTMLElement>(':scope > [data-picker-trigger]');
  }

  get #panel(): HTMLElement | null {
    return this.querySelector<HTMLElement>(':scope > [data-picker-panel]');
  }

  get #choices(): HTMLButtonElement[] {
    return [...this.#panel?.querySelectorAll<HTMLButtonElement>(CHOICE) ?? []];
  }

  /** Bring every attribute the element owns into line with its state. Idempotent, so any change may call it. */
  #sync(): void {
    const trigger = this.#trigger;
    const panel = this.#panel;
    if (panel) {
      if (!panel.id) {
        panelCount += 1;
        panel.id = `dl-picker-panel-${panelCount}`;
      }
      panel.hidden = !this.#open;
      trigger?.setAttribute('aria-haspopup', panel.getAttribute('role') ?? 'dialog');
      trigger?.setAttribute('aria-controls', panel.id);
    }
    trigger?.setAttribute('aria-expanded', String(this.#open));
    for (const choice of this.#choices) {
      if (choice.value === this.value) choice.setAttribute('aria-current', 'true');
      else choice.removeAttribute('aria-current');
    }
  }

  #setOpen(open: boolean): void {
    this.#open = open;
    this.toggleAttribute('open', open);
    this.#sync();
    if (open) this.#dismissal.arm();
    else this.#dismissal.disarm();
  }

  #choose(value: string): void {
    const changed = value !== this.value;
    if (changed) this.value = value;
    this.close(true);
    if (!changed) return;
    this.dispatchEvent(new CustomEvent<PickerChangeDetail>('dl-picker-change', {
      bubbles: true,
      composed: true,
      detail: {value},
    }));
  }

  readonly #onClick = (event: MouseEvent): void => {
    const target = event.target instanceof Element ? event.target : null;
    const trigger = this.#trigger;
    if (target && trigger?.contains(target)) {
      this.toggle();
      return;
    }
    const choice = target?.closest<HTMLButtonElement>(CHOICE);
    if (choice && this.#panel?.contains(choice)) this.#choose(choice.value);
  };

  readonly #onKeydown = (event: KeyboardEvent): void => {
    const target = event.target instanceof Node ? event.target : null;
    if (target && this.#trigger?.contains(target)) {
      if ((event.key === 'ArrowDown' || event.key === 'ArrowUp') && !isImeKey(event)) {
        event.preventDefault();
        this.show(event.key === 'ArrowUp' ? 'last' : 'first');
      }
      return;
    }
    if (this.#open) rovingFocusKeydown(event, this.#choices);
  };
}

declare global {
  interface HTMLElementEventMap {
    'dl-picker-change': CustomEvent<PickerChangeDetail>;
  }
}
