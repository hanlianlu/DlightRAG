// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** A popover that opens from a trigger closes one way, whichever it is: the design system's `dl-picker` and
 *  the product's `TriggerPopover` (the search scope, the memory notice, the theme menu) run the same
 *  scenarios here and must give the same answers. */

import {expect} from '@esm-bundle/chai';
import {sendKeys} from '@web/test-runner-commands';
import {html, nothing, type TemplateResult} from 'lit';
import {defineDesignSystemElements, type DlPicker} from '../design-system/index.ts';
import {LightElement} from '../lib/lit-host.ts';
import {TriggerPopover} from '../lib/popover.ts';

defineDesignSystemElements();

/** A host that draws a trigger and, while open, a panel holding a field, the way the search scope does. */
class PopoverSubject extends LightElement {
  readonly popup = new TriggerPopover(this, {
    trigger: () => this.querySelector('button'),
    enter: () => { this.querySelector('input')?.focus(); },
  });

  protected override render(): TemplateResult {
    return html`<button type="button" @click=${this.popup.toggle}>Choose</button>
      ${this.popup.open ? html`<div role="dialog" aria-label="Choose"><input aria-label="Name"></div>` : nothing}`;
  }
}
customElements.define('dl-popover-subject', PopoverSubject);

interface Subject {
  readonly root: HTMLElement;
  readonly trigger: HTMLElement;
  readonly isOpen: () => boolean;
  /** Open it as the reader does, and wait for the field inside to hold focus. */
  readonly open: () => Promise<void>;
  /** The field inside the open panel. */
  readonly field: () => HTMLInputElement;
}

/** After an open popover's next task, which is when its outside click is armed. */
const nextTask = (): Promise<void> => new Promise((resolve) => { setTimeout(resolve, 0); });

const SUBJECTS: Record<string, (container: HTMLElement) => Promise<Subject>> = {
  async TriggerPopover(container) {
    const root = document.createElement('dl-popover-subject') as PopoverSubject;
    container.append(root);
    await root.updateComplete;
    const trigger = root.querySelector('button')!;
    const field = (): HTMLInputElement => root.querySelector('input')!;
    return {
      root,
      trigger,
      isOpen: () => root.popup.open,
      async open() {
        trigger.click();
        await root.updateComplete;
        await nextTask();
        expect(document.activeElement === field()).to.equal(true);
      },
      field,
    };
  },
  async 'dl-picker'(container) {
    const root = document.createElement('dl-picker') as DlPicker;
    root.innerHTML = '<button type="button" data-picker-trigger>Choose</button>'
      + '<div class="dl-popover dl-anchored" data-picker-panel role="dialog" aria-label="Choose">'
      + '<input aria-label="Name"></div>';
    container.append(root);
    const trigger = root.querySelector<HTMLElement>('[data-picker-trigger]')!;
    const field = (): HTMLInputElement => root.querySelector('input')!;
    return {
      root,
      trigger,
      isOpen: () => root.open,
      async open() {
        trigger.click();
        await nextTask();
        expect(document.activeElement === field()).to.equal(true);
      },
      field,
    };
  },
};

afterEach(() => { document.body.replaceChildren(); });

const press = (target: EventTarget, key: string, init: KeyboardEventInit = {}): KeyboardEvent => {
  const event = new KeyboardEvent('keydown', {key, bubbles: true, cancelable: true, ...init});
  target.dispatchEvent(event);
  return event;
};

for (const [name, mount] of Object.entries(SUBJECTS)) {
  describe(name, () => {
    let outside: HTMLButtonElement;
    let subject: Subject;

    beforeEach(async () => {
      outside = document.createElement('button');
      outside.textContent = 'Outside';
      document.body.append(outside);
      subject = await mount(document.body);
    });

    it('closes on a click outside it, and leaves focus off its trigger', async () => {
      await subject.open();
      outside.click();
      expect(subject.isOpen()).to.equal(false);
      expect(document.activeElement !== subject.trigger, 'focus is not taken back for a click').to.equal(true);
    });

    it('stays open for a click inside it', async () => {
      await subject.open();
      subject.field().click();
      subject.root.click();
      expect(subject.isOpen()).to.equal(true);
    });

    it('closes when focus moves to an element outside, which keeps the focus', async () => {
      await subject.open();
      outside.focus();
      expect(subject.isOpen()).to.equal(false);
      expect(document.activeElement === outside).to.equal(true);
    });

    it('stays open while focus moves within it, trigger included', async () => {
      await subject.open();
      subject.trigger.focus();
      expect(subject.isOpen()).to.equal(true);
      subject.field().focus();
      expect(subject.isOpen()).to.equal(true);
    });

    it('closes on Escape, gives the trigger focus back, and takes the key from the page', async () => {
      await subject.open();
      const seen: string[] = [];
      const page = (): void => { seen.push('page'); };
      document.addEventListener('keydown', page);
      const closing = press(subject.field(), 'Escape');
      await nextTask();
      document.removeEventListener('keydown', page);
      expect([closing.defaultPrevented, subject.isOpen(), document.activeElement]).to.deep.equal([true, false, subject.trigger]);
      expect(seen, 'the page\'s own handlers never hear it').to.deep.equal([]);
    });

    it('leaves the Escape of an IME composition to the composition', async () => {
      await subject.open();
      for (const composing of [{isComposing: true}, {keyCode: 229}]) {
        expect(press(subject.field(), 'Escape', composing).defaultPrevented).to.equal(false);
        expect(subject.isOpen()).to.equal(true);
      }
    });

    it('holds no listener once closed: the next Escape is the page\'s', async () => {
      await subject.open();
      press(subject.field(), 'Escape');
      await nextTask();
      outside.focus();
      expect(press(document, 'Escape').defaultPrevented).to.equal(false);
    });

    it('closes first on Escape inside a dialog, and leaves the dialog to the next one', async () => {
      const dialog = document.createElement('dialog');
      document.body.append(dialog);
      const inner = await mount(dialog);
      dialog.showModal();
      try {
        await inner.open();
        await sendKeys({press: 'Escape'});
        await nextTask();
        expect([inner.isOpen(), dialog.open], 'the popover closes, the dialog stays').to.deep.equal([false, true]);
        await sendKeys({press: 'Escape'});
        expect(dialog.open, 'and the next Escape is the dialog\'s').to.equal(false);
      } finally {
        if (dialog.open) dialog.close();
      }
    });
  });
}
