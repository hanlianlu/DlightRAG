// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import type {ReactiveController, ReactiveControllerHost} from 'lit';
import {Dismissal, holdsFocus} from '../design-system/index.ts';

interface TriggerPopoverOptions {
    /** The control the reader opened it with; closing by Escape or a choice gives focus back here. */
    trigger: () => HTMLElement | null;
    /** Move focus into the open popover; `which` is the end a menu button's key asked for. */
    enter: (which: 'first' | 'last') => void;
    /** Whether the host shows the surface the popover belongs to. A host that stops showing it has
     *  closed the popover: open is a state its surface shows, not one it remembers. Defaults to
     *  always shown, for a trigger that never leaves the page. */
    showing?: () => boolean;
}

/**
 * The state of a popover its host opens from one trigger: it closes by the design system's one dismissal
 * contract (`Dismissal`: a click outside the host, focus leaving it, Escape, taken before the dialog it may
 * stand in), when the host stops showing the surface it belongs to, and when the host leaves the document.
 * The host draws it from `open`. `dl-picker` closes by the same contract.
 *
 * The listeners exist only while it is open.
 */
export class TriggerPopover implements ReactiveController {
    #open = false;
    readonly #host: ReactiveControllerHost & HTMLElement;
    readonly #options: TriggerPopoverOptions;
    readonly #dismissal: Dismissal;

    constructor(host: ReactiveControllerHost & HTMLElement, options: TriggerPopoverOptions) {
        this.#host = host;
        this.#options = options;
        this.#dismissal = new Dismissal({root: () => host, dismiss: (restoreFocus) => { this.close(restoreFocus); }});
        host.addController(this);
    }

    get open(): boolean {
        return this.#open;
    }

    /** The trigger's click. */
    toggle = (): void => {
        if (this.#open) this.close();
        else this.show();
    };

    show(which: 'first' | 'last' = 'first'): void {
        this.#open = true;
        this.#host.requestUpdate();
        void this.#host.updateComplete.then(() => { this.#options.enter(which); });
    }

    /** Close it; with `restoreFocus` the trigger takes focus back, unless the reader has moved on. */
    close(restoreFocus = false): void {
        this.#open = false;
        this.#host.requestUpdate();
        if (restoreFocus && holdsFocus(this.#host)) {
            void this.#host.updateComplete.then(() => { this.#options.trigger()?.focus(); });
        }
    }

    /** A host that stops showing the surface has closed the popover for the render that hides it,
     *  so the state it would come back with is not a popover the reader left open. */
    hostUpdate(): void {
        if (this.#open && !(this.#options.showing?.() ?? true)) this.close();
    }

    hostUpdated(): void {
        if (this.#open) this.#dismissal.arm();
        else this.#dismissal.disarm();
    }

    hostDisconnected(): void {
        if (this.#open) this.close();
        this.#dismissal.disarm();
    }
}
