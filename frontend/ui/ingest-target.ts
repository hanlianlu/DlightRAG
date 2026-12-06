// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {msg, str} from '@lit/localize';
import {html, nothing, type TemplateResult} from 'lit';
import {live} from 'lit/directives/live.js';
import {repeat} from 'lit/directives/repeat.js';
import {icon, type DlPicker, type PickerChangeDetail} from '../design-system/index.ts';
import {LightElement, StoreController} from '../lib/lit-host.ts';
import {type AppHandles, productionHandles } from '../stores/app-handles.ts';
import type {WorkspaceRecord} from '../stores/workspace-store.ts';
import './workspace-create.ts';
import ingestStyles from '../styles/ingest-target.module.css';

/** Picks which workspace an upload lands in; shown only while Files is open. The design system's picker owns
 *  the popover (its open state, focus, dismissal, and which choice is pressed); this element says what the
 *  choices are and what choosing one does. */
export class DlIngestTarget extends LightElement {
    static properties = {
        handles: {attribute: false},
        active: {attribute: false},
    };

    declare handles: AppHandles;
    declare active: boolean;

    constructor() {
        super();
        this.handles = productionHandles();
        this.active = false;
        /** Store reads: workspaces.records, ingest.workspace. */
        new StoreController(this, () => [this.handles.workspaces, this.handles.ingest]);
    }

    protected override updated(): void {
        this.classList.add(ingestStyles['ingest-target']);
    }

    get #displayName(): string {
        const workspace = this.handles.ingest.workspace;
        return this.handles.workspaces.records.find((r) => r.workspace === workspace)?.displayName
            ?? workspace;
    }

    #chosen = (event: CustomEvent<PickerChangeDetail>): void => {
        this.handles.ingest.set(event.detail.value);
    };

    /** A workspace made from the popover is the target, and the popover has done its work. */
    #created = (event: Event): void => {
        (event.currentTarget as DlPicker).close(true);
    };

    #renderOption(record: WorkspaceRecord) {
        return html`
            <button class="dl-popover-item" type="button" data-ingest-workspace-choice value=${record.workspace}>
                <span class="dl-popover-radio" aria-hidden="true"></span>
                <span>${record.displayName}</span>
            </button>
        `;
    }

    protected override render(): TemplateResult | typeof nothing {
        if (!this.active) return nothing;
        const displayName = this.#displayName;
        const sorted = [...this.handles.workspaces.records]
            .sort((left, right) => left.displayName.localeCompare(right.displayName));
        return html`
            <dl-picker value=${live(this.handles.ingest.workspace)}
                       @dl-picker-change=${this.#chosen} @dl-workspace-created=${this.#created}>
                <button
                    class=${ingestStyles['ingest-target-pill']}
                    id="ingest-target-trigger"
                    data-picker-trigger
                    data-ingest-pill
                    type="button"
                    aria-label=${msg(str`Files in ${displayName}; choose file workspace`, {id: 'ingestTarget.filesInAria'})}
                >
                    <span class=${ingestStyles['ingest-target-dot']}></span>
                    <span class=${ingestStyles['ingest-target-name']} data-ingest-name>${displayName}</span>
                    <span class=${ingestStyles['ingest-target-caret']}>
                        ${icon('chevron-down', {size: 'xs'})}
                    </span>
                </button>
                <div
                    class="dl-popover ${ingestStyles.popover} dl-anchored"
                    id="ingest-target-popover"
                    data-picker-panel
                    role="dialog"
                    aria-label=${msg('Select ingest workspace', {id: 'ingestTarget.selectWorkspaceAria'})}
                >
                    ${repeat(sorted, (record) => record.workspace, (record) => this.#renderOption(record))}
                    <dl-workspace-create .handles=${this.handles}></dl-workspace-create>
                </div>
            </dl-picker>
        `;
    }
}

customElements.define('dl-ingest-target', DlIngestTarget);

declare global {
    interface HTMLElementTagNameMap {
        'dl-ingest-target': DlIngestTarget;
    }
}
