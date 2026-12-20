// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Isolated living catalog for foundations, icons, primitives, and DS elements. */

import {html, render} from 'lit';
import '../design-system/index.css';
import '../styles/design-system.css';
import {
  defineDesignSystemElements,
  type DlPicker,
  icon,
  ICON_REGISTRY,
  type IconName,
  rovingFocusKeydown,
} from '../design-system/index.ts';

defineDesignSystemElements();

const TOKEN_NAMES = [
  'color-bg-base',
  'color-bg-surface',
  'color-text-primary',
  'color-text-muted',
  'color-accent-action',
  'color-danger',
  'color-success',
  'color-chart-1',
  'color-chart-2',
  'color-chart-3',
  'color-chart-4',
  'color-chart-5',
  'color-chart-6',
  'color-chart-7',
  'color-chart-8',
  'color-border-subtle',
  'focus-ring-color',
  'radius-control',
  'radius-dialog',
  'duration-control',
] as const;

const PICKER_CHOICES = [
  {value: 'a', name: 'Alpha'},
  {value: 'b', name: 'Beta'},
  {value: 'c', name: 'Gamma'},
] as const;

/** The anchored single-choice picker: its owner draws the trigger and the choices from primitives, and the
 *  element owns the open state, the roving focus, the dismissal and the pressed state. */
function pickerSpecimen() {
  return html`
    <dl-picker data-ds-picker value="b">
      <button class="dl-btn" type="button" data-picker-trigger>
        <span data-picker-label>Beta</span>${icon('chevron-down', {size: 'xs'})}
      </button>
      <div class="dl-popover ds-picker-panel dl-anchored" data-picker-panel role="dialog" aria-label="Picker specimen">
        ${PICKER_CHOICES.map(({value, name}) => html`
          <button class="dl-popover-item" type="button" value=${value}>
            <span class="dl-popover-radio" aria-hidden="true"></span><span>${name}</span>
          </button>`)}
      </div>
    </dl-picker>`;
}

/** A picker at the foot of a box that scrolls: it opens upward where the box has no room below it, and its panel
 *  is bounded to the room it has. */
function pickerBoundedSpecimen() {
  return html`<div class="ds-picker-bound" data-ds-picker-bound>${pickerSpecimen()}</div>`;
}

/** The status pill (neutral and semantic tones) and unread dot, in a line of words. */
function tagSpecimen() {
  return html`
    <p class="dl-note">
      Tag:
      <span class="dl-tag">credential</span>
      <span class="dl-tag">Disabled</span>
      <span class="dl-tag" data-tone="active">Active</span>
      <span class="dl-tag" data-tone="action">Action needed</span>
      <span class="dl-tag" data-tone="alert">Alert</span>
    </p>
    <p class="dl-note">
      Unread dot:
      <span class="dl-unread-dot" aria-hidden="true"></span> Action
      <span class="dl-unread-dot" data-tone="alert" aria-hidden="true"></span> Alert
    </p>`;
}

/** The field primitive: a labelled field, one whose content is refused (its border and its error line), one
 *  that cannot be edited, and a fieldset whose legend is the label. `id` keeps two specimens' ids apart. */
function fieldSpecimens(id: string) {
  return html`
    <div class="ds-fields">
      <label class="dl-field">
        <span class="dl-field-label">Label</span>
        <input class="dl-input" type="text" value="Lark Docs">
      </label>
      <label class="dl-field">
        <span class="dl-field-label">Endpoint</span>
        <input class="dl-input" type="url" value="not a url" aria-describedby="ds-field-error-${id}" aria-invalid="true">
        <p class="dl-field-error" id="ds-field-error-${id}">That is not an address the Agent can reach.</p>
      </label>
      <label class="dl-field">
        <span class="dl-field-label">Region</span>
        <input class="dl-input" type="text" value="eu-west" disabled>
      </label>
      <fieldset class="dl-field">
        <legend class="dl-field-label">Fieldset legend</legend>
        <div class="dl-chips">
          <label class="dl-chip"><input type="radio" name="ds-field-radio-${id}" checked>One</label>
          <label class="dl-chip"><input type="radio" name="ds-field-radio-${id}">Two</label>
        </div>
      </fieldset>
      <div class="ds-field-row" data-ds-field-row>
        <label class="dl-field">
          <span class="dl-field-label">Short</span>
          <input class="dl-input" type="text" value="Beside a taller field">
        </label>
        <fieldset class="dl-field">
          <legend class="dl-field-label">Taller neighbour</legend>
          <div class="dl-chips">
            ${['One', 'Two', 'Three', 'Four'].map((name) => html`<label class="dl-chip"><input type="radio" name="ds-field-tall-${id}">${name}</label>`)}
          </div>
        </fieldset>
      </div>
    </div>`;
}

/** A callout in each tone, a field row whose buttons stand on the controls' line, and a list card of form entries.
 *  `id` keeps two specimens' ids apart. */
function formSpecimens(id: string) {
  return html`
    <div class="ds-fields">
      <p class="dl-callout" role="status" aria-label="Callout specimen">A callout says what the reader must not miss.</p>
      <p class="dl-callout" data-tone="action" role="status" aria-label="Action callout specimen">
        Lowering this stops every Schedule whose identity was confirmed longer ago than the new number.
      </p>
      <p class="dl-callout" data-tone="alert" role="alert" aria-label="Alert callout specimen">
        max_age_days: Input should be greater than or equal to 1
      </p>
      <ul class="dl-list-card" role="list" aria-label="Form entry specimen">
        <li class="dl-list-card-entry">
          <div class="dl-field-row">
            <label class="dl-field">
              <span class="dl-field-label">Claim</span>
              <input class="dl-input" type="text" value="email">
            </label>
            <label class="dl-field">
              <span class="dl-field-label">Value</span>
              <input class="dl-input" type="text" value="intern@example.com">
            </label>
            <div class="dl-field-row-actions">
              <button class="dl-icon-button" type="button" aria-label="Move rule up ${id}">${icon('move-up', {size: 'sm'})}</button>
              <button class="dl-icon-button" type="button" aria-label="Move rule down ${id}">${icon('move-down', {size: 'sm'})}</button>
              <button class="dl-icon-button" type="button" aria-label="Remove rule ${id}">${icon('remove', {size: 'sm'})}</button>
            </div>
          </div>
        </li>
        <li class="dl-list-card-entry">
          <p class="dl-note">The second entry: the list draws the hairline before it.</p>
        </li>
      </ul>
    </div>`;
}

/** An aside with a mark leading its words, and one that names terms and the statements they name. */
function asideSpecimens() {
  return html`
    <div class="ds-fields">
      <div class="dl-aside" aria-label="Aside specimen with a mark">
        <span class="dl-aside-icon">${icon('info', {size: 'sm'})}</span>
        <span>Turn it on to view, forget or clear the stored memories.</span>
      </div>
      <dl class="dl-aside dl-aside--terms" aria-label="Aside specimen with terms">
        <dt>May include</dt>
        <dd>Your messages and the agent's answers, its reasoning and tool calls, and your feedback on them.</dd>
        <dt>Never includes</dt>
        <dd>The passwords of your agent accounts and the secrets of your connections.</dd>
      </dl>
    </div>`;
}

/** A tablist with its panel, and one with a disabled tab. The first follows the contract the README documents
 *  (wired below). */
function tabsSpecimen(id: string) {
  return html`
    <div class="dl-tabs" role="tablist" aria-label="Tabs specimen" data-ds-tabs>
      ${['Connections', 'Roles', 'History'].map((name, index) => html`
        <button class="dl-tab" type="button" role="tab" id="ds-tab-${id}-${index}" aria-selected=${String(index === 0)}
                aria-controls="ds-tab-panel-${id}" tabindex=${index === 0 ? '0' : '-1'}>${name}</button>`)}
    </div>
    <div class="dl-tabs" role="tablist" aria-label="Disabled tab specimen">
      <button class="dl-tab" type="button" role="tab" aria-selected="true" tabindex="0">Shown</button>
      <button class="dl-tab" type="button" role="tab" aria-selected="false" tabindex="-1" disabled>Off</button>
    </div>
    <p class="dl-note" id="ds-tab-panel-${id}" role="tabpanel" aria-labelledby="ds-tab-${id}-0">Connections is showing.</p>`;
}

/** Where a glyph comes from: its source, and the shape it was derived from where this product drew it, so
 *  the catalog never shows an authored solid as if the source shipped it. */
function provenance(name: IconName): string {
  const {source, derivedFrom} = ICON_REGISTRY[name];
  return derivedFrom === null ? source : `${source} · ${derivedFrom}`;
}

const host = document.getElementById('ds-primitives');
if (host) {
  render(html`
    <article class="ds-card">
      <h2>Theme and state matrix</h2>
      <div class="ds-stage">
        <button class="dl-btn" type="button" data-color-mode="dark">Dark</button>
        <button class="dl-btn" type="button" data-color-mode="light">Light</button>
        <button class="dl-btn" type="button" disabled>Disabled</button>
        <button class="dl-icon-button" type="button" aria-label="Add item">
          ${icon('add', {size: 'md'})}
        </button>
        <span class="ds-forced-colors-note">Forced-colors: native borders and Highlight focus ring.</span>
      </div>
    </article>

    <article class="ds-card">
      <h2>Semantic icon registry</h2>
      <div class="ds-icon-grid">
        ${(Object.keys(ICON_REGISTRY) as IconName[]).map((name) => html`
          <figure class="ds-icon-specimen">
            ${icon(name, {size: 'md'})}
            <figcaption><code>${name}</code><small>${provenance(name)}</small></figcaption>
          </figure>
        `)}
      </div>
    </article>

    <article class="ds-card">
      <h2>Action row</h2>
      <div class="dl-action-row">
        <button type="button">Agent traces</button>
        <button type="button">Fork</button>
        <span class="ds-action-part" data-action-part>
          <button class="dl-icon-button dl-icon-button--dense" type="button" aria-label="Good answer">
            ${icon('thumbs-up', {size: 'xs'})}
          </button>
          <button class="dl-icon-button dl-icon-button--dense" type="button" aria-label="Bad answer">
            ${icon('thumbs-down', {size: 'xs'})}
          </button>
        </span>
        <span class="dl-note">1,234 tokens</span>
      </div>
    </article>

    <article class="ds-card">
      <h2>Native-first controls</h2>
      <div class="ds-viewport-matrix">
        <section class="ds-viewport ds-viewport--390" aria-label="390 pixel specimen">
          <strong>390px</strong>
          <div class="ds-stage">
            <button class="dl-btn" type="button">Standard</button>
            <button class="dl-btn dl-btn-danger-text" type="button">Destructive</button>
            <button class="dl-btn dl-btn-primary" type="button">Primary</button>
            <button class="dl-btn dl-btn-primary" type="button" disabled>Primary disabled</button>
            <button class="dl-btn dl-btn-primary" type="button" aria-disabled="true" aria-busy="true">Primary busy, keeps focus</button>
            <button class="dl-btn" type="button">${icon('add', {size: 'xs'})}With an icon</button>
            <button class="dl-btn dl-btn-quiet" type="button">Quiet</button>
            <button class="dl-btn dl-btn-quiet" type="button" aria-pressed="true">${icon('independent', {size: 'sm'})}Quiet, switched on</button>
            <button class="dl-btn dl-btn-quiet" type="button" aria-pressed="true" disabled>Quiet, on and fixed</button>
            <label class="dl-dialog-checkbox"><input type="checkbox" checked> Checkbox</label>
            <label class="dl-dialog-checkbox"><input type="radio" checked> Radio</label>
            <button class="dl-switch" type="button" role="switch" aria-checked="false"
                    aria-label="Switch off specimen"></button>
            <button class="dl-switch" type="button" role="switch" aria-checked="true"
                    aria-label="Switch on specimen"></button>
            <button class="dl-switch" type="button" role="switch" aria-checked="false" disabled
                    aria-label="Switch disabled specimen"></button>
            <textarea class="dl-dialog-input" rows="2" placeholder="Text input"></textarea>
            <input class="dl-input" type="search" placeholder="Search specimen">
            <p class="dl-note">One quiet line that says what is happening.</p>
            <p class="dl-note">Marked: <mark class="dl-mark">found words</mark></p>
            <p class="dl-note">Monospace: <code>search_documents</code>, <kbd>Esc</kbd>, <samp>exit 0</samp></p>
            ${tagSpecimen()}
            <article class="dl-quote-card ds-list-width" aria-label="Quote card specimen">
              <header class="dl-quote-card-head">
                <span>From the conversation</span><span class="dl-quote-card-title">Gold research</span>
                <time datetime="2026-12-18T09:00:00Z">Dec 18, 09:00</time>
              </header>
              <div class="dl-quote-card-text">The case is sealed.
See previous/case.json.</div>
            </article>
            <article class="dl-quote-card ds-list-width" data-tone="quiet" aria-label="Quiet quote card specimen">
              <header class="dl-quote-card-head"><span>To the conversation</span><span class="dl-quote-card-title">Scheduled check</span></header>
              <div class="dl-quote-card-text">Thanks, nothing further.</div>
            </article>
            <div class="dl-scroll-x ds-list-width" tabindex="0">
              <table class="ds-scroll-x-table">
                <tbody><tr><td>A block wider than its column</td><td>scrolls sideways in its own box</td><td>and the text around it never does</td></tr></tbody>
              </table>
            </div>
            ${fieldSpecimens('narrow')}
            ${formSpecimens('narrow')}
            ${asideSpecimens()}
            ${tabsSpecimen('narrow')}
            ${pickerSpecimen()}
            ${pickerBoundedSpecimen()}
            <button class="dl-text-action" type="button">2 reads skipped</button>
            <nav class="ds-nav" aria-label="Navigation item specimen">
              <p class="dl-nav-group-label">Group label</p>
              <button class="dl-nav-item" type="button" aria-current="page">
                <span class="dl-nav-item-icon">${icon('connections', {size: 'sm'})}</span>
                <span class="dl-nav-item-text"><span class="dl-nav-item-label">Selected</span></span>
                <span class="dl-nav-item-status">1/2</span>
              </button>
              <button class="dl-nav-item" type="button">
                <span class="dl-nav-item-icon">${icon('agent-accounts', {size: 'sm'})}</span>
                <span class="dl-nav-item-text"><span class="dl-nav-item-label">Idle</span></span>
                <span class="dl-nav-item-status">3</span>
              </button>
              <button class="dl-nav-item" type="button" aria-label="Notices, 3 waiting">
                <span class="dl-nav-item-icon">${icon('bell', {size: 'sm'})}</span>
                <span class="dl-nav-item-text"><span class="dl-nav-item-label">Notices</span></span>
                <span class="dl-nav-item-status dl-nav-item-status--count" aria-hidden="true">3</span>
              </button>
              <button class="dl-nav-item" type="button" aria-label="Alerts, 2 waiting">
                <span class="dl-nav-item-icon">${icon('bell', {size: 'sm'})}</span>
                <span class="dl-nav-item-text"><span class="dl-nav-item-label">Alerts</span></span>
                <span class="dl-nav-item-status dl-nav-item-status--count" data-tone="alert" aria-hidden="true">2</span>
              </button>
              <button class="dl-nav-item" type="button" disabled>
                <span class="dl-nav-item-icon">${icon('connections', {size: 'sm'})}</span>
                <span class="dl-nav-item-text"><span class="dl-nav-item-label">Disabled</span></span>
              </button>
            </nav>
            <nav class="dl-list-card ds-list-width" aria-label="Navigation list form specimen">
              <button class="dl-nav-item dl-nav-item--list" type="button">
                <span class="dl-nav-item-icon">${icon('connections', {size: 'sm'})}</span>
                <span class="dl-nav-item-text">
                  <span class="dl-nav-item-label">Connections</span>
                  <span class="dl-nav-item-detail">MCP · 1 of 2 enabled</span>
                </span>
                <span class="dl-nav-item-status" aria-hidden="true">1/2</span>
                <span class="dl-nav-item-disclosure" aria-hidden="true">${icon('disclosure', {size: 'sm'})}</span>
              </button>
              <button class="dl-nav-item dl-nav-item--list" type="button">
                <span class="dl-nav-item-icon">${icon('agent-accounts', {size: 'sm'})}</span>
                <span class="dl-nav-item-text">
                  <span class="dl-nav-item-label">Agent Accounts</span>
                  <span class="dl-nav-item-detail">3 websites</span>
                </span>
                <span class="dl-nav-item-status" aria-hidden="true">3</span>
                <span class="dl-nav-item-disclosure" aria-hidden="true">${icon('disclosure', {size: 'sm'})}</span>
              </button>
            </nav>
            <ul class="dl-list-card ds-list-width" role="list" aria-label="List card specimen">
              <li>
                <button class="dl-nav-item dl-nav-item--list" type="button">
                  <span class="dl-nav-item-text">
                    <span class="dl-nav-item-label">Weekly review</span>
                    <span class="dl-nav-item-detail">Mondays at 08:00 · Next: tomorrow 08:00</span>
                  </span>
                  <span class="dl-nav-item-disclosure" aria-hidden="true">${icon('disclosure', {size: 'sm'})}</span>
                </button>
              </li>
              <li>
                <button class="dl-nav-item dl-nav-item--list" type="button">
                  <span class="dl-nav-item-text">
                    <span class="dl-nav-item-label">Filing watch</span>
                    <span class="dl-nav-item-detail">Weekdays at 07:30 · Paused</span>
                  </span>
                  <span class="dl-nav-item-disclosure" aria-hidden="true">${icon('disclosure', {size: 'sm'})}</span>
                </button>
              </li>
            </ul>
            <div class="dl-list-card ds-list-width" role="radiogroup" aria-label="Choice row specimen">
              <label class="dl-dialog-checkbox dl-dialog-checkbox--row">
                <input type="radio" name="ds-choice" checked> Automatic
              </label>
              <label class="dl-dialog-checkbox dl-dialog-checkbox--row">
                <input type="radio" name="ds-choice"> English
              </label>
            </div>
            <div class="dl-chips" role="radiogroup" aria-label="Chip radio specimen">
              <label class="dl-chip"><input type="radio" name="ds-chip" checked>Daily</label>
              <label class="dl-chip"><input type="radio" name="ds-chip">Weekly</label>
              <label class="dl-chip"><input type="radio" name="ds-chip">Monthly</label>
              <label class="dl-chip"><input type="radio" name="ds-chip" disabled>Custom</label>
            </div>
            <div class="dl-chips" role="radiogroup" aria-label="Short chip specimen">
              <label class="dl-chip"><input type="radio" name="ds-chip-short">Off</label>
              <label class="dl-chip"><input type="radio" name="ds-chip-short" checked>On</label>
            </div>
            <div class="dl-chips" role="group" aria-label="Chip checkbox specimen">
              <label class="dl-chip"><input type="checkbox" checked>Mon</label>
              <label class="dl-chip"><input type="checkbox">Tue</label>
              <label class="dl-chip"><input type="checkbox" checked>Wed</label>
            </div>
          </div>
        </section>
        <section class="ds-viewport ds-viewport--1440" aria-label="1440 pixel specimen">
          <strong>1440px</strong>
          <div class="ds-stage">
            <button class="dl-btn" type="button">Standard</button>
            <button class="dl-btn" type="button" disabled>Disabled</button>
            <button class="dl-btn" id="ds-dialog-open" type="button">Open dialog</button>
            <button class="dl-switch dl-switch--dense" type="button" role="switch" aria-checked="false"
                    aria-label="Dense switch off specimen"></button>
            <button class="dl-switch dl-switch--dense" type="button" role="switch" aria-checked="true"
                    aria-label="Dense switch on specimen"></button>
            <button class="dl-text-action dl-text-action--disclosure" type="button" aria-expanded="false">
              3 reads skipped ${icon('chevron-down', {size: 'xs'})}
            </button>
            ${tagSpecimen()}
            ${fieldSpecimens('wide')}
            ${formSpecimens('wide')}
            ${asideSpecimens()}
            ${tabsSpecimen('wide')}
            ${pickerSpecimen()}
          </div>
          <div class="ds-stage">
            <div class="dl-dialog-actions" role="group" aria-label="Dialog actions specimen">
              <button type="button">Close</button>
              <button class="dl-btn dl-btn-primary" type="button">New schedule</button>
              <button class="dl-btn dl-btn-primary" type="button" disabled>Disabled</button>
            </div>
          </div>
        </section>
      </div>
      <dialog class="confirm-dialog" id="ds-dialog" aria-labelledby="ds-dialog-title">
        <form method="dialog">
          <h2 id="ds-dialog-title">Native dialog primitive</h2>
          <p>Focus, Escape, and modality remain browser-owned.</p>
          <p class="dl-note">A note inside the dialog keeps its own face.</p>
          <div class="dl-dialog-actions">
            <button type="submit">Cancel</button>
            <button class="dl-dialog-danger" type="submit">Confirm</button>
          </div>
        </form>
      </dialog>
    </article>

    <article class="ds-card">
      <h2>Split layout</h2>
      <dl-split-layout class="ds-split" orientation="horizontal" primary="start"
                       size="180" min="100" max="300">
        <div class="ds-pane" slot="start">Primary pane</div>
        <div class="ds-pane" slot="end">Flexible pane</div>
      </dl-split-layout>
    </article>
  `, host);
}

const tokenHost = document.getElementById('ds-tokens');
if (tokenHost) {
  const styles = getComputedStyle(document.documentElement);
  render(html`
    <article class="ds-card">
      <h2>Runtime CSS authority</h2>
      <div class="ds-token-group">
        ${TOKEN_NAMES.map((name) => html`
          <div class="ds-token-row">
            <span class="ds-token-swatch" style=${`background:var(--${name})`}></span>
            <code class="dl-note">--${name}: ${styles.getPropertyValue(`--${name}`).trim()}</code>
          </div>
        `)}
      </div>
    </article>
  `, tokenHost);
}

document.querySelectorAll<HTMLButtonElement>('[data-color-mode]').forEach((button) => {
  button.addEventListener('click', () => {
    const mode = button.dataset.colorMode ?? 'dark';
    document.documentElement.setAttribute('data-color-mode', mode);
    document.documentElement.style.colorScheme = mode;
  });
});
// Each tab specimen follows the contract it documents: roving tabindex, arrows and Home/End through
// rovingFocusKeydown, and selection on focus (the panes cost nothing to show).
document.querySelectorAll<HTMLElement>('[data-ds-tabs]').forEach((list) => {
  const tabs = [...list.querySelectorAll<HTMLButtonElement>('[role="tab"]')];
  const panel = document.getElementById(tabs[0]?.getAttribute('aria-controls') ?? '');
  const select = (tab: HTMLButtonElement): void => {
    for (const each of tabs) {
      each.setAttribute('aria-selected', String(each === tab));
      each.tabIndex = each === tab ? 0 : -1;
    }
    panel?.setAttribute('aria-labelledby', tab.id);
    if (panel) panel.textContent = `${tab.textContent ?? ''} is showing.`;
  };
  for (const tab of tabs) {
    tab.addEventListener('click', () => { select(tab); });
    tab.addEventListener('keydown', (event) => {
      if (rovingFocusKeydown(event, tabs, {orientation: 'horizontal'})) select(document.activeElement as HTMLButtonElement);
    });
  }
});
// A picker says what was chosen; its owner decides what that does. Here, the trigger shows it.
document.querySelectorAll<DlPicker>('dl-picker[data-ds-picker]').forEach((picker) => {
  picker.addEventListener('dl-picker-change', (event) => {
    const label = picker.querySelector('[data-picker-label]');
    const name = picker.querySelector(`.dl-popover-item[value="${event.detail.value}"]`)?.textContent?.trim();
    if (label && name) label.textContent = name;
  });
});
document.getElementById('ds-dialog-open')?.addEventListener('click', () => {
  document.querySelector<HTMLDialogElement>('#ds-dialog')?.showModal();
});
