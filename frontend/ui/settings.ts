// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** Settings Dialog Feature: the native dialog, its navigation, and the one page beside it.
 *
 * The dialog owns what is common to every page: opening and closing, focus, which page shows, and
 * the title, description, and notices around it. Each page is an element of its own that owns its
 * data and reports a typed summary for the navigation row to show. Pages are mounted while the
 * dialog is open and hidden while another shows, so a page that polls keeps its status fresh;
 * closing tears them down. Profile Memory is the one page that stays in the dialog while it is
 * closed, because a live Memory change arrives with an Undo whenever Chat says so. It also keeps a
 * scrolling window of its own: it fills the pane beside the description, so a long list of stored
 * memories scrolls in its card while the switch above it and the Clear action below stay put. A
 * notice shows in a toast region of the dialog's own, in the top layer with it, because the shell's
 * would sit under the scrim; a page's notice reaches it whichever level a phone is on, and so does
 * one the shell raises while the dialog is open. What still awaits the reader when the dialog
 * closes, an Undo or an error, goes on in the shell's region.
 *
 * On a phone the same markup is two levels: the section list, then one page with a Back button.
 */

import {msg, str} from '@lit/localize';
import {html, nothing, type PropertyValues, type TemplateResult} from 'lit';
import {createRef, ref, type Ref} from 'lit/directives/ref.js';
import type {MemoryOperationEvent} from '../api/memory.ts';
import {type IconName, icon, rovingFocusKeydown} from '../design-system/index.ts';
import {PHONE_DIALOG_MEDIA} from '../lib/breakpoints.ts';
import {focusedElement} from '../lib/dom.ts';
import {LightElement, MediaController} from '../lib/lit-host.ts';
import {type AppHandles, productionHandles} from '../stores/app-handles.ts';
import styles from '../styles/settings-dialog.module.css';
import shared from '../styles/settings-page.module.css';
import {modalResult, publishModalState, showOwnedModal} from './modal.ts';
import './settings-agent-accounts.ts';
import './settings-connections.ts';
import './settings-conversations.ts';
import {languageLabel} from './settings-language.ts';
import './settings-memory.ts';
import './settings-models.ts';
import './settings-notifications.ts';
import './settings-policies.ts';
import './settings-privacy.ts';
import './settings-skills.ts';
import type {SettingsSection, SettingsSummary} from './settings-summary.ts';
import './toast.ts';
import {requestToast} from './toast-request.ts';
import {type ToastRequestDetail, toastRegionOf} from './toast.ts';

type Group = 'agent' | 'data' | 'general' | 'deployment';

interface SectionDefinition {
  section: SettingsSection;
  group: Group;
  icon: IconName;
  label: () => string;
  description: () => string;
  /** The page holds a scrolling window of its own, so it fills the pane instead of letting it scroll. */
  fills?: boolean;
}

// Non-empty by its type, so the dialog's fallback page is always there to read.
const SECTIONS: readonly [SectionDefinition, ...SectionDefinition[]] = [
  {
    section: 'connections',
    group: 'agent',
    icon: 'connections',
    label: () => msg('Connections', {id: 'settings.connections'}),
    description: () => msg(
      'External MCP servers that the agent can call. Turning the first one on asks you to confirm once.',
      {id: 'settings.connectionsDescription'},
    ),
  },
  {
    section: 'agent-accounts',
    group: 'agent',
    icon: 'agent-accounts',
    label: () => msg('Agent Accounts', {id: 'settings.agentAccounts'}),
    description: () => msg(
      'Accounts the agent registered on websites. DlightRAG generates and seals each password; nobody can view it.',
      {id: 'settings.agentAccountsDescription'},
    ),
  },
  {
    section: 'memory',
    group: 'agent',
    icon: 'profile-memory',
    label: () => msg('Profile Memory', {id: 'settings.profileMemory'}),
    description: () => msg(
      'Preferences and facts the agent remembers about you across conversations.',
      {id: 'settings.memoryDescription'},
    ),
    fills: true,
  },
  {
    section: 'skills',
    group: 'agent',
    icon: 'skills',
    label: () => msg('Skills', {id: 'settings.skills'}),
    description: () => msg(
      'Instructions the agent can load when they fit the task. Turn one off to keep it without the agent using it; delete removes it for good.',
      {id: 'settings.skillsDescription'},
    ),
  },
  {
    section: 'conversations',
    group: 'data',
    icon: 'conversations',
    label: () => msg('Conversation Sessions', {id: 'settings.conversationSessions'}),
    description: () => msg('Conversations retain 365 days', {id: 'settings.retentionNote'}),
  },
  {
    section: 'privacy',
    group: 'data',
    icon: 'privacy',
    label: () => msg('Privacy', {id: 'settings.privacy'}),
    description: () => msg(
      'Choose whether your conversations may be used to improve DlightRAG.',
      {id: 'settings.privacyDescription'},
    ),
  },
  {
    section: 'language',
    group: 'general',
    icon: 'language',
    label: () => msg('Language', {id: 'settings.language'}),
    description: () => msg('The language of the interface.', {id: 'settings.languageDescription'}),
  },
  {
    section: 'notifications',
    group: 'general',
    icon: 'bell',
    label: () => msg('Notifications', {id: 'settings.notifications'}),
    description: () => msg(
      'Choose how DlightRAG alerts you when a Run finishes or a Notice arrives.',
      {id: 'settings.notificationsDescription'},
    ),
  },
  {
    section: 'models',
    group: 'deployment',
    icon: 'models',
    label: () => msg('Models', {id: 'settings.models'}),
    description: () => msg(
      'The accounts and keys this deployment calls models with, and which model each role uses. A change applies to Runs accepted after it is published.',
      {id: 'settings.modelsDescription'},
    ),
  },
  {
    section: 'policies',
    group: 'deployment',
    icon: 'policies',
    label: () => msg('Runtime policies', {id: 'settings.policies'}),
    description: () => msg(
      'Settings an administrator changes while the product runs: what each user is offered and how far automatic work is trusted.',
      {id: 'settings.policiesDescription'},
    ),
  },
];

const GROUPS: readonly {group: Group; label: () => string}[] = [
  {group: 'agent', label: () => msg('Agent', {id: 'settings.groupAgent'})},
  {group: 'data', label: () => msg('Data', {id: 'settings.groupData'})},
  {group: 'general', label: () => msg('General', {id: 'settings.groupGeneral'})},
  {group: 'deployment', label: () => msg('Deployment', {id: 'settings.groupDeployment'})},
];

/** A short status for a desktop row, and the full line a phone's list shows under the name. */
function statusOf(
  summary: SettingsSummary | undefined,
  hasOlderConversations = false,
): {short: string; detail: string} {
  const none = {short: '', detail: ''};
  if (!summary) return none;
  switch (summary.section) {
    case 'connections':
      return summary.total === 0
        ? {short: '', detail: msg('MCP · none yet', {id: 'settings.status.connectionsNone'})}
        : {
          short: `${summary.enabled}/${summary.total}`,
          detail: msg(str`MCP · ${summary.enabled} of ${summary.total} enabled`, {id: 'settings.status.connections'}),
        };
    case 'agent-accounts':
      return {
        short: String(summary.count),
        detail: summary.count === 0
          ? msg('None yet', {id: 'settings.status.accountsNone'})
          : summary.count === 1
            ? msg('1 website', {id: 'settings.status.accountsOne'})
            : msg(str`${summary.count} websites`, {id: 'settings.status.accounts'}),
      };
    case 'memory':
      if (summary.enabled === null) return none;
      if (!summary.enabled) return {short: '', detail: msg('Off', {id: 'settings.status.memoryOff'})};
      return summary.count === null
        ? {short: '', detail: msg('On', {id: 'settings.status.memoryOn'})}
        : {short: String(summary.count), detail: msg(str`On · ${summary.count} stored`, {id: 'settings.status.memoryStored'})};
    case 'skills':
      return summary.total === 0
        ? {short: '', detail: msg('None yet', {id: 'settings.status.skillsNone'})}
        : {
          short: `${summary.enabled}/${summary.total}`,
          detail: msg(str`${summary.enabled} of ${summary.total} on`, {id: 'settings.status.skills'}),
        };
    case 'conversations':
      return hasOlderConversations
        ? {
          short: `${summary.count}+`,
          detail: msg(str`${summary.count}+ conversations · kept 365 days`, {
            id: 'settings.status.conversationsMore',
          }),
        }
        : {
          short: String(summary.count),
          detail: summary.count === 1
            ? msg('1 conversation · kept 365 days', {id: 'settings.status.conversationsOne'})
            : msg(str`${summary.count} conversations · kept 365 days`, {id: 'settings.status.conversations'}),
        };
    case 'privacy':
      return {
        short: '',
        detail: summary.contribute
          ? msg('On', {id: 'settings.status.privacyOn'})
          : msg('Off', {id: 'settings.status.privacyOff'}),
      };
    case 'language':
      return {short: '', detail: languageLabel(summary.preference)};
    case 'notifications': {
      if (!summary.pushOffered) return none;
      const label = summary.pushSubscribed
        ? msg('On', {id: 'settings.status.notificationsOn'})
        : msg('Off', {id: 'settings.status.notificationsOff'});
      return {short: label, detail: label};
    }
    case 'policies':
      // No count beside the name: a number of policies that differ from their defaults says nothing the list itself
      // does not say better, with its tags. The line under the name (a phone's list, and the row's description for
      // assistive technology) says it in words.
      return summary.changed === 0
        ? {short: '', detail: msg('All at their defaults', {id: 'settings.status.policiesDefault'})}
        : {
          short: '',
          detail: summary.changed === 1
            ? msg('1 changed from its default', {id: 'settings.status.policiesOne'})
            : msg(str`${summary.changed} changed from their defaults`, {id: 'settings.status.policies'}),
        };
    case 'models':
      return {
        short: summary.connections === 0 ? '' : String(summary.connections),
        detail: !summary.configured
          ? msg('Not configured yet', {id: 'settings.status.modelsNone'})
          : summary.connections === 1
            ? msg('1 Connection', {id: 'settings.status.modelsOne'})
            : msg(str`${summary.connections} Connections`, {id: 'settings.status.models'}),
      };
  }
}

/** Owns the dialog's lifecycle, its navigation, and native Dialog semantics. */
export class DlSettingsDialog extends LightElement {
  static properties = {
    handles: {attribute: false},
    deleteAllConversations: {attribute: false},
    canManageModels: {attribute: false},
    canManagePolicies: {attribute: false},
    mounted: {state: true},
    discarding: {state: true},
    page: {state: true},
    level: {state: true},
    summaries: {state: true},
  };

  declare handles: AppHandles;
  declare deleteAllConversations: (returnFocus?: HTMLElement | null) => Promise<boolean>;
  /** The bootstrap says the reader holds `models.manage`: only then is the Models page theirs to see. */
  declare canManageModels: boolean;
  /** The bootstrap says the reader holds `runtime_policy.manage`: only then is the Runtime policies page theirs to see. */
  declare canManagePolicies: boolean;
  /** The pages are in the dialog: it is open, or it is about to be. */
  declare mounted: boolean;
  /** What the discard dialog is asking about while it asks: the pages that hold something not saved. */
  declare discarding: {models: boolean; policies: boolean};
  declare page: SettingsSection;
  /** What a phone shows: the section list, or the page the reader chose. */
  declare level: 'list' | 'page';
  declare summaries: Partial<Record<SettingsSection, SettingsSummary>>;

  #returnFocus: HTMLElement | null = null;
  readonly #phone = new MediaController(this, PHONE_DIALOG_MEDIA);
  readonly #dialogRef: Ref<HTMLDialogElement> = createRef();
  readonly #discardDialogRef: Ref<HTMLDialogElement> = createRef();
  readonly #pageTitleRef: Ref<HTMLElement> = createRef();
  readonly #pageBodyRef: Ref<HTMLElement> = createRef();
  readonly #memoryPageRef: Ref<HTMLElementTagNameMap['dl-settings-memory']> = createRef();
  readonly #modelsPageRef: Ref<HTMLElementTagNameMap['dl-settings-models']> = createRef();
  readonly #policiesPageRef: Ref<HTMLElementTagNameMap['dl-settings-policies']> = createRef();
  readonly #noticeToastRef: Ref<HTMLElementTagNameMap['dl-toast-region']> = createRef();
  readonly #errorToastRef: Ref<HTMLElementTagNameMap['dl-toast-region']> = createRef();
  readonly #navRefs = new Map<SettingsSection, Ref<HTMLButtonElement>>();

  constructor() {
    super();
    this.handles = productionHandles();
    this.deleteAllConversations = async () => false;
    this.canManageModels = false;
    this.canManagePolicies = false;
    this.mounted = false;
    this.discarding = {models: false, policies: false};
    this.page = 'connections';
    this.level = 'list';
    this.summaries = {};
  }

  override disconnectedCallback(): void {
    document.body.classList.remove('settings-open');
    super.disconnectedCallback();
  }

  protected override updated(changed: PropertyValues<this>): void {
    // A page opens at its top, whatever the one before it was scrolled to.
    if (changed.has('page')) this.#pageBodyRef.value?.scrollTo({top: 0});
  }

  /** Open Settings on a page. A page that is named opens on a phone too; otherwise a phone opens on the list. */
  async open(returnFocus?: HTMLElement | null, page?: SettingsSection): Promise<void> {
    const signal = this.lifetime;
    if (signal.aborted) return;
    this.#returnFocus = returnFocus ?? focusedElement();
    if (this.mounted && this.#dialog()?.open === false) {
      // The last session closed and its close event is still on its way: end it here, so this
      // one reads on pages of its own and not on the ones the last left behind.
      this.mounted = false;
      await this.updateComplete;
      if (signal.aborted) return;
    }
    // A page the reader is not offered (Models, without `models.manage`) is no page to open on.
    const target = this.#sections().some((item) => item.section === page) ? page : undefined;
    // Asked from inside Settings for a page that is not theirs, the reader stays where they are.
    if (page !== undefined && target === undefined && this.#dialog()?.open) return;
    this.page = target ?? 'connections';
    this.level = target === undefined ? 'list' : 'page';
    this.mounted = true;
    await this.updateComplete;
    if (signal.aborted) return;
    const dialog = this.#dialog();
    if (!dialog) return;
    if (!dialog.open) {
      dialog.returnValue = '';
      showOwnedModal(this, dialog);
      document.body.classList.add('settings-open');
    }
    this.#focusEntry();
  }

  /** The dialog while it is showing, which holds the top layer: a notice is seen there and nowhere else. */
  get openDialog(): HTMLDialogElement | null {
    const dialog = this.#dialog();
    return dialog?.open ? dialog : null;
  }

  /** Hand one live Profile Memory fact from Chat to the page that turns it into a receipt. */
  handleMemoryOperation(event: MemoryOperationEvent): void {
    this.#memoryPageRef.value?.handleOperation(event);
  }

  /** The pages this reader is offered. */
  #sections(): readonly SectionDefinition[] {
    return SECTIONS.filter((item) => {
      if (item.section === 'models') return this.canManageModels;
      if (item.section === 'policies') return this.canManagePolicies;
      return true;
    });
  }

  #renderDeploymentExtras(_isPage: (section: SettingsSection) => boolean): TemplateResult | typeof nothing {
    return nothing;
  }

  protected override render(): TemplateResult {
    const phone = this.#phone.matches;
    const sections = this.#sections();
    const definition = sections.find((item) => item.section === this.page) ?? SECTIONS[0];
    const isPage = (section: SettingsSection): boolean => this.page === section;
    return html`
      <dialog id="settings-dialog" class="settings-dialog" aria-labelledby="settings-title"
              ${ref(this.#dialogRef)}
              @click=${this.#scrimClick} @cancel=${this.#cancelled} @close=${this.#closed}
              @dl-settings-summary=${this.#summarized} @dl-toast-request=${this.#toastRequested}>
        <div class=${styles.frame} data-level=${this.level}>
          <dl-icon-button class="${styles.close} ${shared.iconAction}" name="close" size="sm"
            aria-label=${msg('Close settings', {id: 'settings.close'})}
            @click=${this.#close}></dl-icon-button>
          <nav class=${styles.nav} aria-label=${msg('Settings', {id: 'settings.title'})}
               @keydown=${this.#navKeydown}>
            <h2 id="settings-title" class=${styles.navTitle}>${msg('Settings', {id: 'settings.title'})}</h2>
            ${GROUPS.filter(({group}) => sections.some((item) => item.group === group)).map(({group, label}) => html`
              <div class=${styles.group} role="group" aria-labelledby="settings-group-${group}">
                <span id="settings-group-${group}" class=${styles.groupLabel}>${label()}</span>
                <div class=${styles.groupItems}>
                  ${sections.filter((item) => item.group === group).map((item) => this.#navItem(item, phone))}
                </div>
              </div>`)}
          </nav>
          <section class=${styles.pane} role="region" aria-labelledby="settings-page-title">
            <header class=${styles.paneHeader}>
              <dl-icon-button class=${styles.back} name="previous" size="md"
                aria-label=${msg('Back', {id: 'settings.back'})}
                @click=${this.#back}></dl-icon-button>
              <h3 id="settings-page-title" class=${styles.paneTitle} tabindex="-1"
                  ${ref(this.#pageTitleRef)}>${definition.label()}</h3>
            </header>
            <div class="${styles.paneBody} ${definition.fills ? styles.paneFill : ''}" data-page-body
                 ${ref(this.#pageBodyRef)}>
              <p class=${styles.description}>${definition.description()}</p>
              ${this.mounted ? html`
                <dl-settings-connections class=${styles.page} ?hidden=${!isPage('connections')}></dl-settings-connections>
                <dl-settings-agent-accounts class=${styles.page}
                  ?hidden=${!isPage('agent-accounts')}></dl-settings-agent-accounts>` : nothing}
              <dl-settings-memory class="${styles.page} ${styles.pageFill}" ${ref(this.#memoryPageRef)}
                .active=${this.mounted}
                .current=${isPage('memory')} ?hidden=${!isPage('memory')}></dl-settings-memory>
              ${this.mounted ? html`
                <dl-settings-skills class=${styles.page} ?hidden=${!isPage('skills')}></dl-settings-skills>
                <dl-settings-conversations class=${styles.page} .handles=${this.handles}
                  .deleteAll=${this.#deleteAll} ?hidden=${!isPage('conversations')}></dl-settings-conversations>
                <dl-settings-privacy class=${styles.page} ?hidden=${!isPage('privacy')}></dl-settings-privacy>
                <dl-settings-language class=${styles.page}
                  ?hidden=${!isPage('language')}></dl-settings-language>
                <dl-settings-notifications class=${styles.page} .handles=${this.handles}
                  ?hidden=${!isPage('notifications')}></dl-settings-notifications>` : nothing}
              ${this.#renderDeploymentExtras(isPage)}
              ${this.mounted && this.canManageModels ? html`
                <dl-settings-models class=${styles.page} ${ref(this.#modelsPageRef)}
                  ?hidden=${!isPage('models')}></dl-settings-models>` : nothing}
              ${this.mounted && this.canManagePolicies ? html`
                <dl-settings-policies class=${styles.page} ${ref(this.#policiesPageRef)}
                  ?hidden=${!isPage('policies')}></dl-settings-policies>` : nothing}
            </div>
          </section>
        </div>
        ${this.mounted ? html`
          <dl-toast-region class="toast" ${ref(this.#noticeToastRef)}></dl-toast-region>
          <dl-toast-region class="toast" tone="error" ${ref(this.#errorToastRef)}></dl-toast-region>` : nothing}
        <dialog id="settings-discard" class="confirm-dialog" aria-labelledby="settings-discard-title"
                ${ref(this.#discardDialogRef)}>
          <form method="dialog" novalidate>
            ${this.#discardWords()}
            <div class="dl-dialog-actions">
              <button type="submit" value="cancel">${msg('Keep editing', {id: 'settings.keepEditing'})}</button>
              <button type="submit" value="discard" class="dl-dialog-danger">${msg('Discard', {id: 'settings.discard'})}</button>
            </div>
          </form>
        </dialog>
      </dialog>
    `;
  }

  /** One row of the navigation: beside a pointer it shows its short status, on a phone's list its full line. */
  #navItem(item: SectionDefinition, phone: boolean): TemplateResult {
    const status = statusOf(
      this.summaries[item.section],
      this.handles.conversations.olderConversations.hasOlder,
    );
    const label = `settings-nav-${item.section}-label`;
    const detail = `settings-nav-${item.section}-detail`;
    // Only a dialog that is showing has a current page, and a phone's list shows no page at all.
    const current = this.mounted && this.page === item.section && (!phone || this.level === 'page');
    return html`
      <button class="dl-nav-item ${phone ? 'dl-nav-item--list' : ''}" type="button" data-section=${item.section}
        ${ref(this.#navItemRef(item.section))}
        aria-current=${current ? 'page' : nothing}
        aria-labelledby=${label} aria-describedby=${status.detail ? detail : nothing}
        @click=${() => { void this.#select(item.section); }}>
        <span class="dl-nav-item-icon">${icon(item.icon, {size: 'sm'})}</span>
        <span class="dl-nav-item-text">
          <span id=${label} class="dl-nav-item-label">${item.label()}</span>
          <span id=${detail} class="dl-nav-item-detail">${status.detail}</span>
        </span>
        <span class="dl-nav-item-status" aria-hidden="true">${status.short}</span>
        <span class="dl-nav-item-disclosure" aria-hidden="true">${icon('disclosure', {size: 'sm'})}</span>
      </button>`;
  }

  #navItemRef(section: SettingsSection): Ref<HTMLButtonElement> {
    let itemRef = this.#navRefs.get(section);
    if (!itemRef) {
      itemRef = createRef<HTMLButtonElement>();
      this.#navRefs.set(section, itemRef);
    }
    return itemRef;
  }

  #navButtons(): HTMLButtonElement[] {
    const sections = this.#sections();
    const buttons: HTMLButtonElement[] = [];
    for (const {group} of GROUPS) {
      for (const item of sections) {
        if (item.group !== group) continue;
        const button = this.#navRefs.get(item.section)?.value;
        if (button) buttons.push(button);
      }
    }
    return buttons;
  }

  #dialog(): HTMLDialogElement | null {
    return this.#dialogRef.value ?? null;
  }

  #pageTitle(): HTMLElement | null {
    return this.#pageTitleRef.value ?? null;
  }

  /** Where focus starts: the page the reader is on, or the top of the list on a phone. */
  #focusEntry(): void {
    if (!this.#phone.matches) {
      this.#navItemRef(this.page).value?.focus();
    } else if (this.level === 'list') {
      this.#navButtons()[0]?.focus();
    } else {
      this.#pageTitle()?.focus();
    }
  }

  async #select(section: SettingsSection): Promise<void> {
    this.page = section;
    this.level = 'page';
    if (!this.#phone.matches) return;
    // The list is gone from a phone's screen: the page's title is where the reader now is.
    await this.updateComplete;
    this.#pageTitle()?.focus();
  }

  #back = async (): Promise<void> => {
    const leaving = this.page;
    this.level = 'list';
    await this.updateComplete;
    this.#navItemRef(leaving).value?.focus();
  };

  #close = (): void => {
    void this.#requestClose();
  };

  /** Close Settings, asking first when the Models page holds changes that were not published: closing tears it down. */
  async #requestClose(): Promise<void> {
    const confirm = this.#discardDialogRef.value;
    if (this.#holdsUnpublished() && confirm) {
      this.discarding = this.#unsaved();
      await this.updateComplete;
      const answer = await modalResult(this, confirm, () => undefined, this.lifetime);
      if (answer !== 'discard') return;
    }
    this.#dialog()?.close();
  }

  /** What Closing Settings would lose: the Models page's changes that were not published, the Runtime policies
   *  page's that were not saved, or both. */
  #unsaved(): {models: boolean; policies: boolean} {
    return {
      models: this.#modelsPageRef.value?.dirty ?? false,
      policies: this.#policiesPageRef.value?.dirty ?? false,
    };
  }

  #holdsUnpublished(): boolean {
    const {models, policies} = this.#unsaved();
    return models || policies;
  }

  /** The question the discard dialog asks, in words for the page whose changes it would lose. */
  #discardWords(): TemplateResult {
    const {models, policies} = this.discarding;
    if (models && policies) {
      return html`
        <h2 id="settings-discard-title">${msg('Discard unsaved changes?', {id: 'settings.discardBothTitle'})}</h2>
        <p>${msg('Your changes to the models have not been published and your changes to Runtime policies have not been saved. Closing Settings discards them.', {id: 'settings.discardBothBody'})}</p>`;
    }
    if (policies) {
      return html`
        <h2 id="settings-discard-title">${msg('Discard unsaved policy changes?', {id: 'settings.discardPoliciesTitle'})}</h2>
        <p>${msg('Your changes to Runtime policies have not been saved. Closing Settings discards them.', {id: 'settings.discardPoliciesBody'})}</p>`;
    }
    return html`
      <h2 id="settings-discard-title">${msg('Discard unpublished model changes?', {id: 'settings.discardTitle'})}</h2>
      <p>${msg('Your changes to the models have not been published. Closing Settings discards them.', {id: 'settings.discardBody'})}</p>`;
  }

  /** Escape asks as the close button does. */
  #cancelled = (event: Event): void => {
    if (!this.#holdsUnpublished()) return;
    event.preventDefault();
    void this.#requestClose();
  };

  #navKeydown = (event: KeyboardEvent): void => {
    const items = this.#navButtons();
    if (items.includes(event.target as HTMLButtonElement)) rovingFocusKeydown(event, items);
  };

  #scrimClick = (event: MouseEvent): void => {
    if (event.target === this.#dialog()) void this.#requestClose();
  };

  #summarized = (event: CustomEvent<SettingsSummary>): void => {
    event.stopPropagation();
    this.summaries = {...this.summaries, [event.detail.section]: event.detail};
  };

  /** While Settings is open its own region shows a page's notice, above the scrim; otherwise the shell does. */
  #toastRequested = (event: CustomEvent<ToastRequestDetail>): void => {
    const dialog = this.openDialog;
    const toast = dialog ? toastRegionOf(dialog, event.detail.tone) : undefined;
    if (!toast) return;
    event.stopPropagation();
    toast.show(event.detail);
  };

  #closed = (): void => {
    // The event is queued when the dialog closes, so it can arrive after Settings opened again;
    // it then reports the session before this one, which has nothing left to tear down.
    if (this.#dialog()?.open) return;
    // What still awaits the reader outlives the dialog, an Undo and an error alike (one raised from the shell
    // while Settings was open is gone with it otherwise): the shell's regions take it over. Focus goes back to
    // where Settings was opened from, not to an Undo the reader never reached.
    for (const toast of [this.#noticeToastRef.value, this.#errorToastRef.value]) {
      if (!toast) continue;
      const notice = toast.visible && !toast.pending ? toast.request : null;
      if (notice && (notice.action || toast.tone === 'error')) {
        requestToast(this, {...notice, tone: toast.tone, action: notice.action && {...notice.action, focus: false}});
      }
    }
    this.mounted = false;
    this.summaries = {};
    publishModalState(this);
    document.body.classList.remove('settings-open');
    const returnFocus = this.#returnFocus;
    this.#returnFocus = null;
    returnFocus?.focus();
  };

  /** Deleting every conversation is the sidebar's command; Settings has nothing left to show once it ran. */
  #deleteAll = async (returnFocus?: HTMLElement | null): Promise<boolean> => {
    const deleted = await this.deleteAllConversations(returnFocus);
    if (deleted) this.#dialog()?.close();
    return deleted;
  };
}

customElements.define('dl-settings-dialog', DlSettingsDialog);

declare global {
  interface HTMLElementTagNameMap {
    'dl-settings-dialog': DlSettingsDialog;
  }
}
