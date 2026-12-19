// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** What a Settings page tells the dialog's navigation about itself.
 *
 * Every page lives in its own element and owns its data. The navigation row beside a page shows a
 * short status of that data without asking for it: a page reports a typed summary whenever the
 * data behind it changes, and the dialog keeps the latest one per section and finds the words.
 */

import {raise} from '../lib/dom.ts';
import type {LanguagePreference} from '../lib/language.ts';

export type SettingsSection =
  | 'connections'
  | 'agent-accounts'
  | 'memory'
  | 'skills'
  | 'conversations'
  | 'privacy'
  | 'language'
  | 'notifications'
  | 'models'
  | 'policies';

export type SettingsSummary =
  | {section: 'connections'; enabled: number; total: number}
  | {section: 'agent-accounts'; count: number}
  /** `enabled` is null while the switch is unread, and `count` is null while Memory is off. */
  | {section: 'memory'; enabled: boolean | null; count: number | null}
  | {section: 'skills'; enabled: number; total: number}
  | {section: 'conversations'; count: number}
  /** Reported once the owner's setting has been read, so an unread switch is never shown as off. */
  | {section: 'privacy'; contribute: boolean}
  | {section: 'language'; preference: LanguagePreference}
  /** Whether Web Push is offered here and whether this device holds a subscription. */
  | {section: 'notifications'; pushOffered: boolean; pushSubscribed: boolean}
  /** How many policies hold something other than the default the application ships with. */
  | {section: 'policies'; changed: number}
  /** `connections` counts the active ones, and `configured` is whether anything has been published. */
  | {section: 'models'; connections: number; configured: boolean};

/** Tell the dialog what this page's navigation row should say now. */
export function reportSettingsSummary(host: HTMLElement, summary: SettingsSummary): void {
  raise(host, 'dl-settings-summary', summary);
}

/** What a reader who asks for Settings from outside it can say about where to open it. */
export interface SettingsRequestDetail {
  page: SettingsSection;
}

declare global {
  interface HTMLElementEventMap {
    'dl-settings-summary': CustomEvent<SettingsSummary>;
    /** The reader asked for Settings: on the page they name, else on the dialog's own first view. */
    'dl-settings-request': CustomEvent<SettingsRequestDetail | undefined>;
  }
}
