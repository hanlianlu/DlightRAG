// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import { Store } from './base.ts';
import type {WorkspaceChange, WorkspacePage, WorkspacePageItem} from '../api/workspaces.ts';
import {KeysetPager, type KeysetPagerStatus} from '../lib/paged.ts';

export type WorkspaceRecord = WorkspacePageItem;

const PRIMARY_COOKIE = 'dlightrag_workspace';
const ACTIVE_COOKIE = 'dlightrag_workspace_ids';

type WorkspacePageLoader = (
  cursor: string | null,
  signal?: AbortSignal,
) => Promise<WorkspacePage>;

function setCookie(name: string, value: string): void {
  if (typeof document === 'undefined') return;
  // biome-ignore lint/suspicious/noDocumentCookie: cookies are the workspace preference channel
  document.cookie = `${name}=${encodeURIComponent(value)};path=/;SameSite=Lax`;
}

function clearCookie(name: string): void {
  if (typeof document === 'undefined') return;
  // biome-ignore lint/suspicious/noDocumentCookie: cookies are the workspace preference channel
  document.cookie = `${name}=;path=/;SameSite=Lax;Max-Age=0`;
}

export class WorkspaceStore extends Store {
  #records: WorkspaceRecord[] = [];
  #known: string[] = [];
  #active: string[] = [];
  #primary = '';
  #deploymentDefault = '';
  #loader: WorkspacePageLoader | null = null;
  readonly #pager: KeysetPager<WorkspacePage>;

  get records(): readonly WorkspaceRecord[] {
    return this.#records;
  }

  /** The corpus changes this caller may make to one workspace; none when it is not listed. */
  changes(workspace: string): readonly WorkspaceChange[] {
    return this.#records.find((record) => record.workspace === workspace)?.changes ?? [];
  }

  get knownWorkspaces(): readonly string[] {
    return this.#known;
  }

  get active(): readonly string[] {
    return this.#active;
  }

  get primary(): string {
    return this.#primary || this.#fallbackPrimary();
  }

  /** The deployment's configured Workspace: it can be reset but never deleted. */
  get deploymentDefault(): string {
    return this.#deploymentDefault;
  }

  /** The picker's next-page control reads this. */
  get moreWorkspaces(): KeysetPagerStatus {
    return this.#pager.snapshot();
  }

  init(
    records: WorkspaceRecord[],
    active: string[],
    primary = '',
    loader: WorkspacePageLoader | null = null,
    nextCursor: string | null = null,
    knownWorkspaces: string[] | null = null,
    deploymentDefault = '',
  ): void {
    this.#loader = loader;
    this.#deploymentDefault = deploymentDefault;
    // Without a loader there is no next page to offer.
    this.#pager.reset(loader === null ? null : nextCursor);
    this.#records = records;
    // The full authorized id set stays separate from the bounded display
    // page: active/primary are server-validated against the full catalog and
    // must never be re-validated (and silently narrowed, then persisted to
    // cookies) against the first display page alone.
    this.#known = knownWorkspaces ?? records.map((record) => record.workspace);
    this.#active = this.#validActive(active);
    this.#primary = this.#validPrimary(primary);
    this.#syncCookies();
    this.changed();
  }

  loadMoreWorkspaces(): Promise<void> {
    return this.#pager.loadNext((page) => {
      const known = new Set(this.#records.map((record) => record.workspace));
      const appended: WorkspaceRecord[] = [];
      for (const item of page.workspaces) {
        if (!item.workspace || known.has(item.workspace)) continue;
        known.add(item.workspace);
        appended.push({...item, displayName: item.displayName || item.workspace});
      }
      this.#records = [...this.#records, ...appended];
    });
  }

  constructor() {
    super();
    this.#pager = new KeysetPager<WorkspacePage>(
      async (cursor, signal) => {
        // Without a loader `init` offered no next page, so this is asked only of a store that has one.
        const loader = this.#loader;
        if (loader === null) throw new Error('no page loader');
        return await loader(cursor, signal);
      },
      () => this.changed(),
    );
  }

  toggle(workspace: string): void {
    const idx = this.#active.indexOf(workspace);
    if (idx >= 0) {
      if (this.#active.length <= 1) return;
      this.#active.splice(idx, 1);
      if (this.#primary === workspace) this.#primary = this.#fallbackPrimary();
    } else {
      this.#active.push(workspace);
      this.#primary = workspace;
    }
    this.#syncCookies();
    this.changed();
  }

  select(workspace: string): void {
    if (!workspace) return;
    this.#active = [workspace];
    this.#primary = workspace;
    this.#syncCookies();
    this.changed();
  }

  selectAll(): void {
    const knownIds = this.#allWorkspaces();
    if (knownIds.length === 0) return;
    this.#active = knownIds;
    this.#primary = this.#defaultWorkspace();
    this.#syncCookies();
    this.changed();
  }

  /** "All workspaces" as a switch: selecting it again leaves only the default one. */
  toggleAll(): void {
    const knownIds = this.#allWorkspaces();
    if (knownIds.length > 0 && knownIds.every((workspace) => this.#active.includes(workspace))) {
      this.select(this.#defaultWorkspace());
      return;
    }
    this.selectAll();
  }

  #allWorkspaces(): string[] {
    return this.#known.length > 0
      ? [...this.#known]
      : this.#records.map((record) => record.workspace);
  }

  /** Restore an earlier composer scope after an editable submission failure. */
  restoreActive(workspaces: readonly string[]): void {
    this.#active = this.#validActive([...workspaces]);
    this.#primary = this.#validPrimary(this.#primary);
    this.#syncCookies();
    this.changed();
  }

  add(record: WorkspaceRecord): void {
    if (!this.#records.some((r) => r.workspace === record.workspace)) {
      this.#records.push(record);
    }
    if (!this.#known.includes(record.workspace)) this.#known.push(record.workspace);
    this.#active = [record.workspace];
    this.#primary = record.workspace;
    this.#syncCookies();
    this.changed();
  }

  /** Forget every workspace record, selection, and in-flight page load (used on sign-out). */
  reset(): void {
    this.#pager.reset(null);
    this.#loader = null;
    this.#records = [];
    this.#known = [];
    this.#active = [];
    this.#primary = '';
    this.#deploymentDefault = '';
    this.#syncCookies();
    this.changed();
  }

  /** Forget a deleted Workspace while keeping a valid search scope. */
  remove(workspace: string): void {
    this.#records = this.#records.filter((r) => r.workspace !== workspace);
    this.#known = this.#known.filter((known) => known !== workspace);
    this.#active = this.#validActive(this.#active.filter((active) => active !== workspace));
    this.#primary = this.#validPrimary(this.#primary);
    this.#syncCookies();
    this.changed();
  }

  #validActive(active: string[]): string[] {
    const known = new Set(this.#known);
    const result: string[] = [];
    active.forEach((workspace) => {
      if (known.has(workspace) && !result.includes(workspace)) result.push(workspace);
    });
    if (result.length > 0) return result;
    const fallback = this.#defaultWorkspace();
    return fallback ? [fallback] : [];
  }

  #validPrimary(primary: string): string {
    if (primary && this.#active.includes(primary)) return primary;
    return this.#fallbackPrimary(primary);
  }

  #defaultWorkspace(): string {
    const configured = this.#deploymentDefault;
    if (configured && this.#known.includes(configured)) return configured;
    return this.#records[0]?.workspace || '';
  }

  #fallbackPrimary(preferred = ''): string {
    if (preferred && this.#active.includes(preferred)) return preferred;
    const defaultWorkspace = this.#defaultWorkspace();
    if (defaultWorkspace && this.#active.includes(defaultWorkspace)) return defaultWorkspace;
    return this.#active[0] || '';
  }

  #syncCookies(): void {
    if (this.#active.length === 0) {
      clearCookie(PRIMARY_COOKIE);
      clearCookie(ACTIVE_COOKIE);
      return;
    }
    setCookie(PRIMARY_COOKIE, this.primary);
    setCookie(ACTIVE_COOKIE, this.#active.join(','));
  }
}
