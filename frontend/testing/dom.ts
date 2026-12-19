// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** DOM helpers shared by the browser tests. */

// Bound at import, before any test replaces the page's timers with fakes.
const realSetTimeout = globalThis.setTimeout.bind(globalThis);

/** Resolve once `predicate` holds, yielding one macrotask between checks. */
export async function waitFor(predicate: () => boolean, attempts = 100): Promise<void> {
  for (let attempt = 0; attempt < attempts; attempt += 1) {
    if (predicate()) return;
    await new Promise((resolve) => realSetTimeout(resolve, 0));
  }
  throw new Error('condition did not become true');
}

/** The first button whose accessible name (its aria-label, else its text) is `name`. */
export function buttonNamed<T extends HTMLElement = HTMLElement>(
  root: ParentNode,
  name: string,
): T | null {
  return Array.from(root.querySelectorAll<T>('button, dl-icon-button'))
    .find((button) => (button.getAttribute('aria-label') || button.textContent?.trim()) === name)
    ?? null;
}

/** The first link whose text is `name`. */
export function linkNamed<T extends HTMLAnchorElement = HTMLAnchorElement>(
  root: ParentNode,
  name: string,
): T | null {
  return Array.from(root.querySelectorAll<T>('a[href]')).find((link) => link.textContent?.trim() === name) ?? null;
}

/** The control a visible label names, whether the label wraps it or points at it. */
export function fieldNamed<T extends HTMLElement = HTMLInputElement>(root: ParentNode, name: string): T | null {
  const label = Array.from(root.querySelectorAll('label')).find((item) => item.textContent?.trim() === name);
  return (label?.control as T | null | undefined) ?? null;
}

/** The first radio whose name, the text its `aria-labelledby` points at, is `name`. */
export function radioNamed(root: ParentNode, name: string): HTMLInputElement | null {
  return Array.from(root.querySelectorAll<HTMLInputElement>('input[type="radio"]')).find((radio) => (
    document.getElementById(radio.getAttribute('aria-labelledby') ?? '')?.textContent?.trim() === name
  )) ?? null;
}

/** Link stylesheets into the page and resolve once every one has loaded; returns how to remove them.
 *  The suite loads no product CSS by itself, so a test about layout asks for the files it needs. */
export async function linkStyles(urls: readonly string[]): Promise<() => void> {
  const links = await Promise.all(urls.map(async (href) => new Promise<HTMLLinkElement>((resolve, reject) => {
    const link = document.createElement('link');
    link.rel = 'stylesheet';
    link.href = href;
    link.addEventListener('load', () => { resolve(link); }, {once: true});
    link.addEventListener('error', () => { reject(new Error(`could not load ${href}`)); }, {once: true});
    document.head.appendChild(link);
  })));
  return () => { for (const link of links) link.remove(); };
}

/** Choose files in a host's file picker the way a reader does: the input's files, then its change. */
export function chooseFiles(host: ParentNode, files: readonly File[]): void {
  const input = host.querySelector<HTMLInputElement>('input[type="file"]')!;
  const transfer = new DataTransfer();
  for (const file of files) transfer.items.add(file);
  input.files = transfer.files;
  input.dispatchEvent(new Event('change', {bubbles: true}));
}

/**
 * What the page does when the browser takes it away: `pagehide` reaches the page's own listeners.
 * The test runner's dev server also closes its socket on `pagehide`, so that a page it navigates
 * away from does not linger in the back/forward cache, and a runner whose socket closes mid-test
 * ends the file as interrupted. A synthetic event is no navigation: the socket stays open for it.
 */
export function pageGoesAway(): void {
  const runner = (window as unknown as {__WDS_WEB_SOCKET__?: {webSocket: WebSocket}}).__WDS_WEB_SOCKET__;
  const socket = runner?.webSocket;
  if (socket) socket.close = () => undefined;
  try {
    window.dispatchEvent(new Event('pagehide'));
  } finally {
    if (socket) delete (socket as {close?: unknown}).close;
  }
}
