// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** Whether the page is being looked at, and when that changes. */
export interface PageVisibility {
  visible(): boolean;
  /** Call `handler` whenever the page is shown or hidden; the result stops it. */
  onChange(handler: () => void): () => void;
}

export const browserVisibility: PageVisibility = {
  visible: () => typeof document === 'undefined' || document.visibilityState === 'visible',
  onChange: (handler) => {
    if (typeof document === 'undefined') return () => {};
    document.addEventListener('visibilitychange', handler);
    return () => { document.removeEventListener('visibilitychange', handler); };
  },
};

/** Whether the page can reach the network, and when it may again. */
export interface PageConnectivity {
  online(): boolean;
  /** Call `handler` when the network comes back or the page is shown again; the result stops it. */
  onReturn(handler: () => void): () => void;
}

export const browserConnectivity: PageConnectivity = {
  online: () => globalThis.navigator?.onLine !== false,
  onReturn: (handler) => {
    const shown = (): void => {
      if (browserVisibility.visible() && browserConnectivity.online()) handler();
    };
    window.addEventListener('online', handler);
    const stopVisibility = browserVisibility.onChange(shown);
    return () => {
      window.removeEventListener('online', handler);
      stopVisibility();
    };
  },
};
