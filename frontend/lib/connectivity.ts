// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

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
      if (document.visibilityState === 'visible' && browserConnectivity.online()) handler();
    };
    window.addEventListener('online', handler);
    document.addEventListener('visibilitychange', shown);
    return () => {
      window.removeEventListener('online', handler);
      document.removeEventListener('visibilitychange', shown);
    };
  },
};
