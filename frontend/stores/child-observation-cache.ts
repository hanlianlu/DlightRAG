// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** One Run's loaded child pages, kept for as long as the dock that reads them is open.
 *
 * A child's page is the heaviest read the dock makes, and a reader walks the same children
 * over and over: looking at one, looking at the next, coming back. The page of a child that
 * has settled never changes — its Entries are immutable — so it is worth keeping until the
 * budget says otherwise; a child that is still running is not, so it is never kept and every
 * read of it stays live. The budget bounds memory whatever the reader does, and the child on
 * screen is the last one evicted, so moving between children costs one read each and moving
 * back costs none.
 */

import type {
  ActivityEntryDetail,
  ActivityPage,
  AgentChildRosterPage,
  ChildObservation,
  RunOverview,
} from '../api/conversations.ts';
import {mergeActivityMessages} from '../lib/activity.ts';
import type {TracesSource} from './traces-source.ts';

/** How much of the reader's memory the kept pages may hold before the oldest one goes. */
const CHILD_OBSERVATION_BUDGET_BYTES = 8 * 1024 * 1024;
/** Minimum delta size that could indicate a server-capped `since` page (matches backend ACTIVITY_PAGE_DEFAULT_LIMIT = 30). */
const SINCE_PAGE_FULL_THRESHOLD = 30;

/** A TracesSource that keeps what it read, and can read a child ahead of the click. */
interface WarmTracesSource extends TracesSource {
  /** Read a child now, so the click that follows finds it: hovering or focusing its row calls this. */
  warm(childSessionId: string): void;
}

/** Roughly the bytes a kept page holds: the words it would put on screen are the payload. */
function weigh(...texts: (string | null | undefined)[]): number {
  let bytes = 512;
  for (const text of texts) bytes += typeof text === 'string' ? text.length : 0;
  return bytes;
}

/** What one activity page holds, measured across content, reasoning, and inlined tool arguments. */
function weighActivity(page: ActivityPage): number {
  let bytes = 512;
  for (const message of page.messages) {
    if (typeof message.content === 'string') bytes += message.content.length;
    if (typeof message.reasoning === 'string') bytes += message.reasoning.length;
    for (const call of message.toolCalls ?? []) {
      if ('arguments' in call && call.arguments !== undefined && call.arguments !== null) {
        if (typeof call.arguments === 'string') bytes += call.arguments.length;
        else {
          try {
            bytes += JSON.stringify(call.arguments).length;
          } catch {
            bytes += 512;
          }
        }
      }
    }
  }
  return bytes;
}

function maxSequenceOf(messages: readonly {sequence?: number}[]): number {
  let max = 0;
  for (const message of messages) {
    if (typeof message.sequence === 'number' && message.sequence > max) max = message.sequence;
  }
  return max;
}

function weighDetail(detail: ActivityEntryDetail): number {
  let bytes = weigh(detail.content, detail.reasoning);
  for (const call of detail.toolCalls) {
    if (typeof call.arguments === 'string') bytes += call.arguments.length;
    else if (call.arguments !== undefined && call.arguments !== null) {
      try {
        bytes += JSON.stringify(call.arguments).length;
      } catch {
        bytes += 512;
      }
    }
  }
  return bytes;
}

/** The error a reader that stopped waiting sees, as the dock's own abort checks expect. */
function abortError(): Error {
  const error = new Error('aborted');
  error.name = 'AbortError';
  return error;
}

/** Wrap a source so it keeps what it read.
 *
 * `epoch` says how many times the reader has signed out: a page read under an earlier count is not the
 * current reader's, so the wrapper drops what it holds and what it still had in flight when the count
 * moves.
 */
function withChildObservationCache(
  source: TracesSource,
  budgetBytes: number,
  epoch: () => number,
): WarmTracesSource {
  const kept = new Map<string, {observation: ChildObservation; bytes: number}>();
  const inFlight = new Map<string, Promise<ChildObservation>>();
  const pages = new Map<string, {page: ActivityPage; bytes: number}>();
  const pageInFlight = new Map<string, Promise<ActivityPage>>();
  /** Stale-while-revalidate head snapshots keyed by `(agent, filter)`, including live running agents. */
  const snapshots = new Map<string, {page: ActivityPage; bytes: number}>();
  /** Immutable per-entry details keyed by `(agent, sequence)`, surviving panel close & agent switches. */
  const details = new Map<string, {detail: ActivityEntryDetail; bytes: number}>();
  const detailInFlight = new Map<string, Promise<ActivityEntryDetail>>();
  /** Latest Run overview and first roster page snapshots for zero-flash panel reopening. */
  let lastOverview: RunOverview | null = null;
  let overviewInFlight: Promise<RunOverview> | null = null;
  let lastFirstPage: AgentChildRosterPage | null = null;
  /** Last observed `operationId` per child so a restarted/continued child invalidates stale cache entries. */
  const lastOperationByChild = new Map<string, string | null>();
  /** Per-agent invalidation epoch for strict settled cache (`pages`/`kept`), bumped on any running or restart. */
  const agentGeneration = new Map<string, number>();
  /** Per-agent operation epoch for SWR snapshots & entry details, bumped ONLY on child restart (`opChanged`). */
  const operationGeneration = new Map<string, number>();
  let held = 0;
  let pageHeld = 0;
  let snapshotHeld = 0;
  let detailHeld = 0;
  let readUnder = epoch();
  // What a reader is looking at now: eviction takes this last, so the page on screen stays.
  let shownChild: string | null = null;
  let shownPage: string | null = null;

  /** Drop what a reader who has since signed out read, and the reads they still had coming. */
  const forgetIfSignedOut = (): void => {
    if (readUnder === epoch()) return;
    readUnder = epoch();
    kept.clear();
    pages.clear();
    inFlight.clear();
    pageInFlight.clear();
    snapshots.clear();
    details.clear();
    detailInFlight.clear();
    lastOverview = null;
    overviewInFlight = null;
    lastFirstPage = null;
    lastOperationByChild.clear();
    agentGeneration.clear();
    operationGeneration.clear();
    shownChild = null;
    shownPage = null;
    held = 0;
    pageHeld = 0;
    snapshotHeld = 0;
    detailHeld = 0;
  };

  const forget = (childSessionId: string): void => {
    const entry = kept.get(childSessionId);
    if (!entry) return;
    kept.delete(childSessionId);
    held -= entry.bytes;
  };

  const forgetPagesFor = (agent: string | null, dropSnapshots = false): void => {
    const prefix = `${agent ?? ''}|`;
    for (const [key, entry] of [...pages.entries()]) {
      if (key.startsWith(prefix)) {
        pages.delete(key);
        pageHeld -= entry.bytes;
      }
    }
    for (const key of [...pageInFlight.keys()]) {
      if (key.startsWith(prefix)) pageInFlight.delete(key);
    }
    if (dropSnapshots) {
      for (const [key, entry] of [...snapshots.entries()]) {
        if (key.startsWith(prefix)) {
          snapshots.delete(key);
          snapshotHeld -= entry.bytes;
        }
      }
      const detailPrefix = `${agent ?? ''}:`;
      for (const [key, entry] of [...details.entries()]) {
        if (key.startsWith(detailPrefix)) {
          details.delete(key);
          detailHeld -= entry.bytes;
        }
      }
      for (const key of [...detailInFlight.keys()]) {
        if (key.startsWith(detailPrefix)) detailInFlight.delete(key);
      }
    } else {
      // Agent is known to be running: any SWR snapshot previously marked settled (`running: false`)
      // must be marked live so `peekActivity` never skips background `?since=` revalidation.
      for (const [key, entry] of [...snapshots.entries()]) {
        if (key.startsWith(prefix) && !entry.page.running) {
          snapshots.set(key, {page: {...entry.page, running: true}, bytes: entry.bytes});
        }
      }
    }
  };

  const invalidateAgent = (agent: string | null, dropSnapshots = false): void => {
    const genKey = agent ?? '';
    agentGeneration.set(genKey, (agentGeneration.get(genKey) ?? 0) + 1);
    if (dropSnapshots) {
      operationGeneration.set(genKey, (operationGeneration.get(genKey) ?? 0) + 1);
    }
    if (agent !== null) {
      forget(agent);
      inFlight.delete(agent);
    }
    forgetPagesFor(agent, dropSnapshots);
  };

  const reconcileChild = (
    childSessionId: string,
    status: string,
    operationId: string | null,
  ): void => {
    const prevOp = lastOperationByChild.has(childSessionId)
      ? lastOperationByChild.get(childSessionId)
      : (kept.get(childSessionId)?.observation.child.operationId ?? undefined);
    const opChanged = prevOp !== undefined && prevOp !== operationId;
    if (status === 'running' || opChanged) {
      // Only drop live SWR snapshots & details when the child started a new operation;
      // normal running progress keeps the SWR snapshot warm for zero-flash switches.
      invalidateAgent(childSessionId, opChanged);
    }
    lastOperationByChild.set(childSessionId, operationId);
  };

  const keep = (childSessionId: string, observation: ChildObservation): void => {
    const nextOp = observation.child.operationId ?? null;
    const prevOp = lastOperationByChild.has(childSessionId)
      ? lastOperationByChild.get(childSessionId)
      : (kept.get(childSessionId)?.observation.child.operationId ?? undefined);
    if (prevOp !== undefined && prevOp !== nextOp) {
      invalidateAgent(childSessionId, true);
    }
    lastOperationByChild.set(childSessionId, nextOp);
    if (observation.child.status === 'running') return; // still being written: never keep it
    forget(childSessionId);
    const bytes = weigh(observation.child.objective ?? '');
    kept.set(childSessionId, {observation, bytes});
    held += bytes;
    // The one read longest ago goes first, and the one on screen goes only if it is alone.
    while (held > budgetBytes && kept.size > 1) {
      const victim = [...kept.keys()].find((key) => key !== shownChild) ?? null;
      if (victim === null) break;
      forget(victim);
    }
  };

  /** Deliver a shared read to one caller: its own abort stops the waiting, never the read. */
  const deliver = <T>(
    flight: Promise<T>,
    signal: AbortSignal,
  ): Promise<T> => {
    if (signal.aborted) return Promise.reject(abortError());
    return new Promise((resolve, reject) => {
      const stop = (): void => reject(abortError());
      signal.addEventListener('abort', stop, {once: true});
      flight.then(
        (observation) => {
          signal.removeEventListener('abort', stop);
          resolve(observation);
        },
        (error: unknown) => {
          signal.removeEventListener('abort', stop);
          reject(error);
        },
      );
    });
  };

  const load = (childSessionId: string): Promise<ChildObservation> => {
    const bornUnder = readUnder;
    const bornGen = agentGeneration.get(childSessionId) ?? 0;
    const existing = inFlight.get(childSessionId);
    if (existing) return existing;
    // The read runs on the cache's own signal: a reader that looks away mid-flight stops
    // waiting, but the page it asked for still lands here, so looking back costs nothing.
    // The cleanup rides the promise a reader awaits, so a settled flight is already gone
    // when the next look starts: two looks at a child still running are two reads, and one
    // look that a reader repeats while it is in the air is still one.
    const flight = source
      .observe(childSessionId, new AbortController().signal)
      .then((observation) => {
        if (bornUnder !== epoch()) return observation; // its reader signed out while it flew
        if ((agentGeneration.get(childSessionId) ?? 0) !== bornGen) return observation;
        keep(childSessionId, observation);
        return observation;
      })
      .finally(() => {
        if (inFlight.get(childSessionId) === flight) inFlight.delete(childSessionId);
      });
    inFlight.set(childSessionId, flight);
    return flight;
  };

  const pageKey = (agent: string | null, cursor: string | null, filter?: string): string => (
    `${agent ?? ''}|${cursor ?? ''}|${filter && filter !== 'all' ? filter : ''}`
  );

  const detailKey = (agent: string | null, sequence: number): string => (
    `${agent ?? ''}:${sequence}`
  );

  const dropSnapshot = (key: string): void => {
    const previous = snapshots.get(key);
    if (!previous) return;
    snapshots.delete(key);
    snapshotHeld -= previous.bytes;
  };

  const keepSnapshot = (agent: string | null, filter: string | undefined, page: ActivityPage): void => {
    const key = pageKey(agent, null, filter);
    const previous = snapshots.get(key);
    if (previous) {
      // Never regress a live SWR snapshot with an older out-of-order response.
      if (
        previous.page.running
        && page.running
        && maxSequenceOf(page.messages) < maxSequenceOf(previous.page.messages)
      ) {
        return;
      }
      snapshots.delete(key);
      snapshotHeld -= previous.bytes;
    }
    const bytes = weighActivity(page);
    snapshots.set(key, {page, bytes});
    snapshotHeld += bytes;
    while (pageHeld + snapshotHeld + detailHeld > budgetBytes && snapshots.size > 1) {
      const victim = [...snapshots.keys()].find((candidate) => candidate !== shownPage) ?? null;
      if (victim === null) break;
      dropSnapshot(victim);
    }
  };

  const loadPage = (
    agent: string | null,
    cursor: string | null,
    filter?: string,
  ): Promise<ActivityPage> => {
    const bornUnder = readUnder;
    const genKey = agent ?? '';
    const bornGen = agentGeneration.get(genKey) ?? 0;
    const bornOpGen = operationGeneration.get(genKey) ?? 0;
    const key = pageKey(agent, cursor, filter);
    const existing = pageInFlight.get(key);
    if (existing) return existing;
    const flight = source
      .activity(agent, cursor, new AbortController().signal, filter)
      .then((page) => {
        if (bornUnder !== epoch()) return page; // as above, for a transcript page
        if ((operationGeneration.get(genKey) ?? 0) !== bornOpGen) return page;
        // Skip caching ANY page returned while the agent is running (`running === true`) in the
        // strict settled cache; keep a single SWR head snapshot for instant panel reopen instead.
        if (page.running || (agentGeneration.get(genKey) ?? 0) !== bornGen) {
          if (cursor === null) {
            keepSnapshot(agent, filter, page.running ? page : {...page, running: true});
          }
          return page;
        }
        // Settled page: store once in `pages` and remove any duplicate live snapshot.
        if (cursor === null) dropSnapshot(key);
        const previous = pages.get(key);
        if (previous) {
          pages.delete(key);
          pageHeld -= previous.bytes;
        }
        const bytes = weighActivity(page);
        pages.set(key, {page, bytes});
        pageHeld += bytes;
        while (pageHeld + snapshotHeld + detailHeld > budgetBytes && pages.size > 1) {
          const victim = [...pages.keys()].find((candidate) => candidate !== shownPage) ?? null;
          if (victim === null) break;
          const gone = pages.get(victim);
          pages.delete(victim);
          pageHeld -= gone?.bytes ?? 0;
        }
        return page;
      })
      .finally(() => {
        if (pageInFlight.get(key) === flight) pageInFlight.delete(key);
      });
    pageInFlight.set(key, flight);
    return flight;
  };

  const loadDetail = (agent: string | null, sequence: number): Promise<ActivityEntryDetail> => {
    const fetcher = source.entryDetail;
    if (!fetcher) return Promise.reject(new Error('entryDetail unsupported'));
    const bornUnder = readUnder;
    const genKey = agent ?? '';
    const bornOpGen = operationGeneration.get(genKey) ?? 0;
    const key = detailKey(agent, sequence);
    const existing = detailInFlight.get(key);
    if (existing) return existing;
    const flight = fetcher(agent, sequence, new AbortController().signal)
      .then((detail) => {
        if (bornUnder !== epoch()) return detail;
        if ((operationGeneration.get(genKey) ?? 0) !== bornOpGen) return detail;
        const previous = details.get(key);
        if (previous) {
          details.delete(key);
          detailHeld -= previous.bytes;
        }
        const bytes = weighDetail(detail);
        details.set(key, {detail, bytes});
        detailHeld += bytes;
        while (pageHeld + snapshotHeld + detailHeld > budgetBytes && details.size > 1) {
          const oldest = details.keys().next().value;
          if (oldest === undefined) break;
          const gone = details.get(oldest);
          details.delete(oldest);
          detailHeld -= gone?.bytes ?? 0;
        }
        return detail;
      })
      .finally(() => {
        if (detailInFlight.get(key) === flight) detailInFlight.delete(key);
      });
    detailInFlight.set(key, flight);
    return flight;
  };

  const loadOverview = (): Promise<RunOverview> => {
    const bornUnder = readUnder;
    if (overviewInFlight) return overviewInFlight;
    const flight = source
      .overview(new AbortController().signal)
      .then((overview) => {
        if (bornUnder === epoch()) lastOverview = overview;
        return overview;
      })
      .finally(() => {
        if (overviewInFlight === flight) overviewInFlight = null;
      });
    overviewInFlight = flight;
    return flight;
  };

  const readSince = source.since;
  const readEntryDetail = source.entryDetail;

  return {
    ...source,
    page: async (cursor, signal) => {
      forgetIfSignedOut();
      if (signal.aborted) return Promise.reject(abortError());
      const bornUnder = readUnder;
      const result = await source.page(cursor, signal);
      if (bornUnder === epoch()) {
        if (cursor === null) lastFirstPage = result;
        if (result.run?.status === 'running') invalidateAgent(null);
        for (const child of result.children ?? []) {
          if (child.childSessionId) {
            reconcileChild(child.childSessionId, child.status, child.operationId ?? null);
          }
        }
      }
      return result;
    },
    overview: (signal) => {
      forgetIfSignedOut();
      if (signal.aborted) return Promise.reject(abortError());
      return deliver(loadOverview(), signal);
    },
    activity: (agent, cursor, signal, filter) => {
      forgetIfSignedOut();
      if (signal.aborted) return Promise.reject(abortError());
      const key = pageKey(agent, cursor, filter);
      shownPage = key;
      const entry = pages.get(key);
      if (entry) {
        pages.delete(key);
        pages.set(key, entry);
        return Promise.resolve(entry.page);
      }
      return deliver(loadPage(agent, cursor, filter), signal);
    },
    ...(readSince
      ? {
          since: async (agent: string | null, sequence: number, signal: AbortSignal, filter?: string) => {
            forgetIfSignedOut();
            if (signal.aborted) return Promise.reject(abortError());
            const bornUnder = readUnder;
            const genKey = agent ?? '';
            const bornOpGen = operationGeneration.get(genKey) ?? 0;
            const delta = await readSince(agent, sequence, signal, filter);
            if (bornUnder === epoch() && (operationGeneration.get(genKey) ?? 0) === bornOpGen) {
              const key = pageKey(agent, null, filter);
              const existing = snapshots.get(key)?.page;
              if (existing) {
                const existingMax = maxSequenceOf(existing.messages);
                if (existing.messages.length > 0 && sequence > existingMax) {
                  // A delta starting beyond our snapshot would create a silent sequence hole.
                  dropSnapshot(key);
                } else {
                  // Never mark an SWR snapshot settled (`running: false`) from a full bounded `since`
                  // page (>= 30 messages) because more messages may exist past the server's cap.
                  const possiblyTruncated = !delta.running && delta.messages.length >= SINCE_PAGE_FULL_THRESHOLD;
                  keepSnapshot(agent, filter, {
                    messages: delta.messages.length > 0
                      ? mergeActivityMessages(existing.messages, delta.messages)
                      : existing.messages,
                    nextCursor: existing.nextCursor,
                    running: delta.running || possiblyTruncated,
                    counts: delta.counts ?? existing.counts,
                  });
                }
              }
            }
            return delta;
          },
        }
      : {}),
    ...(readEntryDetail
      ? {
          entryDetail: (agent: string | null, sequence: number, signal: AbortSignal) => {
            forgetIfSignedOut();
            if (signal.aborted) return Promise.reject(abortError());
            const key = detailKey(agent, sequence);
            const entry = details.get(key);
            if (entry) {
              details.delete(key);
              details.set(key, entry);
              return Promise.resolve(entry.detail);
            }
            return deliver(loadDetail(agent, sequence), signal);
          },
        }
      : {}),
    peekOverview: () => {
      forgetIfSignedOut();
      return lastOverview;
    },
    peekPage: () => {
      forgetIfSignedOut();
      return lastFirstPage;
    },
    peekActivity: (agent, filter) => {
      forgetIfSignedOut();
      const key = pageKey(agent, null, filter);
      shownPage = key;
      const settled = pages.get(key);
      if (settled) {
        pages.delete(key);
        pages.set(key, settled);
        return settled.page;
      }
      const live = snapshots.get(key);
      if (live) {
        snapshots.delete(key);
        snapshots.set(key, live);
        return live.page;
      }
      return null;
    },
    peekEntryDetail: (agent, sequence) => {
      forgetIfSignedOut();
      return details.get(detailKey(agent, sequence))?.detail ?? null;
    },
    observe: (childSessionId, signal) => {
      forgetIfSignedOut();
      if (signal.aborted) return Promise.reject(abortError());
      shownChild = childSessionId;
      const entry = kept.get(childSessionId);
      if (entry) {
        // Re-inserting moves it to the young end, so what a reader returns to stays.
        kept.delete(childSessionId);
        kept.set(childSessionId, entry);
        return Promise.resolve(entry.observation);
      }
      return deliver(load(childSessionId), signal);
    },
    warm: (childSessionId) => {
      forgetIfSignedOut();
      if (kept.has(childSessionId)) return;
      // A prefetch nobody waits for: it fails quietly and the click reads again if it must.
      void load(childSessionId).catch(() => undefined);
    },
  };
}

/** How many Runs keep their kept pages: enough for the one on screen and the one before it. */
const RUNS_KEPT = 3;

/** The sources of the Runs a reader has opened, kept across the times each dock is opened and closed.
 *
 * A cache per opening would forget everything the moment the dock closes, which is exactly when a reader
 * comes back; a Run's pages therefore live beside the Run, and only the last few Runs keep any. The
 * page's bag holds the one of these, so what it keeps goes when the bag is reset on sign-out.
 */
export class KeptTraces {
  readonly #perRun = new Map<string, WarmTracesSource>();
  /** How many times a reader has signed out; a page read before the last one is not ours. */
  #signOuts = 0;

  /** The one source for a Run, built the first time it is asked for. */
  sourceFor(
    runId: string,
    build: () => TracesSource,
    budgetBytes: number = CHILD_OBSERVATION_BUDGET_BYTES,
  ): WarmTracesSource {
    const warm = this.#perRun.get(runId);
    if (warm) {
      this.#perRun.delete(runId);
      this.#perRun.set(runId, warm);
      return warm;
    }
    const created = withChildObservationCache(build(), budgetBytes, () => this.#signOuts);
    this.#perRun.set(runId, created);
    while (this.#perRun.size > RUNS_KEPT) {
      const oldest = this.#perRun.keys().next().value;
      if (oldest === undefined) break;
      this.#perRun.delete(oldest);
    }
    return created;
  }

  /** Forget every kept child page, and stop any source a dock still holds from serving them.
   *
   * Signing out must drop what the last sign-in read, or whoever signs in next on this tab
   * could be shown a child they never opened. */
  forget(): void {
    this.#signOuts += 1;
    this.#perRun.clear();
  }
}
