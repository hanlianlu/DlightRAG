// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** XState v5 live-follow polling machine for `TrajectoryController`.
 *
 *  Models the live transcript follow lifecycle cleanly with zero manual timers or abort juggling:
 *    - `idle`: no timer, no poll in flight
 *    - `scheduled`: waiting `followMs` before the next tick (debouncing recent pokes)
 *    - `polling.active`: running one in-flight poll under an XState-managed `AbortSignal`
 *    - `polling.queued`: a poke arrived mid-poll; preserves the in-flight poll and immediately
 *      re-enters `polling` once it settles
 *
 *  `forceActive` is strictly one-shot: consumed once the scheduled poll starts and cleared whenever
 *  returning to `idle`, so a single `schedule(true)` never causes an unbounded polling loop.
 *
 *  Sending `STOP` from any state atomically cancels pending timers, aborts any in-flight poll
 *  signal, clears queued follow-ups, and resolves awaiting callers without leaked promises.
 */

import {assign, createActor, fromPromise, setup, type ActorRefFrom} from 'xstate';

export interface TrajectoryFollowServices {
  readonly followMs: number;
  readonly now?: () => number;
  /** Whether a scheduled timer should keep polling for the current `(source, agent)` state. */
  readonly shouldFollow: (forceActive: boolean) => boolean;
  /** Whether an explicit immediate poll can run (source still mounted). */
  readonly canPoll: () => boolean;
  /** Whether a background/queued follow-up poll may continue (host connected & allowed to follow).
   *  Defaults to `canPoll` when omitted. */
  readonly canFollow?: () => boolean;
  /** Execute one transcript/overview poll under the machine-owned `AbortSignal`. */
  readonly poll: (forceTranscript: boolean, signal: AbortSignal) => Promise<void>;
}

interface FollowContext {
  forceActive: boolean;
  forceTranscript: boolean;
  queued: boolean;
  queuedForceTranscript: boolean;
  lastPoke: number;
  waiters: Array<() => void>;
  queuedWaiters: Array<() => void>;
}

type FollowEvent =
  | {type: 'SCHEDULE'; forceActive: boolean}
  | {type: 'POLL_NOW'; forceTranscript: boolean; resolve?: () => void}
  | {type: 'MARK_FRESH'}
  | {type: 'STOP'};

function resolveWaiters(waiters: readonly (() => void)[]): void {
  for (const done of waiters) done();
}

function createTrajectoryFollowMachine(services: TrajectoryFollowServices) {
  const now = services.now ?? (() => performance.now());
  const canFollow = services.canFollow ?? services.canPoll;

  return setup({
    types: {
      context: {} as FollowContext,
      events: {} as FollowEvent,
    },
    delays: {
      followDelay: () => services.followMs,
    },
    actors: {
      runPoll: fromPromise(
        ({input, signal}: {input: {forceTranscript: boolean}; signal: AbortSignal}) =>
          services.poll(input.forceTranscript, signal),
      ),
    },
    guards: {
      shouldFollowEvent: ({event}) =>
        event.type === 'SCHEDULE' && services.shouldFollow(event.forceActive),
      shouldContinue: ({context}) => services.shouldFollow(context.forceActive),
      canPoll: () => services.canPoll(),
      canScheduledPoll: () => canFollow() && services.canPoll(),
      hasQueuedFollowUp: ({context}) => context.queued && canFollow() && services.canPoll(),
      recentlyPoked: ({context}) => now() - context.lastPoke < services.followMs / 2,
    },
    actions: {
      rememberForceActive: assign({
        forceActive: ({context, event}) =>
          event.type === 'SCHEDULE' ? event.forceActive : context.forceActive,
      }),
      mergeForceActive: assign({
        forceActive: ({context, event}) =>
          event.type === 'SCHEDULE' ? context.forceActive || event.forceActive : context.forceActive,
      }),
      clearForceActive: assign({
        forceActive: () => false,
      }),
      prepareImmediatePoll: assign(({context, event}) => {
        if (event.type !== 'POLL_NOW') return {};
        return {
          forceActive: false,
          forceTranscript: event.forceTranscript,
          queued: false,
          queuedForceTranscript: false,
          lastPoke: now(),
          waiters: event.resolve ? [...context.waiters, event.resolve] : context.waiters,
        };
      }),
      prepareScheduledPoll: assign({
        forceActive: () => false,
        forceTranscript: () => false,
        queued: () => false,
        queuedForceTranscript: () => false,
        lastPoke: () => now(),
      }),
      queueFollowUp: assign(({context, event}) => {
        if (event.type !== 'POLL_NOW') return {};
        return {
          queued: true,
          queuedForceTranscript: context.queuedForceTranscript || event.forceTranscript,
          queuedWaiters: event.resolve
            ? [...context.queuedWaiters, event.resolve]
            : context.queuedWaiters,
        };
      }),
      promoteQueuedPoll: assign(({context}) => {
        resolveWaiters(context.waiters);
        return {
          forceActive: false,
          forceTranscript: context.queuedForceTranscript,
          queued: false,
          queuedForceTranscript: false,
          lastPoke: now(),
          waiters: context.queuedWaiters,
          queuedWaiters: [],
        };
      }),
      markFresh: assign({
        lastPoke: () => now(),
      }),
      settleWaiters: assign(({context}) => {
        resolveWaiters(context.waiters);
        resolveWaiters(context.queuedWaiters);
        return {
          queued: false,
          queuedForceTranscript: false,
          waiters: [],
          queuedWaiters: [],
        };
      }),
      resolveRejectedPoll: ({event}) => {
        if (event.type === 'POLL_NOW') event.resolve?.();
      },
      resetOnStop: assign(({context}) => {
        resolveWaiters(context.waiters);
        resolveWaiters(context.queuedWaiters);
        return {
          forceActive: false,
          forceTranscript: false,
          queued: false,
          queuedForceTranscript: false,
          lastPoke: 0,
          waiters: [],
          queuedWaiters: [],
        };
      }),
    },
  }).createMachine({
    id: 'trajectoryFollow',
    initial: 'idle',
    context: {
      forceActive: false,
      forceTranscript: false,
      queued: false,
      queuedForceTranscript: false,
      lastPoke: 0,
      waiters: [],
      queuedWaiters: [],
    },
    states: {
      idle: {
        entry: 'clearForceActive',
        on: {
          MARK_FRESH: {actions: 'markFresh'},
          SCHEDULE: {
            guard: 'shouldFollowEvent',
            target: 'scheduled',
            actions: 'rememberForceActive',
          },
          POLL_NOW: [
            {guard: 'canPoll', target: 'polling', actions: 'prepareImmediatePoll'},
            {actions: 'resolveRejectedPoll'},
          ],
          STOP: {actions: 'resetOnStop'},
        },
      },
      scheduled: {
        after: {
          followDelay: [
            {guard: ({context}) => !services.shouldFollow(context.forceActive), target: 'idle'},
            {guard: 'recentlyPoked', target: 'scheduled', reenter: true},
            {guard: 'canScheduledPoll', target: 'polling', actions: 'prepareScheduledPoll'},
            {target: 'idle'},
          ],
        },
        on: {
          MARK_FRESH: {actions: 'markFresh'},
          SCHEDULE: [
            {
              guard: 'shouldFollowEvent',
              target: 'scheduled',
              reenter: true,
              actions: 'rememberForceActive',
            },
            {target: 'idle'},
          ],
          POLL_NOW: [
            {guard: 'canPoll', target: 'polling', actions: 'prepareImmediatePoll'},
            {actions: 'resolveRejectedPoll'},
          ],
          STOP: {target: 'idle', actions: 'resetOnStop'},
        },
      },
      polling: {
        initial: 'active',
        invoke: {
          id: 'runPoll',
          src: 'runPoll',
          input: ({context}) => ({forceTranscript: context.forceTranscript}),
          onDone: [
            {guard: 'hasQueuedFollowUp', target: 'polling', reenter: true, actions: 'promoteQueuedPoll'},
            {guard: 'shouldContinue', target: 'scheduled', actions: ['markFresh', 'settleWaiters']},
            {target: 'idle', actions: ['markFresh', 'settleWaiters']},
          ],
          onError: [
            {guard: 'hasQueuedFollowUp', target: 'polling', reenter: true, actions: 'promoteQueuedPoll'},
            {guard: 'shouldContinue', target: 'scheduled', actions: ['markFresh', 'settleWaiters']},
            {target: 'idle', actions: ['markFresh', 'settleWaiters']},
          ],
        },
        on: {
          MARK_FRESH: {actions: 'markFresh'},
          SCHEDULE: {actions: 'mergeForceActive'},
          STOP: {target: 'idle', actions: 'resetOnStop'},
        },
        states: {
          active: {
            on: {
              POLL_NOW: [
                {guard: 'canScheduledPoll', target: 'queued', actions: 'queueFollowUp'},
                {actions: 'resolveRejectedPoll'},
              ],
            },
          },
          queued: {
            on: {
              POLL_NOW: [
                {guard: 'canScheduledPoll', actions: 'queueFollowUp'},
                {actions: 'resolveRejectedPoll'},
              ],
            },
          },
        },
      },
    },
  });
}

type TrajectoryFollowActor = ActorRefFrom<ReturnType<typeof createTrajectoryFollowMachine>>;

export type TrajectoryFollowState = 'idle' | 'scheduled' | 'polling' | 'pollingQueued';

/** Thin lifecycle facade around the XState v5 trajectory live-follow machine. */
export class TrajectoryFollowController {
  readonly #actor: TrajectoryFollowActor;

  constructor(services: TrajectoryFollowServices) {
    this.#actor = createActor(createTrajectoryFollowMachine(services));
    this.#actor.start();
  }

  get state(): TrajectoryFollowState {
    const snapshot = this.#actor.getSnapshot();
    if (snapshot.matches({polling: 'queued'})) return 'pollingQueued';
    if (snapshot.matches('polling')) return 'polling';
    if (snapshot.matches('scheduled')) return 'scheduled';
    return 'idle';
  }

  schedule(forceActive = false): void {
    this.#actor.send({type: 'SCHEDULE', forceActive});
  }

  markFresh(): void {
    this.#actor.send({type: 'MARK_FRESH'});
  }

  pollNow(forceTranscript = false): Promise<void> {
    return new Promise<void>((resolve) => {
      this.#actor.send({type: 'POLL_NOW', forceTranscript, resolve});
    });
  }

  stop(): void {
    this.#actor.send({type: 'STOP'});
  }
}
