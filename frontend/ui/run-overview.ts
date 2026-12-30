// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The Run overview: one Run navigated through three unified design-system tabs.
 *
 *  Instead of stacking four competing widgets vertically in a narrow rail, the dossier organizes
 *  itself into one segmented `.dl-tabs` bar with three focused views:
 *   1. Agents (`agents`, default): compact ledger with each agent's distinguishing title, live
 *      status, span over the Run's clock, and spend — clearly highlighting the inspected agent.
 *   2. Quality (`quality`): interactive severity filter pills over the Run's findings so failures
 *      can be isolated in one click and jumped straight to their step in the trajectory.
 *   3. Overview (`summary`): step composition (By kind / By agent) and delivery attestation record.
 *
 *  It raises `dl-run-agent-select`, `dl-run-finding-select`, and `dl-agent-load-older` upward,
 *  staying strictly read-only.
 */

import {msg, str} from '@lit/localize';
import {html, nothing, type PropertyValues, type TemplateResult} from 'lit';
import type {
  AgentChildStatus,
  AgentRunStatus,
  AnswerPresentation,
  DecisionMark,
  RunFinding,
  RunOverview,
  TimelineKind,
} from '../api/conversations.ts';
import {icon, rovingFocusKeydown} from '../design-system/index.ts';
import {getLocale} from '../i18n/locale.ts';
import {agentIdOf, MAIN_AGENT} from '../lib/agent-id.ts';
import {agentName, childDisplayTitle} from '../lib/agent-name.ts';
import {elapsed, timeOfDay} from '../lib/date-format.ts';
import {LightElement} from '../lib/lit-host.ts';
import {
  attentionSummary,
  barSegments,
  deliveryStates,
  laneGeometry,
  laneRange,
  ledgerRows,
  runIsRunning,
  SEVERITY_ORDER,
  type AttentionSummary,
  type BarDimension,
  type BarSegment,
  type DeliverySummary,
  type RunLedgerRow,
  type TimeRange,
} from '../lib/run-overview.ts';
import {toolActionDisplay, toolVerbText} from '../lib/tool-display.ts';
import styles from '../styles/run-overview.module.css';
import {agentGlyph, agentStateText} from './agent-status.ts';
import type {AgentSwitcherPaging} from './agent-switcher.ts';
import {artifactDeliveryRecord} from './artifact-attestation.ts';
import {subscribeSecondTick} from '../lib/clock.ts';
import './live-elapsed.ts';
import {markBadge, markLabel} from './run-mark.ts';
import {tokenCountLabel} from './token-count.ts';

/** A roster row a reader can open: the wire leaves the id optional, and a row without one has nothing
 *  to open. */
export type ListedChild = AgentChildStatus & {childSessionId: string};

/** What the delivery section says a Run did, from its state and its Answer. */
type DeliveryState = 'running' | 'stopped' | 'failed' | 'delivered' | 'empty' | 'unknown';

/** The three focused tabs of the Run overview rail. */
export type OverviewTab = 'agents' | 'quality' | 'summary';

/** Severity filter inside the Quality tab. */
type QualityFilter = 'all' | DecisionMark | 'delivery';

/** One word the client owns: its English source and the catalog id that translates it. */
interface Copy {
  readonly source: string;
  readonly id: string;
}

const SRC: Copy = {source: 'Sources', id: 'runOverview.sources'};
const ARTIFACTS: Copy = {source: 'Files', id: 'runOverview.artifacts'};
const ATTESTATION_NONE: Copy = {source: 'No record', id: 'runOverview.attestationNone'};
const UNAVAILABLE: Copy = {source: 'Unavailable', id: 'runOverview.unavailable'};
const ARTIFACT_ISSUES: Copy = {source: 'File issues', id: 'runOverview.artifactIssues'};
const DELIVERED: Copy = {source: 'Delivered', id: 'runOverview.delivered'};
const QUALITY: Copy = {source: 'Run quality', id: 'runOverview.quality'};
const QUALITY_CLEAN: Copy = {
  source: 'The Run completed with nothing to flag.',
  id: 'runOverview.qualityClean',
};

/** The six step kinds, named for the legend and for a finding that is not a Tool call. */
const KIND_TEXT: Record<TimelineKind, {readonly one: Copy; readonly many: Copy}> = {
  thinking: {
    one: {source: 'Thought', id: 'runOverview.kindThought'},
    many: {source: 'Thoughts', id: 'runOverview.kindThoughts'},
  },
  tool: {
    one: {source: 'Tool call', id: 'runOverview.kindToolCall'},
    many: {source: 'Tool calls', id: 'runOverview.kindToolCalls'},
  },
  say: {
    one: {source: 'Message', id: 'runOverview.kindMessage'},
    many: {source: 'Messages', id: 'runOverview.kindMessages'},
  },
  answer: {
    one: {source: 'Answer', id: 'runOverview.kindAnswer'},
    many: {source: 'Answers', id: 'runOverview.kindAnswers'},
  },
  instruction: {
    one: {source: 'Instruction', id: 'runOverview.kindInstruction'},
    many: {source: 'Instructions', id: 'runOverview.kindInstructions'},
  },
  delivery: {
    one: {source: 'Delivery note', id: 'runOverview.kindDeliveryNote'},
    many: {source: 'Delivery notes', id: 'runOverview.kindDeliveryNotes'},
  },
};

/** The honest one-line states a Run that has not delivered can be in. */
const DELIVERY_SENTENCES: Record<Exclude<DeliveryState, 'delivered'>, Copy> = {
  running: {source: 'The Run is still going, so nothing is delivered yet.', id: 'runOverview.deliveryRunning'},
  stopped: {source: 'The Run was stopped before it delivered.', id: 'runOverview.deliveryStopped'},
  failed: {source: 'The Run failed, so nothing was delivered.', id: 'runOverview.deliveryFailed'},
  empty: {source: 'The Run finished without delivering an answer.', id: 'runOverview.deliveryEmpty'},
  unknown: {source: 'No delivery record yet.', id: 'runOverview.deliveryUnknown'},
};

const METRICS_SEPARATOR = '·';
const AGENT_TINTS = 6;

function edgeOf(index: number, count: number): 'first' | 'last' | typeof nothing {
  if (index === 0) return 'first';
  if (index === count - 1) return 'last';
  return nothing;
}

function statusRowOf(row: RunLedgerRow): AgentChildStatus {
  return {
    childSessionId: row.main ? MAIN_AGENT : row.agent,
    status: row.status ?? '',
    title: row.main ? undefined : row.label ?? undefined,
    objective: row.main ? undefined : row.objective ?? row.label ?? undefined,
    modelRole: undefined,
    usage: null,
    operationId: null,
    operationSequence: null,
    operationStatus: null,
    cancellationOrigin: row.cancellationOrigin,
    summary: null,
    resultHandles: [],
    startedAt: null,
    finishedAt: null,
    pendingQuestions: 0,
    resultSequence: null,
    feedback: null,
  };
}

function matchesQualityFilter(finding: RunFinding, filter: QualityFilter): boolean {
  if (filter === 'all') return true;
  if (filter === 'delivery') return finding.kind === 'delivery' && finding.marks.length === 0;
  return finding.marks.includes(filter);
}

export class DlRunOverview extends LightElement {
  static override properties = {
    overview: {attribute: false},
    loading: {attribute: false},
    failed: {attribute: false},
    entries: {attribute: false},
    lead: {attribute: false},
    run: {attribute: false},
    presentation: {attribute: false},
    selected: {attribute: false},
    paging: {attribute: false},
    primaryNav: {attribute: false},
  };

  declare overview: RunOverview | null;
  declare loading: boolean;
  declare failed: boolean;
  declare entries: readonly ListedChild[];
  declare lead: ListedChild | null;
  declare run: AgentRunStatus | null;
  declare presentation: AnswerPresentation | null;
  declare selected: string | null;
  declare paging: AgentSwitcherPaging | null;
  /** Whether this overview's Agents tab is the dock's sole agent navigator (wide rail expanded). */
  declare primaryNav: boolean;

  /** Active rail tab: defaults to Agents so the agent list is immediately navigable. */
  #tab: OverviewTab = 'agents';
  /** Which breakdown the composition bar states. */
  #dimension: BarDimension = 'kind';
  /** Active severity filter inside the Quality tab. */
  #qualityFilter: QualityFilter = 'all';
  /** Whether the delivery record's evidence is showing. */
  #recordExpanded = false;
  /** The clock this render draws "so far" times against. */
  #now = Date.now();
  /** Track last seen Run ID to reset transient filters when switching Runs. */
  #lastRunId: string | null = null;
  /** Shared 1 Hz lane-span subscription (updates inline bar geometry without re-rendering Lit). */
  #unsubscribeLaneTick: (() => void) | null = null;
  #latestRows: readonly RunLedgerRow[] = [];

  constructor() {
    super();
    this.overview = null;
    this.loading = false;
    this.failed = false;
    this.entries = [];
    this.lead = null;
    this.run = null;
    this.presentation = null;
    this.selected = null;
    this.paging = null;
    this.primaryNav = false;
  }

  override connectedCallback(): void {
    super.connectedCallback();
    this.#syncLaneTick();
  }

  override disconnectedCallback(): void {
    this.#stopLaneTick();
    super.disconnectedCallback();
  }

  #moving(): boolean {
    if (runIsRunning(this.run?.status ?? null)) return true;
    if (this.lead?.status === 'running') return true;
    return (this.entries ?? []).some((row) => row.status === 'running');
  }

  #syncLaneTick(): void {
    const active = this.isConnected
      && !this.failed
      && this.overview !== null
      && this.#tab === 'agents'
      && this.#moving();
    if (active) {
      if (this.#unsubscribeLaneTick === null) {
        this.#unsubscribeLaneTick = subscribeSecondTick(() => {
          this.#tickLanes();
        });
      }
    } else {
      this.#stopLaneTick();
    }
  }

  #stopLaneTick(): void {
    this.#unsubscribeLaneTick?.();
    this.#unsubscribeLaneTick = null;
  }

  #tickLanes(): void {
    const overview = this.overview;
    if (!overview || this.failed || this.#tab !== 'agents' || this.#latestRows.length === 0) return;
    const now = Date.now();
    const range = laneRange(overview, this.run, now);
    if (range === null) return;
    for (const row of this.#latestRows) {
      if (row.start === null) continue;
      const rowButton = this.querySelector<HTMLElement>(
        `[data-agent-row][data-agent="${CSS.escape(row.agent)}"]`,
      );
      if (!rowButton) continue;
      const span = rowButton.querySelector<HTMLElement>('[data-lane-span]');
      if (!span) continue;
      const end = row.running ? (row.end === null ? now : Math.max(row.end, now)) : row.end;
      if (end === null) continue;
      const geometry = laneGeometry({...row, end}, range);
      span.style.insetInlineStart = `${geometry.left}%`;
      span.style.width = `${geometry.width}%`;
      const dots = rowButton.querySelectorAll<HTMLElement>('[data-lane-dot]');
      geometry.dots.forEach((dot, idx) => {
        const dotEl = dots[idx];
        if (dotEl) dotEl.style.insetInlineStart = `${dot.left}%`;
      });
    }
  }

  protected override willUpdate(): void {
    this.#now = Date.now();
    const runId = this.overview?.runId ?? null;
    if (runId !== null && runId !== this.#lastRunId) {
      this.#lastRunId = runId;
      this.#tab = 'agents';
      this.#qualityFilter = 'all';
    }
  }

  protected override updated(changed: PropertyValues<this>): void {
    super.updated(changed);
    if (changed.has('presentation')) this.#recordExpanded = false;
    this.#syncLaneTick();
  }

  #setTab(tab: OverviewTab): void {
    if (this.#tab === tab) return;
    this.#tab = tab;
    this.requestUpdate();
  }

  #onTabKeydown = (event: KeyboardEvent): void => {
    const tabs = Array.from(this.querySelectorAll<HTMLButtonElement>('[data-overview-tab]'));
    if (tabs.includes(event.target as HTMLButtonElement)) {
      rovingFocusKeydown(event, tabs, {orientation: 'horizontal'});
    }
  };

  protected override render(): TemplateResult | typeof nothing {
    if (this.failed) {
      return html`
        <div class=${styles.overview} data-run-overview data-state="failed">
          <p class="dl-note ${styles.note}" role="status" data-overview-failed>
            ${msg('The Run overview could not be read.', {id: 'runOverview.failed'})}
          </p>
        </div>
      `;
    }
    const overview = this.overview;
    if (overview === null) {
      if (!this.loading) return nothing;
      return html`
        <div class=${styles.overview} data-run-overview data-state="loading">
          <p class="dl-note ${styles.note}" role="status" data-overview-loading>
            ${msg('Reading the Run overview…', {id: 'runOverview.loading'})}
          </p>
        </div>
      `;
    }
    const rows = ledgerRows(overview, this.entries ?? [], this.lead ?? null, this.run, this.#now);
    this.#latestRows = rows;
    const range = laneRange(overview, this.run, this.#now);
    const delivery = deliveryStates(this.presentation);
    const attention = attentionSummary(overview);
    return html`
      <div class=${styles.overview} data-run-overview>
        ${this.#tabBar(rows.length, attention)}
        <div class=${styles.panel} role="tabpanel" id=${`run-overview-panel-${this.#tab}`}
             aria-labelledby=${`run-overview-tab-${this.#tab}`} data-overview-panel=${this.#tab}>
          ${this.#tab === 'agents'
            ? this.#ledger(rows, range)
            : this.#tab === 'quality'
              ? this.#quality(attention, rows)
              : html`
                ${this.#composition(overview, rows)}
                ${this.#delivery(delivery)}
              `}
        </div>
      </div>
    `;
  }

  #tabBar(agentCount: number, attention: AttentionSummary): TemplateResult {
    const hasFailures = attention.counts.failed > 0;
    return html`
      <div class=${styles.tabBarWrap}>
        <div class="dl-tabs ${styles.tabs}" role="tablist"
             aria-label=${msg('Run overview sections', {id: 'runOverview.tabsAria'})}
             @keydown=${this.#onTabKeydown}>
          <button type="button" class="dl-tab ${styles.tab}" role="tab"
                  id="run-overview-tab-agents"
                  data-overview-tab="agents"
                  aria-controls="run-overview-panel-agents"
                  aria-selected=${this.#tab === 'agents' ? 'true' : 'false'}
                  tabindex=${this.#tab === 'agents' ? '0' : '-1'}
                  @click=${() => this.#setTab('agents')}>
            <span class=${styles.tabLabel}>${msg('Agents', {id: 'runOverview.agents'})}</span>
            <span class=${styles.tabCount} data-agent-count>${agentCount}</span>
          </button>
          <button type="button" class="dl-tab ${styles.tab}" role="tab"
                  id="run-overview-tab-quality"
                  data-overview-tab="quality"
                  aria-controls="run-overview-panel-quality"
                  aria-selected=${this.#tab === 'quality' ? 'true' : 'false'}
                  tabindex=${this.#tab === 'quality' ? '0' : '-1'}
                  @click=${() => this.#setTab('quality')}>
            <span class=${styles.tabLabel}>${msg('Quality', {id: 'runOverview.tabQuality'})}</span>
            ${attention.total > 0 ? html`
              <span class=${styles.tabCount} data-tone=${hasFailures ? 'alert' : nothing} data-quality-count>
                ${attention.total}
              </span>
            ` : nothing}
          </button>
          <button type="button" class="dl-tab ${styles.tab}" role="tab"
                  id="run-overview-tab-summary"
                  data-overview-tab="summary"
                  aria-controls="run-overview-panel-summary"
                  aria-selected=${this.#tab === 'summary' ? 'true' : 'false'}
                  tabindex=${this.#tab === 'summary' ? '0' : '-1'}
                  @click=${() => this.#setTab('summary')}>
            <span class=${styles.tabLabel}>${msg('Overview', {id: 'runOverview.tabSummary'})}</span>
          </button>
        </div>
      </div>
    `;
  }

  /** The Run's shape: a bar and the legend that names every part of it, switchable between step
   *  kinds and agents. */
  #composition(overview: RunOverview, rows: readonly RunLedgerRow[]): TemplateResult {
    const dimension = this.#dimension;
    const segments = barSegments(overview, dimension);
    const head = html`
      <div class=${styles.sectionHead}>
        <h3 class=${styles.sectionTitle} id="run-overview-composition">
          ${msg('Composition', {id: 'runOverview.composition'})}
        </h3>
        ${segments.length === 0 ? nothing : html`
          <div class=${styles.dimensions} role="group"
               aria-label=${msg('Group the steps by', {id: 'runOverview.groupBy'})}>
            <button type="button" class=${styles.dimensionButton} data-dimension="kind"
                    aria-pressed=${String(dimension === 'kind')} @click=${() => this.#setDimension('kind')}>
              ${msg('By kind', {id: 'runOverview.byKind'})}
            </button>
            <button type="button" class=${styles.dimensionButton} data-dimension="agent"
                    aria-pressed=${String(dimension === 'agent')} @click=${() => this.#setDimension('agent')}>
              ${msg('By agent', {id: 'runOverview.byAgent'})}
            </button>
          </div>
        `}
      </div>
    `;
    if (segments.length === 0) {
      return html`
        <section class=${styles.section} aria-labelledby="run-overview-composition">
          ${head}
          <p class="dl-note ${styles.note}" data-composition-empty>${msg('No steps yet.', {id: 'runOverview.noSteps'})}</p>
        </section>
      `;
    }
    return html`
      <section class=${styles.section} aria-labelledby="run-overview-composition" data-composition>
        ${head}
        ${dimension === 'agent'
          ? html`
            <div class=${styles.bar} role="group" aria-labelledby="run-overview-composition"
                 data-bar data-dimension="agent">
              ${segments.map((segment, index) => this.#agentBarPart(segment, index, segments.length, rows))}
            </div>`
          : html`
            <div class=${styles.bar} aria-hidden="true" data-bar data-dimension="kind">
              ${segments.map((segment, index) => this.#kindBarPart(segment, index, segments.length))}
            </div>`}
        ${dimension === 'agent'
          ? this.#agentLegend(segments, rows)
          : this.#kindLegend(segments)}
      </section>
    `;
  }

  #kindBarPart(segment: BarSegment, index: number, count: number): TemplateResult {
    return html`
      <span class=${styles.barPart} data-bar-segment data-key=${segment.key}
            data-edge=${edgeOf(index, count)}
            style=${`flex-grow: ${segment.count}`}>
        <span class=${styles.barTip} aria-hidden="true">${this.#kindTip(segment)}</span>
      </span>
    `;
  }

  #agentBarPart(segment: BarSegment, index: number, count: number, rows: readonly RunLedgerRow[]): TemplateResult {
    const name = this.#agentName(segment.key, rows);
    const current = this.selected !== null && this.selected === segment.key;
    return html`
      <button type="button" class=${styles.barPart} data-bar-segment data-key=${segment.key}
              data-agent-tint=${String(index % AGENT_TINTS)} data-edge=${edgeOf(index, count)}
              aria-label=${this.#agentSegmentAria(name, segment.count)}
              aria-current=${current ? 'true' : nothing}
              style=${`flex-grow: ${segment.count}`}
              @click=${() => this.#selectAgent(segment.key)}>
        <span class=${styles.barTip} aria-hidden="true">${name} · ${this.#stepCount(segment.count)}</span>
      </button>
    `;
  }

  #kindTip(segment: BarSegment): string {
    return `${this.#kindNoun(segment.key as TimelineKind, segment.count)} · ${segment.count}`;
  }

  #agentSegmentAria(name: string, count: number): string {
    return count === 1
      ? msg(str`${name}: 1 step`, {id: 'runOverview.agentSegmentOneAria'})
      : msg(str`${name}: ${count} steps`, {id: 'runOverview.agentSegmentManyAria'});
  }

  #kindLegend(segments: readonly BarSegment[]): TemplateResult {
    return html`
      <ul class=${styles.legend} role="list" data-legend="kind">
        ${segments.map((segment) => html`
          <li class=${styles.legendItem} data-legend-kind=${segment.key}>
            <span class=${styles.swatch} data-kind=${segment.key} aria-hidden="true"></span>
            <span class=${styles.legendName}>${this.#kindNoun(segment.key as TimelineKind, segment.count)}</span>
            <span class=${styles.legendCount}>${segment.count}</span>
          </li>
        `)}
      </ul>
    `;
  }

  #agentLegend(segments: readonly BarSegment[], rows: readonly RunLedgerRow[]): TemplateResult {
    return html`
      <ul class=${styles.legend} role="list" data-legend="agent">
        ${segments.map((segment, index) => {
          const name = this.#agentName(segment.key, rows);
          const current = this.selected !== null && this.selected === segment.key;
          return html`
            <li class=${styles.legendItem}>
              <button type="button" class=${styles.legendAgent} data-legend-agent=${segment.key}
                      aria-label=${this.#agentSegmentAria(name, segment.count)}
                      aria-current=${current ? 'true' : nothing}
                      @click=${() => this.#selectAgent(segment.key)}>
                <span class=${styles.swatch} data-agent-tint=${String(index % AGENT_TINTS)} aria-hidden="true"></span>
                <span class=${styles.legendName}>${name}</span>
                <span class=${styles.legendCount}>${segment.count}</span>
              </button>
            </li>
          `;
        })}
      </ul>
    `;
  }

  #delivery(delivery: DeliverySummary | null): TemplateResult {
    const state = this.#deliveryState(delivery);
    const sentence = this.#deliverySentence(state);
    return html`
      <section class=${styles.section} aria-labelledby="run-overview-delivery" data-delivery data-delivery-state=${state}>
        <div class=${styles.sectionHead}>
          <h3 class=${styles.sectionTitle} id="run-overview-delivery">
            ${msg('Delivery', {id: 'runOverview.delivery'})}
          </h3>
          ${state === 'delivered'
            ? html`<span class=${styles.stateWord}>${msg(DELIVERED.source, {id: DELIVERED.id})}</span>`
            : nothing}
        </div>
        ${sentence === null
          ? (delivery === null ? nothing : this.#deliveryRecord(delivery))
          : html`<p class="dl-note ${styles.note}" data-delivery-sentence>${sentence}</p>`}
      </section>
    `;
  }

  #deliverySentence(state: DeliveryState): string | null {
    if (state === 'delivered') return null;
    const copy = DELIVERY_SENTENCES[state];
    return msg(copy.source, {id: copy.id});
  }

  #deliveryRecord(delivery: DeliverySummary): TemplateResult {
    const counts = delivery.sources > 0 || delivery.artifacts.length > 0;
    return html`
      <div class=${styles.deliveryCard}>
        ${counts ? html`
          <dl class=${styles.deliveryCounts} data-delivery-counts>
            ${delivery.sources === 0
              ? nothing
              : this.#count(msg(SRC.source, {id: SRC.id}), delivery.sources, 'sources')}
            ${delivery.artifacts.length === 0
              ? nothing
              : this.#count(msg(ARTIFACTS.source, {id: ARTIFACTS.id}), delivery.artifacts.length, 'artifacts')}
          </dl>
        ` : html`
          <p class="dl-note ${styles.note}" data-delivery-text-only>
            ${msg('Text-only answer: no cited sources or published files.', {id: 'runOverview.deliveryTextOnly'})}
          </p>
        `}
        ${delivery.artifacts.length === 0
          ? nothing
          : html`
            <ul class=${styles.artifacts} role="list" data-artifacts>
              ${delivery.artifacts.map((state) => html`
                <li class=${styles.artifact} data-artifact data-status=${state.artifact.status}>
                  <span class=${styles.artifactText}>
                    <span class=${styles.artifactLabel} title=${state.artifact.label}>${state.artifact.label}</span>
                    <span class=${styles.artifactFile}>${state.artifact.filename}</span>
                  </span>
                  ${state.available
                    ? nothing
                    : html`<span class=${styles.artifactState}>${msg(UNAVAILABLE.source, {id: UNAVAILABLE.id})}</span>`}
                </li>
              `)}
            </ul>
          `}
        ${this.#attestationBuckets(delivery)}
        ${delivery.outcome === 'complete'
          ? nothing
          : html`
            <p class=${styles.warning} data-delivery-outcome>
              ${msg('Some requested files could not be published.', {id: 'answerPresentation.publicationWarning'})}
            </p>
          `}
        ${delivery.issues.length === 0 ? nothing : html`
          <div class=${styles.issues} data-artifact-issues>
            <p class=${styles.issueHeading}>${msg(ARTIFACT_ISSUES.source, {id: ARTIFACT_ISSUES.id})}</p>
            <ul class=${styles.issueList} role="list">
              ${delivery.issues.map((issue) => html`
                <li class=${styles.issue}>${issue.description === '' ? issue.kind : issue.description}</li>
              `)}
            </ul>
          </div>
        `}
        ${artifactDeliveryRecord(delivery.record, {
          expanded: this.#recordExpanded,
          evidenceId: 'run-overview-delivery-evidence',
          onToggle: this.#toggleRecord,
        })}
      </div>
    `;
  }

  #attestationBuckets(delivery: DeliverySummary): TemplateResult | typeof nothing {
    const buckets: Array<{count: number; copy: Copy; key: string}> = [
      {count: delivery.attestation.attested, key: 'attested', copy: {source: 'Attested', id: 'artifactAttestation.attested'}},
      {count: delivery.attestation.unattested, key: 'unattested', copy: {source: 'Not attested', id: 'artifactAttestation.notAttested'}},
      {count: delivery.attestation.unknown, key: 'unknown', copy: {source: 'Attestation unknown', id: 'artifactAttestation.unknown'}},
      {count: delivery.attestation.none, key: 'none', copy: ATTESTATION_NONE},
    ].filter((bucket) => bucket.count > 0);
    if (buckets.length < 2) return nothing;
    return html`
      <p class="dl-note ${styles.buckets}" data-attestation-buckets>
        ${buckets.map((bucket) => html`
          <span class=${styles.bucket} data-bucket=${bucket.key}>
            ${msg(bucket.copy.source, {id: bucket.copy.id})} ${bucket.count}
          </span>
        `)}
      </p>
    `;
  }

  #count(label: string, count: number, name: string): TemplateResult {
    return html`
      <div class=${styles.deliveryCount} data-delivery-count=${name}>
        <dt class="dl-note">${label}</dt>
        <dd>${count}</dd>
      </div>
    `;
  }

  /** The agents' ledger: compact scannable rows with clear active selection, distinct child titles,
   *  span over the Run's clock, and live metrics. */
  #ledger(rows: readonly RunLedgerRow[], range: TimeRange | null): TemplateResult | typeof nothing {
    if (rows.length === 0) return nothing;
    return html`
      <section class=${styles.section} aria-labelledby="run-overview-agents" data-ledger>
        <h3 class="dl-sr-only" id="run-overview-agents">${msg('Agents', {id: 'runOverview.agents'})}</h3>
        <ul class=${styles.ledger} role="list">
          ${rows.map((row) => {
            const current = this.selected !== null && this.selected === row.agent;
            return html`
              <li class=${styles.ledgerItem}>
                <button type="button" class=${styles.ledgerRow} data-agent-row data-agent=${row.agent}
                        data-agent-session=${this.primaryNav ? row.agent : nothing}
                        aria-current=${current ? 'true' : nothing}
                        @click=${() => this.#selectAgent(row.agent)}>
                  ${this.#ledgerHead(row, rows)}
                  ${this.#lane(row, range, rows)}
                  ${this.#metrics(row)}
                </button>
              </li>
            `;
          })}
        </ul>
        ${this.paging === null || !this.paging.hasOlder ? nothing : html`
          <div class=${styles.olderRow}>
            <button type="button" class="dl-btn" data-load-older="children"
                    aria-disabled=${this.paging.loading ? 'true' : nothing}
                    @click=${() => { if (!this.paging?.loading) this.#loadOlder(); }}>
              ${this.paging.failed
                ? msg('Retry loading older children', {id: 'tracesPanel.retryLoadOlder'})
                : this.paging.loading
                  ? msg('Loading older children…', {id: 'tracesPanel.loadingOlder'})
                  : msg('Load older children', {id: 'tracesPanel.loadOlder'})}
            </button>
          </div>
        `}
      </section>
    `;
  }

  #ledgerHead(row: RunLedgerRow, rows: readonly RunLedgerRow[]): TemplateResult {
    const name = this.#agentName(row.agent, rows);
    const fullTitle = row.main ? name : (row.objective ?? row.label ?? name);
    return html`
      <span class=${styles.rowHead}>
        ${row.status === null
          ? html`<span class=${styles.glyphBox} aria-hidden="true"></span>`
          : agentGlyph(statusRowOf(row))}
        <span class=${styles.rowName} title=${fullTitle}>${name}</span>
        ${row.status === null
          ? nothing
          : html`<span class=${styles.rowState} data-state=${row.status}>${agentStateText(statusRowOf(row))}</span>`}
      </span>
    `;
  }

  #lane(row: RunLedgerRow, range: TimeRange | null, rows: readonly RunLedgerRow[]): TemplateResult {
    const geometry = laneGeometry(row, range);
    const agent = this.#agentName(row.agent, rows);
    const took = row.durationMs === null ? '' : elapsed(row.durationMs, getLocale());
    const spanTitle = took === '' ? agent : `${agent} · ${took}`;
    return html`
      <span class=${styles.laneRow} aria-hidden="true">
        <span class=${styles.lane} data-lane>
          <span class=${styles.laneTrack}></span>
          ${row.start === null || row.end === null || range === null
            ? nothing
            : html`
              <span class=${styles.laneSpan} data-lane-span data-running=${String(row.running)}
                    title=${spanTitle}
                    style=${`inset-inline-start: ${geometry.left}%; width: ${geometry.width}%`}></span>
              ${geometry.dots.map((dot) => html`
                <span class=${styles.laneDot} data-lane-dot data-mark=${dot.mark ?? 'delivery'}
                      title=${this.#dotTitle(dot.mark, dot.at)}
                      style=${`inset-inline-start: ${dot.left}%`}></span>
              `)}
            `}
        </span>
      </span>
    `;
  }

  #dotTitle(mark: DecisionMark | null, at: number | null): string {
    const word = mark === null
      ? this.#kindNoun('delivery', 1)
      : markLabel(mark);
    return at === null ? word : `${word} · ${timeOfDay(at, getLocale(), true)}`;
  }

  #metrics(row: RunLedgerRow): TemplateResult {
    const metrics: TemplateResult[] = [];
    if (row.running && row.start !== null) {
      metrics.push(html`
        <span class=${styles.metric} data-metric="duration" title=${msg('Duration', {id: 'runOverview.duration'})}>
          <dl-live-elapsed mode="elapsed" .since=${row.start} .live=${true}></dl-live-elapsed>
        </span>
      `);
    } else if (row.durationMs !== null) {
      metrics.push(html`
        <span class=${styles.metric} data-metric="duration" title=${msg('Duration', {id: 'runOverview.duration'})}>
          ${elapsed(row.durationMs, getLocale())}
        </span>
      `);
    }
    if (row.tokens !== null) {
      metrics.push(html`<span class=${styles.metric} data-metric="tokens">${tokenCountLabel(row.tokens)}</span>`);
    }
    metrics.push(html`<span class=${styles.metric} data-metric="steps">${this.#stepCount(row.steps)}</span>`);
    metrics.push(html`
      <span class=${styles.metric} data-metric="tool-calls">${this.#toolCallCount(row.toolCalls)}</span>
    `);
    return html`
      <span class="dl-note ${styles.metrics}" data-metrics>
        ${metrics.map((metric, index) => (index === 0 ? metric : html`
          <span class=${styles.metricSeparator} aria-hidden="true">${METRICS_SEPARATOR}</span>${metric}
        `))}
      </span>
    `;
  }

  /** Run quality tab: calm green confirmation when clean, or interactive severity filter pills over
   *  direct clickable findings when details were recorded. */
  #quality(attention: AttentionSummary, rows: readonly RunLedgerRow[]): TemplateResult {
    const total = attention.total;
    const clean = total === 0;
    const state = clean ? 'clean' : 'noted';
    const counts = attention.counts;
    const activeFilter =
      this.#qualityFilter === 'all'
      || (this.#qualityFilter === 'delivery' ? counts.delivery > 0 : counts[this.#qualityFilter] > 0)
        ? this.#qualityFilter
        : 'all';
    const visibleFindings = attention.findings.filter((finding) => matchesQualityFilter(finding, activeFilter));
    const activeTotal = activeFilter === 'all' ? attention.total : counts[activeFilter];
    const activeTruncated = activeTotal - visibleFindings.length;
    const hasCounts = SEVERITY_ORDER.some((mark) => counts[mark] > 0) || counts.delivery > 0;
    return html`
      <section class=${styles.section} aria-labelledby="run-overview-quality"
               data-attention data-quality data-quality-state=${state}>
        <h3 class="dl-sr-only" id="run-overview-quality">${msg(QUALITY.source, {id: QUALITY.id})}</h3>
        <p class=${styles.qualityLine} data-quality-line>
          <span class=${styles.qualityGlyph} data-quality-glyph=${state} aria-hidden="true">
            ${icon(clean ? 'check' : 'info', {size: 'sm'})}
          </span>
          <span>${clean
            ? msg(QUALITY_CLEAN.source, {id: QUALITY_CLEAN.id})
            : msg(str`${total} details were recorded during the Run (retries, reviews, degraded searches, or delivery notes).`, {id: 'runOverview.qualityNoted'})}</span>
        </p>
        ${clean ? nothing : html`
          ${hasCounts ? html`
            <div class=${styles.counts} role="group"
                 aria-label=${msg('Filter findings', {id: 'runOverview.filterAria'})}
                 data-attention-counts>
              <button type="button" class=${styles.countChip} data-filter="all"
                      aria-pressed=${activeFilter === 'all' ? 'true' : 'false'}
                      @click=${() => this.#setQualityFilter('all')}>
                ${msg('All', {id: 'runOverview.filterAll'})} ${attention.total}
              </button>
              ${SEVERITY_ORDER.map((mark) => counts[mark] > 0 ? html`
                <button type="button" class=${styles.countChip} data-count-mark=${mark}
                        data-filter=${mark}
                        aria-pressed=${activeFilter === mark ? 'true' : 'false'}
                        @click=${() => this.#setQualityFilter(activeFilter === mark ? 'all' : mark)}>
                  ${markLabel(mark)} ${counts[mark]}
                </button>
              ` : nothing)}
              ${counts.delivery > 0 ? html`
                <button type="button" class=${styles.countChip} data-count-delivery
                        data-filter="delivery"
                        aria-pressed=${activeFilter === 'delivery' ? 'true' : 'false'}
                        @click=${() => this.#setQualityFilter(activeFilter === 'delivery' ? 'all' : 'delivery')}>
                  ${this.#kindNoun('delivery', counts.delivery)} ${counts.delivery}
                </button>
              ` : nothing}
            </div>
          ` : nothing}
          ${visibleFindings.length === 0
            ? nothing
            : html`
              <ul class=${styles.findings} role="list">
                ${visibleFindings.map((finding) => this.#finding(finding, rows))}
              </ul>
            `}
          ${activeTruncated > 0 ? html`
            <p class="dl-note ${styles.note}" data-attention-truncated>
              ${msg(str`Showing the first ${visibleFindings.length} of ${activeTotal} findings.`, {id: 'runOverview.findingsTruncated'})}
            </p>
          ` : nothing}
        `}
      </section>
    `;
  }

  #finding(finding: RunFinding, rows: readonly RunLedgerRow[]): TemplateResult {
    const title = this.#findingTitle(finding);
    const time = timeOfDay(finding.at, getLocale(), true);
    return html`
      <li class=${styles.finding}>
        <button type="button" class=${styles.findingRow} data-finding
                data-agent=${finding.agent} data-sequence=${finding.sequence} data-kind=${finding.kind}
                @click=${() => this.#selectFinding(finding)}>
          <span class=${styles.findingHead}>
            <span class=${styles.findingTitle}>
              ${finding.marks.length === 0
                ? html`
                  <span class=${styles.findingKind} data-run-mark=${finding.kind}>
                    ${this.#kindNoun(finding.kind, 1)}
                  </span>
                `
                : finding.marks.map((mark) => markBadge(mark))}
              ${finding.kind === 'tool'
                ? html`<span class=${styles.findingVerb}>${title}</span>`
                : nothing}
              ${finding.subject === null || finding.subject === ''
                ? nothing
                : html`<span class=${styles.findingSubject}>${finding.subject}</span>`}
            </span>
            ${time === '' ? nothing : html`<span class=${styles.findingTime}>${time}</span>`}
          </span>
          <span class=${styles.findingMeta}>
            <span class=${styles.findingAgent}>${this.#agentName(finding.agent, rows)}</span>
            ${finding.excerpt === ''
              ? nothing
              : html`<span class=${styles.findingExcerpt} title=${finding.excerpt}>${finding.excerpt}</span>`}
          </span>
        </button>
      </li>
    `;
  }

  /** Concise settled action label for a Tool finding. */
  #findingTitle(finding: RunFinding): string {
    if (finding.kind === 'tool' && finding.name !== null) {
      const display = toolActionDisplay(finding.name);
      return toolVerbText(display.verb, display.verbId);
    }
    return '';
  }

  #agentName(agent: string, rows: readonly RunLedgerRow[]): string {
    const id = agentIdOf(agent);
    if (id.kind === 'run') return agentName(id);
    const row = rows.find((candidate) => candidate.agent === agent) ?? null;
    const rawLabel = row?.label ?? null;
    const rawObjective = row?.objective ?? null;
    const explicit = rawLabel !== null && rawLabel !== '' && rawLabel !== MAIN_AGENT && rawLabel !== rawObjective
      ? rawLabel
      : null;
    const display = childDisplayTitle(explicit, rawObjective ?? rawLabel);
    if (display !== null && display !== '' && display !== MAIN_AGENT) return display;
    const index = rows.filter((candidate) => !candidate.main).findIndex((candidate) => candidate.agent === agent);
    return index >= 0
      ? msg(str`Child ${index + 1}`, {id: 'runOverview.childNumber'})
      : agentName(id);
  }

  #kindNoun(kind: TimelineKind, count: number): string {
    const words = KIND_TEXT[kind];
    return count === 1
      ? msg(words.one.source, {id: words.one.id})
      : msg(words.many.source, {id: words.many.id});
  }

  #stepCount(count: number): string {
    return count === 1
      ? msg('1 step', {id: 'runOverview.stepOne'})
      : msg(str`${count} steps`, {id: 'runOverview.steps'});
  }

  #toolCallCount(count: number): string {
    return count === 1
      ? msg('1 tool call', {id: 'runOverview.toolCallOne'})
      : msg(str`${count} tool calls`, {id: 'runOverview.toolCalls'});
  }

  #deliveryState(delivery: DeliverySummary | null): DeliveryState {
    const status = this.run?.status ?? null;
    if (runIsRunning(status)) return 'running';
    if (status === 'cancelled') return 'stopped';
    if (status === 'failed') return 'failed';
    if (delivery !== null) return 'delivered';
    if (status === 'succeeded') return 'empty';
    return 'unknown';
  }

  #setDimension(dimension: BarDimension): void {
    if (this.#dimension === dimension) return;
    this.#dimension = dimension;
    this.requestUpdate();
  }

  #setQualityFilter(filter: QualityFilter): void {
    if (this.#qualityFilter === filter) return;
    this.#qualityFilter = filter;
    this.requestUpdate();
  }

  #toggleRecord = (): void => {
    this.#recordExpanded = !this.#recordExpanded;
    this.requestUpdate();
  };

  #selectAgent(agent: string): void {
    this.dispatchEvent(new CustomEvent<{agent: string}>('dl-run-agent-select', {
      detail: {agent}, bubbles: true, composed: true,
    }));
  }

  #selectFinding(finding: RunFinding): void {
    this.dispatchEvent(new CustomEvent<{agent: string; sequence: number}>('dl-run-finding-select', {
      detail: {agent: finding.agent, sequence: finding.sequence}, bubbles: true, composed: true,
    }));
  }

  #loadOlder(): void {
    this.dispatchEvent(new CustomEvent('dl-agent-load-older', {bubbles: true, composed: true}));
  }
}

customElements.define('dl-run-overview', DlRunOverview);

declare global {
  interface HTMLElementTagNameMap {
    'dl-run-overview': DlRunOverview;
  }
}
