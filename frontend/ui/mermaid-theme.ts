// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import type {InitializeConfig} from 'mermaid';
import {contrast, hex, over, parseComputedColor, type Rgba} from '../lib/color.ts';
import type {ColorMode} from '../lib/theme.ts';

// A diagram is an isolated <img> of SVG, which no page CSS reaches, so Mermaid is told the product's look
// in its own terms: theme variables valued from the design system's tokens at the moment the diagram is
// drawn. The page's color mode picks which values those are (data-color-mode on <html>, see
// design-system/foundations/color.css). Nothing here names a color, a font, a radius or a line width of its
// own: a role the design system lacks is added there, as a token with its test, and not written here.
// `mermaid-theme.structure.test.ts` holds that every token this file names is declared.

/** The part of Mermaid's config that carries the look: its theme, the variables and the font. */
export type MermaidLook = Pick<InitializeConfig, 'theme' | 'themeVariables' | 'fontFamily'>;

/** The design tokens as the page resolves them, read through one probe element. */
class Tokens {
  readonly #probe = document.createElement('span');
  readonly #root = getComputedStyle(document.documentElement);

  constructor() {
    this.#probe.hidden = true;
    document.documentElement.append(this.#probe);
  }

  close(): void {
    this.#probe.remove();
  }

  /** What `var(token)` computes to as `property`. A token the page does not declare throws: it would
   *  otherwise compute to the inherited value, and a renamed token would pass unnoticed. */
  #computed(property: string, token: string): string {
    this.value(token);
    this.#probe.style.setProperty(property, `var(${token})`);
    const value = getComputedStyle(this.#probe).getPropertyValue(property).trim();
    this.#probe.style.removeProperty(property);
    return value;
  }

  /** A color, opaque. A translucent token (a hairline, a tint) is laid over `backdrop`, the surface it is
   *  drawn on: a diagram is an image, with nothing behind it to show through to. */
  color(token: string, backdrop?: Rgba): Rgba {
    const value = this.#computed('color', token);
    const color = parseComputedColor(value);
    if (!color) throw new Error(`design token ${token} is not an sRGB color: ${value}`);
    return color.a === 1 || backdrop === undefined ? color : over(color, backdrop);
  }

  /** A length in CSS pixels, as `property` computes it. */
  length(token: string, property: 'width' | 'font-size' | 'border-top-left-radius'): number {
    return Number.parseFloat(this.#computed(property, token));
  }

  /** The declared value of a token, as written but on one line: a font stack. */
  value(token: string): string {
    const value = this.#root.getPropertyValue(token).replace(/\s+/g, ' ').trim();
    if (value === '') throw new Error(`design token ${token} is not declared`);
    return value;
  }
}

/** The page's two inks in a look: its text color, and its own color. */
export function lookInks(look: MermaidLook): {ink: string; page: string} {
  const variables = look.themeVariables ?? {};
  return {ink: String(variables.primaryTextColor), page: String(variables.background)};
}

/** The categorical data colours are `--color-chart-1` to `-8`; a twelve-slot scale goes around again. */
const CHART_SLOTS = 8;

type Variables = NonNullable<MermaidLook['themeVariables']>;

/** Mermaid's numbered variables, `actor0`, `actor1` or `pie1`, `pie2`, from `first` on. */
function numbered(prefix: string, first: number, values: string[]): Record<string, string> {
  return Object.fromEntries(values.map((value, slot) => [`${prefix}${first + slot}`, value]));
}

/** How Mermaid draws in the page's color mode. Its `base` theme is the one it documents for a host's own look:
 *  it derives every color a diagram needs from a few base variables, where `default` and `dark` carry their
 *  own indigo and pastel palettes for each diagram type. Each variable below is a role of the design system. */
export function mermaidLook(mode: ColorMode): MermaidLook {
  const tokens = new Tokens();
  try {
    const page = tokens.color('--color-bg-base');
    const surface = tokens.color('--color-bg-surface', page);
    const raised = tokens.color('--color-bg-elevated', page);
    const ink = tokens.color('--color-text-primary');
    const outline = tokens.color('--color-text-subtle');
    const accent = tokens.color('--color-accent-action');
    const danger = tokens.color('--color-danger');
    const note = tokens.color('--color-accent-surface', page);
    const noteEdge = tokens.color('--color-accent-border', page);
    const chart = Array.from({length: CHART_SLOTS}, (_, slot) => tokens.color(`--color-chart-${slot + 1}`));

    // Whichever of the page's two ends reads better on a fill: the text of a bar, a slice or a section.
    const inkOn = (fill: Rgba): string => hex(contrast(ink, fill) >= contrast(page, fill) ? ink : page);
    // The one ink that reads on every data color at once, for the text a diagram sets on all of them alike.
    const worst = (candidate: Rgba): number => Math.min(...chart.map((fill) => contrast(candidate, fill)));
    const chartInk = hex(worst(ink) >= worst(page) ? ink : page);
    const scale = (count: number): Rgba[] => Array.from({length: count}, (_, slot) => chart[slot % CHART_SLOTS]);
    // Twelve slots: the eight again for nine to eleven, and the twelfth a neutral. A timeline draws its axis and
    // connectors in the twelfth label ink, which has to read on the page, so the twelfth fill is one that the
    // page's own ink reads on.
    const cScale = [...scale(11), raised];
    const font = tokens.value('--font-body');

    // C4 names an element by its kind, and each kind keeps its place in the data colors; what is outside the system
    // is the slate. Mermaid has two C4 renderers: the legacy one reads `c4<Kind>Color` and `c4<Kind>Border`, the beta
    // one `c4<Kind>BgColor` and `c4<Kind>BorderColor`.
    const kindVariables = (kinds: Record<string, Rgba>, fill: string, border: string): Variables => Object.fromEntries(
      Object.entries(kinds).flatMap(([kind, color]) => [[`c4${kind}${fill}`, hex(color)], [`c4${kind}${border}`, hex(outline)]]),
    );
    const external = chart[3];
    const c4Variables: Variables = {
      ...kindVariables({
        Person: chart[1], SoftwareSystem: chart[0], Container: chart[2], Component: chart[4],
        InfrastructureNode: external, External: external,
      }, 'Color', 'Border'),
      ...kindVariables({
        Person: chart[1], ExternalPerson: external, System: chart[0], ExternalSystem: external,
        Container: chart[2], ExternalContainer: external, Component: chart[4], ExternalComponent: external,
      }, 'BgColor', 'BorderColor'),
      c4ElementTextColor: chartInk,
      c4ElementAltTextColor: chartInk,
      c4RelationColor: hex(outline),
      c4BoundaryColor: hex(outline),
      c4TitleColor: hex(ink),
      c4EdgeLabelBackground: hex(page),
      c4EdgeLabelColor: hex(ink),
    };

    const variables: Variables = {
      darkMode: mode === 'dark',

      // The eight base variables, from which the rest of the theme derives.
      background: hex(page),
      primaryColor: hex(raised),
      secondaryColor: hex(surface),
      tertiaryColor: hex(surface),
      primaryTextColor: hex(ink),
      lineColor: hex(outline),
      fontFamily: font,
      fontSize: tokens.length('--font-size-body', 'font-size'),

      // Geometry: flat, hairline outlines, the control radius, no drop shadow.
      radius: tokens.length('--radius-control', 'border-top-left-radius'),
      strokeWidth: tokens.length('--size-hairline', 'width'),
      clusterStrokeWidth: tokens.length('--size-hairline', 'width'),
      dropShadow: 'none',
      nodeBorder: hex(outline),

      // A note is the accent's tint.
      noteBkgColor: hex(note),
      noteBorderColor: hex(noteEdge),
      noteTextColor: hex(ink),

      // The data colours: slices, sections, branches, series; each label in the ink that reads on its fill.
      cScale: cScale.map(hex),
      cScaleInv: cScale.map(hex),
      cScaleLabel: cScale.map(inkOn),
      git: scale(8).map(hex),
      gitBranchLabel: scale(8).map(inkOn),
      seriesColorArray: chart.map(hex),
      plotColorArray: chart.map(hex),

      // The people of a user journey, and the face it draws their mood with.
      ...numbered('actor', 0, chart.slice(0, 6).map(hex)),
      faceColor: hex(raised),

      // Sequence numbers sit on an ink-colored badge.
      sequenceNumberColor: hex(page),

      // Gantt: planned work is neutral, work in progress is the accent's tint with the accent's border, and the
      // critical path is the danger color; one ink reads on the first two, the third states its own.
      activeTaskBkgColor: hex(note),
      activeTaskBorderColor: hex(accent),
      critBkgColor: hex(danger),
      critBorderColor: hex(danger),
      todayLineColor: hex(danger),
      critTextColor: inkOn(danger),

      // C4: what an element is is told by its data color, an external one by the slate; one ink on all of them.
      ...c4Variables,

      // Architecture: edges and group borders are hairlines in the outline color. The icons are drawn by the
      // diagram itself in a fixed blue that no variable reaches.
      archEdgeColor: hex(outline),
      archEdgeArrowColor: hex(outline),
      archEdgeWidth: tokens.length('--size-hairline', 'width'),
      archGroupBorderColor: hex(outline),
      archGroupBorderWidth: tokens.length('--size-hairline', 'width'),

      // A pie: full-strength slices, parted by the page, and the one ink on all of them.
      ...numbered('pie', 1, cScale.map(hex)),
      pieOpacity: 1,
      pieStrokeColor: hex(page),
      pieOuterStrokeColor: hex(page),
      pieSectionTextColor: chartInk,
    };
    return {theme: 'base', fontFamily: font, themeVariables: variables};
  } finally {
    tokens.close();
  }
}
