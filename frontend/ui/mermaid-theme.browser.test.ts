// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The look a diagram is drawn in is the design system's: each role Mermaid is told of is what an element painted
 *  with that token shows, in both color modes. */

import {expect} from '@esm-bundle/chai';
import {linkStyles} from '../testing/dom.ts';
import {mermaidLook as lookOf} from './mermaid-theme.ts';

type Variables = Record<string, string | number | string[]>;

/** The look of a mode, its theme variables as a record. */
function mermaidLook(mode: 'dark' | 'light'): {fontFamily: string; themeVariables: Variables} {
  const {fontFamily, themeVariables} = lookOf(mode);
  return {fontFamily: String(fontFamily), themeVariables: themeVariables as Variables};
}

const FOUNDATIONS = new URL('../design-system/foundations/index.css', import.meta.url).href;
const originalColorMode = document.documentElement.getAttribute('data-color-mode');
let unlinkStyles: (() => void) | null = null;

beforeEach(async () => { unlinkStyles = await linkStyles([FOUNDATIONS]); });
afterEach(() => {
  unlinkStyles?.();
  unlinkStyles = null;
  if (originalColorMode === null) document.documentElement.removeAttribute('data-color-mode');
  else document.documentElement.setAttribute('data-color-mode', originalColorMode);
});

type Channels = [number, number, number, number];

/** What an element styled `property: var(token)` computes to, as r, g, b and alpha. */
function painted(token: string): Channels {
  const probe = document.createElement('div');
  probe.style.color = `var(${token})`;
  document.body.append(probe);
  const numbers = getComputedStyle(probe).color.match(/[\d.]+/g)!.map(Number);
  probe.remove();
  return [numbers[0], numbers[1], numbers[2], numbers[3] ?? 1];
}

/** The token laid over the page, as a reader sees it. */
function seen(token: string, over = '--color-bg-base'): [number, number, number] {
  const [r, g, b, a] = painted(token);
  const [pr, pg, pb] = painted(over);
  return [r * a + pr * (1 - a), g * a + pg * (1 - a), b * a + pb * (1 - a)];
}

function channels(hex: unknown): [number, number, number] {
  expect(hex).to.match(/^#[0-9a-f]{6}$/);
  const value = String(hex);
  return [1, 3, 5].map((at) => Number.parseInt(value.slice(at, at + 2), 16)) as [number, number, number];
}

function expectToken(actual: unknown, token: string, over?: string): void {
  const expected = seen(token, over);
  channels(actual).forEach((channel, index) => {
    // A color is written out as 8-bit channels, so a layered one is within a step of the exact blend.
    expect(Math.abs(channel - expected[index]), `${token} (${String(actual)})`).to.be.at.most(1);
  });
}

function contrast(first: [number, number, number], second: [number, number, number]): number {
  const luminance = ([r, g, b]: [number, number, number]): number => {
    const linear = (value: number): number => {
      const channel = value / 255;
      return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
    };
    return 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b);
  };
  const [light, dark] = [luminance(first), luminance(second)].sort((a, b) => b - a);
  return (light + 0.05) / (dark + 0.05);
}

for (const mode of ['dark', 'light'] as const) {
  describe(`the ${mode} mode`, () => {
    beforeEach(() => { document.documentElement.dataset.colorMode = mode; });

    it('draws on the page, with the raised and the surface step for nodes and groups, in the text roles', () => {
      const {themeVariables: v} = mermaidLook(mode);

      expectToken(v.background, '--color-bg-base');
      expectToken(v.primaryColor, '--color-bg-elevated');
      expectToken(v.secondaryColor, '--color-bg-surface');
      expectToken(v.tertiaryColor, '--color-bg-surface');
      expectToken(v.primaryTextColor, '--color-text-primary');
      // Outlines and connectors are the role held to the 3:1 floor for non-text.
      expectToken(v.lineColor, '--color-text-subtle');
      expectToken(v.nodeBorder, '--color-text-subtle');
      expect(v.darkMode).to.equal(mode === 'dark');
    });

    it('takes a note from the accent tint and the accent border, laid over the page', () => {
      const {themeVariables: v} = mermaidLook(mode);

      expectToken(v.noteBkgColor, '--color-accent-surface');
      expectToken(v.noteBorderColor, '--color-accent-border');
      expectToken(v.noteTextColor, '--color-text-primary');
    });

    it('takes its data colors from the chart tokens, in order, and the twelve-slot scales around again', () => {
      const {themeVariables: v} = mermaidLook(mode);
      const cScale = v.cScale as string[];

      expect(cScale).to.have.length(12);
      for (let slot = 0; slot < 8; slot += 1) expectToken(cScale[slot], `--color-chart-${slot + 1}`);
      for (let slot = 8; slot < 11; slot += 1) expect(cScale[slot]).to.equal(cScale[slot - 8]);
      // The twelfth is a neutral: a timeline draws its axis in that slot's label ink.
      expectToken(cScale[11], '--color-bg-elevated');
      expect(v.pie1).to.equal(cScale[0]);
      expect(v.pie12).to.equal(cScale[11]);
      expect(v.git).to.have.length(8);
      expect((v.seriesColorArray as string[])).to.have.length(8);
    });

    it('writes the label of each data color in the ink that reads on it', () => {
      const {themeVariables: v} = mermaidLook(mode);
      const fills = v.cScale as string[];
      const labels = v.cScaleLabel as string[];

      expect(labels).to.have.length(12);
      labels.forEach((label, slot) => {
        expect(contrast(channels(label), channels(fills[slot])), `slot ${slot}`).to.be.at.least(4);
      });
      // The twelfth label is what the axis of a timeline is drawn in, on the page.
      expect(contrast(channels(labels[11]), channels(String(v.background)))).to.be.at.least(4.5);
    });

    it('takes the font, the size, the radius and the line from the type, geometry and size tokens', () => {
      const {fontFamily, themeVariables: v} = mermaidLook(mode);
      const probe = document.createElement('div');
      probe.style.cssText = 'font-size:var(--font-size-body);border-top-left-radius:var(--radius-control);width:var(--size-hairline)';
      document.body.append(probe);
      const style = getComputedStyle(probe);

      expect(fontFamily).to.equal(getComputedStyle(document.documentElement).getPropertyValue('--font-body').replace(/\s+/g, ' ').trim());
      expect(v.fontSize).to.equal(Number.parseFloat(style.fontSize));
      expect(v.radius).to.equal(Number.parseFloat(style.borderTopLeftRadius));
      expect(v.strokeWidth).to.equal(Number.parseFloat(style.width));
      expect(v.clusterStrokeWidth).to.equal(Number.parseFloat(style.width));
      expect(v.dropShadow).to.equal('none');
      probe.remove();
    });

    it('draws each kind of C4 element in its data color and the outside of the system in the slate', () => {
      const {themeVariables: v} = mermaidLook(mode);
      const kinds: Array<[variable: string, token: string]> = [
        ['c4PersonColor', '--color-chart-2'], ['c4SoftwareSystemColor', '--color-chart-1'],
        ['c4ContainerColor', '--color-chart-3'], ['c4ComponentColor', '--color-chart-5'],
        ['c4ExternalColor', '--color-chart-4'], ['c4InfrastructureNodeColor', '--color-chart-4'],
        ['c4PersonBgColor', '--color-chart-2'], ['c4SystemBgColor', '--color-chart-1'],
        ['c4ExternalSystemBgColor', '--color-chart-4'], ['c4ExternalPersonBgColor', '--color-chart-4'],
      ];

      for (const [variable, token] of kinds) expectToken(v[variable], token);
      for (const variable of ['c4PersonBorder', 'c4ContainerBorderColor', 'c4RelationColor', 'c4BoundaryColor']) {
        expectToken(v[variable], '--color-text-subtle');
      }
      expectToken(v.c4EdgeLabelBackground, '--color-bg-base');
      expectToken(v.c4TitleColor, '--color-text-primary');
      // The one ink on every element reads on each of the colors the elements are drawn in.
      for (const variable of ['c4PersonColor', 'c4SoftwareSystemColor', 'c4ContainerColor', 'c4ComponentColor', 'c4ExternalColor']) {
        expect(contrast(channels(v.c4ElementTextColor), channels(v[variable])), variable).to.be.at.least(4);
      }
      expect(v.c4ElementAltTextColor).to.equal(v.c4ElementTextColor);
    });

    it('draws the lines of an architecture diagram as hairlines in the outline color', () => {
      const {themeVariables: v} = mermaidLook(mode);
      const probe = document.createElement('div');
      probe.style.width = 'var(--size-hairline)';
      document.body.append(probe);
      const hairline = Number.parseFloat(getComputedStyle(probe).width);
      probe.remove();

      for (const variable of ['archEdgeColor', 'archEdgeArrowColor', 'archGroupBorderColor']) {
        expectToken(v[variable], '--color-text-subtle');
      }
      expect(v.archEdgeWidth).to.equal(hairline);
      expect(v.archGroupBorderWidth).to.equal(hairline);
    });

    it('hands Mermaid only opaque literal colors', () => {
      const {themeVariables: v} = mermaidLook(mode);
      const colors = [
        v.background, v.primaryColor, v.lineColor, v.nodeBorder, v.noteBkgColor, v.noteBorderColor,
        ...(v.cScale as string[]), ...(v.cScaleLabel as string[]), ...(v.git as string[]),
      ];

      for (const color of colors) expect(color).to.match(/^#[0-9a-f]{6}$/);
    });
  });
}

describe('the two modes', () => {
  it('differ in the surfaces and the ink, and in the data colors', () => {
    document.documentElement.dataset.colorMode = 'dark';
    const dark = mermaidLook('dark').themeVariables;
    document.documentElement.dataset.colorMode = 'light';
    const light = mermaidLook('light').themeVariables;

    expect(dark.background).to.not.equal(light.background);
    expect(dark.primaryTextColor).to.not.equal(light.primaryTextColor);
    expect((dark.cScale as string[])[0]).to.not.equal((light.cScale as string[])[0]);
  });
});

describe('a token the page does not declare', () => {
  it('fails the look, so that a renamed token cannot pass as the inherited color', () => {
    unlinkStyles?.();
    unlinkStyles = null;

    expect(() => mermaidLook('dark')).to.throw(/design token --\S+ is not declared/);
  });
});
