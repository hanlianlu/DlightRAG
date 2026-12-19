// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** sRGB colors: reading one a browser has computed, laying a translucent one over another, WCAG 2 contrast. */

export interface Rgba {
  r: number;
  g: number;
  b: number;
  a: number;
}

const COMPUTED = /^rgba?\(\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)(?:\s*[,/]\s*([\d.]+)(%?))?\s*\)$/;

/** A color as a browser computes it (`rgb(…)` or `rgba(…)`, in either syntax); null for anything else. */
export function parseComputedColor(value: string): Rgba | null {
  const match = COMPUTED.exec(value.trim());
  if (!match) return null;
  const alpha = match[4] === undefined ? 1 : Number(match[4]) / (match[5] === '%' ? 100 : 1);
  return {r: Number(match[1]), g: Number(match[2]), b: Number(match[3]), a: alpha};
}

/** `color` laid over `backdrop` the way the browser paints it: the opaque color a reader sees. */
export function over(color: Rgba, backdrop: Rgba): Rgba {
  const mix = (top: number, bottom: number): number => top * color.a + bottom * (1 - color.a);
  return {r: mix(color.r, backdrop.r), g: mix(color.g, backdrop.g), b: mix(color.b, backdrop.b), a: 1};
}

export function hex({r, g, b}: Rgba): string {
  const channel = (value: number): string => Math.round(value).toString(16).padStart(2, '0');
  return `#${channel(r)}${channel(g)}${channel(b)}`;
}

/** WCAG 2 relative luminance. */
function luminance({r, g, b}: Rgba): number {
  const linear = (value: number): number => {
    const channel = value / 255;
    return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b);
}

/** WCAG 2 contrast ratio of two opaque colors. */
export function contrast(first: Rgba, second: Rgba): number {
  const [light, dark] = [luminance(first), luminance(second)].sort((a, b) => b - a);
  return (light + 0.05) / (dark + 0.05);
}

/** Reads any CSS color a person wrote (a name, a hex, `rgb()`, `hsl()`) as the browser resolves it, through one
 *  hidden probe element for as long as `use` runs. A value that is not a color, or that the browser keeps in
 *  a space other than sRGB, is null. */
export function withColorResolver<T>(use: (resolve: (value: string) => Rgba | null) => T): T {
  const probe = document.createElement('span');
  probe.hidden = true;
  document.documentElement.append(probe);
  try {
    return use((value) => {
      probe.style.color = '';
      probe.style.color = value;
      // An invalid value leaves the property empty, and the probe would otherwise read as the inherited color.
      return probe.style.color === '' ? null : parseComputedColor(getComputedStyle(probe).color);
    });
  } finally {
    probe.remove();
  }
}
