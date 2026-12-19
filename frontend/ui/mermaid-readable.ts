// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {contrast, hex, over, type Rgba, withColorResolver} from '../lib/color.ts';

// A diagram's author can choose colors of their own: `style` and `classDef` give a node a fill and a text color,
// `rect` colors the background behind a run of messages. Those colors are kept, but a model writes them for
// one page and the product has two, and a text color written for a light page is not one that reads on a dark
// one. Mermaid 13 already sets a node's text in black or white when an author's fill alone would hide the theme's
// ink, but "a `color` the author sets wins", and a `rect` in a sequence diagram is not a fill it looks at. So after
// Mermaid has drawn, every text that sits on a color the author chose is held to WCAG AA (4.5:1); one that falls
// short is set in whichever of the page's two inks reads better on that color, and nothing else is touched.

export interface Inks {
  /** The page's text color. */
  ink: string;
  /** The page's own color, the other end of the page's range. */
  page: string;
}

/** WCAG 2 level AA for text of a normal size. */
const AA = 4.5;

const SHAPES = 'rect, path, polygon, circle, ellipse';

/** The `fill` a text is drawn in: its own, or the nearest ancestor's. Null when none says, or it is not a color. */
function textFill(text: Element, resolve: (value: string) => Rgba | null): Rgba | null {
  for (let element: Element | null = text; element; element = element.parentElement) {
    const fill = element.getAttribute('fill');
    if (fill !== null) return resolve(fill);
  }
  return null;
}

function number(element: Element, name: string): number | null {
  const value = element.getAttribute(name);
  return value === null || value.trim() === '' ? null : Number(value);
}

/** Whether the point a text is anchored at lies in a `<rect>`, in the coordinates both are drawn in. */
function holds(rect: Element, text: Element): boolean {
  const [x, y] = [number(text, 'x'), number(text, 'y')];
  const [left, top, width, height] = [number(rect, 'x') ?? 0, number(rect, 'y') ?? 0, number(rect, 'width'), number(rect, 'height')];
  if (x === null || y === null || width === null || height === null) return false;
  return x >= left && x <= left + width && y >= top && y <= top + height;
}

/** Set `text` (and any run in it that names its own color) in `color`. */
function recolor(text: Element, color: Rgba): void {
  text.setAttribute('fill', hex(color));
  for (const run of text.querySelectorAll('[fill]')) run.setAttribute('fill', hex(color));
}

/** `svg` with each text that an author's colors leave unreadable set in the page's ink that reads. */
export function readableText(svg: string, inks: Inks): string {
  const doc = new DOMParser().parseFromString(svg, 'image/svg+xml');
  if (doc.querySelector('parsererror')) return svg;
  const root = doc.documentElement;
  let changed = false;

  withColorResolver((resolve) => {
    const [ink, page] = [resolve(inks.ink), resolve(inks.page)];
    if (!ink || !page) return;
    /** A fill as it is seen: laid over the page when it is translucent. Null when it is no plain color. */
    const seen = (value: string | null): Rgba | null => {
      const color = value === null || value === 'none' ? null : resolve(value);
      return color && (color.a === 1 ? color : over(color, page));
    };
    const best = (fill: Rgba): Rgba => (contrast(ink, fill) >= contrast(page, fill) ? ink : page);
    /** Sets `text` in a readable ink when it falls short on `fill`; returns whether it did. */
    const hold = (text: Element, fill: Rgba): boolean => {
      const color = textFill(text, resolve);
      if (color === null || contrast(color, fill) >= AA) return false;
      recolor(text, best(fill));
      return true;
    };

    // A node, a subgraph and an edge label each draw their own shape with their text inside the same group.
    for (const group of root.querySelectorAll('g.node, g.cluster, g.edgeLabel')) {
      const shapes = [...group.querySelectorAll(SHAPES)].filter((shape) => seen(shape.getAttribute('fill')) !== null);
      if (shapes.length === 0) continue;
      for (const text of group.querySelectorAll('text')) {
        const under = shapes.filter((shape) => shape.localName === 'rect' && holds(shape, text)).at(-1) ?? shapes[0];
        const fill = seen(under.getAttribute('fill'));
        if (fill && hold(text, fill)) changed = true;
      }
    }

    // The background an author lays behind messages in a sequence diagram (`rect rgb(…)`): the messages on it
    // are the text, and their line and head are drawn in the same ink.
    const backgrounds = [...root.querySelectorAll('g.rects > rect')];
    for (const message of root.querySelectorAll('g.message')) {
      const text = message.querySelector('text');
      const under = text && backgrounds.filter((background) => holds(background, text)).at(-1);
      const fill = under ? seen(under.getAttribute('fill')) : null;
      if (!text || !fill || !hold(text, fill)) continue;
      changed = true;
      const ink = best(fill);
      for (const line of message.querySelectorAll('line')) line.setAttribute('stroke', hex(ink));
      for (const head of message.querySelectorAll('polygon, path')) {
        if (head.hasAttribute('fill') && head.getAttribute('fill') !== 'none') head.setAttribute('fill', hex(ink));
        if (head.hasAttribute('stroke') && head.getAttribute('stroke') !== 'none') head.setAttribute('stroke', hex(ink));
      }
    }
  });

  return changed ? new XMLSerializer().serializeToString(root) : svg;
}
