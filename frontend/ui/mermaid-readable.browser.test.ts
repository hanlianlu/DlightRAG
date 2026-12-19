// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** What an author colored in a diagram stays, and the text on it reads: a text that falls short of AA on the
 *  color it sits on is set in the page's own ink, and nothing else is touched. */

import {expect} from '@esm-bundle/chai';
import {contrast, withColorResolver} from '../lib/color.ts';
import {type Inks, readableText} from './mermaid-readable.ts';

const DARK: Inks = {ink: '#e5e3e1', page: '#0c0a09'};
const LIGHT: Inks = {ink: '#1c1917', page: '#fafaf9'};

const NS = 'xmlns="http://www.w3.org/2000/svg"';

function svg(body: string, group = ''): string {
  return `<svg ${NS} viewBox="0 0 400 200">${body}${group}</svg>`;
}

/** A flowchart node as Mermaid 13 writes it: a group with its shape, then its text; the text may name its own fill. */
function node(fill: string, text: string, textFill?: string, kind = 'node default'): string {
  const own = textFill === undefined ? '' : ` fill="${textFill}"`;
  return `<g class="${kind}" data-id="A" transform="translate(84,28)">`
    + `<rect x="-90" y="-24" width="180" height="48" fill="${fill}" stroke="#78716c"/>`
    + `<text${own} x="0" y="6" text-anchor="middle">${text}</text></g>`;
}

/** The nodes live in a group that states the theme's text color for all of them. */
function nodes(...each: string[]): string {
  return svg(`<g class="nodes" fill="#e5e3e1">${each.join('')}</g>`);
}

function parsed(output: string): Document {
  return new DOMParser().parseFromString(output, 'image/svg+xml');
}

/** The contrast of a text's fill against the fill of the shape under it, as read from the output. */
function readsOn(doc: Document, textSelector: string, shapeSelector: string): number {
  const text = doc.querySelector(textSelector)!;
  const shape = doc.querySelector(shapeSelector)!;
  let fill = text.getAttribute('fill');
  for (let element = text.parentElement; fill === null && element; element = element.parentElement) fill = element.getAttribute('fill');
  return withColorResolver((resolve) => contrast(resolve(fill!)!, resolve(shape.getAttribute('fill')!)!));
}

describe('a node the author colored', () => {
  it('keeps a fill and leaves a text that already reads, whoever chose it', () => {
    // Mermaid has set this text black on the author's pink itself.
    const input = nodes(node('#ff99ff', 'ok', '#000000'));

    expect(readableText(input, DARK)).to.equal(input);
    expect(readableText(input, LIGHT)).to.equal(input);
  });

  it('sets text the author made unreadable on its own fill in the page ink that reads, and keeps the fill', () => {
    const output = readableText(nodes(node('#000000', 'dark on dark', '#000000')), DARK);
    const doc = parsed(output);

    expect(doc.querySelector('rect')!.getAttribute('fill')).to.equal('#000000');
    expect(doc.querySelector('text')!.getAttribute('fill')).to.equal(DARK.ink);
    expect(readsOn(doc, 'text', 'rect')).to.be.at.least(4.5);
  });

  it('sets white on white in the dark ink of the page, in either mode', () => {
    for (const inks of [DARK, LIGHT]) {
      const doc = parsed(readableText(nodes(node('#ffffff', 'white on white', '#ffffff')), inks));

      expect(doc.querySelector('rect')!.getAttribute('fill')).to.equal('#ffffff');
      expect(readsOn(doc, 'text', 'rect')).to.be.at.least(4.5);
    }
  });

  it('sets text that takes the theme\'s color from the group when an author\'s fill hides it', () => {
    // `classDef c fill:#ffffff` on the dark page: the text has no fill of its own, and inherits the light ink.
    const doc = parsed(readableText(nodes(node('#ffffff', 'inherits')), DARK));

    expect(doc.querySelector('text')!.hasAttribute('fill')).to.equal(true);
    expect(readsOn(doc, 'text', 'rect')).to.be.at.least(4.5);
  });

  it('holds a subgraph title and an edge label to the same rule', () => {
    const cluster = node('#ffff00', 'Title', '#ffffff', 'cluster');
    const label = node('#ffffff', 'yes', '#ffffff', 'edgeLabel');
    const doc = parsed(readableText(svg(cluster + label), LIGHT));

    for (const group of ['g.cluster', 'g.edgeLabel']) {
      expect(readsOn(doc, `${group} text`, `${group} rect`), group).to.be.at.least(4.5);
    }
  });

  it('judges each text of a node on the box it sits in', () => {
    // A class box: a header on one fill and a member on another.
    const box = '<g class="node default"><rect x="0" y="0" width="100" height="30" fill="#000000"/>'
      + '<rect x="0" y="30" width="100" height="30" fill="#ffffff"/>'
      + '<text fill="#ffffff" x="50" y="15">Header</text><text fill="#000000" x="50" y="45">member</text></g>';
    const output = readableText(svg(box), LIGHT);

    // Both read already: white on black, black on white. Nothing is rewritten.
    expect(output).to.equal(svg(box));
  });

  it('keeps a shape or a text it cannot judge: a gradient, no fill, a color it cannot read', () => {
    for (const fill of ['url(#g)', 'none', 'currentColor']) {
      const input = nodes(node(fill, 'x', '#ffffff'));

      expect(readableText(input, LIGHT), fill).to.equal(input);
    }
  });

  it('lays a translucent fill over the page before it judges the text', () => {
    // 10% blue over the dark page is nearly the page, and the light ink reads: nothing to do.
    const input = nodes(node('rgba(0, 0, 255, .1)', 'ok', '#e5e3e1'));

    expect(readableText(input, DARK)).to.equal(input);
  });

  it('reads a fill written as a name, hsl() or three digits', () => {
    for (const fill of ['white', 'hsl(0, 0%, 100%)', '#fff']) {
      const doc = parsed(readableText(nodes(node(fill, 'x', '#ffffff')), LIGHT));

      expect(readsOn(doc, 'text', 'rect'), fill).to.be.at.least(4.5);
    }
  });
});

describe('a background an author lays behind messages in a sequence diagram', () => {
  const message = (text: string, y: number, ink: string): string => `<g class="message">`
    + `<text class="messageText" fill="${ink}" x="173" y="${y}" text-anchor="middle">${text}</text>`
    + `<line class="messageLine0" fill="none" stroke="${ink}" stroke-width="1.5" x1="76" y1="${y + 10}" x2="271" y2="${y + 10}"/>`
    + `<polygon class="arrowhead" points="263,${y + 5} 273,${y + 10} 263,${y + 15}" fill="${ink}" stroke="${ink}"/></g>`;
  const diagram = (rect: string): string => svg(
    `<g class="rects">${rect}</g><g class="messages">${message('inside', 100, '#e5e3e1')}${message('outside', 300, '#e5e3e1')}</g>`,
  );
  const background = (fill: string): string => `<rect class="rect" x="64" y="75" width="222" height="100" fill="${fill}"/>`;

  it('sets the messages on a light background in the dark ink, line and head with their text', () => {
    const doc = parsed(readableText(diagram(background('rgb(255, 255, 200)')), DARK));
    const [inside, outside] = [...doc.querySelectorAll('g.message')];

    expect(inside.querySelector('text')!.getAttribute('fill')).to.equal(DARK.page);
    expect(inside.querySelector('line')!.getAttribute('stroke')).to.equal(DARK.page);
    expect(inside.querySelector('polygon')!.getAttribute('fill')).to.equal(DARK.page);
    expect(inside.querySelector('polygon')!.getAttribute('stroke')).to.equal(DARK.page);
    // A message off the background is the theme's, as drawn.
    expect(outside.querySelector('text')!.getAttribute('fill')).to.equal('#e5e3e1');
    expect(doc.querySelector('rect.rect')!.getAttribute('fill')).to.equal('rgb(255, 255, 200)');
  });

  it('leaves messages alone on a background they read on', () => {
    const input = diagram(background('rgba(0, 0, 255, .1)'));

    expect(readableText(input, DARK)).to.equal(input);
  });
});

describe('what cannot be read', () => {
  it('returns the input when it is not SVG', () => {
    expect(readableText('<svg', DARK)).to.equal('<svg');
  });

  it('returns the input when the page inks are not colors', () => {
    const input = nodes(node('#ffffff', 'x', '#ffffff'));

    expect(readableText(input, {ink: 'nonsense', page: 'nonsense'})).to.equal(input);
  });
});
