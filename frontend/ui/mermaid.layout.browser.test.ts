// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** How a diagram sits in an answer's column, as the shipped stylesheets lay it out (the product-styles page of
 *  the runner): a diagram narrower than the column is shown at the size it was drawn, a wider one is fitted to the
 *  column in proportion, and none runs past it. */

import {expect} from '@esm-bundle/chai';
import {setViewport} from '@web/test-runner-commands';
import chatStyles from '../styles/chat.module.css';
import {waitFor} from '../testing/dom.ts';
import {DiagramRenderer, type MermaidApi} from './mermaid.ts';

const originalViewport = {width: window.innerWidth, height: window.innerHeight};

/** A Mermaid that draws a diagram of the size it is asked for, in the shape Mermaid writes it: a `viewBox` and
 *  `width="100%"`, which says nothing of its own size to an <img>. */
function drawing(width: number, height: number): MermaidApi {
  return {
    async render() {
      return {
        svg: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="100%"`
          + ` style="max-width:${width}px"><rect width="${width}" height="${height}" fill="#78716c"/></svg>`,
        diagramType: 'flowchart-v2',
        width,
        height,
      };
    },
  };
}

/** The image of a diagram of this size, drawn in a column this wide. */
async function shown(diagram: {width: number; height: number}, column: number) {
  const host = document.createElement('div');
  host.className = chatStyles.markdownContent;
  host.style.width = `${column}px`;
  const pre = document.createElement('pre');
  pre.className = 'mermaid-source';
  pre.textContent = 'graph TD;\nA-->B;';
  host.append(pre);
  document.body.append(host);

  new DiagramRenderer(async () => drawing(diagram.width, diagram.height)).render(host);
  await waitFor(() => host.querySelector('figure.mermaid-figure img') !== null);
  const img = host.querySelector('img')!;
  await waitFor(() => img.complete);
  const figure = host.querySelector('figure')!;
  return {img: img.getBoundingClientRect(), figure, host};
}

afterEach(async () => {
  document.body.replaceChildren();
  await setViewport(originalViewport);
});

for (const column of [700, 380]) {
  describe(`in a column ${column}px wide`, () => {
    it('shows a diagram narrower than the column as it was drawn, not stretched to the column', async () => {
      const {img} = await shown({width: 240, height: 120}, column);

      expect(img.width).to.equal(240);
      expect(img.height).to.equal(120);
    });

    it('shows a diagram as wide as the column as it was drawn', async () => {
      const {img} = await shown({width: column, height: 200}, column);

      expect(img.width).to.equal(column);
      expect(img.height).to.equal(200);
    });

    it('fits a diagram wider than the column to it, in proportion, and runs past nothing', async () => {
      const {img, figure, host} = await shown({width: 1400, height: 700}, column);

      expect(img.width).to.equal(column);
      expect(img.height).to.be.closeTo(column / 2, 0.5);
      expect(figure.scrollWidth).to.be.at.most(figure.clientWidth);
      expect(host.scrollWidth).to.be.at.most(host.clientWidth);
    });
  });
}

it('keeps a tall narrow diagram at its own size in a column that is wider', async () => {
  // A state diagram is often 200 wide and 500 tall: stretched to a 700px column it was 1750px tall.
  const {img} = await shown({width: 200, height: 500}, 700);

  expect(img.width).to.equal(200);
  expect(img.height).to.equal(500);
});
