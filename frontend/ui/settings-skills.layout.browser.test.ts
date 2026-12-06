// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** The Skills page as the shipped stylesheets lay it out (the product-styles page of the runner). */

import {expect} from '@esm-bundle/chai';
import {waitFor} from '../testing/dom.ts';
import {mountSettings, openSettings, ownerSkills, wire, wireSkill} from '../testing/settings.ts';

const originalFetch = window.fetch;

afterEach(() => {
  window.fetch = originalFetch;
  document.body.replaceChildren();
});

/** Whether an element is turned a quarter, as its computed transform says. */
const quarterTurned = (element: Element): boolean => {
  const {b, c} = new DOMMatrix(getComputedStyle(element).transform);
  return Math.abs(b - 1) < 1e-6 && Math.abs(c + 1) < 1e-6;
};

it('sets a Skill\'s View button as its words with the chevron after them on one line, as the design system lays a button with an icon out, and turns the chevron when the Skill opens', async () => {
  window.fetch = wire({'GET /web/api/skills/mine': () => ownerSkills([wireSkill('csv-report')])}).fetch;
  const {settings} = mountSettings();
  await openSettings(settings, 'skills');
  await waitFor(() => settings.querySelector('[data-skill]') !== null);
  const view = settings.querySelector<HTMLButtonElement>('[data-view="csv-report"]')!;
  const chevron = view.querySelector<SVGElement>(':scope > .dl-icon')!;
  const face = getComputedStyle(view);
  const words = document.createRange();
  words.selectNodeContents([...view.childNodes].find((node) => node.nodeType === Node.TEXT_NODE && node.textContent!.trim() === 'View')!);
  const [box, text, mark] = [view.getBoundingClientRect(), words.getBoundingClientRect(), chevron.getBoundingClientRect()];
  const edge = parseFloat(face.borderLeftWidth) + parseFloat(face.paddingLeft);

  // The button is a flex item of the actions row, so its inline-flex face reads as flex; the page states none of it.
  expect([face.display, face.alignItems]).to.deep.equal(['flex', 'center']);
  // The words start at the face's inner edge, the mark follows after the design system's gap, and the button ends after the mark.
  expect(text.left - box.left).to.be.closeTo(edge, 0.5);
  expect(parseFloat(face.columnGap)).to.be.greaterThan(0);
  expect(mark.left - text.right).to.be.closeTo(parseFloat(face.columnGap), 0.5);
  expect(box.right - mark.right).to.be.closeTo(edge, 0.5);
  expect(Math.abs((text.top + text.bottom) / 2 - (mark.top + mark.bottom) / 2)).to.be.lessThan(2);
  expect([box.width, box.height, mark.width]).to.deep.equal([text.width + mark.width + 2 * edge + parseFloat(face.columnGap), 44, 16]);

  expect(quarterTurned(chevron)).to.equal(false);
  view.click();
  await waitFor(() => quarterTurned(chevron));
});
