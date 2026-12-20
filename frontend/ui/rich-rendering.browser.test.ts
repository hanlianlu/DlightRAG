// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {expect} from '@esm-bundle/chai';
import {mountRichHtml} from './rich-rendering.ts';

function mounted(html: string): HTMLElement {
  const host = document.createElement('div');
  document.body.appendChild(host);
  mountRichHtml(host, html);
  return host;
}

afterEach(() => { document.body.replaceChildren(); });

it('keeps dollar amounts as the words they are, and marks real formulas for MathJax', () => {
  const host = mounted(
    '<p>The base case ($16.99 per share, 55%) puts it above spot; the downside is $14.86.</p>' +
    '<p>Costs $5 and $10 in total.</p><p>Both $x^2$ and $\\alpha$ are formulas.</p>',
  );
  const [amounts, prices, formulas] = [...host.querySelectorAll('p')].map((paragraph) => paragraph.textContent);
  expect(amounts).to.equal('The base case ($16.99 per share, 55%) puts it above spot; the downside is $14.86.');
  expect(prices).to.equal('Costs $5 and $10 in total.');
  expect(formulas).to.equal('Both \\(x^2\\) and \\(\\alpha\\) are formulas.');
});

it('leaves a dollar sign in code as written, and shows an escaped one as a dollar sign', () => {
  const host = mounted(
    '<p>Use <code>$x$</code> in a shell, or pay \\$5.</p>' +
    '<pre><code>echo $HOME and $PATH$\n</code></pre>',
  );
  expect(host.querySelector('p code')!.textContent).to.equal('$x$');
  expect(host.querySelector('pre code')!.textContent).to.equal('echo $HOME and $PATH$\n');
  expect(host.querySelector('p')!.textContent).to.equal('Use $x$ in a shell, or pay $5.');
});
