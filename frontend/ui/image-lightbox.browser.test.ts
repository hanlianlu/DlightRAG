// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {expect} from '@esm-bundle/chai';
import {setLanguagePreference} from '../i18n/locale.ts';
import {waitFor} from '../testing/dom.ts';
import type {DlImageLightbox} from './image-lightbox.ts';
import './image-lightbox.ts';

afterEach(() => { document.body.replaceChildren(); });

it('owns safe gallery navigation, Escape, ARIA, and focus restoration', async () => {
  const trigger = document.createElement('button');
  trigger.textContent = 'Open chart';
  const lightbox = document.createElement('dl-image-lightbox') as DlImageLightbox;
  const states: boolean[] = [];
  lightbox.addEventListener('dl-image-lightbox-state-change', (event) => {
    states.push(event.detail.open);
  });
  document.body.append(trigger, lightbox);
  trigger.focus();

  await lightbox.open('/first.png', trigger, ['/first.png', '/second.png']);

  expect(lightbox.getAttribute('role')).to.equal('dialog');
  expect(lightbox.getAttribute('aria-modal')).to.equal('true');
  expect(lightbox.getAttribute('aria-hidden')).to.equal('false');
  expect(document.activeElement === lightbox).to.equal(true);
  expect(states).to.deep.equal([true]);

  const backward = new KeyboardEvent('keydown', {
    key: 'Tab', shiftKey: true, bubbles: true, cancelable: true,
  });
  document.dispatchEvent(backward);
  expect(backward.defaultPrevented).to.equal(true);
  expect(document.activeElement === lightbox.querySelector<HTMLButtonElement>('[aria-label="Next"]'),).to.equal(true);

  document.dispatchEvent(new KeyboardEvent('keydown', {
    key: 'ArrowLeft', bubbles: true, cancelable: true,
  }));
  await lightbox.updateComplete;
  expect(lightbox.querySelector<HTMLImageElement>('img')?.src)
    .to.equal(new URL('/second.png', location.origin).href);

  document.dispatchEvent(new KeyboardEvent('keydown', {
    key: 'Escape', bubbles: true, cancelable: true,
  }));
  await new Promise((resolve) => requestAnimationFrame(resolve));
  expect(lightbox.getAttribute('aria-hidden')).to.equal('true');
  expect(lightbox.inert).to.equal(true);
  expect(states).to.deep.equal([true, false]);
  expect(document.activeElement === trigger).to.equal(true);
});

it('is named in the language the reader switches to while it stays mounted', async () => {
  const lightbox = document.createElement('dl-image-lightbox') as DlImageLightbox;
  document.body.append(lightbox);
  await lightbox.updateComplete;
  expect(lightbox.getAttribute('aria-label')).to.equal('Image viewer');

  try {
    await setLanguagePreference('zh');
    await waitFor(() => lightbox.getAttribute('aria-label') === '图片查看器');
  } finally {
    await setLanguagePreference('auto');
  }
});
