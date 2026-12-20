// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import {expect} from '@esm-bundle/chai';
import {emulateMedia, resetMouse, sendKeys, sendMouse, setViewport} from '@web/test-runner-commands';
import {html, render} from 'lit';
import {linkStyles} from '../../testing/dom.ts';
import {
  DlIconButton,
  DlMenu,
  DlPicker,
  DlSplitLayout,
  defineDesignSystemElements,
  icon,
  type IconName,
  type MenuDismissDetail,
  type PickerChangeDetail,
  menuButtonFocus,
  rovingFocusKeydown,
} from '../index.ts';

defineDesignSystemElements();

// The primitives are judged on their own stylesheet, without the product's.
before(async () => { await linkStyles([new URL('../index.css', import.meta.url).href]); });

afterEach(() => {
  document.body.replaceChildren();
});

it('renders semantic icons as decorative fixed-size SVG', () => {
  const sizes = {xs: '12px', sm: '16px', md: '20px', lg: '24px'} as const;
  // The weight is 1.5 of the glyph's own 24 units; the 12px step keeps Lucide's 2-unit floor so its ink
  // stays a CSS pixel there.
  const weights = {xs: '2px', sm: '1.5px', md: '1.5px', lg: '1.5px'} as const;
  for (const [size, expected] of Object.entries(sizes)) {
    const host = document.createElement('div');
    document.body.append(host);
    render(icon('add', {size: size as keyof typeof sizes}), host);
    const svg = host.querySelector('svg')!;
    expect(svg.getAttribute('aria-hidden')).to.equal('true');
    expect(svg.getAttribute('focusable')).to.equal('false');
    expect(svg.getAttribute('stroke-width')).to.equal('1.5');
    expect(svg.classList.contains('dl-icon--stroke')).to.equal(true);
    expect(getComputedStyle(svg).width).to.equal(expected);
    // The weight is stated in the glyph's own 24-unit viewBox, so the engine scales it with the drawing:
    // nothing pins the line to CSS pixels as the icon shrinks, and no shape opts out of that scale.
    expect(getComputedStyle(svg).strokeWidth).to.equal(weights[size as keyof typeof weights]);
    expect(getComputedStyle(svg.querySelector('path')!).vectorEffect).to.equal('none');
    expect(svg.querySelectorAll('path').length).to.equal(2);
  }
  const fillHost = document.createElement('div');
  document.body.append(fillHost);
  render(icon('stop'), fillHost);
  expect(fillHost.querySelector('svg')?.classList.contains('dl-icon--fill')).to.equal(true);
});

it('carries the paint a shape states for itself, beside the whole-glyph paint', () => {
  // lucide draws key-round's dot as a filled circle inside an unfilled glyph, and an authored solid rules
  // its hole even-odd so the hole does not depend on how its subpaths are wound.
  const host = document.createElement('div');
  document.body.append(host);
  render(icon('agent-accounts'), host);
  expect(host.querySelector('circle')?.getAttribute('fill')).to.equal('currentColor');
  expect(host.querySelector('path')?.getAttribute('fill')).to.equal(null);

  const solid = document.createElement('div');
  document.body.append(solid);
  render(icon('thumbs-up-filled'), solid);
  expect(solid.querySelector('path')?.getAttribute('fill-rule')).to.equal('evenodd');
});

/** What one icon paints, read back from a 96 px raster of the glyph as the renderer drew it. */
async function painted(name: IconName): Promise<{
  box: {left: number; top: number; right: number; bottom: number};
  alphaAt: (x: number, y: number) => number;
}> {
  const host = document.createElement('div');
  document.body.append(host);
  render(icon(name, {size: 'lg'}), host);
  const svg = host.querySelector('svg')!;
  // A serialized SVG is rastered as a standalone image, not as a styled element: Chromium takes its size
  // from the inline style, but Firefox and WebKit take the intrinsic size from the width and height
  // attributes alone and draw the viewBox into a default 300 x 150 box without them.
  svg.setAttribute('width', '96');
  svg.setAttribute('height', '96');
  svg.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  // A serialized glyph carries no stylesheet, but its weight is stated in its own viewBox, so it rasters
  // at the proportion the product draws: the 96px board is four times the 24px glyph, and the stroke is
  // four times the 1.5px of ink a 24px mark carries.
  const image = new Image();
  image.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(new XMLSerializer().serializeToString(svg))}`;
  await image.decode();
  const canvas = document.createElement('canvas');
  canvas.width = 96;
  canvas.height = 96;
  const context = canvas.getContext('2d')!;
  context.drawImage(image, 0, 0);
  const {data} = context.getImageData(0, 0, 96, 96);
  const alphaAt = (x: number, y: number): number => data[(Math.round(y) * 96 + Math.round(x)) * 4 + 3]!;
  let left = 96;
  let top = 96;
  let right = -1;
  let bottom = -1;
  for (let y = 0; y < 96; y += 1) {
    for (let x = 0; x < 96; x += 1) {
      if (alphaAt(x, y) < 24) continue;
      left = Math.min(left, x);
      top = Math.min(top, y);
      right = Math.max(right, x);
      bottom = Math.max(bottom, y);
    }
  }
  return {box: {left, top, right, bottom}, alphaAt};
}

it('draws the weight with the drawing, so the stroke scales with the icon', async () => {
  const {alphaAt} = await painted('add');
  // The 96px raster is four times the 24px glyph, so the 1.5-unit weight inks six device pixels across the
  // plus's upright; a weight pinned to CSS pixels would ink two there whatever the drawing did.
  let ink = 0;
  for (let x = 0; x < 96; x += 1) ink += alphaAt(x, 24) / 255;
  expect(ink).to.be.above(5.5);
  expect(ink).to.be.below(6.5);
});

it('draws a solid thumb as its outline with a hole, never as ink added outside it', async () => {
  const viewBox = 96 / 24;
  // Where the cuff sits in each glyph: the point at its centre, one point inside each wall around it, and
  // points well inside the hand, where a filled silhouette is inked and an outline is not.
  const cuffs = {
    'thumbs-up': {
      centre: [4.85, 16],
      walls: [[4.85, 10.65], [4.85, 21.35], [2.65, 16], [6.9, 16]],
      interior: [[12, 13], [14, 15]],
    },
    'thumbs-down': {
      centre: [19.15, 8],
      walls: [[19.15, 2.65], [19.15, 13.35], [17.1, 8], [21.35, 8]],
      interior: [[12, 11], [10, 9]],
    },
  } as const;

  for (const [outlineName, {centre, walls, interior}] of Object.entries(cuffs)) {
    const solid = await painted(`${outlineName}-filled` as IconName);
    const outline = await painted(outlineName as IconName);
    // The cuff is a hole: empty where it is, inked on every side of it.
    expect(solid.alphaAt(centre[0] * viewBox, centre[1] * viewBox), `${outlineName}: the cuff is empty`)
      .to.be.below(24);
    for (const [x, y] of walls) {
      expect(solid.alphaAt(x * viewBox, y * viewBox), `${outlineName}: the cuff is inked at ${x},${y}`)
        .to.be.above(150);
    }
    // The hand is filled in the solid and empty in the outline: the solid is the full silhouette, not an
    // outline of it. A proportional weight inks much of what the fill covers, so counting ink cannot tell
    // the two apart; a point well inside the hand can.
    for (const [x, y] of interior) {
      expect(solid.alphaAt(x * viewBox, y * viewBox), `${outlineName}: the hand is filled at ${x},${y}`)
        .to.be.above(150);
      expect(outline.alphaAt(x * viewBox, y * viewBox), `${outlineName}: the outline leaves ${x},${y} empty`)
        .to.be.below(24);
    }
    // A hole subtracts ink; it does not add any, so the solid keeps the outline's silhouette. The solid is
    // the stroke's own geometry filled, so its ink box may only reach the outline's ink box, which the
    // outline already inflates by half a stroke; the one pixel is antialiasing, not that overhang.
    const overhang = 1;
    expect(solid.box.left, `${outlineName}: nothing is drawn beyond the outline`).to.be.at.least(outline.box.left - overhang);
    expect(solid.box.top, `${outlineName}: nothing is drawn beyond the outline`).to.be.at.least(outline.box.top - overhang);
    expect(solid.box.right, `${outlineName}: nothing is drawn beyond the outline`).to.be.at.most(outline.box.right + overhang);
    expect(solid.box.bottom, `${outlineName}: nothing is drawn beyond the outline`).to.be.at.most(outline.box.bottom + overhang);
  }
});

it('registers design-system elements idempotently', () => {
  expect(() => defineDesignSystemElements()).not.to.throw();
  expect(customElements.get('dl-split-layout')).to.equal(DlSplitLayout);
  expect(customElements.get('dl-icon-button')).to.equal(DlIconButton);
  expect(customElements.get('dl-menu')).to.equal(DlMenu);
  expect(customElements.get('dl-picker')).to.equal(DlPicker);
});

it('renders a decorative icon inside an accessible host button', () => {
  const button = document.createElement('dl-icon-button') as DlIconButton;
  button.name = 'close';
  button.size = 'sm';
  button.setAttribute('aria-label', 'Close panel');
  document.body.append(button);
  const inner = button.shadowRoot!.querySelector('button')!;
  expect(inner.getAttribute('aria-label')).to.equal('Close panel');
  expect(inner.querySelector('svg')?.getAttribute('aria-hidden')).to.equal('true');
  const glyph = button.shadowRoot!.querySelector('svg')!;
  expect(glyph.classList.contains('dl-icon--sm')).to.equal(true);
  // The element's own tree states the same viewBox-unit weight the stylesheet does, so a mark in the
  // shadow tree and a mark in the page draw one weight.
  expect(getComputedStyle(glyph).strokeWidth).to.equal('1.5px');
  expect(getComputedStyle(glyph.querySelector('path')!).vectorEffect).to.equal('none');
  // The 12px step keeps the 2-unit floor inside the shadow tree too.
  const tiny = document.createElement('dl-icon-button') as DlIconButton;
  tiny.name = 'close';
  tiny.size = 'xs';
  document.body.append(tiny);
  expect(getComputedStyle(tiny.shadowRoot!.querySelector('svg')!).strokeWidth).to.equal('2px');
  expect(glyph.getBoundingClientRect().width).to.be.at.least(12);
  expect(glyph.getBoundingClientRect().height).to.be.at.least(12);
  expect(inner.getBoundingClientRect().width).to.be.at.least(44);
  expect(inner.getBoundingClientRect().height).to.be.at.least(44);
});

it('moves focus among slotted menuitems and dismisses on Escape', () => {
  const menu = document.createElement('dl-menu') as DlMenu;
  menu.innerHTML = '<button type="button" role="menuitem">Rename</button>' +
    '<button type="button" role="menuitem">Delete</button>';
  document.body.append(menu);
  const items = [...menu.querySelectorAll<HTMLButtonElement>('[role="menuitem"]')];
  items[0].focus();
  const dismissed: string[] = [];
  menu.addEventListener('dl-menu-dismiss', () => { dismissed.push('yes'); });
  menu.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowDown', bubbles: true}));
  expect(document.activeElement === items[1]).to.equal(true);
  menu.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}));
  expect(dismissed).to.deep.equal(['yes']);
});

/** A menu with its controlling button and a control elsewhere, recording each dismissal. */
function dismissibleMenu() {
  const button = document.createElement('button');
  button.setAttribute('aria-controls', 'actions');
  button.textContent = 'Actions';
  const menu = document.createElement('dl-menu') as DlMenu;
  menu.id = 'actions';
  menu.innerHTML = '<button type="button" role="menuitem" tabindex="-1">Rename</button>'
    + '<button type="button" role="menuitem" tabindex="-1">Delete</button>';
  const elsewhere = document.createElement('button');
  elsewhere.textContent = 'Elsewhere';
  document.body.append(button, menu, elsewhere);
  const dismissals: boolean[] = [];
  menu.addEventListener('dl-menu-dismiss', (event: CustomEvent<MenuDismissDetail>) => {
    dismissals.push(event.detail.restoreFocus);
  });
  const [rename, remove] = [...menu.querySelectorAll<HTMLButtonElement>('[role="menuitem"]')];
  return {button, menu, elsewhere, rename: rename!, remove: remove!, dismissals};
}

it('closes on Tab and on focus leaving without asking for focus back; only Escape asks', () => {
  const {button, menu, elsewhere, rename, remove, dismissals} = dismissibleMenu();
  rename.focus();
  const tab = new KeyboardEvent('keydown', {key: 'Tab', bubbles: true, cancelable: true});
  rename.dispatchEvent(tab);
  expect(dismissals).to.deep.equal([false]);
  expect(tab.defaultPrevented, 'the browser still moves focus on').to.equal(false);

  remove.focus();
  menu.focus();
  expect(document.activeElement === menu, 'a press on the menu chrome keeps focus in the menu')
    .to.equal(true);
  rename.focus();
  expect(dismissals, 'focus moving within the menu, its chrome included, keeps it open')
    .to.deep.equal([false]);

  button.focus();
  expect(dismissals, 'its own button closes it on click instead').to.deep.equal([false]);

  rename.focus();
  elsewhere.focus();
  expect(dismissals).to.deep.equal([false, false]);

  menu.hidden = true;
  rename.focus();
  elsewhere.focus();
  expect(dismissals, 'a closed menu asks nothing').to.deep.equal([false, false]);

  menu.hidden = false;
  rename.focus();
  rename.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}));
  expect(dismissals).to.deep.equal([false, false, true]);
});

// Script focus rings only until the page has seen a pointer press, so this test stays ahead of the ones that press.
it('rings a dialog checkbox row on keyboard focus', () => {
  const host = document.createElement('div');
  host.innerHTML = '<label class="dl-dialog-checkbox"><input type="checkbox"> Remember this</label>';
  const probe = document.createElement('div');
  probe.style.color = 'var(--color-control-ring)';
  document.body.append(host, probe);
  const input = host.querySelector('input')!;
  input.focus();

  expect(input.matches(':focus-visible')).to.equal(true);
  const ring = getComputedStyle(host.querySelector('label')!);
  expect(ring.outlineStyle).to.equal('solid');
  expect(ring.outlineWidth).to.equal('2px');
  expect(ring.outlineColor).to.equal(getComputedStyle(probe).color);
});

it('closes on a real click on its own button, whether or not the engine focuses the button', async () => {
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = 'Actions';
  button.setAttribute('aria-controls', 'owned');
  const menu = document.createElement('dl-menu') as DlMenu;
  menu.id = 'owned';
  menu.innerHTML = '<button type="button" role="menuitem" tabindex="-1">Rename</button>';
  document.body.append(button, menu);
  // A minimal owner: its button toggles the menu and a dismissal closes it,
  // with the surface's own [hidden] rule.
  let open = false;
  let opened = 0;
  const show = (next: boolean): void => {
    open = next;
    menu.hidden = !next;
    menu.style.display = next ? '' : 'none';
    if (!next) return;
    opened += 1;
    menu.focusItem('first');
  };
  show(false);
  button.addEventListener('click', () => { show(!open); });
  menu.addEventListener('dl-menu-dismiss', () => { show(false); });
  const box = button.getBoundingClientRect();
  const center: [number, number] = [
    Math.round(box.left + box.width / 2),
    Math.round(box.top + box.height / 2),
  ];

  try {
    await sendMouse({type: 'click', position: center});
    expect(open, 'a press on the button opens the menu').to.equal(true);
    expect(document.activeElement === menu.querySelector('[role="menuitem"]')).to.equal(true);
    // WebKit leaves a pressed button unfocused: the item's focus lands on no element.
    await sendMouse({type: 'click', position: center});
    expect(open, 'a second press on its button closes the menu').to.equal(false);
    expect(opened, 'and does not reopen it').to.equal(1);
  } finally {
    await resetMouse();
  }
});

it('keeps an aria-disabled item in reach but never activates it', () => {
  const {rename, remove} = dismissibleMenu();
  const activated: string[] = [];
  rename.addEventListener('click', () => { activated.push('rename'); });
  remove.addEventListener('click', () => { activated.push('delete'); });
  remove.setAttribute('aria-disabled', 'true');

  rename.focus();
  rename.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowDown', bubbles: true}));
  expect(document.activeElement === remove, 'the disabled item takes focus').to.equal(true);
  remove.click();
  rename.click();
  expect(activated).to.deep.equal(['rename']);

  remove.removeAttribute('aria-disabled');
  remove.click();
  expect(activated).to.deep.equal(['rename', 'delete']);
});

it('keeps one menu contract across item roles, disabled items, and typeahead', () => {
  const menu = document.createElement('dl-menu') as DlMenu;
  menu.innerHTML = '<button type="button" role="menuitemradio" aria-checked="true">Alpha</button>'
    + '<button type="button" role="menuitemradio" disabled>Archive</button>'
    + '<button type="button" role="menuitemcheckbox" aria-label="Fold sections">Fold</button>'
    + '<button type="button" role="menuitem" aria-disabled="true">Finance</button>'
    + '<button type="button" role="menuitem">Recent</button>';
  document.body.append(menu);
  const [alpha, , fold, , recent] = [...menu.querySelectorAll<HTMLButtonElement>('button')];
  const key = (name: string, init: KeyboardEventInit = {}): boolean => {
    const event = new KeyboardEvent('keydown', {key: name, bubbles: true, cancelable: true, ...init});
    (document.activeElement as HTMLElement).dispatchEvent(event);
    return event.defaultPrevented;
  };

  const [, , , finance] = [...menu.querySelectorAll<HTMLButtonElement>('button')];
  const focused = (item: HTMLButtonElement | undefined): boolean => document.activeElement === item;

  menu.focusItem('last');
  expect(focused(recent)).to.equal(true);
  menu.focusItem('first');
  expect(focused(alpha)).to.equal(true);
  key('ArrowDown');
  expect(focused(fold), 'a natively disabled item cannot take focus').to.equal(true);
  key('ArrowDown');
  expect(focused(finance), 'an aria-disabled item still does').to.equal(true);
  key('ArrowUp');
  key('ArrowUp');
  key('ArrowUp');
  expect(focused(recent), 'ArrowUp wraps').to.equal(true);
  key('a');
  expect(focused(alpha), 'typeahead searches on from the current item').to.equal(true);
  key('f');
  expect(focused(fold), 'typeahead reads the accessible label').to.equal(true);
  key('f');
  expect(focused(finance), 'typeahead moves on to the next match').to.equal(true);
  key('f');
  expect(focused(fold), 'and wraps to the first').to.equal(true);
  expect(key('r', {ctrlKey: true}), 'a shortcut is not typeahead').to.equal(false);
  expect(focused(fold)).to.equal(true);
  expect(key(' '), 'Space stays with the item').to.equal(false);
  expect(key('Enter'), 'Enter stays with the item').to.equal(false);
});

it('anchors a surface to its trigger wrapper along the writing direction', () => {
  const wrapper = document.createElement('div');
  wrapper.style.cssText = 'position: relative; width: 200px; height: 40px; margin: 120px 80px;';
  const surface = document.createElement('div');
  surface.className = 'dl-anchored';
  surface.style.cssText = 'width: 60px; height: 30px; --anchored-gap: 7px;';
  wrapper.append(surface);
  document.body.append(wrapper);
  const place = (classes: string, dir: 'ltr' | 'rtl' = 'ltr') => {
    surface.className = classes;
    wrapper.dir = dir;
    const outer = wrapper.getBoundingClientRect();
    const inner = surface.getBoundingClientRect();
    return {
      start: dir === 'ltr' ? inner.left - outer.left : outer.right - inner.right,
      end: dir === 'ltr' ? outer.right - inner.right : inner.left - outer.left,
      below: inner.top - outer.bottom,
      above: outer.top - inner.bottom,
    };
  };

  for (const dir of ['ltr', 'rtl'] as const) {
    const below = place('dl-anchored', dir);
    expect([below.start, below.below], `${dir}: below, from the start edge`).to.deep.equal([0, 7]);
    const end = place('dl-anchored dl-anchored--end', dir);
    expect([end.end, end.below], `${dir}: aligned with the end edge`).to.deep.equal([0, 7]);
    const above = place('dl-anchored dl-anchored--above dl-anchored--end', dir);
    expect([above.end, above.above], `${dir}: opening upward`).to.deep.equal([0, 7]);
  }
});

it('gives a link the button face, never the link underline', () => {
  const row = document.createElement('div');
  row.innerHTML = '<button class="dl-btn" type="button">Retry</button>'
    + '<a class="dl-btn" href="/download">Download</a>';
  document.body.append(row);
  const face = (element: Element): string[] => {
    const style = getComputedStyle(element);
    return ['text-decoration-line', 'color', 'border-top-width', 'border-top-style', 'border-top-color',
      'height', 'font-size', 'cursor'].map((property) => style.getPropertyValue(property));
  };
  const link = row.querySelector('a')!;

  expect(face(link)).to.deep.equal(face(row.querySelector('button')!));
  expect(getComputedStyle(link).textDecorationLine).to.equal('none');
});

it('lays an icon beside the words of a button as a row, and leaves a text-only button its own flow', () => {
  const row = document.createElement('div');
  row.innerHTML = '<button class="dl-btn" type="button">Retry</button>';
  const iconed = document.createElement('button');
  iconed.className = 'dl-btn';
  iconed.type = 'button';
  render(html`${icon('add', {size: 'xs'})}<span>Add</span>`, iconed);
  row.append(iconed);
  document.body.append(row);
  const [plain, withIcon] = [...row.querySelectorAll('button')];

  expect(getComputedStyle(plain!).display, 'a text-only button keeps the native flow').to.equal('inline-block');
  expect(getComputedStyle(withIcon!).display).to.equal('inline-flex');
  const mark = withIcon!.querySelector('svg')!.getBoundingClientRect();
  const word = withIcon!.querySelector('span')!.getBoundingClientRect();
  expect(mark.right, 'the mark stands before the words, not over them').to.be.at.most(word.left);
  expect(word.left - mark.right, 'by the inline gap').to.be.closeTo(Number.parseFloat(tokenOf('padding-left', '--space-inline')), 1);
  expect((mark.top + mark.bottom) / 2, 'on the words\' own line').to.be.closeTo((word.top + word.bottom) / 2, 1);
  expect(withIcon!.getBoundingClientRect().height, 'at the button height').to.equal(plain!.getBoundingClientRect().height);
});

it('lights a dialog checkbox row under the pointer, with its tint inset past the text', async () => {
  const host = document.createElement('div');
  host.style.cssText = 'width:300px;padding:40px';
  host.innerHTML = '<label class="dl-dialog-checkbox"><input type="checkbox"> Remember this</label>';
  const probe = document.createElement('div');
  probe.style.backgroundColor = 'var(--color-bg-hover)';
  document.body.append(host, probe);
  const row = host.querySelector('label')!;

  expect(getComputedStyle(row).backgroundColor, 'plain at rest').to.equal('rgba(0, 0, 0, 0)');
  // The tint reaches past the text by the row's padding, so the words stay where the form's other rows keep them.
  const padding = Number.parseFloat(getComputedStyle(row).paddingInlineStart);
  expect(padding).to.be.greaterThan(0);
  expect(row.getBoundingClientRect().left + padding).to.be.closeTo(host.getBoundingClientRect().left + 40, 0.5);

  const box = row.getBoundingClientRect();
  try {
    await sendMouse({type: 'move', position: [Math.round(box.left + box.width - 4), Math.round(box.top + box.height / 2)]});
    await Promise.all(row.getAnimations().map((animation) => animation.finished));
    expect(getComputedStyle(row).backgroundColor).to.equal(getComputedStyle(probe).backgroundColor);
  } finally {
    await resetMouse();
  }
});

/** A colour, length or size a token states, as the engine computes it. */
function tokenOf(property: string, token: string): string {
  const probe = document.createElement('div');
  probe.style.setProperty(property, `var(${token})`);
  document.body.append(probe);
  const value = getComputedStyle(probe).getPropertyValue(property);
  probe.remove();
  return value;
}

it('keeps a note\'s face inside a confirm dialog, on a paragraph, and leaves the dialog its own sentences', () => {
  const dialog = document.createElement('dialog');
  dialog.className = 'confirm-dialog';
  dialog.innerHTML = '<p>The dialog\'s own sentence.</p><p class="dl-note">A quiet line.</p>';
  document.body.append(dialog);
  const [sentence, note] = [...dialog.querySelectorAll('p')].map((paragraph) => getComputedStyle(paragraph));

  expect(note!.fontSize, 'a note is caption size').to.equal(tokenOf('font-size', '--font-size-caption'));
  expect(note!.marginBottom, 'and has no margin of the dialog\'s').to.equal('0px');
  expect(sentence!.fontSize).to.equal(tokenOf('font-size', '--font-size-detail'));
  expect(sentence!.marginBottom, 'the dialog\'s sentence keeps its margin').not.to.equal('0px');
});

it('draws a list card as one bordered, clipped list with a hairline before every entry but the first', () => {
  const host = document.createElement('div');
  host.innerHTML = '<ul class="dl-list-card"><li>One</li><li>Two</li><li>Three</li></ul>';
  document.body.append(host);
  const card = getComputedStyle(host.querySelector('ul')!);
  const entries = [...host.querySelectorAll('li')].map((entry) => getComputedStyle(entry).borderTopWidth);

  expect([card.borderTopWidth, card.borderTopStyle, card.borderTopColor]).to.deep.equal(['1px', 'solid', tokenOf('color', '--color-border-subtle')]);
  expect(card.borderTopLeftRadius).to.equal(tokenOf('border-radius', '--radius-card'));
  expect([card.overflow, card.listStyleType, card.paddingLeft, card.marginTop]).to.deep.equal(['clip', 'none', '0px', '0px']);
  expect(entries).to.deep.equal(['0px', '1px', '1px']);
});

it('draws a primary button on the plain button\'s geometry, in a dialog row or out of one, dims it when disabled, and tints only an enabled one under the pointer', async () => {
  const host = document.createElement('div');
  host.innerHTML = '<div class="dl-dialog-actions"><button type="button">Close</button>'
    + '<button type="button" class="dl-btn dl-btn-primary">Save</button>'
    + '<button type="button" class="dl-btn dl-btn-primary" disabled>Saving</button></div>'
    + '<button type="button" class="dl-btn dl-btn-primary">Elsewhere</button>'
    + '<button type="button" class="dl-btn">Plain</button>';
  document.body.append(host);
  const [plain, primary, disabled, elsewhere, outside] = [...host.querySelectorAll('button')];
  const face = (button: Element): string[] => {
    const style = getComputedStyle(button);
    return ['height', 'padding-left', 'padding-right', 'font-size', 'font-weight', 'border-top-width', 'border-top-left-radius']
      .map((property) => style.getPropertyValue(property));
  };

  expect(face(primary!), 'the same geometry and weight as the button beside it').to.deep.equal(face(plain!));
  expect(face(elsewhere!), 'and as the plain button out of a dialog').to.deep.equal(face(outside!));
  for (const button of [primary!, elsewhere!]) {
    expect(getComputedStyle(button).backgroundColor).to.equal(tokenOf('background-color', '--color-action-bg'));
    expect(getComputedStyle(button).color).to.equal(tokenOf('color', '--color-on-action'));
  }
  expect([getComputedStyle(disabled!).opacity, getComputedStyle(disabled!).cursor]).to.deep.equal(['0.5', 'not-allowed']);

  const under = async (button: Element): Promise<string> => {
    const box = button.getBoundingClientRect();
    await sendMouse({type: 'move', position: [Math.round(box.left + box.width / 2), Math.round(box.top + box.height / 2)]});
    await Promise.all(button.getAnimations().map((animation) => animation.finished));
    return getComputedStyle(button).backgroundColor;
  };
  try {
    expect(await under(primary!), 'tinted under the pointer').to.equal(tokenOf('background-color', '--color-action-bg-hover'));
    expect(await under(elsewhere!), 'in a dialog row or out of one').to.equal(tokenOf('background-color', '--color-action-bg-hover'));
    expect(await under(disabled!), 'a disabled one is not').to.equal(tokenOf('background-color', '--color-action-bg'));
  } finally {
    await resetMouse();
  }
});

it('sets code, kbd, samp and pre in the one monospace stack, and body text in the body face', () => {
  const host = document.createElement('div');
  host.innerHTML = '<code>id</code><kbd>Esc</kbd><samp>ok</samp><pre>x</pre><p>words</p>';
  document.body.append(host);
  const mono = tokenOf('font-family', '--font-mono');

  for (const tag of ['code', 'kbd', 'samp', 'pre']) {
    expect(getComputedStyle(host.querySelector(tag)!).fontFamily, tag).to.equal(mono);
  }
  expect(getComputedStyle(host.querySelector('p')!).fontFamily).to.equal(tokenOf('font-family', '--font-body'));
  expect(mono, 'the generic closes the stack').to.match(/, monospace$/);
  for (const tag of ['code', 'kbd', 'samp', 'pre']) {
    expect(getComputedStyle(host.querySelector(tag)!).fontVariantLigatures, `${tag} sets no ligatures`).to.equal('none');
  }
});

/** A key press, so that the page's last interaction was the keyboard's: a script focus then shows the ring a
 *  keyboard focus does (`:focus-visible`), which an earlier pointer press in this file would otherwise suppress.
 *  ArrowRight on the page moves nothing, and is no engine's shortcut for anything. */
async function keyboardModality(): Promise<void> {
  // Firefox 159+ requires a keyboard navigation key (Tab) to set the window's focus-ring modality
  // before a programmatic .focus() matches :focus-visible.
  (document.activeElement as HTMLElement | null)?.blur();
  await sendKeys({press: 'Tab'});
}

/** A tablist of three tabs, the middle one selected, the way an owner draws one. */
function tablist(): {list: HTMLElement; tabs: HTMLButtonElement[]} {
  const list = document.createElement('div');
  list.className = 'dl-tabs';
  list.setAttribute('role', 'tablist');
  list.innerHTML = ['Connections', 'Roles', 'History'].map((name, index) => (
    `<button class="dl-tab" type="button" role="tab" aria-selected="${index === 1}" tabindex="${index === 1 ? 0 : -1}">${name}</button>`
  )).join('');
  document.body.append(list);
  return {list, tabs: [...list.querySelectorAll('button')]};
}

it('draws a tablist as one bordered bar at the control height, one equal column per tab', () => {
  const {list, tabs} = tablist();
  const bar = getComputedStyle(list);
  const widths = tabs.map((tab) => Math.round(tab.getBoundingClientRect().width));

  expect([bar.borderTopWidth, bar.borderTopStyle, bar.borderTopColor])
    .to.deep.equal(['1px', 'solid', tokenOf('color', '--color-border-strong')]);
  expect(bar.borderTopLeftRadius).to.equal(tokenOf('border-radius', '--radius-control'));
  expect(bar.overflow, 'the bar clips nothing, so a ring may stand outside a tab').to.equal('visible');
  for (const tab of tabs) {
    expect(tab.getBoundingClientRect().height, 'the control height').to.be.at.least(Number.parseFloat(tokenOf('height', '--size-button')));
  }
  expect(new Set(widths).size, 'equal columns').to.equal(1);
  expect(getComputedStyle(tabs[1]!).borderInlineStartWidth, 'a hairline parts one tab from the one before').to.equal('1px');
  expect(getComputedStyle(tabs[0]!).borderInlineStartWidth).to.equal('0px');
});

it('shows the selected tab with the navigation item\'s selected look, and a hover that leaves it alone', async () => {
  const {tabs} = tablist();
  const [first, selected] = tabs;
  const hover = async (tab: HTMLElement): Promise<string> => {
    const box = tab.getBoundingClientRect();
    await sendMouse({type: 'move', position: [Math.round(box.left + box.width / 2), Math.round(box.top + box.height / 2)]});
    await Promise.all(tab.getAnimations().map((animation) => animation.finished));
    return getComputedStyle(tab).backgroundColor;
  };

  expect(getComputedStyle(selected!).backgroundColor).to.equal(tokenOf('background-color', '--color-selected-row'));
  expect(getComputedStyle(selected!).color).to.equal(tokenOf('color', '--color-text-primary'));
  expect(getComputedStyle(first!).backgroundColor, 'an unselected tab is bare').to.equal('rgba(0, 0, 0, 0)');
  try {
    expect(await hover(first!), 'an unselected tab is tinted under the pointer').to.equal(tokenOf('background-color', '--color-bg-hover'));
    // The two tints are all but one colour on the dark page, so the cue that tells a hovered tab from the
    // selected one is the indicator along the selected tab's foot.
    expect(getComputedStyle(first!).boxShadow, 'a hovered tab has no indicator').to.equal('none');
    expect(getComputedStyle(selected!).boxShadow, 'the selected one does').to.contain(tokenOf('color', '--color-accent-action'));
    expect(getComputedStyle(selected!).boxShadow).to.contain('inset');
    expect(await hover(selected!), 'the selected tab keeps its own tint').to.equal(tokenOf('background-color', '--color-selected-row'));
    expect(getComputedStyle(selected!).boxShadow, 'and its indicator under the pointer').to.contain(tokenOf('color', '--color-accent-action'));
  } finally {
    await resetMouse();
  }
});

it('rings a keyboard-focused tab outside it with the focus ring, and dims a disabled one', async () => {
  const {tabs} = tablist();
  tabs[2]!.disabled = true;
  await keyboardModality();
  tabs[1]!.focus();

  const ring = getComputedStyle(tabs[1]!);
  expect(document.activeElement === tabs[1]).to.equal(true);
  expect(tabs[1]!.matches(':focus-visible')).to.equal(true);
  expect([ring.outlineStyle, ring.outlineWidth, ring.outlineOffset]).to.deep.equal(['solid', '2px', '2px']);
  expect(ring.outlineColor).to.equal(tokenOf('color', '--focus-ring-color'));
  expect([getComputedStyle(tabs[2]!).opacity, getComputedStyle(tabs[2]!).cursor]).to.deep.equal(['0.5', 'not-allowed']);
});

it('keeps the selected tab distinguishable under forced colors without its tint', async function () {
  const {tabs} = tablist();
  const system = (color: string): string => {
    const probe = document.createElement('div');
    probe.style.backgroundColor = color;
    document.body.append(probe);
    const value = getComputedStyle(probe).backgroundColor;
    probe.remove();
    return value;
  };
  try {
    await emulateMedia({forcedColors: 'active'});
    // Safari has no forced-colors mode to emulate, so there is nothing for its rule to answer there.
    if (!matchMedia('(forced-colors: active)').matches) this.skip();
    // The tint changes to the highlight over a transition, and a read mid-way is a blend of the two.
    await Promise.all(tabs.flatMap((tab) => tab.getAnimations().map((animation) => animation.finished)));
    expect(getComputedStyle(tabs[1]!).backgroundColor).to.equal(system('Highlight'));
    expect(getComputedStyle(tabs[1]!).color).to.equal(system('HighlightText'));
    expect(getComputedStyle(tabs[0]!).backgroundColor, 'the other tabs do not wear it').not.to.equal(system('Highlight'));
  } finally {
    await emulateMedia({forcedColors: 'none'});
  }
});

/** One key sent to a tab, the way the browser delivers it. */
function tabKey(from: HTMLElement, key: string, items: HTMLElement[], target: HTMLElement = from): boolean {
  from.focus();
  const event = new KeyboardEvent('keydown', {key, bubbles: true, cancelable: true});
  target.dispatchEvent(event);
  return rovingFocusKeydown(event, items, {orientation: 'horizontal'});
}

it('moves focus among tabs with the horizontal arrows, Home and End, wrapping at both ends', () => {
  const {tabs} = tablist();
  const focused = (): HTMLElement => document.activeElement as HTMLElement;

  expect(tabKey(tabs[0]!, 'ArrowRight', tabs)).to.equal(true);
  expect(focused()).to.equal(tabs[1]);
  tabKey(tabs[2]!, 'ArrowRight', tabs);
  expect(focused(), 'ArrowRight wraps from the last to the first').to.equal(tabs[0]);
  tabKey(tabs[0]!, 'ArrowLeft', tabs);
  expect(focused(), 'ArrowLeft wraps from the first to the last').to.equal(tabs[2]);
  tabKey(tabs[1]!, 'End', tabs);
  expect(focused()).to.equal(tabs[2]);
  tabKey(tabs[1]!, 'Home', tabs);
  expect(focused()).to.equal(tabs[0]);

  tabs[1]!.focus();
  for (const key of ['ArrowDown', 'ArrowUp', 'r', 'Tab', 'Enter']) {
    expect(tabKey(tabs[1]!, key, tabs), `${key} is not a tablist key`).to.equal(false);
    expect(focused()).to.equal(tabs[1]);
  }
});

it('steps over a disabled tab, lands on an aria-disabled one, and moves nothing in a list with no enabled tab', () => {
  const {tabs} = tablist();
  const focused = (): HTMLElement => document.activeElement as HTMLElement;
  tabs[1]!.disabled = true;

  tabKey(tabs[0]!, 'ArrowRight', tabs);
  expect(focused(), 'ArrowRight passes over the disabled middle tab').to.equal(tabs[2]);
  tabKey(tabs[2]!, 'ArrowLeft', tabs);
  expect(focused(), 'and so does ArrowLeft').to.equal(tabs[0]);
  tabKey(tabs[0]!, 'ArrowLeft', tabs);
  expect(focused(), 'wrapping skips it too').to.equal(tabs[2]);
  tabs[0]!.disabled = true;
  tabKey(tabs[2]!, 'Home', tabs);
  expect(focused(), 'Home is the first tab that can take focus').to.equal(tabs[2]);
  tabs[0]!.disabled = false;
  tabs[2]!.disabled = true;
  tabKey(tabs[0]!, 'End', tabs);
  expect(focused(), 'and End the last').to.equal(tabs[0]);

  tabs[2]!.disabled = false;
  tabs[1]!.disabled = false;
  tabs[1]!.setAttribute('aria-disabled', 'true');
  tabKey(tabs[0]!, 'ArrowRight', tabs);
  expect(focused(), 'an aria-disabled tab still takes focus').to.equal(tabs[1]);

  for (const tab of tabs) tab.disabled = true;
  const anchor = document.createElement('button');
  document.body.append(anchor);
  anchor.focus();
  const event = new KeyboardEvent('keydown', {key: 'ArrowRight', bubbles: true, cancelable: true});
  anchor.dispatchEvent(event);
  expect(rovingFocusKeydown(event, tabs, {orientation: 'horizontal'}), 'nothing can take focus').to.equal(false);
  expect([event.defaultPrevented, document.activeElement]).to.deep.equal([false, anchor]);
});

it('mirrors the tablist arrows under right-to-left text and leaves a field its caret keys', () => {
  const {list, tabs} = tablist();
  list.dir = 'rtl';
  tabKey(tabs[0]!, 'ArrowLeft', tabs);
  expect(document.activeElement === tabs[1], 'ArrowLeft is forward under RTL').to.equal(true);
  tabKey(tabs[1]!, 'ArrowRight', tabs);
  expect(document.activeElement === tabs[0], 'ArrowRight is backward under RTL').to.equal(true);

  const field = document.createElement('input');
  document.body.append(field);
  tabs[1]!.focus();
  field.focus();
  const event = new KeyboardEvent('keydown', {key: 'ArrowRight', bubbles: true, cancelable: true});
  field.dispatchEvent(event);
  expect(rovingFocusKeydown(event, tabs, {orientation: 'horizontal'}), 'a field keeps its caret keys').to.equal(false);
  expect(event.defaultPrevented).to.equal(false);
  expect(document.activeElement === field).to.equal(true);
});

it('draws a tag as a quiet caption pill on a hairline, on one line', () => {
  const host = document.createElement('div');
  host.style.width = '40px';
  host.innerHTML = '<span class="dl-tag">a long state word</span>';
  document.body.append(host);
  const tag = getComputedStyle(host.querySelector('span')!);

  expect([tag.borderTopWidth, tag.borderTopStyle, tag.borderTopColor])
    .to.deep.equal(['1px', 'solid', tokenOf('color', '--color-border-subtle')]);
  expect(tag.borderTopLeftRadius).to.equal(tokenOf('border-radius', '--radius-pill'));
  expect(tag.color).to.equal(tokenOf('color', '--color-text-muted'));
  expect(tag.fontSize).to.equal(tokenOf('font-size', '--font-size-caption'));
  expect(tag.paddingLeft).to.equal(tokenOf('padding-left', '--space-tight'));
  expect(tag.whiteSpace).to.equal('nowrap');
});

it('styles semantic tag tones and unread dots in dark, light, and forced-colors modes', async function () {
  const host = document.createElement('div');
  host.innerHTML = '<span class="dl-tag" data-tone="alert">Alert</span>'
    + '<span class="dl-tag" data-tone="action">Action</span>'
    + '<span class="dl-tag" data-tone="active">Active</span>'
    + '<span class="dl-unread-dot"></span>'
    + '<span class="dl-unread-dot" data-tone="alert"></span>';
  document.body.append(host);
  const [alertTag, actionTag, activeTag] = [...host.querySelectorAll<HTMLElement>('.dl-tag')];
  const [actionDot, alertDot] = [...host.querySelectorAll<HTMLElement>('.dl-unread-dot')];

  try {
    for (const mode of ['dark', 'light'] as const) {
      if (mode === 'light') document.documentElement.dataset.colorMode = 'light';
      else delete document.documentElement.dataset.colorMode;

      const alertStyle = getComputedStyle(alertTag!);
      expect(alertStyle.color, `${mode} alert text`).to.equal(tokenOf('color', '--color-danger'));
      expect(alertStyle.borderTopColor, `${mode} alert border`).to.equal(tokenOf('color', '--color-danger'));
      expect(alertStyle.backgroundColor, `${mode} alert surface`).to.equal(tokenOf('background-color', '--color-danger-surface'));

      const actionStyle = getComputedStyle(actionTag!);
      expect(actionStyle.color, `${mode} action text`).to.equal(tokenOf('color', '--color-accent-text'));
      expect(actionStyle.borderTopColor, `${mode} action border`).to.equal(tokenOf('color', '--color-accent-border'));
      expect(actionStyle.backgroundColor, `${mode} action surface`).to.equal(tokenOf('background-color', '--color-action-bg-subtle'));

      const activeStyle = getComputedStyle(activeTag!);
      expect(activeStyle.color, `${mode} active text`).to.equal(tokenOf('color', '--color-text-secondary'));
      expect(activeStyle.borderTopColor, `${mode} active border`).to.equal(tokenOf('color', '--color-border-strong'));
      expect(activeStyle.backgroundColor, `${mode} active surface`).to.equal(tokenOf('background-color', '--color-bg-hover'));

      const dotStyle = getComputedStyle(actionDot!);
      expect([dotStyle.width, dotStyle.height], `${mode} dot size`).to.deep.equal(['6px', '6px']);
      expect(dotStyle.backgroundColor, `${mode} action dot`).to.equal(tokenOf('background-color', '--color-accent-action'));
      expect(getComputedStyle(alertDot!).backgroundColor, `${mode} alert dot`).to.equal(tokenOf('background-color', '--color-danger'));
    }

    delete document.documentElement.dataset.colorMode;
    await emulateMedia({forcedColors: 'active'});
    if (!matchMedia('(forced-colors: active)').matches) this.skip();
    const system = (color: string): string => {
      const probe = document.createElement('div');
      probe.style.backgroundColor = color;
      document.body.append(probe);
      const value = getComputedStyle(probe).backgroundColor;
      probe.remove();
      return value;
    };
    expect(getComputedStyle(alertTag!).borderTopColor).to.equal(system('Highlight'));
    expect(getComputedStyle(actionTag!).borderTopColor).to.equal(system('Highlight'));
    expect(getComputedStyle(actionDot!).backgroundColor).to.equal(system('Highlight'));
    expect(getComputedStyle(alertDot!).backgroundColor).to.equal(system('Highlight'));
  } finally {
    delete document.documentElement.dataset.colorMode;
    await emulateMedia({forcedColors: 'none'});
  }
});

it('draws a quiet button with no outline of its own, and one switched on in the action\'s tokens', async function () {
  const host = document.createElement('div');
  // The face eases between states; what is read here is the state reached, not the way to it.
  host.innerHTML = '<button class="dl-btn dl-btn-quiet" style="transition: none" type="button">Off</button>'
    + '<button class="dl-btn dl-btn-quiet" style="transition: none" type="button" aria-pressed="false">Unpressed</button>'
    + '<button class="dl-btn dl-btn-quiet" style="transition: none" type="button" aria-pressed="true">On</button>'
    + '<button class="dl-btn dl-btn-quiet" style="transition: none" type="button" aria-pressed="true" disabled>On, fixed</button>';
  document.body.append(host);
  const [plain, unpressed, pressed, fixed] = [...host.querySelectorAll<HTMLElement>('button')];

  try {
    for (const mode of ['dark', 'light'] as const) {
      if (mode === 'light') document.documentElement.dataset.colorMode = 'light';
      else delete document.documentElement.dataset.colorMode;
      for (const quiet of [plain!, unpressed!]) {
        const style = getComputedStyle(quiet);
        expect(style.borderTopColor, `${mode} no outline`).to.equal('rgba(0, 0, 0, 0)');
        expect(style.backgroundColor, `${mode} no surface`).to.equal('rgba(0, 0, 0, 0)');
        expect(style.color, `${mode} muted text`).to.equal(tokenOf('color', '--color-text-muted'));
        expect(style.height, `${mode} the control height`).to.equal(tokenOf('height', '--size-button'));
        expect(style.fontWeight).to.equal('500');
      }
      const onStyle = getComputedStyle(pressed!);
      expect(onStyle.backgroundColor, `${mode} on surface`).to.equal(tokenOf('background-color', '--color-action-bg-subtle'));
      expect(onStyle.color, `${mode} on text`).to.equal(tokenOf('color', '--color-accent-text'));
      expect(onStyle.borderTopColor, `${mode} on keeps no outline`).to.equal('rgba(0, 0, 0, 0)');
      // A switched-on button that cannot change says on, dimmed, and is not a hover target.
      const fixedStyle = getComputedStyle(fixed!);
      expect(fixedStyle.backgroundColor, `${mode} fixed on surface`).to.equal(tokenOf('background-color', '--color-action-bg-subtle'));
      expect(fixedStyle.opacity).to.equal('0.5');
      expect(fixedStyle.cursor).to.equal('not-allowed');
    }

    delete document.documentElement.dataset.colorMode;
    await emulateMedia({forcedColors: 'active'});
    if (!matchMedia('(forced-colors: active)').matches) this.skip();
    const system = (color: string): string => {
      const probe = document.createElement('div');
      probe.style.backgroundColor = color;
      document.body.append(probe);
      const value = getComputedStyle(probe).backgroundColor;
      probe.remove();
      return value;
    };
    expect(getComputedStyle(pressed!).backgroundColor).to.equal(system('Highlight'));
    expect(getComputedStyle(pressed!).color).to.equal(system('HighlightText'));
  } finally {
    delete document.documentElement.dataset.colorMode;
    await emulateMedia({forcedColors: 'none'});
  }
});

it('raises a quiet button on hover and keeps a switched-on one in the action\'s tokens under it', async () => {
  const host = document.createElement('div');
  host.innerHTML = '<button class="dl-btn dl-btn-quiet" style="transition: none" type="button">Quiet</button>'
    + '<button class="dl-btn dl-btn-quiet" style="transition: none" type="button" aria-pressed="true">On</button>';
  document.body.append(host);
  const [quiet, pressed] = [...host.querySelectorAll<HTMLElement>('button')];
  try {
    const centre = (node: HTMLElement): [number, number] => {
      const box = node.getBoundingClientRect();
      return [Math.round(box.left + box.width / 2), Math.round(box.top + box.height / 2)];
    };
    await sendMouse({type: 'move', position: centre(quiet!)});
    expect(getComputedStyle(quiet!).backgroundColor).to.equal(tokenOf('background-color', '--color-bg-elevated'));
    expect(getComputedStyle(quiet!).color).to.equal(tokenOf('color', '--color-text-tertiary'));
    await sendMouse({type: 'move', position: centre(pressed!)});
    expect(getComputedStyle(pressed!).backgroundColor, 'on stays on under the pointer')
      .to.equal(tokenOf('background-color', '--color-action-bg-subtle'));
    expect(getComputedStyle(pressed!).color).to.equal(tokenOf('color', '--color-accent-text'));
  } finally {
    await resetMouse();
  }
});

it('draws a quote card as attributed words behind a rule on its leading edge, quiet where they are our own', () => {
  const host = document.createElement('div');
  host.style.width = '200px';
  host.innerHTML = '<article class="dl-quote-card">'
    + '<header class="dl-quote-card-head"><span>From</span><span class="dl-quote-card-title">A title that is long enough to need to break somewhere</span></header>'
    + '<div class="dl-quote-card-text">First line.\nSecond averyveryveryveryveryveryverylongwordwithoutanyspaceinit.</div></article>'
    + '<article class="dl-quote-card" data-tone="quiet"><div class="dl-quote-card-text">Ours.</div></article>';
  document.body.append(host);
  const [other, ours] = [...host.querySelectorAll<HTMLElement>('.dl-quote-card')];
  const style = getComputedStyle(other!);

  expect(style.backgroundColor).to.equal(tokenOf('background-color', '--color-bg-elevated'));
  expect([style.borderTopWidth, style.borderTopStyle, style.borderTopColor])
    .to.deep.equal([tokenOf('width', '--size-hairline'), 'solid', tokenOf('color', '--color-border-subtle')]);
  expect(style.borderInlineStartWidth).to.equal(tokenOf('width', '--space-3xs'));
  expect(style.borderInlineStartColor, 'the rule that says it is quoted').to.equal(tokenOf('color', '--color-accent-indicator'));
  expect(style.borderTopLeftRadius).to.equal(tokenOf('border-radius', '--radius-control'));
  expect(style.paddingTop).to.equal(tokenOf('padding-top', '--space-component'));
  expect(getComputedStyle(ours!).borderInlineStartColor, 'our own side is told by the rule')
    .to.equal(tokenOf('color', '--color-border-strong'));
  const head = getComputedStyle(other!.querySelector('.dl-quote-card-head')!);
  expect([head.fontSize, head.color]).to.deep.equal([
    tokenOf('font-size', '--font-size-caption'),
    tokenOf('color', '--color-text-secondary'),
  ]);
  expect(getComputedStyle(other!.querySelector('.dl-quote-card-title')!).fontWeight).to.equal('600');
  const text = other!.querySelector<HTMLElement>('.dl-quote-card-text')!;
  expect(getComputedStyle(text).whiteSpace, 'the words keep their lines').to.equal('pre-wrap');
  expect(text.getBoundingClientRect().height, 'two lines and a broken word').to.be.greaterThan(
    2 * Number.parseFloat(getComputedStyle(text).lineHeight) - 1,
  );
  expect(text.scrollWidth, 'a long word breaks inside the column').to.be.at.most(text.clientWidth);
  expect(other!.getBoundingClientRect().width).to.be.at.most(200);
});

it('scrolls a block wider than its column sideways in its own box, and never up and down', () => {
  const host = document.createElement('div');
  host.style.width = '200px';
  host.innerHTML = '<div class="dl-scroll-x" tabindex="0"><div style="width: 600px; height: 20px"></div></div>';
  document.body.append(host);
  const box = host.querySelector<HTMLElement>('.dl-scroll-x')!;
  const style = getComputedStyle(box);

  expect(style.overflowX).to.equal('auto');
  expect(style.overflowY, 'a box that scrolls one way must not scroll the other').to.equal('hidden');
  expect(box.getBoundingClientRect().width, 'the box stays in its column').to.be.at.most(200);
  expect(box.scrollWidth, 'the wide block scrolls inside it').to.be.greaterThan(box.clientWidth);
});

it('draws a callout as its words on the subtle surface, with a tone said by its border and surface and never by its text', () => {
  const host = document.createElement('div');
  host.style.width = '240px';
  host.innerHTML = '<p class="dl-callout">Plain callout.</p>'
    + '<p class="dl-callout" data-tone="alert">Refused: max_age_days averyveryveryveryveryveryverylongwordwithoutanyspaceinit</p>'
    + '<p class="dl-callout" data-tone="action">About to happen.</p>';
  document.body.append(host);
  const [plain, alert, action] = [...host.querySelectorAll<HTMLElement>('.dl-callout')];
  const style = getComputedStyle(plain!);

  expect(style.backgroundColor).to.equal(tokenOf('background-color', '--color-bg-subtle'));
  expect([style.borderTopWidth, style.borderTopStyle, style.borderTopColor])
    .to.deep.equal([tokenOf('width', '--size-hairline'), 'solid', tokenOf('color', '--color-border-subtle')]);
  expect(style.borderTopLeftRadius).to.equal(tokenOf('border-radius', '--radius-control'));
  expect(style.fontSize).to.equal(tokenOf('font-size', '--font-size-detail'));
  expect(style.paddingInlineStart).to.equal(tokenOf('padding-left', '--space-component'));
  for (const callout of [plain, alert, action]) {
    expect(getComputedStyle(callout!).color, 'the words are the primary text in every tone')
      .to.equal(tokenOf('color', '--color-text-primary'));
  }
  expect(getComputedStyle(alert!).backgroundColor).to.equal(tokenOf('background-color', '--color-danger-surface'));
  expect(getComputedStyle(alert!).borderTopColor).to.equal(tokenOf('color', '--color-danger'));
  expect(getComputedStyle(action!).backgroundColor).to.equal(tokenOf('background-color', '--color-action-bg-subtle'));
  expect(getComputedStyle(action!).borderTopColor).to.equal(tokenOf('color', '--color-accent-border'));
  expect(alert!.scrollWidth, 'a long word breaks inside the column').to.be.at.most(alert!.clientWidth);
  expect(alert!.getBoundingClientRect().width).to.be.at.most(240);
});

it('draws an aside as muted words on the hover tint in the card\'s radius, with no border, and a long word breaks inside it', () => {
  const host = document.createElement('div');
  host.style.width = '220px';
  host.innerHTML = '<p class="dl-aside">Explains the control beside it. averyveryveryveryveryveryverylongwordwithoutanyspaceinit</p>';
  document.body.append(host);
  const aside = host.querySelector<HTMLElement>('.dl-aside')!;
  const style = getComputedStyle(aside);

  expect(style.backgroundColor).to.equal(tokenOf('background-color', '--color-bg-hover'));
  expect(style.color).to.equal(tokenOf('color', '--color-text-muted'));
  expect(style.fontSize).to.equal(tokenOf('font-size', '--font-size-detail'));
  expect(style.borderTopLeftRadius).to.equal(tokenOf('border-radius', '--radius-card'));
  expect([style.paddingTop, style.paddingRight, style.paddingBottom, style.paddingLeft])
    .to.deep.equal(Array(4).fill(tokenOf('padding-top', '--space-component')));
  expect([style.borderTopWidth, style.borderTopStyle], 'no border in the ordinary look').to.deep.equal(['0px', 'none']);
  expect(aside.scrollWidth, 'a long word breaks inside the panel').to.be.at.most(aside.clientWidth);
  expect(aside.getBoundingClientRect().width).to.be.at.most(220);
});

it('leads an aside\'s words with its mark, centred on their first line however many lines they take', () => {
  const host = document.createElement('div');
  host.style.width = '200px';
  host.innerHTML = '<div class="dl-aside"><span class="dl-aside-icon">'
    + '<svg class="dl-icon" width="16" height="16" aria-hidden="true"><circle cx="8" cy="8" r="6"/></svg></span>'
    + '<span>Turn it on to view, forget or clear the stored memories, and to see them all in one list.</span></div>';
  document.body.append(host);
  const aside = host.querySelector<HTMLElement>('.dl-aside')!;
  const mark = aside.querySelector<SVGElement>('svg')!.getBoundingClientRect();
  const words = aside.querySelector<HTMLElement>('span:not(.dl-aside-icon)')!;
  const range = document.createRange();
  range.selectNodeContents(words.firstChild!);
  const lines = [...range.getClientRects()];
  const first = lines[0]!;

  expect(getComputedStyle(aside).display).to.equal('flex');
  expect(getComputedStyle(aside).columnGap).to.equal(tokenOf('column-gap', '--space-tight'));
  expect(lines.length, 'the words take several lines').to.be.greaterThan(1);
  expect(mark.top + mark.height / 2, 'the mark stands at the middle of the first line').to.be.closeTo(first.top + first.height / 2, 0.75);
  expect(mark.right, 'and the words start after it, one gap on').to.be.lessThan(words.getBoundingClientRect().left);
});

it('sets an aside\'s terms in a column of their own beside their statements, and over them on the phone layout', async () => {
  const host = document.createElement('div');
  host.innerHTML = '<dl class="dl-aside dl-aside--terms"><dt>May include</dt><dd>Your messages and the agent\'s answers.</dd>'
    + '<dt>Never includes</dt><dd>The passwords of your agent accounts.</dd></dl>';
  document.body.append(host);
  const [first, second] = [...host.querySelectorAll<HTMLElement>('dt')];
  const [one, two] = [...host.querySelectorAll<HTMLElement>('dd')];
  const box = (node: Element) => node.getBoundingClientRect();
  const originalViewport = {width: window.innerWidth, height: window.innerHeight};

  try {
    await setViewport({width: 1000, height: 800});
    expect(box(one!).left, 'a statement stands beside its term').to.be.greaterThan(box(first!).right - 1);
    expect(box(one!).left, 'in one column, as wide as the longest term').to.be.closeTo(box(two!).left, 1);
    expect(box(first!).top).to.be.closeTo(box(one!).top, 6);
    expect(getComputedStyle(first!).fontWeight).to.equal('600');
    expect(getComputedStyle(first!).fontSize).to.equal(tokenOf('font-size', '--font-size-caption'));
    expect(getComputedStyle(one!).textWrap).to.contain('balance');

    await setViewport({width: 390, height: 800});
    expect(box(one!).top, 'the statement stands under its term').to.be.at.least(box(first!).bottom - 1);
    expect(box(second!).top - box(one!).bottom, 'one pair is parted from the next by more than a term from its statement')
      .to.be.greaterThan(box(one!).top - box(first!).bottom);
    expect(getComputedStyle(one!).textWrap).to.equal('wrap');
  } finally {
    await setViewport(originalViewport);
  }
});

it('draws the border an aside\'s tint stands for under forced colors', async () => {
  const host = document.createElement('div');
  host.innerHTML = '<p class="dl-aside">Explains the control beside it.</p>';
  document.body.append(host);
  const aside = host.querySelector<HTMLElement>('.dl-aside')!;

  await emulateMedia({forcedColors: 'active'});
  try {
    expect([getComputedStyle(aside).borderTopWidth, getComputedStyle(aside).borderTopStyle]).to.deep.equal(['1px', 'solid']);
  } finally {
    await emulateMedia({forcedColors: 'none'});
  }
});

it('lets a note break a long unbroken word where it must, so it never reaches past what holds it', () => {
  const host = document.createElement('div');
  host.style.width = '120px';
  host.innerHTML = '<p class="dl-note">averyveryveryveryveryveryverylongwordwithoutanyspaceinit</p>';
  document.body.append(host);
  const note = host.querySelector<HTMLElement>('.dl-note')!;

  expect(getComputedStyle(note).overflowWrap).to.equal('anywhere');
  expect(note.scrollWidth).to.be.at.most(note.clientWidth);
});

it('wraps a field row to one field a line when it is narrow, and stands its buttons on the controls\' line', () => {
  const row = (width: number) => {
    const host = document.createElement('div');
    host.style.width = `${width}px`;
    host.innerHTML = '<div class="dl-field-row">'
      + '<label class="dl-field"><span class="dl-field-label">Claim</span><input class="dl-input"></label>'
      + '<label class="dl-field"><span class="dl-field-label">Value</span><input class="dl-input"></label>'
      + '<div class="dl-field-row-actions"><button type="button" class="dl-btn">Up</button><button type="button" class="dl-btn">Del</button></div>'
      + '</div>';
    document.body.append(host);
    const [claim, value] = [...host.querySelectorAll<HTMLElement>('.dl-field')];
    const [claimInput, valueInput] = [...host.querySelectorAll<HTMLElement>('.dl-input')];
    return {host, claim: claim!, value: value!, claimInput: claimInput!, valueInput: valueInput!, actions: host.querySelector<HTMLElement>('.dl-field-row-actions')!};
  };
  const box = (node: Element) => node.getBoundingClientRect();

  const wide = row(560);
  expect(box(wide.claim).top, 'two fields share a line where there is room').to.be.closeTo(box(wide.value).top, 1);
  expect(box(wide.claim).width, 'and share what is left').to.be.closeTo(box(wide.value).width, 1);
  expect(box(wide.claim).width).to.be.at.least(9 * 16 - 1);
  expect(box(wide.actions).bottom, 'the buttons stand on the controls\' line, not the labels\'')
    .to.be.closeTo(box(wide.valueInput).bottom, 1);
  expect(box(wide.actions).left).to.be.greaterThan(box(wide.value).right - 1);
  wide.host.remove();

  const narrow = row(240);
  expect(box(narrow.value).top, 'one field a line on a phone').to.be.greaterThan(box(narrow.claim).bottom - 1);
  expect(box(narrow.claim).width).to.be.closeTo(box(narrow.value).width, 1);
  expect(box(narrow.claim).width, 'a field fills the line it has').to.be.at.least(238);
  expect(getComputedStyle(narrow.host.firstElementChild!).rowGap).to.equal(tokenOf('row-gap', '--space-related'));
});

it('gives a list card entry the list\'s inset on every side and one related gap between its parts', () => {
  const host = document.createElement('div');
  host.innerHTML = '<ul class="dl-list-card" role="list"><li class="dl-list-card-entry"><p>First</p><p>Second</p></li>'
    + '<li class="dl-list-card-entry"><p>Third</p></li></ul>';
  document.body.append(host);
  const [first, second] = [...host.querySelectorAll<HTMLElement>('.dl-list-card-entry')];
  const style = getComputedStyle(first!);

  expect([style.paddingTop, style.paddingLeft]).to.deep.equal([
    tokenOf('padding-top', '--space-related'),
    tokenOf('padding-left', '--space-component'),
  ]);
  expect(style.rowGap).to.equal(tokenOf('row-gap', '--space-related'));
  expect(getComputedStyle(second!).borderTopWidth, 'the list draws the hairline before the second entry')
    .to.equal(tokenOf('width', '--size-hairline'));
  expect(getComputedStyle(first!).borderTopWidth).to.equal('0px');
});

it('stacks a field\'s label or legend over its control by one gap, and sets its error line at the detail size, not the caption size', () => {
  const host = document.createElement('div');
  host.style.width = '120px';
  host.innerHTML = '<label class="dl-field"><span class="dl-field-label">Endpoint</span><input class="dl-input"></label>'
    + '<fieldset class="dl-field"><legend class="dl-field-label">Mode</legend><input class="dl-input"></fieldset>'
    + '<p class="dl-field-error">Refused.</p>';
  document.body.append(host);
  const [label, fieldset, legend, error] = ['label.dl-field', 'fieldset', 'legend', 'p']
    .map((selector) => host.querySelector(selector)!);
  const box = (node: Element) => node.getBoundingClientRect();
  const gap = Number.parseFloat(tokenOf('padding-left', '--space-inline'));

  expect(getComputedStyle(label!).display).to.equal('grid');
  expect(box(label!.querySelector('input')!).top - box(label!.querySelector('span')!).bottom, 'the label stands the gap over its control')
    .to.be.closeTo(gap, 1);
  expect(box(fieldset!.querySelector('input')!).top - box(legend!).bottom, 'a legend is not a grid item, and stands the same gap over its control')
    .to.be.closeTo(gap, 1);
  expect(box(label!.querySelector('input')!).width, 'a field never widens past what holds it').to.be.at.most(120);
  expect(box(fieldset!.querySelector('input')!).width).to.be.at.most(120);
  expect(getComputedStyle(label!.querySelector('span')!).color).to.equal(tokenOf('color', '--color-text-muted'));
  expect(getComputedStyle(label!.querySelector('span')!).fontSize).to.equal(tokenOf('font-size', '--font-size-caption'));
  expect(getComputedStyle(legend!).fontSize, 'a legend is a label').to.equal(tokenOf('font-size', '--font-size-caption'));
  expect([getComputedStyle(fieldset!).display, getComputedStyle(fieldset!).borderTopWidth]).to.deep.equal(['grid', '0px']);
  expect(getComputedStyle(error!).color).to.equal(tokenOf('color', '--color-danger'));
  expect(getComputedStyle(error!).fontSize).to.equal(tokenOf('font-size', '--font-size-detail'));
  expect(getComputedStyle(error!).marginBottom).to.equal('0px');
});

it('keeps a field\'s label on its control when a taller neighbour stretches its row', () => {
  const host = document.createElement('div');
  host.style.cssText = 'display: grid; grid-template-columns: 1fr 1fr; width: 300px';
  host.innerHTML = '<label class="dl-field"><span class="dl-field-label">Short</span><input class="dl-input"></label>'
    + '<fieldset class="dl-field"><legend class="dl-field-label">Tall</legend><div style="height: 120px"></div></fieldset>';
  document.body.append(host);
  const [field, neighbour] = host.querySelectorAll('.dl-field');
  const [label, input] = [field!.querySelector('span')!, field!.querySelector('input')!];

  expect(neighbour!.getBoundingClientRect().height, 'the row is stretched').to.be.greaterThan(field!.getBoundingClientRect().height - 1);
  expect(field!.getBoundingClientRect().height).to.equal(neighbour!.getBoundingClientRect().height);
  expect(input.getBoundingClientRect().top - label.getBoundingClientRect().bottom, 'the control stands the inline gap under its label')
    .to.be.closeTo(Number.parseFloat(tokenOf('padding-left', '--space-inline')), 1);
});

it('rings a focused button and a focused field with the focus ring, the field\'s inside its own box', async () => {
  const host = document.createElement('div');
  host.innerHTML = '<button class="dl-btn" type="button">Go</button><input class="dl-input" aria-label="Name">'
    + '<textarea class="dl-dialog-input" aria-label="Notes"></textarea>';
  document.body.append(host);
  const [button, input, textarea] = [...host.children] as HTMLElement[];
  await keyboardModality();

  for (const [control, offset] of [[button!, '2px'], [input!, '-2px'], [textarea!, '-2px']] as const) {
    control.focus();
    expect(document.activeElement === control).to.equal(true);
    expect(control.matches(':focus-visible')).to.equal(true);
    const ring = getComputedStyle(control);
    expect([ring.outlineStyle, ring.outlineWidth, ring.outlineOffset]).to.deep.equal(['solid', '2px', offset]);
    expect(ring.outlineColor).to.equal(tokenOf('color', '--focus-ring-color'));
  }
});

it('makes a chip the control height each way and reaches it from a text action without growing the line, whatever the ladder says', () => {
  const host = document.createElement('div');
  host.style.cssText = 'padding: 60px; width: 300px';
  host.innerHTML = '<label class="dl-chip"><input type="radio" name="size">Daily</label>'
    + '<label class="dl-chip"><input type="radio" name="size">On</label>'
    + '<p class="dl-note">Some words <button class="dl-text-action" type="button">Retry</button> more words</p>';
  document.body.append(host);
  const [chip, short] = host.querySelectorAll('label');
  const action = host.querySelector('button')!;
  const size = (token: string): number => Number.parseFloat(tokenOf('height', token));
  const line = host.querySelector('p')!;
  const at = (x: number, y: number): Element | null => document.elementFromPoint(x, y);

  for (const ladder of ['34px', '44px']) {
    // The product states the ladder (it raises --size-button below 1200px); the primitives read it.
    host.style.setProperty('--size-button', ladder);
    const reach = Number.parseFloat(ladder);
    const box = action.getBoundingClientRect();
    const [middle, above, below] = [box.left + box.width / 2, box.top, box.bottom];
    expect(chip!.getBoundingClientRect().height, `a chip is ${ladder} tall`).to.be.at.least(reach);
    expect(short!.getBoundingClientRect().width, `and a short one is ${ladder} wide`).to.be.at.least(reach);
    expect(box.height, 'the action keeps the caption line and the target floor').to.be.closeTo(size('--size-target-min'), 0.5);
    expect(line.getBoundingClientRect().height, 'and the line is not made taller').to.be.at.most(size('--size-target-min') + 8);
    const lack = (reach - box.height) / 2;
    expect(at(middle, above - lack + 1), `${ladder}: a tap just above the words lands on the action`).to.equal(action);
    expect(at(middle, below + lack - 1), `${ladder}: and just below`).to.equal(action);
    expect(at(middle, above - lack - 3), `${ladder}: beyond the ladder it does not`).not.to.equal(action);
  }
});

it('draws a refused field\'s border in the danger colour, for either field class', () => {
  const host = document.createElement('div');
  host.innerHTML = '<input class="dl-input" aria-label="One"><input class="dl-input" aria-label="Two" aria-invalid="true">'
    + '<textarea class="dl-dialog-input" aria-label="Three" aria-invalid="true"></textarea>'
    + '<input class="dl-input" aria-label="Four" aria-invalid="false">';
  document.body.append(host);
  const [plain, invalid, notes, valid] = [...host.children].map((field) => getComputedStyle(field).borderTopColor);

  expect(plain).to.equal(tokenOf('border-top-color', '--color-border-subtle'));
  expect(invalid).to.equal(tokenOf('border-top-color', '--color-danger'));
  expect(notes, 'the dialog field too').to.equal(invalid);
  expect(valid, 'aria-invalid=false is not refused').to.equal(plain);
});

it('sizes a textarea of either field class as a field of rows, not as a single-line control', () => {
  const host = document.createElement('div');
  host.innerHTML = '<textarea class="dl-input" aria-label="One"></textarea><textarea class="dl-dialog-input" aria-label="Two"></textarea>'
    + '<input class="dl-input" aria-label="Three">';
  document.body.append(host);
  const [one, two, three] = [...host.children].map((node) => node.getBoundingClientRect().height);

  expect(one, 'two lines at least').to.be.at.least(2 * Number.parseFloat(tokenOf('height', '--size-button')));
  expect(two).to.be.closeTo(one, 0.5);
  expect(three, 'a single-line field is the control height').to.equal(Number.parseFloat(tokenOf('height', '--size-button')));
  expect(getComputedStyle(host.children[0]!).resize).to.equal('vertical');
});

/** A picker of three choices, `b` chosen, beside a button outside it, recording what it says. */
function pickerOf(value = 'b') {
  const outside = document.createElement('button');
  outside.textContent = 'Outside';
  const picker = document.createElement('dl-picker') as DlPicker;
  picker.setAttribute('value', value);
  picker.innerHTML = '<button type="button" data-picker-trigger>Choose</button>'
    + '<div class="dl-popover dl-anchored" data-picker-panel role="dialog" aria-label="Pick one">'
    + [['a', 'Alpha'], ['b', 'Beta'], ['c', 'Gamma']].map(([each, name]) => `<button type="button" class="dl-popover-item" value="${each}">`
      + `<span class="dl-popover-radio"></span>${name}</button>`).join('')
    + '<input type="text" aria-label="New choice"></div>';
  document.body.append(picker, outside);
  const changes: string[] = [];
  picker.addEventListener('dl-picker-change', (event: CustomEvent<PickerChangeDetail>) => { changes.push(event.detail.value); });
  const trigger = picker.querySelector<HTMLButtonElement>('[data-picker-trigger]')!;
  const panel = picker.querySelector<HTMLElement>('[data-picker-panel]')!;
  const [a, b, c] = [...picker.querySelectorAll<HTMLButtonElement>('.dl-popover-item')];
  const input = picker.querySelector('input')!;
  return {picker, trigger, panel, a: a!, b: b!, c: c!, input, outside, changes};
}

const press = (target: HTMLElement, key: string, init: KeyboardEventInit = {}): KeyboardEvent => {
  const event = new KeyboardEvent('keydown', {key, bubbles: true, cancelable: true, ...init});
  target.dispatchEvent(event);
  return event;
};

it('owns the picker\'s trigger and panel state, and says which choice is current', () => {
  const {picker, trigger, panel, a, b, c} = pickerOf();

  expect(trigger.getAttribute('aria-haspopup'), 'the panel\'s role').to.equal('dialog');
  expect(trigger.getAttribute('aria-controls')).to.equal(panel.id);
  expect(panel.id, 'the element gives a panel without an id one').to.match(/^dl-picker-panel-\d+$/);
  expect([trigger.getAttribute('aria-expanded'), panel.hidden, picker.hasAttribute('open')]).to.deep.equal(['false', true, false]);
  expect([a, b, c].map((choice) => choice.getAttribute('aria-current'))).to.deep.equal([null, 'true', null]);
  expect([a, b, c].map((choice) => choice.hasAttribute('aria-pressed')), 'a single choice is not a toggle').to.deep.equal([false, false, false]);

  trigger.click();
  expect([trigger.getAttribute('aria-expanded'), panel.hidden, picker.hasAttribute('open')]).to.deep.equal(['true', false, true]);
  expect(document.activeElement === b, 'focus enters on the chosen choice').to.equal(true);
  expect(getComputedStyle(panel).position, 'the panel is anchored to the picker').to.equal('absolute');

  picker.value = 'c';
  expect([a, b, c].map((choice) => choice.getAttribute('aria-current'))).to.deep.equal([null, null, 'true']);
});

it('states which choice is current for a choice the owner draws later', async () => {
  const {panel} = pickerOf('d');
  const late = document.createElement('button');
  late.className = 'dl-popover-item';
  late.value = 'd';
  panel.append(late);
  await new Promise((resolve) => queueMicrotask(() => { resolve(undefined); }));
  expect(late.getAttribute('aria-current')).to.equal('true');
});

it('opens on the chosen choice from the arrows on its trigger, and the last from ArrowUp', () => {
  const {picker, trigger, b, c} = pickerOf();

  trigger.focus();
  expect(press(trigger, 'ArrowDown').defaultPrevented).to.equal(true);
  expect([picker.open, document.activeElement]).to.deep.equal([true, b]);
  picker.close(true);
  press(trigger, 'ArrowUp');
  expect(document.activeElement === c, 'ArrowUp opens on the last choice').to.equal(true);
});

it('moves among the choices with the roving keys and leaves a field inside the panel its own', () => {
  const {a, b, c, input} = pickerOf();
  b.parentElement!.parentElement!.querySelector<HTMLButtonElement>('[data-picker-trigger]')!.click();

  press(b, 'ArrowDown');
  expect(document.activeElement === c).to.equal(true);
  press(c, 'ArrowDown');
  expect(document.activeElement === a, 'it wraps').to.equal(true);
  press(a, 'End');
  expect(document.activeElement === c).to.equal(true);
  press(c, 'a');
  expect(document.activeElement === a, 'typeahead reads the label').to.equal(true);

  input.focus();
  expect(press(input, 'Home').defaultPrevented, 'a field keeps its caret keys').to.equal(false);
  expect(document.activeElement === input).to.equal(true);
  press(input, 'ArrowUp');
  expect(document.activeElement === c, 'the arrows leave it for the choices').to.equal(true);
});

/** A picker at `offset` px down a 200px scrolling box, inside a bordered card that does not clip. */
function pickerInBox(offset: number) {
  const box = document.createElement('div');
  box.style.cssText = 'height: 200px; overflow-y: auto; margin: 20px';
  const card = document.createElement('div');
  card.style.cssText = `border: 1px solid; padding: ${offset}px 8px 8px`;
  const picker = document.createElement('dl-picker') as DlPicker;
  picker.setAttribute('value', 'a');
  picker.innerHTML = '<button type="button" data-picker-trigger>Choose</button>'
    + '<div class="dl-popover dl-anchored" data-picker-panel role="dialog" aria-label="Pick one">'
    + Array.from({length: 12}, (_, index) => `<button type="button" class="dl-popover-item" value="${index ? `v${index}` : 'a'}">`
      + `<span class="dl-popover-radio"></span>Choice ${index}</button>`).join('') + '</div>';
  card.append(picker);
  box.append(card);
  document.body.append(box);
  return {box, card, picker, panel: picker.querySelector<HTMLElement>('[data-picker-panel]')!, trigger: picker.querySelector<HTMLElement>('button')!};
}

it('opens below its trigger where the scroll container has room, and scrolls nothing but its own panel to the chosen choice', () => {
  const {box, card, picker, panel} = pickerInBox(0);
  picker.value = 'v11';
  picker.show();
  const [at, within] = [panel.getBoundingClientRect(), box.getBoundingClientRect()];

  expect(panel.classList.contains('dl-anchored--above'), 'room below, so it opens below').to.equal(false);
  expect([box.scrollTop, card.scrollTop], 'no ancestor was scrolled to show a choice').to.deep.equal([0, 0]);
  expect(at.bottom, 'bounded to the room it opens into').to.be.at.most(within.bottom);
  expect(panel.scrollTop, 'the panel itself is scrolled to the chosen choice').to.be.greaterThan(0);
  const chosen = panel.querySelector('[value="v11"]')!.getBoundingClientRect();
  expect([chosen.top >= at.top - 0.5, chosen.bottom <= at.bottom + 0.5]).to.deep.equal([true, true]);
});

it('opens upward where the space below cannot hold the panel and the space above has more, and a click on its last choice lands on it', () => {
  const {box, card, picker, panel, trigger} = pickerInBox(150);
  box.scrollTop = box.scrollHeight;
  const before = box.scrollTop;
  picker.show('last');
  const [at, within, from] = [panel.getBoundingClientRect(), box.getBoundingClientRect(), trigger.getBoundingClientRect()];

  expect(panel.classList.contains('dl-anchored--above')).to.equal(true);
  expect([at.top >= within.top, at.bottom <= from.top + 0.5]).to.deep.equal([true, true]);
  expect([box.scrollTop, card.scrollTop], 'nothing around it moved').to.deep.equal([before, 0]);
  const last = panel.querySelector('[value="v11"]')!.getBoundingClientRect();
  expect(document.elementFromPoint((last.left + last.right) / 2, (last.top + last.bottom) / 2) === panel.querySelector('[value="v11"]'), 'the last choice is not cut by the card or the box').to.equal(true);
});

it('closes on Escape from anywhere and gives the trigger focus back, but not on the Escape of an IME composition', () => {
  const {picker, trigger, input, outside} = pickerOf();
  trigger.click();
  input.focus();

  for (const composing of [{isComposing: true}, {keyCode: 229}]) {
    expect(press(input, 'Escape', composing).defaultPrevented, 'the composition keeps its key').to.equal(false);
    expect(picker.open).to.equal(true);
  }
  const closing = new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true});
  document.dispatchEvent(closing);
  expect([closing.defaultPrevented, picker.open, document.activeElement]).to.deep.equal([true, false, trigger]);

  // Escape with nothing open is nobody's: the page's own handlers still hear it.
  outside.focus();
  const idle = new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true});
  document.dispatchEvent(idle);
  expect(idle.defaultPrevented).to.equal(false);
});

it('takes the Escape of a modal dialog it stands in before the dialog does, and leaves the next one to it', async () => {
  const {picker, trigger} = pickerOf();
  const dialog = document.createElement('dialog');
  document.body.append(dialog);
  dialog.append(picker);
  dialog.showModal();
  try {
    trigger.click();
    expect(picker.open).to.equal(true);
    await sendKeys({press: 'Escape'});
    expect([picker.open, dialog.open, document.activeElement], 'the picker closes first').to.deep.equal([false, true, trigger]);
    await sendKeys({press: 'Escape'});
    expect(dialog.open, 'and the dialog closes on the next').to.equal(false);
  } finally {
    dialog.close();
  }
});

it('raises a change with the chosen value, closes, and returns focus to the trigger, and stays silent for the value it has', () => {
  const {picker, trigger, a, b, panel, changes} = pickerOf();
  trigger.click();

  a.click();
  expect(changes).to.deep.equal(['a']);
  expect([picker.value, a.getAttribute('aria-current'), b.getAttribute('aria-current')]).to.deep.equal(['a', 'true', null]);
  expect([picker.open, panel.hidden, trigger.getAttribute('aria-expanded'), document.activeElement]).to.deep.equal([false, true, 'false', trigger]);

  trigger.click();
  a.click();
  expect(changes, 'choosing what is chosen is no change').to.deep.equal(['a']);
  expect(picker.open).to.equal(false);
});

it('closes for a click outside it and for focus that leaves it, and leaves focus where it went', async () => {
  const {picker, trigger, input, outside} = pickerOf();
  // The click that outside dismissal listens for is armed on the open picker's next task.
  const nextTask = (): Promise<void> => new Promise((resolve) => { setTimeout(resolve, 0); });

  trigger.click();
  await nextTask();
  outside.click();
  expect(picker.open, 'a click outside').to.equal(false);

  trigger.click();
  outside.focus();
  expect([picker.open, document.activeElement], 'focus moving out').to.deep.equal([false, outside]);

  trigger.click();
  await nextTask();
  input.focus();
  input.click();
  expect(picker.open, 'a click inside is not outside').to.equal(true);

  picker.remove();
  expect(picker.open, 'it comes back closed').to.equal(false);
  document.body.append(picker);
  expect(trigger.getAttribute('aria-expanded')).to.equal('false');
  expect(picker.querySelector<HTMLElement>('[data-picker-panel]')!.hidden).to.equal(true);
});

it('toggles on the trigger and ends its document listeners with it', () => {
  const {picker, trigger, outside} = pickerOf();
  trigger.click();
  expect(picker.open).to.equal(true);
  trigger.click();
  expect(picker.open, 'the trigger closes what it opened').to.equal(false);

  const idle = new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true});
  outside.focus();
  document.dispatchEvent(idle);
  expect(idle.defaultPrevented, 'a closed picker holds no Escape').to.equal(false);
});

it('opens menus from their button with one key map', () => {
  const focus = (key: string) => menuButtonFocus(new KeyboardEvent('keydown', {key}));
  expect(['ArrowDown', 'Enter', ' ', 'ArrowUp', 'Escape', 'a'].map(focus))
    .to.deep.equal(['first', 'first', 'first', 'last', null, null]);
});

it('lets a picker field keep its caret keys and typing', () => {
  const picker = document.createElement('div');
  picker.innerHTML = '<button type="button">Alpha</button><button type="button">Beta</button>'
    + '<input type="text" aria-label="New workspace name">';
  document.body.append(picker);
  const [alpha, beta] = [...picker.querySelectorAll<HTMLButtonElement>('button')];
  const input = picker.querySelector('input')!;
  const roam = (name: string): boolean => {
    const event = new KeyboardEvent('keydown', {key: name, bubbles: true, cancelable: true});
    input.focus();
    input.dispatchEvent(event);
    return rovingFocusKeydown(event, [alpha!, beta!]);
  };

  expect(roam('Home')).to.equal(false);
  expect(document.activeElement === input).to.equal(true);
  expect(roam('b')).to.equal(false);
  expect(document.activeElement === input).to.equal(true);
  expect(roam('ArrowDown')).to.equal(true);
  expect(document.activeElement === alpha, 'the arrows leave the field for the choices').to.equal(true);
});

it('emits normalized input and commit events for keyboard resizing', () => {
  const split = document.createElement('dl-split-layout');
  split.setAttribute('orientation', 'horizontal');
  split.setAttribute('primary', 'start');
  split.setAttribute('size', '150');
  split.setAttribute('min', '100');
  split.setAttribute('max', '200');
  split.style.cssText = 'display:block;width:500px;height:160px';
  split.innerHTML = '<div slot="start">Start</div><div slot="end">End</div>';
  document.body.append(split);

  const input: number[] = [];
  const change: number[] = [];
  split.addEventListener('dl-split-input', (event) => input.push(event.detail.position));
  split.addEventListener('dl-split-change', (event) => change.push(event.detail.position));
  split.divider.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowRight', bubbles: true}));
  split.divider.dispatchEvent(new KeyboardEvent('keydown', {key: 'End', bubbles: true}));

  expect(input).to.deep.equal([160, 200]);
  expect(change).to.deep.equal([160, 200]);
  expect(split.size).to.equal(200);
  expect(split.divider.getAttribute('aria-valuenow')).to.equal('200');
  expect(split.divider.getAttribute('aria-orientation')).to.equal('vertical');
});

it('names its separator with the label its owner gives it, and follows a change', () => {
  const split = document.createElement('dl-split-layout');
  split.setAttribute('label', 'Resize the list');
  document.body.append(split);
  expect(split.divider.getAttribute('aria-label')).to.equal('Resize the list');

  split.setAttribute('label', 'Resize the panel');
  expect(split.divider.getAttribute('aria-label')).to.equal('Resize the panel');
});

it('reflects normalized bounds through size and separator ARIA', () => {
  const split = document.createElement('dl-split-layout');
  split.size = 500;
  split.min = 100;
  split.max = 200;
  split.style.cssText = 'display:block;width:500px;height:160px';
  document.body.append(split);

  expect(split.size).to.equal(200);
  expect(split.divider.getAttribute('aria-valuenow')).to.equal('200');
  split.max = 50;
  expect(split.size).to.equal(100);
  expect(split.divider.getAttribute('aria-valuemax')).to.equal('100');
  expect(split.divider.getAttribute('aria-valuenow')).to.equal('100');

  split.max = 1_000;
  split.size = 900;
  expect(split.size).to.equal(499);
  expect(split.divider.getAttribute('aria-valuemax')).to.equal('499');
  split.removeAttribute('max');
  expect(split.divider.getAttribute('aria-valuemax')).to.equal('499');

  split.size = 0;
  expect(split.divider.hasAttribute('role')).to.equal(false);
  expect(split.divider.getAttribute('aria-hidden')).to.equal('true');
  expect(split.divider.hasAttribute('aria-valuenow')).to.equal(false);
});

it('emits live and commit pixels for pointer resizing', () => {
  const split = document.createElement('dl-split-layout');
  split.primary = 'end';
  split.size = 150;
  split.min = 100;
  split.max = 220;
  split.style.cssText = 'display:block;width:500px;height:160px';
  split.innerHTML = '<div slot="start">Start</div><div slot="end">End</div>';
  document.body.append(split);
  const input: number[] = [];
  const change: number[] = [];
  split.addEventListener('dl-split-input', (event) => input.push(event.detail.position));
  split.addEventListener('dl-split-change', (event) => change.push(event.detail.position));

  split.divider.dispatchEvent(new PointerEvent('pointerdown', {
    bubbles: true,
    button: 0,
    clientX: 400,
    pointerId: 7,
  }));
  split.divider.dispatchEvent(new PointerEvent('pointermove', {clientX: 380, pointerId: 7}));
  split.divider.dispatchEvent(new PointerEvent('pointerup', {clientX: 380, pointerId: 7}));

  expect(input).to.deep.equal([170]);
  expect(change).to.deep.equal([170]);
  expect(split.size).to.equal(170);
});

it('keeps the divider above a high z-index slotted pane', () => {
  const split = document.createElement('dl-split-layout');
  split.primary = 'start';
  split.size = 200;
  split.style.cssText = 'display:block;width:500px;height:160px';
  split.innerHTML = '<div slot="start" style="z-index:120;position:absolute;inset:0"></div><div slot="end"></div>';
  document.body.append(split);
  const box = split.divider.getBoundingClientRect();
  const y = box.top + 40;
  const center = split.shadowRoot?.elementFromPoint(box.left + Math.max(box.width / 2, 0.5), y);
  const overlap = split.shadowRoot?.elementFromPoint(box.left - 4, y);
  expect(center === split.divider, `center=${center?.nodeName}`).to.equal(true);
  expect(overlap === split.divider, `overlap=${overlap?.nodeName}.${(overlap as HTMLElement | null)?.id}`).to.equal(true);
});

it('lets a product owner raise one isolated pane for an overlay', () => {
  const split = document.createElement('dl-split-layout');
  split.style.cssText = [
    'display:block',
    'width:500px',
    'height:160px',
    '--split-start-layer:2',
  ].join(';');
  split.innerHTML = '<div slot="start"></div><div slot="end"></div>';
  document.body.append(split);

  const start = split.shadowRoot?.querySelector<HTMLElement>('#start');
  const end = split.shadowRoot?.querySelector<HTMLElement>('#end');
  expect(getComputedStyle(start!).zIndex).to.equal('2');
  expect(getComputedStyle(end!).zIndex).to.equal('0');
});

it('mirrors horizontal pointer and keyboard direction under RTL', () => {
  const split = document.createElement('dl-split-layout');
  split.dir = 'rtl';
  split.primary = 'start';
  split.size = 200;
  split.min = 100;
  split.max = 400;
  split.style.cssText = 'display:block;width:500px;height:160px';
  document.body.append(split);

  split.divider.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowLeft'}));
  expect(split.size).to.equal(210);
  split.divider.dispatchEvent(new PointerEvent('pointerdown', {
    button: 0,
    clientX: 200,
    pointerId: 11,
  }));
  split.divider.dispatchEvent(new PointerEvent('pointermove', {clientX: 180, pointerId: 11}));
  split.divider.dispatchEvent(new PointerEvent('pointerup', {clientX: 180, pointerId: 11}));
  expect(split.size).to.equal(230);

  split.primary = 'end';
  split.size = 200;
  split.divider.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowRight'}));
  expect(split.size).to.equal(210);
});

it('owns one active pointer and cancels dragging when disabled', () => {
  const split = document.createElement('dl-split-layout');
  split.size = 200;
  split.min = 100;
  split.max = 400;
  split.style.cssText = 'display:block;width:500px;height:160px';
  document.body.append(split);

  split.divider.dispatchEvent(new PointerEvent('pointerdown', {
    button: 0,
    clientX: 200,
    pointerId: 21,
  }));
  split.divider.dispatchEvent(new PointerEvent('pointermove', {clientX: 250, pointerId: 22}));
  expect(split.size).to.equal(200);
  split.disabled = true;
  split.divider.dispatchEvent(new PointerEvent('pointermove', {clientX: 250, pointerId: 21}));
  expect(split.size).to.equal(200);
});

it('supports end-primary and nested layouts without leaking product state', () => {
  const outer = document.createElement('dl-split-layout');
  outer.primary = 'end';
  outer.size = 180;
  outer.min = 100;
  outer.max = 300;
  outer.style.cssText = 'display:block;width:600px;height:200px';
  const inner = document.createElement('dl-split-layout');
  inner.slot = 'start';
  inner.size = 120;
  inner.min = 80;
  inner.max = 240;
  inner.innerHTML = '<div slot="start">A</div><div slot="end">B</div>';
  const end = document.createElement('div');
  end.slot = 'end';
  outer.append(inner, end);
  document.body.append(outer);

  inner.divider.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowRight'}));
  expect(inner.size).to.equal(130);
  expect(outer.size).to.equal(180);
});

/** One synthetic drag on the divider, the way a pointer reports it. */
function drag(split: HTMLElement & {divider: HTMLDivElement}, from: number, to: number): void {
  split.divider.dispatchEvent(new PointerEvent('pointerdown', {
    bubbles: true, button: 0, clientX: from, pointerId: 11,
  }));
  split.divider.dispatchEvent(new PointerEvent('pointermove', {clientX: to, pointerId: 11}));
  split.divider.dispatchEvent(new PointerEvent('pointerup', {clientX: to, pointerId: 11}));
}

function collapsible(primary: 'start' | 'end' = 'start'): HTMLElement & {
  divider: HTMLDivElement; size: number; min: number;
} {
  const split = document.createElement('dl-split-layout') as HTMLElement & {
    divider: HTMLDivElement; size: number; min: number;
  };
  split.setAttribute('primary', primary);
  split.setAttribute('size', '200');
  split.setAttribute('min', '120');
  split.style.cssText = 'display:block;width:500px;height:160px';
  split.innerHTML = '<div slot="start">Start</div><div slot="end">End</div>';
  document.body.append(split);
  return split;
}

it('snaps a panel the reader drags past the threshold all the way shut', () => {
  const split = collapsible();
  const change: number[] = [];
  split.addEventListener('dl-split-change', (event) => change.push((event as CustomEvent).detail.position));

  // Half of the smallest width is the threshold by default, and dragging the start pane narrower
  // takes it below that: 200 -> -50 is past it, so the panel goes.
  drag(split, 350, 100);
  expect(split.size, 'the panel is shut, not left a sliver wide').to.equal(0);
  expect(split.hasAttribute('data-collapsed'), 'and says so').to.equal(true);
  expect(split.divider.hasAttribute('role'), 'while its divider leaves the tab order').to.equal(false);
  expect(change).to.deep.equal([0]);
});

it('holds a panel near the threshold still, and only brings it back past it', () => {
  const split = collapsible();
  drag(split, 350, 100);
  expect(split.size).to.equal(0);

  // A drag that stays inside the threshold leaves it shut: that is the hysteresis.
  drag(split, 0, 40);
  expect(split.size, 'a nudge inside the threshold is not a decision').to.equal(0);

  drag(split, 0, 80);
  expect(split.size, 'past the threshold it comes back at its smallest width').to.equal(120);
});

it('collapses with Enter and restores the width it had, as the window splitter pattern asks', () => {
  const split = collapsible();
  const change: number[] = [];
  split.addEventListener('dl-split-change', (event) => change.push((event as CustomEvent).detail.position));

  split.divider.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true}));
  expect(split.size, 'Enter collapses it').to.equal(0);
  split.divider.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true}));
  expect(split.size, 'and Enter again restores the width it had, not its smallest').to.equal(200);
  expect(change).to.deep.equal([0, 200]);
});

it('asks its owner for the default width when the divider is double-clicked', () => {
  const split = collapsible();
  const resets: Event[] = [];
  split.addEventListener('dl-split-reset', (event) => resets.push(event));
  split.divider.dispatchEvent(new MouseEvent('dblclick', {bubbles: true}));
  expect(resets.length, 'a reset is a request: the default width belongs to whoever owns the panel').to.equal(1);
});

it('paints the nav-item count pill on the action and danger roles, and keeps it visible under forced colors', async function () {
  const host = document.createElement('nav');
  document.body.append(host);
  render(html`
    <button class="dl-nav-item" type="button" aria-label="Notices, 3 waiting">
      <span class="dl-nav-item-icon">${icon('bell', {size: 'sm'})}</span>
      <span class="dl-nav-item-text"><span class="dl-nav-item-label">Notices</span></span>
      <span class="dl-nav-item-status dl-nav-item-status--count" data-action aria-hidden="true">3</span>
    </button>
    <button class="dl-nav-item" type="button" aria-label="Alerts, 2 waiting">
      <span class="dl-nav-item-icon">${icon('bell', {size: 'sm'})}</span>
      <span class="dl-nav-item-text"><span class="dl-nav-item-label">Alerts</span></span>
      <span class="dl-nav-item-status dl-nav-item-status--count" data-tone="alert" data-alert aria-hidden="true">2</span>
    </button>
  `, host);
  const action = host.querySelector<HTMLElement>('[data-action]')!;
  const alert = host.querySelector<HTMLElement>('[data-alert]')!;

  for (const mode of [null, 'light'] as const) {
    if (mode) document.documentElement.dataset.colorMode = mode;
    else delete document.documentElement.dataset.colorMode;
    expect(getComputedStyle(action).backgroundColor).to.equal(tokenOf('background-color', '--color-action-bg'));
    expect(getComputedStyle(action).color).to.equal(tokenOf('color', '--color-on-action'));
    expect(getComputedStyle(alert).backgroundColor).to.equal(tokenOf('background-color', '--color-danger-bg'));
    expect(getComputedStyle(alert).color).to.equal(tokenOf('color', '--color-on-danger'));
  }
  delete document.documentElement.dataset.colorMode;

  try {
    await emulateMedia({forcedColors: 'active'});
    if (!matchMedia('(forced-colors: active)').matches) this.skip();
    const probe = document.createElement('div');
    probe.style.backgroundColor = 'Highlight';
    probe.style.color = 'HighlightText';
    document.body.append(probe);
    const highlight = getComputedStyle(probe).backgroundColor;
    const highlightText = getComputedStyle(probe).color;
    probe.remove();
    expect(getComputedStyle(action).backgroundColor).to.equal(highlight);
    expect(getComputedStyle(action).color).to.equal(highlightText);
    expect(getComputedStyle(alert).backgroundColor).to.equal(highlight);
    expect(getComputedStyle(alert).color).to.equal(highlightText);
  } finally {
    await emulateMedia({forcedColors: 'none'});
  }
});
