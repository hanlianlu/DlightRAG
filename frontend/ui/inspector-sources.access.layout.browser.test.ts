// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** The sources list says how far the Run reached each source, as the product styles draw it: a read-only mark
 *  beside the source's title, in the words of the reader's language, and nothing where the Run kept no record. */

import {expect} from '@esm-bundle/chai';
import type {PresentationSource, SourceAccess} from '../api/conversations.ts';
import {defineDesignSystemElements} from '../design-system/index.ts';
import {setLanguagePreference} from '../i18n/locale.ts';
import {seriousViolations} from '../testing/axe.ts';
import './inspector-sources.ts';
import type {DlInspectorSources} from './inspector-sources.ts';

defineDesignSystemElements();

afterEach(async () => {
  document.body.replaceChildren();
  document.documentElement.removeAttribute('data-theme');
  document.documentElement.removeAttribute('data-color-mode');
  await setLanguagePreference('en');
});

function source(id: string, access?: SourceAccess): PresentationSource {
  return {
    id,
    title: `Source ${id}`,
    sourceUrl: `https://example.test/${id}`,
    downloadUrl: null,
    ...(access === undefined ? {} : {access}),
    chunks: [],
  };
}

async function mount(sources: PresentationSource[]): Promise<DlInspectorSources> {
  const list = document.createElement('dl-inspector-sources') as DlInspectorSources;
  list.style.display = 'block';
  list.style.width = '360px';
  list.sources = sources;
  document.body.append(list);
  await list.updateComplete;
  return list;
}

const marks = (list: DlInspectorSources): (string | undefined)[] => Array.from(
  list.querySelectorAll<HTMLElement>('[data-ref]'),
).map((row) => row.querySelector<HTMLElement>('[data-source-access]')?.textContent?.trim());

it('marks each source with how far the Run reached it, and none that the Run kept no record of', async () => {
  const list = await mount([source('1', 'read'), source('2', 'copied'), source('3', 'excerpt'), source('4')]);

  expect(marks(list)).to.deep.equal(['Read in full', 'Copied', 'Excerpt only', undefined]);
  const mark = list.querySelector<HTMLElement>('[data-source-access="read"]')!;
  expect(mark.classList.contains('dl-tag'), 'the design system\'s tag').to.equal(true);
  expect(mark.title).to.equal('The page itself was opened and read.');
  expect(mark.querySelector('button, a, input') === null).to.equal(true);
  expect(mark.closest('button') === null, 'it is not part of what the toggle is named by').to.equal(true);
  const header = mark.closest<HTMLElement>('[data-source-header]')!;
  const toggle = header.querySelector<HTMLElement>('[data-source-toggle]')!;
  expect(toggle.textContent).to.not.contain('Read in full');
  expect(toggle.compareDocumentPosition(mark) & Node.DOCUMENT_POSITION_FOLLOWING).to.not.equal(0);
});

it('keeps the mark on the row, beside the title and before the actions, in a narrow list', async () => {
  const list = await mount([source('1', 'excerpt')]);
  const header = list.querySelector<HTMLElement>('[data-source-header]')!;
  const mark = header.querySelector<HTMLElement>('[data-source-access]')!;
  const open = header.querySelector<HTMLElement>('a[target="_blank"]')!;

  const row = header.getBoundingClientRect();
  const box = mark.getBoundingClientRect();
  expect(box.right).to.be.at.most(open.getBoundingClientRect().left + 1);
  expect(box.left).to.be.at.least(row.left);
  expect(box.bottom).to.be.at.most(row.bottom + 1);
  expect(box.top).to.be.at.least(row.top - 1);
  expect(getComputedStyle(mark).whiteSpace).to.equal('nowrap');
});

it('says it in Chinese when the reader reads Chinese', async () => {
  await setLanguagePreference('zh');
  const list = await mount([source('1', 'read'), source('2', 'copied'), source('3', 'excerpt')]);

  expect(marks(list)).to.deep.equal(['已读全文', '已复制', '仅摘录']);
  expect(list.querySelector<HTMLElement>('[data-source-access="excerpt"]')!.title)
    .to.equal('只看到了搜索返回的摘录。');
});

for (const mode of ['light', 'dark'] as const) {
  it(`is readable in the ${mode} theme`, async () => {
    document.documentElement.setAttribute('data-theme', mode);
    document.documentElement.setAttribute('data-color-mode', mode);
    const list = await mount([source('1', 'read'), source('2', 'copied'), source('3', 'excerpt')]);

    expect(await seriousViolations(list)).to.deep.equal([]);
  });
}
