// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The diagrams a model writes, drawn by the real Mermaid through the real renderer: what each kind comes out as,
 *  and that none of it can reach beyond the image. `mermaid.browser.test.ts` holds the renderer's own behaviour
 *  against a stand-in; this file is the one that knows what Mermaid 13 draws. */

import {expect} from '@esm-bundle/chai';
import {contrast, withColorResolver} from '../lib/color.ts';
import {linkStyles} from '../testing/dom.ts';
import {DiagramRenderer} from './mermaid.ts';
import {mermaidLook} from './mermaid-theme.ts';

const FOUNDATIONS = new URL('../design-system/foundations/index.css', import.meta.url).href;

/** One source of each kind the product describes to a reader who cannot see it (the labels in `mermaid.ts`), and
 *  what that reader is told: Mermaid 13 must still report the kind names `diagramLabel` knows. */
const KINDS: ReadonlyArray<readonly [name: string, source: string, described: string]> = [
  ['flowchart', 'flowchart TD\n  A[Start] -->|yes| B{Check}\n  B -->|no| C([Done])\n  subgraph S[Group]\n    D --> E\n  end\n  C --> D', 'Flowchart'],
  ['sequence', 'sequenceDiagram\n  autonumber\n  U->>S: Request\n  S-->>U: Response\n  Note over U,S: A note\n  loop Every minute\n    U->>S: Ping\n  end', 'Sequence diagram'],
  ['class', 'classDiagram\n  class Animal {\n    +String name\n    +eat() void\n  }\n  Animal <|-- Dog', 'Class diagram'],
  ['state', 'stateDiagram-v2\n  [*] --> Idle\n  Idle --> Running : start\n  Running --> [*]', 'State diagram'],
  ['er', 'erDiagram\n  CUSTOMER ||--o{ ORDER : places\n  CUSTOMER {\n    string name\n  }', 'Entity relationship diagram'],
  ['gantt', 'gantt\n  dateFormat YYYY-MM-DD\n  section A\n  One :a1, 2026-01-01, 10d\n  Two :crit, after a1, 5d\n  Now :active, 2026-01-03, 4d', 'Gantt chart'],
  ['pie', 'pie title Share\n  "A" : 40\n  "B" : 30\n  "C" : 20\n  "D" : 10', 'Pie chart'],
  ['mindmap', 'mindmap\n  root((Plan))\n    Alpha\n      One\n    Beta', 'Mind map'],
  ['timeline', 'timeline\n  title History\n  2020 : Founded\n  2021 : Grew : Hired', 'Timeline'],
  ['journey', 'journey\n  title Day\n  section Morning\n    Wake: 3: Me\n    Coffee: 5: Me, Cat', 'User journey'],
  ['gitGraph', 'gitGraph\n  commit\n  branch dev\n  commit\n  checkout main\n  merge dev', 'Git graph'],
  ['quadrant', 'quadrantChart\n  title Reach\n  x-axis Low --> High\n  y-axis Low --> High\n  A: [0.3, 0.6]', 'Diagram'],
  ['xychart', 'xychart-beta\n  x-axis [jan, feb]\n  y-axis "Revenue" 0 --> 100\n  bar [20, 50]\n  line [30, 40]', 'Diagram'],
  ['requirement', 'requirementDiagram\n  requirement r1 {\n    id: 1\n    text: the text\n    risk: high\n    verifymethod: test\n  }', 'Diagram'],
  ['c4', 'C4Context\n  Person(u, "User")\n  System(s, "System")\n  Rel(u, s, "Uses")', 'Diagram'],
  ['block', 'block-beta\n  columns 2\n  a b', 'Diagram'],
  ['architecture', 'architecture-beta\n  group api(cloud)[API]\n  service db(database)[DB] in api\n  service srv(server)[Server] in api\n  db:L -- R:srv', 'Diagram'],
  ['sankey', 'sankey-beta\nA,B,10\nA,C,5\nB,D,8', 'Diagram'],
  ['kanban', 'kanban\n  todo[Todo]\n    t1[Task one]\n  doing[Doing]\n    t2[Task two]', 'Diagram'],
];

const originalCreateObjectURL = URL.createObjectURL;
const originalColorMode = document.documentElement.getAttribute('data-color-mode');
let unlinkStyles: () => void;
let shown: Blob[];

before(async () => { unlinkStyles = await linkStyles([FOUNDATIONS]); });
after(() => { unlinkStyles(); });

beforeEach(() => {
  shown = [];
  URL.createObjectURL = (object) => {
    shown.push(object as Blob);
    return originalCreateObjectURL(object);
  };
});

afterEach(() => {
  URL.createObjectURL = originalCreateObjectURL;
  if (originalColorMode === null) document.documentElement.removeAttribute('data-color-mode');
  else document.documentElement.setAttribute('data-color-mode', originalColorMode);
  document.body.replaceChildren();
});

const GOOD = 'flowchart LR\n  A --> B';

/** Poll until `predicate` holds; Mermaid loads a chunk per kind, which takes real time. */
async function until(predicate: () => boolean, milliseconds = 20000): Promise<void> {
  const end = Date.now() + milliseconds;
  while (!predicate()) {
    if (Date.now() > end) throw new Error('condition did not become true');
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
}

function mountSources(...sources: string[]): HTMLElement {
  const host = document.createElement('div');
  for (const source of sources) {
    const pre = document.createElement('pre');
    pre.className = 'mermaid-source';
    pre.textContent = source;
    host.append(pre);
  }
  document.body.append(host);
  return host;
}

/** Draw `source` in `mode` with the real Mermaid: the SVG its <img> was given, and the image. */
async function drawn(source: string, mode: 'dark' | 'light' = 'dark'): Promise<{svg: string; img: HTMLImageElement}> {
  document.documentElement.dataset.colorMode = mode;
  const host = mountSources(source);
  new DiagramRenderer().render(host);
  await until(() => host.querySelector('figure.mermaid-figure img') !== null);
  return {svg: await shown.at(-1)!.text(), img: host.querySelector('figure.mermaid-figure img') as HTMLImageElement};
}

/** Whether `source` stays as source: it is drawn first, and a diagram after it, so that the draw is known to have run. */
async function staysSource(source: string): Promise<boolean> {
  const host = mountSources(source, GOOD);
  new DiagramRenderer().render(host);
  await until(() => host.querySelector('figure.mermaid-figure') !== null);
  return host.querySelectorAll('pre.mermaid-source').length === 1
    && host.querySelector('pre.mermaid-source')?.textContent === source;
}

function xml(svg: string): Document {
  const doc = new DOMParser().parseFromString(svg, 'image/svg+xml');
  expect(doc.querySelector('parsererror') === null, 'the SVG is well-formed').to.equal(true);
  return doc;
}

describe('every kind a model writes', function () {
  this.timeout(30000);

  for (const mode of ['dark', 'light'] as const) {
    for (const [name, source, described] of KINDS) {
      it(`${name} is drawn in the ${mode} mode, in the design system's colors, and holds nothing that reaches out`, async () => {
        const {svg, img} = await drawn(source, mode);
        const doc = xml(svg);

        expect(doc.documentElement.localName).to.equal('svg');
        expect(img.alt).to.equal(described);

        // The look is the page's: the node fill of this mode is in the drawing, written out as a literal.
        const look = mermaidLook(mode);
        expect(look.themeVariables?.primaryColor).to.match(/^#[0-9a-f]{6}$/);
        expect(svg).to.not.contain('var(--');
        expect(svg).to.not.contain('color-mix(');

        // Nothing in it runs, embeds a page or a style sheet, or points outside the image.
        for (const tag of ['script', 'foreignObject', 'style', 'image', 'iframe', 'object', 'embed']) {
          expect(doc.querySelectorAll(tag).length, `<${tag}>`).to.equal(0);
        }
        for (const element of doc.querySelectorAll('*')) {
          for (const attribute of element.attributes) {
            expect(attribute.name.startsWith('on'), `${element.localName} ${attribute.name}`).to.equal(false);
            if (attribute.name === 'href' || attribute.name.endsWith(':href')) {
              expect(attribute.value.startsWith('#'), `${element.localName} ${attribute.name}=${attribute.value}`).to.equal(true);
            }
          }
        }
        expect(svg).to.not.match(/https?:\/\/(?!www\.w3\.org\/)/);
      });
    }
  }

  it('paints a flowchart node with the node color of the mode, and a different one in the other mode', async () => {
    const dark = await drawn(KINDS[0][1], 'dark');
    const light = await drawn(KINDS[0][1], 'light');
    document.documentElement.dataset.colorMode = 'dark';
    const darkFill = mermaidLook('dark').themeVariables?.primaryColor;
    document.documentElement.dataset.colorMode = 'light';
    const lightFill = mermaidLook('light').themeVariables?.primaryColor;

    expect(darkFill).to.not.equal(lightFill);
    expect(dark.svg).to.contain(`fill="${darkFill}"`);
    expect(light.svg).to.contain(`fill="${lightFill}"`);
  });

  it('draws the diagram text in the page body font, not Mermaid\'s own', async () => {
    const result = await drawn(KINDS[0][1]);
    const family = xml(result.svg).documentElement.getAttribute('font-family') ?? '';

    expect(family).to.equal(getComputedStyle(document.documentElement).getPropertyValue('--font-body').replace(/\s+/g, ' ').trim());
    expect(family).to.not.match(/arimo/i);
  });
});

describe('what Mermaid 13 no longer carries, or no longer lets through', function () {
  this.timeout(30000);

  it('gives a link no way out: the words stay, the link does not', async () => {
    const result = await drawn([
      'flowchart LR',
      '  A[Doc] --> B[Site]',
      '  click A "https://example.com/a" "tip"',
      '  click B "/relative/path"',
      '  C["<a href=\'https://example.org/x\'>inline link</a>"] --> D["[md link](https://example.net/y)"]',
    ].join('\n'));
    const doc = xml(result.svg);

    expect(doc.querySelectorAll('[href], [*|href]').length).to.equal(0);
    expect(doc.documentElement.textContent).to.contain('Doc');
    expect(doc.documentElement.textContent).to.contain('Site');
    expect(doc.documentElement.textContent).to.contain('inline link');
  });

  it('shows markup in a label as the words it is, never as an element', async () => {
    const result = await drawn('flowchart LR\n  A["<script>alert(1)</script><img src=x onerror=alert(1)>"]');
    const doc = xml(result.svg);

    expect(doc.querySelectorAll('script, img, foreignObject').length).to.equal(0);
    expect(doc.documentElement.textContent).to.contain('<script>');
  });

  it('draws a layout that needs the ELK plugin with the built-in one, and does not fail', async () => {
    const elk = await drawn('---\nconfig:\n  layout: elk\n---\nflowchart LR\n  A --> B --> C');
    const header = await drawn('flowchart-elk TD\n  A --> B');

    expect(xml(elk.svg).querySelectorAll('g.node').length).to.equal(3);
    expect(xml(header.svg).querySelectorAll('g.node').length).to.equal(2);
  });

  it('draws the hand-drawn look as the plain diagram, and does not fail', async () => {
    const result = await drawn('---\nconfig:\n  look: handDrawn\n---\nflowchart LR\n  A --> B');

    expect(xml(result.svg).querySelectorAll('g.node').length).to.equal(2);
  });

  it('keeps the readable source for a diagram it cannot parse, and for a kind it does not know', async () => {
    expect(await staysSource('flowchart TD\n A --> ')).to.equal(true);
    expect(await staysSource('notADiagram\n a b c')).to.equal(true);
  });
});

describe('what an image is told of its size', function () {
  this.timeout(30000);

  it('is the size the diagram was drawn at, which a diagram narrower than its column keeps', async () => {
    const {svg, img} = await drawn(KINDS[0][1]);
    const viewBox = xml(svg).documentElement.getAttribute('viewBox')!.split(/\s+/).map(Number);

    expect(Number(img.getAttribute('width'))).to.equal(Math.round(viewBox[2]));
    expect(Number(img.getAttribute('height'))).to.equal(Math.round(viewBox[3]));
  });
});

describe('what an author colors', function () {
  this.timeout(30000);

  const AUTHOR = [
    'flowchart LR',
    '  A[Pink]:::pink --> B[BlackOnBlack]:::dark --> C[WhiteOnly]:::white',
    '  D[BlackOnly]:::black --> E[WhiteOnWhite]:::bad',
    '  subgraph S[Group]',
    '    F[inner]',
    '  end',
    '  style S fill:#ffff00,color:#ffffff',
    '  classDef pink fill:#ff99ff,stroke:#333,stroke-width:4px',
    '  classDef dark fill:#000000,color:#000000',
    '  classDef white color:#ffffff',
    '  classDef black color:#000000',
    '  classDef bad fill:#ffffff,color:#ffffff',
  ].join('\n');

  /** The contrast of each text of a node or a subgraph against the shape it sits on, as the image holds it. */
  function readings(svg: string): Array<{label: string; ratio: number; fill: string}> {
    const doc = xml(svg);
    return withColorResolver((resolve) => [...doc.querySelectorAll('g.node, g.cluster')].flatMap((group) => {
      const shape = group.querySelector('rect, path, polygon')!;
      const text = group.querySelector('text')!;
      let fill = text.getAttribute('fill');
      for (let element = text.parentElement; fill === null && element; element = element.parentElement) fill = element.getAttribute('fill');
      return [{
        label: text.textContent ?? '',
        ratio: contrast(resolve(fill!)!, resolve(shape.getAttribute('fill')!)!),
        fill: shape.getAttribute('fill')!,
      }];
    }));
  }

  for (const mode of ['dark', 'light'] as const) {
    it(`keeps the colors an author chose and reads every text on them, in the ${mode} mode`, async () => {
      const {svg} = await drawn(AUTHOR, mode);
      const found = readings(svg);

      expect(found.length).to.be.at.least(7);
      for (const {label, ratio} of found) expect(ratio, `${label} on its fill`).to.be.at.least(4.5);
      // The author's fills are still the author's.
      const fills = found.map(({fill}) => fill);
      for (const fill of ['#ff99ff', '#000000', '#ffffff', '#ffff00']) expect(fills, fill).to.include(fill);
    });
  }

  for (const mode of ['dark', 'light'] as const) {
    it(`reads the messages on a background an author laid behind them, in the ${mode} mode`, async () => {
      const {svg} = await drawn([
        'sequenceDiagram',
        '  A->>B: outside',
        '  rect rgb(255, 255, 200)',
        '  A->>B: on pale yellow',
        '  end',
        '  rect rgb(0, 0, 60)',
        '  B->>A: on navy',
        '  end',
      ].join('\n'), mode);
      const doc = xml(svg);
      const [pale, navy] = [...doc.querySelectorAll('g.rects > rect')].map((rect) => rect.getAttribute('fill')!);
      const onBackground = (word: string): string => [...doc.querySelectorAll('g.message')]
        .find((message) => message.textContent?.includes(word))!.querySelector('text')!.getAttribute('fill')!;

      withColorResolver((resolve) => {
        expect(contrast(resolve(onBackground('pale'))!, resolve(pale)!)).to.be.at.least(4.5);
        expect(contrast(resolve(onBackground('navy'))!, resolve(navy)!)).to.be.at.least(4.5);
      });
    });
  }
});

describe('the diagram kinds the design system now colors', function () {
  this.timeout(30000);

  it('draws a C4 element in the data color of its kind, with text that reads on it', async () => {
    const {svg} = await drawn('C4Container\n  Person(u, "User")\n  System_Ext(s, "Pay")\n  Container(w, "Web", "React")', 'dark');
    document.documentElement.dataset.colorMode = 'dark';
    const v = mermaidLook('dark').themeVariables!;

    expect(svg).to.contain(`fill="${String(v.c4PersonColor)}"`);
    expect(svg).to.contain(`fill="${String(v.c4ContainerColor)}"`);
    expect(svg).to.contain(`fill="${String(v.c4ExternalColor)}"`);
    expect(svg).to.not.contain('#08427b').and.to.not.contain('#1168bd');
  });

  it('draws architecture edges and group borders as hairlines, in the outline color', async () => {
    const {svg} = await drawn(KINDS.find(([name]) => name === 'architecture')![1], 'dark');
    document.documentElement.dataset.colorMode = 'dark';
    const v = mermaidLook('dark').themeVariables!;

    expect(svg).to.contain(`stroke="${String(v.archEdgeColor)}"`);
    expect(svg).to.contain(`stroke-width="${String(v.archEdgeWidth)}"`);
  });
});
