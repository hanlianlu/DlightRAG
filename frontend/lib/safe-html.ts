// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

import DOMPurify, {type Config, type UponSanitizeAttributeHook} from 'dompurify';
import {safeImageSrc} from './urls.ts';

// Attributes shared by both profiles. Citation identities use data attributes;
// server-created resource slots use ordinary span classes. Image and Artifact
// intent is rendered by Lit, never admitted as active model-authored HTML.
const BASE_ADD_ATTR = [
  'aria-label',
  'data-chunk',
  'data-ref',
  'download',
  'hidden',
  'role',
  'stroke',
  'stroke-linecap',
  'stroke-linejoin',
  'stroke-width',
  'tabindex',
  'viewBox',
  'x1',
  'x2',
  'y1',
  'y2',
];

// Strict profile — untrusted LLM answer/preview/highlight content. It is the second pass behind
// the server's nh3 allowlist (src/dlightrag/adapters/http/browser/safe_html.py), which emits no
// form controls, no <style> and no style or id attributes; this pass refuses the same, so the page
// stays safe if the server pass ever lets one through:
//  - <style> (HTML or inside an inline <svg>) is document-global CSS: it can hide or overlay the
//    application, or fetch URLs, from answer text;
//  - a form with its controls posts what the reader types to an address the model chose;
//  - an id can shadow one the application looks up by id;
//  - an image on another origin is fetched as soon as it is shown, which tells that site and can carry
//    text out in its address. The server leaves none; this pass drops the address of one regardless.
const LLM_SANITIZE_CONFIG: Config = {
  USE_PROFILES: {html: true, svg: true},
  ALLOW_DATA_ATTR: false,
  ADD_TAGS: ['line', 'polyline'],
  ADD_ATTR: [...BASE_ADD_ATTR],
  FORBID_TAGS: ['style', 'form', 'input', 'textarea', 'select', 'option', 'optgroup'],
  FORBID_ATTR: ['style', 'id', 'srcset', 'background'],
};

/** An address the page would fetch by itself survives only when it is this origin's, or inline image data. */
const keepOwnLoadsOnly: UponSanitizeAttributeHook = (node, event) => {
  const loads = event.attrName === 'src' || event.attrName === 'poster'
    || (node.nodeName.toLowerCase() === 'image' && event.attrName.endsWith('href'));
  if (loads && safeImageSrc(event.attrValue) === '') event.keepAttr = false;
};

export function setSanitizedLlmHtml(element: Element, html: string): void {
  DOMPurify.addHook('uponSanitizeAttribute', keepOwnLoadsOnly);
  try {
    element.innerHTML = DOMPurify.sanitize(html, LLM_SANITIZE_CONFIG) as string;
  } finally {
    DOMPurify.removeHook('uponSanitizeAttribute', keepOwnLoadsOnly);
  }
}

// Mermaid renders untrusted model output into SVG. We display it as an isolated <img> (secure static mode
// already blocks scripts and external references) and sanitize the markup first as defense in depth.
//
// Mermaid 13 draws every label as SVG text, writes every color as an attribute and carries no stylesheet, so a
// diagram needs none of: <foreignObject> (HTML inside SVG), <style> (a document-global rule if the SVG were ever
// inlined) or <image> (a raster the diagram would fetch). And a diagram references nothing outside itself: an
// href that is not a fragment of the same document is dropped. An image is not clickable, so a link in one could
// only ever be followed if the SVG were opened on its own, and then without the `noopener` that links in an
// answer get. Mermaid's own `securityLevel: 'stricter'` already removes absolute links; this pass does not
// depend on it.
const SVG_SANITIZE_CONFIG: Config = {
  USE_PROFILES: {svg: true, svgFilters: true},
  FORBID_TAGS: ['foreignObject', 'script', 'style', 'image'],
  ALLOW_UNKNOWN_PROTOCOLS: false,
};

const SVG_REFERENCES = new Set(['href', 'xlink:href']);

/** A reference survives only when it points into the same document: `#id`. */
const keepFragmentReferencesOnly: UponSanitizeAttributeHook = (_node, event) => {
  if (SVG_REFERENCES.has(event.attrName) && !event.attrValue.trim().startsWith('#')) {
    event.keepAttr = false;
  }
};

export function sanitizeSvg(svg: string): string {
  DOMPurify.addHook('uponSanitizeAttribute', keepFragmentReferencesOnly);
  try {
    return DOMPurify.sanitize(svg, SVG_SANITIZE_CONFIG) as string;
  } finally {
    DOMPurify.removeHook('uponSanitizeAttribute', keepFragmentReferencesOnly);
  }
}
