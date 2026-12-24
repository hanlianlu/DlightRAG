# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Safe HTML fragment rendering for browser-inserted web UI payloads.

One rule covers images, whatever wrote them: no image in a fragment loads from another site. Such a request
tells that site the reader opened the answer, and can carry text out in its address.
"""

import html as html_module
import re
from collections.abc import Mapping
from html.parser import HTMLParser
from urllib.parse import urlparse

import nh3

from dlightrag.engine.network_admission import public_http_url_identity

_ALLOWED_TAGS = {
    "a",
    "abbr",
    "b",
    "blockquote",
    "br",
    "button",
    "caption",
    "cite",
    "code",
    "col",
    "colgroup",
    "dd",
    "del",
    "details",
    "div",
    "dl",
    "dt",
    "em",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "hr",
    "i",
    "img",
    "li",
    "mark",
    "ol",
    "p",
    "pre",
    "s",
    "span",
    "strong",
    "sub",
    "summary",
    "sup",
    "svg",
    "table",
    "tbody",
    "td",
    "tfoot",
    "th",
    "thead",
    "tr",
    "u",
    "ul",
    # SVG shape elements (used by source panel download icons)
    "path",
    "line",
    "polyline",
}

_ALLOWED_ATTRS: dict[str, set[str]] = {
    "*": {
        "class",
        "hidden",
        "id",
        "role",
        "tabindex",
        "title",
        # SVG presentation attributes (download icon, upload icons)
        "d",
        "fill",
        "points",
        "stroke",
        "stroke-linecap",
        "stroke-linejoin",
        "stroke-width",
        "viewbox",
        "viewBox",
        "width",
        "height",
        "x1",
        "x2",
        "y1",
        "y2",
    },
    "a": {"aria-label", "download", "href", "target", "title"},
    "button": {"type"},
    "cite": {"aria-label"},
    "col": {"span"},
    "colgroup": {"span"},
    "img": {"alt", "loading", "src"},
    "td": {"colspan", "rowspan"},
    "th": {"colspan", "rowspan", "scope"},
}
_URL_ATTRS = {"href", "src", "data-src", "data-full-src"}
_DATA_ACTIONS = {
    "filter-source",
    "open-lightbox",
    "open-ref-source",
    "toggle-doc",
}
_ALLOWED_IDS: set[str] = set()
_CLEAN_CONTENT_TAGS = {"iframe", "object", "script", "style", "template"}
_URL_SCHEMES = {"http", "https", "data", "blob"}
_DATA_IMAGE_RE = re.compile(r"^data:image/(?:gif|jpe?g|png|webp);base64,", re.IGNORECASE)
# A browser drops these from anywhere in an address before it reads it.
_IGNORED_IN_URL = str.maketrans("", "", "\t\r\n")


def _is_safe_url(value: str) -> bool:
    candidate = value.strip()
    if not candidate:
        return True
    lowered = candidate.lower()
    if lowered.startswith("/") and not lowered.startswith("//"):
        return True
    if lowered.startswith("data:image/"):
        return bool(_DATA_IMAGE_RE.match(candidate))
    parsed = urlparse(candidate)
    if parsed.scheme == "blob":
        return True
    return parsed.scheme in {"http", "https"}


def _attribute_filter(tag: str, attr: str, value: str) -> str | None:
    lowered = attr.lower()
    if lowered.startswith("on"):
        return None
    if tag == "img" and lowered == "src":
        return value  # _OwnSiteImages decides, and needs the address it is turning into a link.
    if lowered == "id":
        return value if value in _ALLOWED_IDS else None
    if lowered in _URL_ATTRS:
        return value if _is_safe_url(value) else None
    if lowered == "data-action":
        return value if value in _DATA_ACTIONS else None
    if lowered == "target":
        return value if value == "_blank" else None
    return value


class _OwnSiteImages(HTMLParser):
    """Re-emit a sanitised fragment so that every image in it loads from this site.

    An image the Run holds points at the stored copy. Any other outside address becomes a link the reader may
    follow, named by the image's alt text or else the host; inside a link only that name stays. ``data:`` images
    and this site's own paths are left as written, and everything that is not an image is re-emitted verbatim.
    """

    def __init__(self, stored_images: Mapping[str, str]) -> None:
        super().__init__(convert_charrefs=False)
        self._stored_images = stored_images
        self._link_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "img":
            self.parts.append(self._image({name: value or "" for name, value in attrs}))
            return
        if tag == "a":
            self._link_depth += 1
        self.parts.append(self.get_starttag_text() or "")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self._link_depth -= 1
        self.parts.append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    def handle_entityref(self, name: str) -> None:
        self.parts.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self.parts.append(f"&#{name};")

    def _image(self, attrs: dict[str, str]) -> str:
        written = attrs.get("src", "")
        address = written.translate(_IGNORED_IN_URL).strip().replace("\\", "/")
        if address.startswith("//"):
            address = f"https:{address}"
        if _DATA_IMAGE_RE.match(address) or address.startswith("/"):
            return self._load(attrs, address)
        identity = public_http_url_identity(address)
        if identity is not None and (stored := self._stored_images.get(identity)):
            return self._load(attrs, stored)
        try:
            outside = urlparse(address)
            host = outside.hostname or ""
        except ValueError:
            return self._load(attrs, None)
        if outside.scheme not in {"http", "https"}:
            return self._load(attrs, None)
        name = html_module.escape(attrs.get("alt", "").strip() or host)
        if self._link_depth:
            return name
        return (
            f'<a href="{html_module.escape(address)}" class="answer-image-link" '
            f'target="_blank" rel="noopener noreferrer">{name}</a>'
        )

    def _load(self, attrs: dict[str, str], source: str | None) -> str:
        """The image with ``source`` as its address; with none it reads as its alt text."""
        if source == attrs.get("src"):
            return self.get_starttag_text() or ""
        kept = {name: value for name, value in attrs.items() if name != "src"}
        if source is not None:
            kept = {"src": source, **kept}
        written = "".join(f' {name}="{html_module.escape(value)}"' for name, value in kept.items())
        return f"<img{written}>"


def sanitize_html_fragment(html: str, *, stored_images: Mapping[str, str] | None = None) -> str:
    """Sanitize app-rendered HTML before it is inserted via browser innerHTML.

    ``stored_images`` addresses, by URL identity, the images the Run holds a copy of on this site.
    """
    cleaned = nh3.clean(
        html,
        tags=_ALLOWED_TAGS,
        attributes=_ALLOWED_ATTRS,
        clean_content_tags=_CLEAN_CONTENT_TAGS,
        attribute_filter=_attribute_filter,
        generic_attribute_prefixes={"data-"},
        url_schemes=_URL_SCHEMES,
    )
    if "<img" not in cleaned:
        return cleaned
    images = _OwnSiteImages(stored_images or {})
    images.feed(cleaned)
    images.close()
    return "".join(images.parts)


__all__ = ["sanitize_html_fragment"]
