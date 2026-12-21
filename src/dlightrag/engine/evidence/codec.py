# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Evidence items as the JSON a Run stores them as, and back.

One reader for one shape: a document of another revision, or one that is malformed, is a
``ValueError``. Pixels are run-local, so they are never written, and a decoded item says it holds
none.
"""

from collections.abc import Mapping
from typing import Any, cast

from dlightrag.engine.evidence.access import SourceAccess, SourceReach
from dlightrag.engine.evidence.model import (
    ChildLineage,
    EvidenceItem,
    GraphItem,
    PassageItem,
    Provenance,
    SourceRef,
    VisualRef,
)

type Json = dict[str, Any]


def item_to_json(item: EvidenceItem) -> Json:
    if isinstance(item, GraphItem):
        return {"kind": item.kind, "row": dict(item.row), "child": _child_json(item.provenance)}
    visual = item.visual
    return {
        "chunk_id": item.chunk_id,
        "reference_id": item.reference_id,
        "text": item.text,
        "page": item.page,
        "relevance": item.relevance,
        "source": {
            "kind": item.source.kind,
            "name": item.source.name,
            "document_id": item.source.document_id,
            # An object, as the metadata has always been stored: a document written to storage
            # lists it in key order, and a Run that reads Evidence back shows its model the
            # headings it always showed. An item that never left memory keeps recorded order.
            "metadata": dict(item.source.metadata),
        },
        "visual": None
        if visual is None
        else {
            "mime_type": visual.mime_type,
            # A picture this process held is one a reader of the stored Run finds by the
            # passage's key: its pixels are not kept, and the fact that it had them is.
            "recorded": visual.recorded or visual.pixels,
            "sidecar_type": visual.sidecar_type,
            "sidecar_id": visual.sidecar_id,
        },
        "workspace": item.provenance.workspace,
        "child": _child_json(item.provenance),
    }


def passage_from_json(value: object) -> PassageItem:
    data = _mapping(value, "passage")
    source = _mapping(_get(data, "source"), "source")
    visual = _get(data, "visual")
    return PassageItem(
        chunk_id=_str(_get(data, "chunk_id"), "chunk_id"),
        reference_id=_str(_get(data, "reference_id"), "reference_id"),
        text=_str(_get(data, "text"), "text"),
        source=SourceRef(
            kind=_str(_get(source, "kind"), "kind"),
            name=_str(_get(source, "name"), "name"),
            document_id=_optional_str(_get(source, "document_id"), "document_id"),
            metadata=tuple(
                (name, value)
                for name, value in _mapping(_get(source, "metadata"), "metadata").items()
            ),
        ),
        page=_optional_int(_get(data, "page"), "page"),
        relevance=_optional_number(_get(data, "relevance"), "relevance"),
        visual=None if visual is None else _visual(_mapping(visual, "visual")),
        provenance=Provenance(
            _optional_str(_get(data, "workspace"), "workspace"),
            _child(_get(data, "child")),
        ),
    )


def graph_from_json(value: object) -> GraphItem:
    data = _mapping(value, "graph item")
    kind = _get(data, "kind")
    if kind not in ("entity", "relationship"):
        raise ValueError("graph item has an unknown kind")
    row = _mapping(_get(data, "row"), "graph row")
    item = GraphItem.of(kind, row)
    return GraphItem(item.kind, item.row, Provenance(item.workspace, _child(_get(data, "child"))))


def reach_to_json(reach: SourceReach) -> Json:
    return {
        "resource_id": reach.resource_id,
        "url": reach.url,
        "access": reach.access,
        "given_urls": list(reach.given_urls),
    }


def reach_from_json(value: object) -> SourceReach:
    data = _mapping(value, "reach")
    access = _get(data, "access")
    if access not in ("read", "copied"):
        raise ValueError("reach has an unknown access")
    given = _get(data, "given_urls")
    if not isinstance(given, list):
        raise ValueError("evidence given_urls must be a list")
    return SourceReach(
        resource_id=_str(_get(data, "resource_id"), "resource_id"),
        url=_str(_get(data, "url"), "url"),
        access=access,
        given_urls=tuple(_str(item, "given_urls") for item in cast(list[Any], given)),
    )


def access_to_json(source: SourceAccess) -> Json:
    return {
        "url": source.url,
        "resource_id": source.resource_id,
        "access": source.access,
        "given_urls": list(source.given_urls),
    }


def access_from_json(value: object) -> SourceAccess:
    data = _mapping(value, "source_access")
    access = _get(data, "access")
    if access not in ("read", "copied", "excerpt"):
        raise ValueError("source_access has an unknown access")
    given = data.get("given_urls", [])
    if not isinstance(given, list):
        raise ValueError("evidence given_urls must be a list")
    return SourceAccess(
        url=_str(_get(data, "url"), "url"),
        resource_id=_optional_str(data.get("resource_id"), "resource_id"),
        access=access,
        given_urls=tuple(_str(item, "given_urls") for item in cast(list[Any], given)),
    )


def _visual(data: Mapping[str, Any]) -> VisualRef:
    recorded = _get(data, "recorded")
    if not isinstance(recorded, bool):
        raise ValueError("visual.recorded must be a boolean")
    return VisualRef(
        mime_type=_optional_str(_get(data, "mime_type"), "mime_type"),
        pixels=False,
        recorded=recorded,
        sidecar_type=_optional_str(_get(data, "sidecar_type"), "sidecar_type"),
        sidecar_id=_optional_str(_get(data, "sidecar_id"), "sidecar_id"),
    )


def _child_json(provenance: Provenance) -> Json | None:
    child = provenance.child
    if child is None:
        return None
    return {"child_session_id": child.child_session_id, "parent_call_id": child.parent_call_id}


def _child(value: object) -> ChildLineage | None:
    if value is None:
        return None
    data = _mapping(value, "child")
    return ChildLineage(
        _str(_get(data, "child_session_id"), "child_session_id"),
        _str(_get(data, "parent_call_id"), "parent_call_id"),
    )


def _get(mapping: Mapping[str, Any], key: str) -> Any:
    if key not in mapping:
        raise ValueError(f"evidence document is missing {key!r}")
    return mapping[key]


def _mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"evidence {name} must be an object")
    return cast(Mapping[str, Any], value)


def _str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"evidence {name} must be a string")
    return value


def _optional_str(value: object, name: str) -> str | None:
    return None if value is None else _str(value, name)


def _optional_int(value: object, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"evidence {name} must be an integer or null")
    return value


def _optional_number(value: object, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"evidence {name} must be a number or null")
    return value


__all__ = [
    "Json",
    "graph_from_json",
    "item_to_json",
    "passage_from_json",
    "reach_from_json",
    "reach_to_json",
]
