# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for Web answer JSON and multipart request normalization."""

import io
import threading
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

import pytest
from fastapi import FastAPI, Request
from httpx import ASGITransport, AsyncClient
from PIL import Image

from dlightrag.adapters.http.browser.attachment_requests import parse_web_answer_request
from dlightrag.application.answer.image_capability import AnswerImageCapability

_IMAGE_MAX_BYTES = 15 * 1024 * 1024


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def _supported_capability() -> AnswerImageCapability:
    return AnswerImageCapability(
        status="supported",
        configured_ceiling=8,
        effective_max_images=8,
        provider="test",
        base_url=None,
        model="vision-test",
        failure_kind=None,
    )


def _text_only_capability() -> AnswerImageCapability:
    return AnswerImageCapability(
        status="unsupported",
        configured_ceiling=8,
        effective_max_images=0,
        provider="test",
        base_url=None,
        model="text-test",
        failure_kind="profile_declared_unsupported",
    )


def _multipart_payload(
    *,
    boundary: str,
    files: list[tuple[str, bytes, str]],
) -> bytes:
    parts: list[bytes] = []
    fields = {
        "query": "inspect",
        "conversation_id": str(uuid4()),
        "submission_id": str(uuid4()),
    }
    for name, value in fields.items():
        parts.append(
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
            ).encode()
        )
    for filename, payload, content_type in files:
        parts.append(
            (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="attachments"; '
                f'filename="{filename}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode()
            + payload
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts)


async def _chunked(payload: bytes) -> AsyncIterator[bytes]:
    midpoint = max(1, len(payload) // 2)
    yield payload[:midpoint]
    yield payload[midpoint:]


@pytest.mark.asyncio
async def test_parse_json_web_answer_request_carries_no_attachments() -> None:
    app = FastAPI()

    @app.post("/probe")
    async def probe(request: Request):
        body = await parse_web_answer_request(
            request,
            max_attachments=6,
            max_attachment_bytes=_IMAGE_MAX_BYTES,
            max_total_attachment_bytes=128 * 1024 * 1024,
            image_max_pixels=40_000_000,
            answer_image_capability=_supported_capability(),
        )
        return {
            "query": body.query,
            "attachments": len(body.attachments),
            "workspaces": body.workspaces,
        }

    payload = {
        "query": "hello",
        "workspaces": ["default"],
        "conversation_id": str(uuid4()),
        "submission_id": str(uuid4()),
    }
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/probe", json=payload)

    assert response.status_code == 200
    assert response.json() == {
        "query": "hello",
        "attachments": 0,
        "workspaces": ["default"],
    }


@pytest.mark.asyncio
async def test_parse_json_web_answer_request_carries_requested_skill() -> None:
    app = FastAPI()

    @app.post("/probe")
    async def probe(request: Request):
        body = await parse_web_answer_request(
            request,
            max_attachments=6,
            max_attachment_bytes=_IMAGE_MAX_BYTES,
            max_total_attachment_bytes=128 * 1024 * 1024,
            image_max_pixels=40_000_000,
            answer_image_capability=_supported_capability(),
        )
        return {"query": body.query, "requested_skill": body.requested_skill}

    payload = {
        "query": "check",
        "workspaces": ["default"],
        "submission_id": str(uuid4()),
        "requested_skill": "review",
    }
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/probe", json=payload)

    assert response.status_code == 200
    assert response.json() == {"query": "check", "requested_skill": "review"}


@pytest.mark.asyncio
async def test_parse_json_web_answer_request_defaults_requested_skill_to_none() -> None:
    app = FastAPI()

    @app.post("/probe")
    async def probe(request: Request):
        body = await parse_web_answer_request(
            request,
            max_attachments=6,
            max_attachment_bytes=_IMAGE_MAX_BYTES,
            max_total_attachment_bytes=128 * 1024 * 1024,
            image_max_pixels=40_000_000,
            answer_image_capability=_supported_capability(),
        )
        return {"requested_skill": body.requested_skill}

    payload = {"query": "check", "workspaces": ["default"], "submission_id": str(uuid4())}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/probe", json=payload)

    assert response.status_code == 200
    assert response.json() == {"requested_skill": None}


@pytest.mark.asyncio
async def test_parse_multipart_web_answer_request_carries_requested_skill() -> None:
    app = FastAPI()

    @app.post("/probe")
    async def probe(request: Request):
        body = await parse_web_answer_request(
            request,
            max_attachments=6,
            max_attachment_bytes=_IMAGE_MAX_BYTES,
            max_total_attachment_bytes=128 * 1024 * 1024,
            image_max_pixels=40_000_000,
            answer_image_capability=_supported_capability(),
        )
        return {"query": body.query, "requested_skill": body.requested_skill}

    boundary = "----test-boundary-123"
    payload = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="query"\r\n\r\ncheck\r\n'
        f'--{boundary}\r\nContent-Disposition: form-data; name="submission_id"\r\n\r\n'
        f"{uuid4()}\r\n"
        f'--{boundary}\r\nContent-Disposition: form-data; name="requested_skill"\r\n\r\n'
        f"review\r\n"
        f"--{boundary}--\r\n"
    ).encode()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/probe",
            content=payload,
            headers={"content-type": f"multipart/form-data; boundary={boundary}"},
        )

    assert response.status_code == 200
    assert response.json() == {"query": "check", "requested_skill": "review"}


@pytest.mark.asyncio
async def test_parse_json_first_submission_allows_no_conversation() -> None:
    app = FastAPI()

    @app.post("/probe")
    async def probe(request: Request):
        body = await parse_web_answer_request(
            request,
            max_attachments=6,
            max_attachment_bytes=_IMAGE_MAX_BYTES,
            max_total_attachment_bytes=128 * 1024 * 1024,
            image_max_pixels=40_000_000,
            answer_image_capability=_supported_capability(),
        )
        return {"conversation_id": body.conversation_id}

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/probe",
            json={
                "query": "hello",
                "submission_id": str(uuid4()),
            },
        )

    assert response.status_code == 200
    assert response.json() == {"conversation_id": None}


@pytest.mark.asyncio
async def test_parse_multipart_web_answer_request_reads_ordered_attachments() -> None:
    app = FastAPI()

    @app.post("/probe")
    async def probe(request: Request):
        body = await parse_web_answer_request(
            request,
            max_attachments=6,
            max_attachment_bytes=_IMAGE_MAX_BYTES,
            max_total_attachment_bytes=128 * 1024 * 1024,
            image_max_pixels=40_000_000,
            answer_image_capability=_supported_capability(),
        )
        return {
            "query": body.query,
            "attachments": [
                {"filename": item.filename, "kind": item.kind} for item in body.attachments
            ],
        }

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/probe",
            data={
                "query": "compare this",
                "workspaces": '["default"]',
                "conversation_id": str(uuid4()),
                "submission_id": str(uuid4()),
            },
            files=[
                ("attachments", ("chart.png", _png_bytes(), "image/png")),
                ("attachments", ("report.pdf", b"%PDF-test", "application/pdf")),
            ],
        )

    assert response.status_code == 200
    assert response.json() == {
        "query": "compare this",
        "attachments": [
            {"filename": "chart.png", "kind": "image"},
            {"filename": "report.pdf", "kind": "document"},
        ],
    }


@pytest.mark.asyncio
async def test_image_ingress_does_not_require_query_model_raw_support() -> None:
    app = FastAPI()

    @app.post("/probe")
    async def probe(request: Request):
        body = await parse_web_answer_request(
            request,
            max_attachments=6,
            max_attachment_bytes=_IMAGE_MAX_BYTES,
            max_total_attachment_bytes=128 * 1024 * 1024,
            image_max_pixels=40_000_000,
            answer_image_capability=_text_only_capability(),
        )
        return {"attachments": len(body.attachments)}

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/probe",
            data={
                "query": "inspect this",
                "submission_id": str(uuid4()),
            },
            files=[("attachments", ("chart.png", _png_bytes(), "image/png"))],
        )

    assert response.status_code == 200
    assert response.json() == {"attachments": 1}


@pytest.mark.asyncio
async def test_parse_multipart_first_submission_allows_no_conversation() -> None:
    app = FastAPI()

    @app.post("/probe")
    async def probe(request: Request):
        body = await parse_web_answer_request(
            request,
            max_attachments=6,
            max_attachment_bytes=_IMAGE_MAX_BYTES,
            max_total_attachment_bytes=128 * 1024 * 1024,
            image_max_pixels=40_000_000,
            answer_image_capability=_supported_capability(),
        )
        return {
            "conversation_id": body.conversation_id,
            "attachments": len(body.attachments),
        }

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/probe",
            data={
                "query": "compare this",
                "submission_id": str(uuid4()),
            },
            files=[("attachments", ("report.pdf", b"%PDF-test", "application/pdf"))],
        )

    assert response.status_code == 200
    assert response.json() == {"conversation_id": None, "attachments": 1}


@pytest.mark.asyncio
async def test_parse_multipart_validates_attachments_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.adapters.http.browser import attachment_requests

    app = FastAPI()
    loop_thread = threading.get_ident()
    validation_threads: list[int] = []
    validate = attachment_requests.validate_web_attachments

    def capture_validation(*args, **kwargs):
        validation_threads.append(threading.get_ident())
        return validate(*args, **kwargs)

    monkeypatch.setattr(attachment_requests, "validate_web_attachments", capture_validation)

    @app.post("/probe")
    async def probe(request: Request):
        body = await parse_web_answer_request(
            request,
            max_attachments=6,
            max_attachment_bytes=_IMAGE_MAX_BYTES,
            max_total_attachment_bytes=128 * 1024 * 1024,
            image_max_pixels=40_000_000,
            answer_image_capability=_supported_capability(),
        )
        return {"attachments": len(body.attachments)}

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/probe",
            data={
                "query": "inspect",
                "conversation_id": str(uuid4()),
                "submission_id": str(uuid4()),
            },
            files=[("attachments", ("chart.png", _png_bytes(), "image/png"))],
        )

    assert response.status_code == 200
    assert validation_threads
    assert all(thread_id != loop_thread for thread_id in validation_threads)


@pytest.mark.asyncio
async def test_parse_chunked_multipart_rejects_running_total_limit() -> None:
    app = FastAPI()

    @app.post("/probe")
    async def probe(request: Request):
        await parse_web_answer_request(
            request,
            max_attachments=6,
            max_attachment_bytes=64,
            max_total_attachment_bytes=6,
            image_max_pixels=40_000_000,
            answer_image_capability=_supported_capability(),
        )
        return {"ok": True}

    boundary = "dlightrag-boundary"
    payload = _multipart_payload(
        boundary=boundary,
        files=[("one.txt", b"1234", "text/plain"), ("two.txt", b"5678", "text/plain")],
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/probe",
            content=_chunked(payload),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )

    assert response.status_code == 413
    assert response.json()["detail"] == "Attachments exceed the total size limit"


@pytest.mark.asyncio
async def test_parse_chunked_multipart_rejects_oversized_attachment() -> None:
    app = FastAPI()

    @app.post("/probe")
    async def probe(request: Request):
        await parse_web_answer_request(
            request,
            max_attachments=6,
            max_attachment_bytes=64,
            max_total_attachment_bytes=128,
            image_max_pixels=40_000_000,
            answer_image_capability=_supported_capability(),
        )
        return {"ok": True}

    boundary = "dlightrag-boundary"
    payload = _multipart_payload(
        boundary=boundary,
        files=[("note.txt", b"x" * 65, "text/plain")],
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/probe",
            content=_chunked(payload),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )

    assert response.status_code == 413


async def _parsed_flag(
    *, json_body: dict[str, object] | None = None, form: dict[str, str] | None = None
) -> tuple[int, Any]:
    app = FastAPI()

    @app.post("/probe")
    async def probe(request: Request):
        body = await parse_web_answer_request(
            request,
            max_attachments=6,
            max_attachment_bytes=_IMAGE_MAX_BYTES,
            max_total_attachment_bytes=128 * 1024 * 1024,
            image_max_pixels=40_000_000,
            answer_image_capability=_supported_capability(),
        )
        return {"independent": body.independent}

    base = {"query": "hello", "submission_id": str(uuid4())}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        if json_body is not None:
            response = await client.post("/probe", json={**base, **json_body})
        else:
            # A multipart form with a text field and no file: what the composer sends without one.
            response = await client.post(
                "/probe", data={**base, **(form or {})}, files={"attachments": ("", b"")}
            )
    return response.status_code, response.json()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sent", "read"), [({"independent": True}, True), ({}, False), ({"independent": False}, False)]
)
async def test_a_json_web_answer_request_says_whether_the_conversation_is_independent(
    sent: dict[str, object], read: bool
) -> None:
    status, body = await _parsed_flag(json_body=sent)

    assert (status, body) == (200, {"independent": read})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sent", "read"),
    [({"independent": "true"}, True), ({"independent": "false"}, False), ({}, False)],
)
async def test_a_multipart_web_answer_request_says_it_the_same_way(
    sent: dict[str, str], read: bool
) -> None:
    status, body = await _parsed_flag(form=sent)

    assert (status, body) == (200, {"independent": read})


@pytest.mark.asyncio
async def test_a_flag_that_is_neither_true_nor_false_is_refused() -> None:
    status, _ = await _parsed_flag(form={"independent": "maybe"})

    assert status == 422


async def _parsed_timezone(
    *, json_body: dict[str, object] | None = None, form: dict[str, str] | None = None
) -> tuple[int, Any]:
    app = FastAPI()

    @app.post("/probe")
    async def probe(request: Request):
        body = await parse_web_answer_request(
            request,
            max_attachments=6,
            max_attachment_bytes=_IMAGE_MAX_BYTES,
            max_total_attachment_bytes=128 * 1024 * 1024,
            image_max_pixels=40_000_000,
            answer_image_capability=_supported_capability(),
        )
        return {"timezone": body.timezone}

    base = {"query": "hello", "submission_id": str(uuid4())}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        if json_body is not None:
            response = await client.post("/probe", json={**base, **json_body})
        else:
            response = await client.post(
                "/probe", data={**base, **(form or {})}, files={"attachments": ("", b"")}
            )
    return response.status_code, response.json()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sent", "read"),
    [
        ({"timezone": "Asia/Shanghai"}, "Asia/Shanghai"),
        # The names browsers report for these zones, which Debian's tzdata has moved out of the
        # package the image installs: they are known to this server all the same.
        ({"timezone": "Asia/Calcutta"}, "Asia/Calcutta"),
        ({"timezone": "Europe/Kiev"}, "Europe/Kiev"),
        ({}, None),
    ],
)
async def test_a_json_web_answer_request_carries_the_zone_the_browser_is_in(
    sent: dict[str, object], read: str | None
) -> None:
    assert await _parsed_timezone(json_body=sent) == (200, {"timezone": read})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sent", "read"),
    [
        ({"timezone": "America/New_York"}, "America/New_York"),
        ({"timezone": ""}, None),
        ({}, None),
    ],
)
async def test_a_multipart_web_answer_request_carries_it_the_same_way(
    sent: dict[str, str], read: str | None
) -> None:
    assert await _parsed_timezone(form=sent) == (200, {"timezone": read})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reported",
    ["Mars/Olympus", "Etc/Unknown", "+08:00", "CST", "asia/shanghai", "../etc/passwd", "x" * 65],
)
async def test_a_zone_this_server_does_not_know_is_left_out_on_either_wire(
    reported: str,
) -> None:
    """The browser's copy of the time zone database is not this server's: a name one does not
    have is not a message the person can fix, so it is not refused, and the Run states UTC."""
    assert await _parsed_timezone(json_body={"timezone": reported}) == (200, {"timezone": None})
    assert await _parsed_timezone(form={"timezone": reported}) == (200, {"timezone": None})


@pytest.mark.asyncio
@pytest.mark.parametrize("blank", ["", " ", "\t "])
async def test_a_blank_zone_is_no_zone_on_either_wire(blank: str) -> None:
    assert await _parsed_timezone(json_body={"timezone": blank}) == (200, {"timezone": None})
    assert await _parsed_timezone(form={"timezone": blank}) == (200, {"timezone": None})


@pytest.mark.asyncio
async def test_a_zone_that_is_not_even_text_is_still_a_malformed_request() -> None:
    status, _ = await _parsed_timezone(json_body={"timezone": 8})

    assert status == 422
