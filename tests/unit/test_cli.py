# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for CLI argument validation."""

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from dlightrag.application.corpus_admin.service import (
    ingest_kwargs_from_spec,
    ingest_spec_from_payload,
)
from tests.support.reader_gate import reader_of

# Load scripts/cli.py as a module (it's a script, not a package)
_cli_path = Path(__file__).resolve().parents[2] / "scripts" / "cli.py"
_spec = importlib.util.spec_from_file_location("cli", _cli_path)
assert _spec is not None and _spec.loader is not None
_cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cli)

build_parser = _cli.build_parser
_build_answer_payload = _cli._build_answer_payload
_apply_query_options = _cli._apply_query_options
_validate_ingest_args = _cli._validate_ingest_args
cmd_answer = _cli.cmd_answer
_run_ingest = _cli._run_ingest


def _image_block(url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": url}}


def _parse_ingest(args: list[str]):
    """Parse CLI args for the ingest subcommand."""
    return build_parser().parse_args(["ingest", *args])


def _parse_query(args: list[str]):
    """Parse CLI args for the query subcommand."""
    return build_parser().parse_args(["query", *args])


def _parse_answer(args: list[str]):
    """Parse CLI args for the answer subcommand."""
    return build_parser().parse_args(["answer", *args])


def _parse_chat(args: list[str]):
    """Parse CLI args for the chat subcommand."""
    return build_parser().parse_args(["chat", *args])


# ---------------------------------------------------------------------------
# Test current REST payload options
# ---------------------------------------------------------------------------


def test_query_payload_supports_current_retrieval_options() -> None:
    args = _parse_query(
        [
            "find diagrams",
            "--top-k",
            "8",
            "--chunk-top-k",
            "5",
            "--workspaces",
            "finance",
            "legal",
            "--filters-json",
            '{"title":"Manual"}',
            "--filter-custom-json",
            '{"department":"finance"}',
            "--query-image",
            "data:image/png;base64,abc",
        ]
    )

    assert _apply_query_options({"query": args.query}, args) == {
        "query": "find diagrams",
        "top_k": 8,
        "chunk_top_k": 5,
        "workspaces": ["finance", "legal"],
        "filters": {
            "title": "Manual",
            "custom": {"department": "finance"},
        },
        "query_images": [_image_block("data:image/png;base64,abc")],
    }


def test_answer_payload_supports_current_answer_options() -> None:
    args = _parse_answer(
        [
            "summarize",
            "--chunk-top-k",
            "9",
            "--filters-json",
            '{"author":"Ada"}',
            "--attach-url",
            "https://example.test/chart.pdf",
        ]
    )

    assert _build_answer_payload(args, query=args.query) == {
        "query": "summarize",
        "chunk_top_k": 9,
        "filters": {"author": "Ada"},
        "attachments": [{"url": "https://example.test/chart.pdf"}],
    }


def test_answer_cli_local_attachment_uses_multipart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "report.pdf"
    source.write_bytes(b"%PDF-body")

    captured: dict[str, Any] = {}

    async def fake_answer(self, payload, *, attachments=(), idempotency_key=None, on_token=None):
        captured["payload"] = payload
        captured["attachments"] = list(attachments)
        return _cli.AnswerResult.from_payload(
            {"answer": "done", "parts": [{"type": "markdown", "text": "done"}]}
        )

    monkeypatch.setattr(_cli.AnswerRunClient, "answer", fake_answer)
    monkeypatch.setattr(_cli.sdk_http, "api_url", lambda: "https://rag.example")
    monkeypatch.setattr(_cli.sdk_http, "auth_headers", lambda: {})
    monkeypatch.setattr(_cli.sdk_http, "client_timeout", lambda: 15)

    args = _parse_answer(
        [
            "summarize",
            "--attach",
            str(source),
            "--attach-url",
            "https://example.test/a.pdf",
        ]
    )
    cmd_answer(args)

    assert captured["payload"]["attachments"] == [{"url": "https://example.test/a.pdf"}]
    upload = captured["attachments"][0]
    assert upload.filename == "report.pdf"
    assert upload.content == b"%PDF-body"


def test_chat_payload_is_stateless_and_preserves_current_answer_options() -> None:
    args = _parse_chat(
        [
            "--chunk-top-k",
            "3",
        ]
    )

    assert _build_answer_payload(args, query="Follow up") == {
        "query": "Follow up",
        "chunk_top_k": 3,
    }


def test_answer_cli_renders_typed_evidence_images(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: dict[str, Any] = {}

    async def fake_answer(self, payload, *, attachments=(), idempotency_key=None, on_token=None):
        captured["payload"] = payload
        return _cli.AnswerResult.from_payload(
            {
                "answer": "The figure shows the flow [1-1].",
                "parts": [{"type": "markdown", "text": "The figure shows the flow [1-1]."}],
                "references": [{"id": "1", "title": "paper.pdf"}],
                "evidence_images": [
                    {
                        "id": "fig-1",
                        "chunk_id": "chunk-1",
                        "source_ref": "1-1",
                        "label": "paper.pdf",
                        "url": "https://example.test/full.png",
                        "thumbnail_url": "https://example.test/thumb.png",
                    }
                ],
            }
        )

    monkeypatch.setattr(_cli.AnswerRunClient, "answer", fake_answer)
    monkeypatch.setattr(_cli.sdk_http, "api_url", lambda: "https://rag.example")
    monkeypatch.setattr(_cli.sdk_http, "auth_headers", lambda: {})
    monkeypatch.setattr(_cli.sdk_http, "client_timeout", lambda: 15)

    args = _parse_answer(["describe diagram"])
    cmd_answer(args)

    output = capsys.readouterr().out
    assert captured["payload"]["query"] == "describe diagram"
    assert "The figure shows the flow [1-1]." in output
    assert "[evidence image 1-1] paper.pdf https://example.test/thumb.png" in output
    assert "References (1):" in output


@pytest.mark.parametrize("status", ["available", "unavailable"])
def test_terminal_keeps_whole_source_and_lists_each_resource_once(status: str) -> None:
    from dlightrag.application.answer.results import project_answer_result

    answer = "Before [Report](artifact:report.md) after [again](artifact:report.md)."
    projected = project_answer_result(
        {
            "answer": answer,
            "artifact_bindings": {"artifact:report.md": "artifact-report"},
            "artifacts": [{"resource_id": "artifact-report", "label": "Report", "status": status}],
        },
        run_id="run-1",
        reader=reader_of(),
    )

    rendered = _cli._render_answer_for_terminal(_cli.AnswerResult.from_payload(projected))

    assert rendered.startswith(answer + "\n\nResources:\n")
    assert rendered.count("[Artifact:") == 1
    assert (
        "dlightrag://answer/run-1/artifacts/artifact-report" in rendered
        if status == "available"
        else rendered.endswith("unavailable")
    )


def test_terminal_resolves_rest_relative_links_against_the_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_cli.sdk_http, "api_url", lambda: "https://rag.example/api/")
    result = _cli.AnswerResult.from_payload(
        {
            "answer": "See the report and the figure.",
            "parts": [
                {
                    "type": "artifact",
                    "artifact": {
                        "resource_id": "artifact-report",
                        "label": "Report",
                        "status": "available",
                        "uri": "dlightrag://answer/run-1/artifacts/artifact-report",
                        "download_url": "/answer/run-1/artifacts/artifact-report/download",
                    },
                }
            ],
            "evidence_images": [
                {
                    "id": "fig-1",
                    "chunk_id": "chunk-1",
                    "source_ref": "1-1",
                    "label": "paper.pdf",
                    "url": "/images/finance/chunk-1",
                    "thumbnail_url": "/images/finance/chunk-1?size=thumb",
                }
            ],
        }
    )

    rendered = _cli._render_answer_for_terminal(result)

    assert (
        "[Artifact: Report] https://rag.example/api/answer/run-1/artifacts/artifact-report/download"
        in rendered
    )
    assert (
        "[evidence image 1-1] paper.pdf https://rag.example/api/images/finance/chunk-1?size=thumb"
        in rendered
    )


def test_terminal_says_first_that_an_answer_was_ended_early() -> None:
    result = _cli.AnswerResult.from_payload(
        {"answer": "What was found.", "ended_early": "turn_budget_exhausted"}
    )

    assert _cli._render_answer_for_terminal(result) == (
        "This answer was ended early: the Run reached its limit of steps.\n\nWhat was found."
    )


def _fake_uploads(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record each upload the CLI sends; every one is accepted as its own Run."""
    uploads: list[dict[str, Any]] = []

    async def fake_ingest_upload(self, files, *, replace=False, fields=None):
        uploads.append(
            {
                "files": {name: handle.read() for name, handle in files},
                "replace": replace,
                "fields": dict(fields or {}),
            }
        )
        return {"action": "replace" if replace else "ingest", "run": len(uploads)}

    monkeypatch.setattr(_cli.AnswerRunClient, "ingest_upload", fake_ingest_upload)
    monkeypatch.setattr(_cli.sdk_http, "api_url", lambda: "https://rag.example")
    monkeypatch.setattr(_cli.sdk_http, "auth_headers", lambda: {})
    monkeypatch.setattr(_cli.sdk_http, "client_timeout", lambda: 15)
    return uploads


async def test_ingest_uploads_a_folder_named_from_the_current_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    books = tmp_path / "books"
    (books / "sub").mkdir(parents=True)
    (books / ".git").mkdir()
    (books / "__parsed__").mkdir()
    (books / "a.pdf").write_bytes(b"A")
    (books / "sub" / "b.pdf").write_bytes(b"B")
    (books / ".DS_Store").write_bytes(b"skip")
    (books / ".git" / "config").write_bytes(b"skip")
    (books / "__parsed__" / "c.pdf").write_bytes(b"skip")
    uploads = _fake_uploads(monkeypatch)
    monkeypatch.chdir(tmp_path)
    results: list[dict[str, Any]] = []

    await _run_ingest(_parse_ingest(["books", "--workspace", "finance"]), results.append)

    assert uploads == [
        {
            "files": {"a.pdf": b"A", "sub/b.pdf": b"B"},
            "replace": False,
            "fields": {"workspace": "finance"},
        }
    ]
    assert results == [{"action": "ingest", "run": 1}]


async def test_ingest_uploads_one_file_with_its_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    report = tmp_path / "report.pdf"
    report.write_bytes(b"%PDF")
    uploads = _fake_uploads(monkeypatch)

    await _run_ingest(
        _parse_ingest(
            [
                str(report),
                "--replace",
                "--title",
                "Quarterly Report",
                "--author",
                "Ada",
                "--metadata-json",
                '{"department":"finance"}',
            ]
        ),
        lambda _result: None,
    )

    assert uploads == [
        {
            "files": {"report.pdf": b"%PDF"},
            "replace": True,
            "fields": {
                "title": "Quarterly Report",
                "author": "Ada",
                "metadata": '{"department": "finance"}',
            },
        }
    ]


async def test_ingest_uploads_a_large_folder_one_run_per_batch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in ("1.pdf", "2.pdf", "3.pdf", "4.pdf", "5.pdf"):
        (tmp_path / name).write_bytes(b"x")
    uploads = _fake_uploads(monkeypatch)
    monkeypatch.setattr(_cli, "_UPLOAD_BATCH_FILES", 2)
    results: list[dict[str, Any]] = []

    await _run_ingest(_parse_ingest([str(tmp_path)]), results.append)

    assert [list(upload["files"]) for upload in uploads] == [
        ["1.pdf", "2.pdf"],
        ["3.pdf", "4.pdf"],
        ["5.pdf"],
    ]
    assert [result["run"] for result in results] == [1, 2, 3]


async def test_ingest_remote_source_uses_the_durable_rest_facade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def fake_ingest(self, payload, *, replace=False, idempotency_key=None):
        captured.update(payload=payload, replace=replace, idempotency_key=idempotency_key)
        return {"action": "ingest", "document_count": 1}

    monkeypatch.setattr(_cli.AnswerRunClient, "ingest", fake_ingest)
    monkeypatch.setattr(_cli.sdk_http, "api_url", lambda: "https://rag.example")
    monkeypatch.setattr(_cli.sdk_http, "auth_headers", lambda: {})
    monkeypatch.setattr(_cli.sdk_http, "client_timeout", lambda: 15)
    results: list[dict[str, Any]] = []

    await _run_ingest(
        _parse_ingest(
            ["--source", "url", "--url", "https://example.test/doc.pdf", "--workspace", "finance"]
        ),
        results.append,
    )

    assert results == [{"action": "ingest", "document_count": 1}]
    assert captured == {
        "payload": {
            "source_type": "url",
            "url": "https://example.test/doc.pdf",
            "replace": False,
            "workspace": "finance",
        },
        "replace": False,
        "idempotency_key": None,
    }


def test_ingest_kwargs_support_document_metadata_options() -> None:
    args = _parse_ingest(
        [
            "./docs/report.pdf",
            "--title",
            "Quarterly Report",
            "--author",
            "Ada",
            "--metadata-json",
            '{"department":"finance"}',
        ]
    )

    assert ingest_kwargs_from_spec(ingest_spec_from_payload(args)) == {
        "path": "./docs/report.pdf",
        "replace": False,
        "title": "Quarterly Report",
        "author": "Ada",
        "metadata": {"department": "finance"},
    }


def test_ingest_kwargs_support_s3_region_and_retention() -> None:
    args = _parse_ingest(
        [
            "--source",
            "s3",
            "--bucket",
            "bucket",
            "--s3-key",
            "docs/report.pdf",
            "--s3-region",
            "eu-north-1",
            "--retain-source-file",
        ]
    )

    assert ingest_kwargs_from_spec(ingest_spec_from_payload(args)) == {
        "bucket": "bucket",
        "s3_key": "docs/report.pdf",
        "s3_region": "eu-north-1",
        "retain_source_file": True,
        "replace": False,
    }


def test_ingest_kwargs_support_url_source() -> None:
    args = _parse_ingest(
        [
            "--source",
            "url",
            "--url",
            "https://cdn.example.com/download?id=asset-1",
            "--filename",
            "asset.pdf",
            "--source-uri",
            "bynder://asset/asset-1",
        ]
    )

    assert ingest_kwargs_from_spec(ingest_spec_from_payload(args)) == {
        "url": "https://cdn.example.com/download?id=asset-1",
        "filename": "asset.pdf",
        "source_uri": "bynder://asset/asset-1",
        "replace": False,
    }


def test_ingest_kwargs_support_url_download_uris() -> None:
    args = _parse_ingest(
        [
            "--source",
            "url",
            "--urls",
            "https://fetch.example.com/a.pdf",
            "https://fetch.example.com/b.pdf",
            "--download-uris",
            "https://cdn.example.com/a.pdf",
            "https://cdn.example.com/b.pdf",
        ]
    )

    _validate_ingest_args(args)

    assert ingest_kwargs_from_spec(ingest_spec_from_payload(args)) == {
        "urls": [
            "https://fetch.example.com/a.pdf",
            "https://fetch.example.com/b.pdf",
        ],
        "download_uris": [
            "https://cdn.example.com/a.pdf",
            "https://cdn.example.com/b.pdf",
        ],
        "replace": False,
    }


def test_ingest_help_explains_signed_url_download_choices(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["ingest", "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out.lower()

    assert "queryless durable download uri" in help_text
    assert "signed url" in help_text
    assert "retain" in help_text
    assert "--source url --urls https://example.com/a.pdf https://example.com/b.pdf" in help_text
    assert (
        "--source url --url 'https://fetch.example.com/doc?sig=...' --retain-source-file"
        in help_text
    )
    assert "--download-uri https://cdn.example.com/doc.pdf" in help_text


@pytest.mark.parametrize(
    "args",
    [
        [
            "--source",
            "url",
            "--urls",
            "https://fetch.example.com/a.pdf",
            "https://fetch.example.com/b.pdf",
            "--download-uri",
            "https://cdn.example.com/a.pdf",
        ],
        [
            "--source",
            "url",
            "--urls",
            "https://fetch.example.com/a.pdf",
            "https://fetch.example.com/b.pdf",
            "--download-uris",
            "https://cdn.example.com/a.pdf",
        ],
        [
            "--source",
            "url",
            "--url",
            "https://fetch.example.com/a.pdf",
            "--download-uri",
            "https://cdn.example.com/a.pdf",
            "--download-uris",
            "https://cdn.example.com/a.pdf",
        ],
        ["./docs/report.pdf", "--download-uri", "https://cdn.example.com/a.pdf"],
    ],
)
def test_ingest_rejects_invalid_download_uri_argument_shapes(args: list[str]) -> None:
    with pytest.raises(SystemExit):
        _validate_ingest_args(_parse_ingest(args))


def test_json_object_arg_rejects_non_object_json() -> None:
    parser = build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(["query", "q", "--filter-custom-json", '["not", "object"]'])


# ---------------------------------------------------------------------------
# TestValidateIngestArgs — local source
# ---------------------------------------------------------------------------


class TestValidateLocal:
    """Validation for local source (default): a file or folder to upload."""

    @pytest.mark.parametrize(
        "argv",
        [
            pytest.param(["{docs}"], id="valid_local"),
            pytest.param(["{docs}", "--replace"], id="valid_local_with_flags"),
            pytest.param(["{docs}/report.pdf", "--title", "T"], id="valid_file_with_title"),
        ],
    )
    def test_valid(self, argv: list[str], tmp_path: Path) -> None:
        args = _parse_ingest(_local_argv(argv, tmp_path))
        _validate_ingest_args(args)  # should not raise

    @pytest.mark.parametrize(
        "argv",
        [
            pytest.param([], id="local_requires_path"),
            pytest.param(["{docs}", "--container", "c"], id="local_rejects_container"),
            pytest.param(["{docs}", "--bucket", "b"], id="local_rejects_bucket"),
            pytest.param(["{docs}/missing"], id="local_requires_an_existing_path"),
            pytest.param(["{docs}", "--title", "T"], id="folder_rejects_title"),
            pytest.param(["{docs}", "--metadata-json", "{}"], id="folder_rejects_metadata"),
            pytest.param(["{docs}", "--retain-source-file"], id="local_rejects_retention"),
        ],
    )
    def test_invalid(self, argv: list[str], tmp_path: Path) -> None:
        args = _parse_ingest(_local_argv(argv, tmp_path))
        with pytest.raises(SystemExit):
            _validate_ingest_args(args)


def _local_argv(argv: list[str], tmp_path: Path) -> list[str]:
    """Point ``{docs}`` at a real folder holding ``report.pdf``."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "report.pdf").write_bytes(b"%PDF")
    return [arg.replace("{docs}", str(docs)) for arg in argv]


# ---------------------------------------------------------------------------
# TestValidateIngestArgs — azure_blob source
# ---------------------------------------------------------------------------


class TestValidateAzureBlob:
    """Validation for azure_blob source."""

    @pytest.mark.parametrize(
        "argv",
        [
            pytest.param(
                ["--source", "azure_blob", "--container", "c"],
                id="valid_azure_container_only",
            ),
            pytest.param(
                ["--source", "azure_blob", "--container", "c", "--prefix", "docs/"],
                id="valid_azure_with_prefix",
            ),
            pytest.param(
                ["--source", "azure_blob", "--container", "c", "--blob-path", "f.pdf"],
                id="valid_azure_with_blob_path",
            ),
        ],
    )
    def test_valid(self, argv: list[str]) -> None:
        args = _parse_ingest(argv)
        _validate_ingest_args(args)

    @pytest.mark.parametrize(
        "argv",
        [
            pytest.param(["--source", "azure_blob"], id="azure_requires_container"),
            pytest.param(
                ["./docs", "--source", "azure_blob", "--container", "c"],
                id="azure_rejects_positional_path",
            ),
            pytest.param(
                [
                    "--source",
                    "azure_blob",
                    "--container",
                    "c",
                    "--blob-path",
                    "f.pdf",
                    "--prefix",
                    "docs/",
                ],
                id="azure_blob_path_and_prefix_mutually_exclusive",
            ),
            pytest.param(
                [
                    "--source",
                    "azure_blob",
                    "--container",
                    "c",
                    "--bucket",
                    "b",
                ],
                id="azure_rejects_bucket",
            ),
        ],
    )
    def test_invalid(self, argv: list[str]) -> None:
        args = _parse_ingest(argv)
        with pytest.raises(SystemExit):
            _validate_ingest_args(args)


# ---------------------------------------------------------------------------
# TestValidateIngestArgs — s3 source
# ---------------------------------------------------------------------------


class TestValidateS3:
    """Validation for s3 source."""

    @pytest.mark.parametrize(
        "argv",
        [
            pytest.param(
                ["--source", "s3", "--bucket", "my-bucket", "--s3-key", "doc.pdf"],
                id="valid_s3_with_key",
            ),
            pytest.param(
                ["--source", "s3", "--bucket", "my-bucket", "--prefix", "docs/"],
                id="valid_s3_with_prefix",
            ),
        ],
    )
    def test_valid(self, argv: list[str]) -> None:
        args = _parse_ingest(argv)
        _validate_ingest_args(args)

    @pytest.mark.parametrize(
        "argv",
        [
            pytest.param(["--source", "s3"], id="s3_requires_bucket"),
            pytest.param(
                ["./docs", "--source", "s3", "--bucket", "b"],
                id="s3_rejects_positional_path",
            ),
            pytest.param(
                [
                    "--source",
                    "s3",
                    "--bucket",
                    "b",
                    "--s3-key",
                    "doc.pdf",
                    "--prefix",
                    "docs/",
                ],
                id="s3_key_and_prefix_mutually_exclusive",
            ),
            pytest.param(
                [
                    "--source",
                    "s3",
                    "--bucket",
                    "b",
                    "--s3-key",
                    "doc.pdf",
                    "--container",
                    "c",
                ],
                id="s3_rejects_container",
            ),
        ],
    )
    def test_invalid(self, argv: list[str]) -> None:
        args = _parse_ingest(argv)
        with pytest.raises(SystemExit):
            _validate_ingest_args(args)
