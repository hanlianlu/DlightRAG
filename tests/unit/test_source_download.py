from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.settings.projections import rag_settings
from dlightrag.engine.rag.corpus.downloads import (
    LocalDownloadTarget,
    RedirectDownloadTarget,
    SourceDownloadInvalidError,
    SourceDownloadNotFoundError,
    SourceDownloadService,
    SourceDownloadUnavailableError,
)
from dlightrag.engine.rag.corpus.sources.aws_s3 import S3CredentialsUnavailable
from dlightrag.engine.rag.retrieval.metadata_fields import (
    INGEST_FINALIZATION_COMPLETE_FIELD,
)
from tests.support.config_helpers import mutate_config


def _service(
    test_config: DlightragConfig,
    metadata_index: AsyncMock,
    *,
    workspace: str = "default",
) -> SourceDownloadService:
    metadata = metadata_index.get.return_value
    if isinstance(metadata, dict):
        metadata.setdefault(INGEST_FINALIZATION_COMPLETE_FIELD, True)
    return SourceDownloadService(
        settings=rag_settings(test_config),
        metadata_index=metadata_index,
        workspace_id=workspace,
    )


async def test_local_download_uses_exact_metadata_document(tmp_path: Path, test_config) -> None:
    source = test_config.corpus_dir_path / "default" / "notes.md"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("notes", encoding="utf-8")
    metadata_index = AsyncMock()
    metadata_index.get.return_value = {"download_locator": str(source)}

    target = await _service(test_config, metadata_index).prepare("doc-notes")

    assert target == LocalDownloadTarget(
        path=source.resolve(),
        media_type="text/markdown",
        filename="notes.md",
    )
    metadata_index.get.assert_awaited_once_with("doc-notes")


async def test_local_download_rejects_path_outside_workspace(tmp_path: Path, test_config) -> None:
    outside = tmp_path / "secret.md"
    outside.write_text("secret", encoding="utf-8")
    metadata_index = AsyncMock()
    metadata_index.get.return_value = {"download_locator": str(outside)}

    with pytest.raises(SourceDownloadInvalidError):
        await _service(test_config, metadata_index).prepare("doc-secret")


async def test_missing_contained_local_file_is_not_found(test_config) -> None:
    missing = test_config.corpus_dir_path / "default" / "missing.md"
    metadata_index = AsyncMock()
    metadata_index.get.return_value = {"download_locator": str(missing)}

    with pytest.raises(SourceDownloadNotFoundError):
        await _service(test_config, metadata_index).prepare("doc-missing-file")


async def test_local_download_never_serves_lightrags_archive(test_config) -> None:
    """LightRAG archives the copy it parsed, an image's with its page margin."""
    kept = test_config.corpus_dir_path / "default" / "__local_sources__" / "plate.png"
    archived = kept.parent.parent / "__parsed__" / kept.name
    archived.parent.mkdir(parents=True, exist_ok=True)
    archived.write_bytes(b"padded")
    metadata_index = AsyncMock()
    metadata_index.get.return_value = {"download_locator": str(kept)}

    with pytest.raises(SourceDownloadNotFoundError):
        await _service(test_config, metadata_index).prepare("doc-plate")

    metadata_index.upsert.assert_not_awaited()


@pytest.mark.parametrize("marker", [False, None])
async def test_unpublished_document_is_not_found(test_config, marker: object) -> None:
    metadata_index = AsyncMock()
    metadata_index.get.return_value = {
        "download_locator": "https://cdn.example.com/report.pdf",
        INGEST_FINALIZATION_COMPLETE_FIELD: marker,
    }

    with pytest.raises(SourceDownloadNotFoundError):
        await _service(test_config, metadata_index).prepare("doc-hidden")


async def test_missing_finalization_marker_is_not_found(test_config) -> None:
    metadata_index = AsyncMock()
    metadata_index.get.return_value = {
        "download_locator": "https://cdn.example.com/report.pdf",
    }
    service = SourceDownloadService(
        settings=rag_settings(test_config),
        metadata_index=metadata_index,
        workspace_id="default",
    )

    with pytest.raises(SourceDownloadNotFoundError):
        await service.prepare("doc-hidden")


async def test_missing_document_is_not_found(test_config) -> None:
    metadata_index = AsyncMock()
    metadata_index.get.return_value = None

    with pytest.raises(SourceDownloadNotFoundError):
        await _service(test_config, metadata_index).prepare("doc-missing")


async def test_queryless_https_returns_canonical_redirect(test_config) -> None:
    metadata_index = AsyncMock()
    metadata_index.get.return_value = {"download_locator": "HTTPS://cdn.example.com/report.pdf"}

    target = await _service(test_config, metadata_index).prepare("doc-report")

    assert target == RedirectDownloadTarget(url="https://cdn.example.com/report.pdf")


async def test_signed_https_locator_is_invalid(test_config) -> None:
    metadata_index = AsyncMock()
    metadata_index.get.return_value = {
        "download_locator": "https://cdn.example.com/report.pdf?sig=secret"
    }

    with pytest.raises(SourceDownloadInvalidError):
        await _service(test_config, metadata_index).prepare("doc-report")


async def test_azure_locator_returns_signed_redirect(test_config) -> None:
    mutate_config(
        test_config, "corpus.sources.blob_connection_string", "AccountName=acct;AccountKey=dGVzdA=="
    )
    metadata_index = AsyncMock()
    metadata_index.get.return_value = {"download_locator": "azure://container/report.pdf"}

    with patch(
        "dlightrag.engine.rag.corpus.downloads.generate_azure_sas_url",
        return_value="https://acct.blob.core.windows.net/container/report.pdf?sig=x",
    ) as signer:
        target = await _service(test_config, metadata_index).prepare("doc-report")

    assert target == RedirectDownloadTarget(
        url="https://acct.blob.core.windows.net/container/report.pdf?sig=x"
    )
    signer.assert_called_once_with(
        connection_string=test_config.corpus.sources.blob_connection_string,
        raw_path="azure://container/report.pdf",
        expiry_seconds=test_config.corpus.sources.azure_sas_expiry,
    )


async def test_s3_locator_returns_signed_redirect(test_config) -> None:
    metadata_index = AsyncMock()
    metadata_index.get.return_value = {"download_locator": "s3://bucket/report.pdf"}

    with patch(
        "dlightrag.engine.rag.corpus.downloads.generate_s3_presigned_url",
        new_callable=AsyncMock,
        return_value="https://bucket.s3.example/report.pdf?sig=x",
    ) as signer:
        target = await _service(test_config, metadata_index).prepare("doc-report")

    assert target == RedirectDownloadTarget(url="https://bucket.s3.example/report.pdf?sig=x")
    signer.assert_awaited_once_with(
        raw_path="s3://bucket/report.pdf",
        expiry_seconds=test_config.corpus.sources.s3_presign_expiry,
        region=test_config.corpus.sources.s3_region,
    )


async def test_s3_credentials_failure_is_unavailable(test_config) -> None:
    metadata_index = AsyncMock()
    metadata_index.get.return_value = {"download_locator": "s3://bucket/report.pdf"}

    with (
        patch(
            "dlightrag.engine.rag.corpus.downloads.generate_s3_presigned_url",
            new_callable=AsyncMock,
            side_effect=S3CredentialsUnavailable("secret provider detail"),
        ),
        pytest.raises(SourceDownloadUnavailableError, match="S3 credentials not configured"),
    ):
        await _service(test_config, metadata_index).prepare("doc-report")


@pytest.mark.parametrize(
    "stored,expected",
    [
        ({"s3_region": "eu-north-1"}, "eu-north-1"),
        ({"s3_region": None}, None),
        (None, "us-east-1"),
        ({}, "us-east-1"),
    ],
)
async def test_s3_download_uses_durable_region(test_config, stored, expected) -> None:
    from dlightrag.engine.rag.retrieval.metadata_fields import SOURCE_RETRIEVAL_OPTIONS_FIELD

    mutate_config(test_config, "corpus.sources.s3_region", "us-east-1")
    metadata = AsyncMock()
    metadata.get.return_value = {
        "download_locator": "s3://bucket/report.pdf",
        SOURCE_RETRIEVAL_OPTIONS_FIELD: stored,
    }
    with patch(
        "dlightrag.engine.rag.corpus.downloads.generate_s3_presigned_url",
        new_callable=AsyncMock,
        return_value="https://bucket.s3.example/report.pdf?sig=x",
    ) as signer:
        await _service(test_config, metadata).prepare("doc-report")
    assert signer.await_args is not None
    assert signer.await_args.kwargs["region"] == expected


@pytest.mark.parametrize(
    "locator,stored",
    [
        ("s3://bucket/report.pdf", {"s3_region": 42}),
        ("s3://bucket/report.pdf", {"aws_secret_access_key": "bad"}),
        ("s3://bucket/report.pdf", []),
        ("https://example.com/report.pdf", {"s3_region": "eu-north-1"}),
    ],
)
async def test_download_rejects_invalid_source_options(test_config, locator, stored) -> None:
    from dlightrag.engine.rag.retrieval.metadata_fields import SOURCE_RETRIEVAL_OPTIONS_FIELD

    metadata = AsyncMock()
    metadata.get.return_value = {
        "download_locator": locator,
        SOURCE_RETRIEVAL_OPTIONS_FIELD: stored,
    }
    with pytest.raises(SourceDownloadInvalidError):
        await _service(test_config, metadata).prepare("doc-report")


async def test_source_download_http_response_sets_private_no_store_and_nosniff(
    tmp_path: Path,
) -> None:
    from dlightrag.adapters.http.source_download import source_download_response
    from dlightrag.application.corpus_admin.errors import (
        LocalDownloadTarget as AppLocalDownloadTarget,
    )
    from dlightrag.application.corpus_admin.errors import (
        RedirectDownloadTarget as AppRedirectDownloadTarget,
    )

    local_file = tmp_path / "memo.pdf"
    local_file.write_bytes(b"%PDF-1.4")
    corpora = AsyncMock()
    corpora.prepare_source_download.return_value = AppLocalDownloadTarget(
        path=local_file, media_type="application/pdf", filename="memo.pdf"
    )
    local_resp = await source_download_response(corpora, workspace="default", document_id="doc-1")
    assert local_resp.headers["cache-control"] == "private, no-store"
    assert local_resp.headers["x-content-type-options"] == "nosniff"

    corpora.prepare_source_download.return_value = AppRedirectDownloadTarget(
        url="https://bucket.example/memo.pdf?sig=x"
    )
    redirect_resp = await source_download_response(
        corpora, workspace="default", document_id="doc-2"
    )
    assert redirect_resp.headers["cache-control"] == "private, no-store"
    assert redirect_resp.headers["x-content-type-options"] == "nosniff"
