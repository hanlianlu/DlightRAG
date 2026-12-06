# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""``dlightrag-models``: a deployment's models from the command line (ADR 0127, Decision 9).

``status`` says where the deployment's models are, with no key (the setup wizard asks it).
``apply FILE`` states the deployment's Connections and Model Bindings in one document and applies
it as an administrator in Settings would: the same services, validation, live check and audit
(actor ``cli:models-apply``). The keys are never in the file: they are read from standard input,
as one JSON or YAML mapping of Connection name to a key, a list of keys, or ``{keys, headers}``.
It is a one-shot command for the container: applying the same document twice changes nothing, and
it exits non-zero where anything is refused.
"""

import argparse
import asyncio
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dlightrag._compose import _compose
from dlightrag.adapters.postgres.core._pool import pg_pool
from dlightrag.adapters.postgres.model_bindings import PGModelBindingsStore
from dlightrag.application.application import Application
from dlightrag.application.config.loading import get_config, load_config, set_config
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.errors import ApplicationError
from dlightrag.application.model_connections.apply import ApplyInterrupted, ApplyResult
from dlightrag.application.model_connections.document import (
    ModelsDocument,
    SeedDocument,
    load_mapping,
    parse_document,
    parse_secrets,
)
from dlightrag.application.model_connections.models import RotationFailure
from dlightrag.application.model_connections.seed import SEED_FILE

ACTOR = "cli:models-apply"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DlightRAG model configuration command")
    parser.add_argument("--env-file", help="Path to .env configuration file")
    operations = parser.add_subparsers(dest="operation", required=True)
    apply = operations.add_parser(
        "apply", help="Apply a document of Connections and Model Bindings; keys come from stdin"
    )
    apply.add_argument("file", type=Path, help="The YAML document: connections and bindings")
    operations.add_parser(
        "status", help="Print as JSON where the models are (head, seed or none), roles and no key"
    )
    return parser


def summarize_bindings(bindings: Mapping[str, Any]) -> dict[str, Any]:
    """What each role calls, one line a role: ``provider · model`` and never an endpoint or a key."""

    def line(assignment: Any) -> str:
        if not isinstance(assignment, Mapping):
            return str(assignment)
        return f"{assignment.get('provider')} · {assignment.get('model')}"

    chat = bindings.get("chat") or {}
    roles: dict[str, Any] = {"default": line(chat.get("default"))}
    roles.update({role: line(value) for role, value in (chat.get("roles") or {}).items()})
    embedding = bindings.get("embedding") or {}
    roles["embedding"] = f"{line(embedding)} (dim {embedding.get('dim')})"
    rerank = bindings.get("rerank") or {}
    roles["rerank"] = rerank.get("strategy") if rerank.get("enabled") else "off"
    web = bindings.get("web") or {}
    for chain in ("search", "extract"):
        steps = [step.get("adapter") for step in web.get(chain) or ()]
        roles[f"web {chain}"] = ", ".join(steps) or "off"
    return roles


def _seed_bindings(path: Path) -> Mapping[str, Any] | None:
    """The bindings of a seed that waits at ``path``, or None; its keys are neither kept nor said."""
    try:
        text = path.read_text(encoding="utf-8")
        return parse_document(
            SeedDocument, load_mapping(text, what=SEED_FILE), what=SEED_FILE
        ).bindings
    except OSError, ApplicationError:
        return None


async def run_status(config: DlightragConfig) -> dict[str, Any]:
    """Where the deployment's models are: Model Bindings in the database (``head``), a first-start
    seed that still waits in the working directory (``seed``), or neither (``none``). ``unknown``
    is a database that does not answer and no seed to say: a head may be there. Roles are listed,
    never a key, and the key ring is not opened."""
    seed = _seed_bindings(config.working_dir_path / SEED_FILE)
    pg_pool.bind(config)
    store = PGModelBindingsStore()
    revision, roles = None, None
    try:
        await store.initialize(validate_only=True)
        revision = await store.head_revision()
        if revision is not None:
            try:
                published = await store.revision(revision)
                roles = (
                    None
                    if published is None
                    else summarize_bindings(published.document.model_dump(mode="json"))
                )
            except ApplicationError, RuntimeError:  # a head this release cannot read
                pass
        reachable = True
    except Exception:  # noqa: BLE001 - a database that does not answer is a state, not a failure
        reachable = False
    finally:
        await store.aclose()
        await pg_pool.close()
    if revision is not None:
        state = "head"
    elif seed is not None:
        state, roles = "seed", summarize_bindings(seed)
    else:
        state = "none" if reachable else "unknown"
    return {
        "state": state,
        "revision": revision,
        "roles": roles,
        "seed_pending": seed is not None,
    }


async def run_apply(config: DlightragConfig, *, document_text: str, keys_text: str) -> ApplyResult:
    """Apply the document with the keys beside it; what the document or keys get wrong is an
    ``ApplicationError`` before anything is changed."""
    document = parse_document(
        ModelsDocument, load_mapping(document_text, what="the document"), what="the document"
    )
    secrets = parse_secrets(load_mapping(keys_text, what="the keys on standard input"))
    pg_pool.bind(config)
    try:
        return await Application(config, _compose(config)).apply_models(
            document, secrets, actor=ACTOR
        )
    finally:
        await pg_pool.close()


def _failed(failures: Sequence[RotationFailure]) -> str:
    """What a rotated key that did not pass its check says: each place, and how it failed."""
    calls = ", ".join(
        f"{item.where or 'the call checked'}: {item.error_class}" for item in failures
    )
    return f" (the new key was saved, but its check failed: {calls})" if failures else ""


def report(result: ApplyResult) -> None:
    """One line for each Connection and for the bindings; never a key."""
    for connection in result.connections:
        print(f"Connection {connection.name}: {connection.action}{_failed(connection.failures)}")
    if result.revision is not None:
        print(
            f"Model Bindings: {'published' if result.published else 'unchanged'} {result.revision}"
        )
    sys.stdout.flush()
    for item in result.refused:
        print(f"refused at {item.step} ({item.where}): {item.reason}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = load_config(args.env_file) if args.env_file else get_config()
    set_config(config)
    if args.operation == "status":
        print(json.dumps(asyncio.run(run_status(config))))
        return
    if config.is_reader:
        raise SystemExit("This deployment is a read-only replica; run the command on a writer.")
    if sys.stdin.isatty():
        raise SystemExit("Pipe the keys to standard input: a JSON or YAML mapping of name to key.")
    try:
        document_text = args.file.read_text(encoding="utf-8")
    except OSError as exc:
        raise SystemExit(f"Cannot read {args.file}: {exc.strerror}") from None
    try:
        result = asyncio.run(
            run_apply(config, document_text=document_text, keys_text=sys.stdin.read())
        )
    except ApplyInterrupted as exc:
        report(ApplyResult(exc.applied))  # what was written before it stopped stays, and is said
        raise SystemExit(f"Refused: {exc}") from None
    except ApplicationError as exc:
        raise SystemExit(f"Refused: {exc}") from None
    report(result)
    if result.refused:
        raise SystemExit(1)


__all__ = [
    "ACTOR",
    "build_parser",
    "main",
    "report",
    "run_apply",
    "run_status",
    "summarize_bindings",
]
