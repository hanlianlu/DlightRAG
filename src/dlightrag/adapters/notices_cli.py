# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""``dlightrag-notices``: an operator's word to the deployment's administrators (ADR 0042).

``post`` raises one ``operator.note`` Notice for the deployment audience: a maintenance window, a
credential about to expire, anything an operator wants every administrator to see where they
already look. Each post is its own Notice, so two posts of the same words are two Notices; an
administrator marks one Done. It is a one-shot command that exits non-zero where nothing was
stored.
"""

import argparse
import asyncio
import uuid
from collections.abc import Sequence

from dlightrag._compose import _compose
from dlightrag.adapters.postgres.core._pool import pg_pool
from dlightrag.application.application import Application
from dlightrag.application.config.loading import get_config, load_config, set_config
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.notices.core_types import OPERATOR_NOTE, OperatorNoteParams
from dlightrag.application.notices.model import DEPLOYMENT, Severity
from dlightrag.application.notices.push import PushDisabledError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DlightRAG operator notices command")
    parser.add_argument("--env-file", help="Path to .env configuration file")
    operations = parser.add_subparsers(dest="operation", required=True)
    post = operations.add_parser("post", help="Tell the deployment's administrators something")
    post.add_argument("title", help="One line, at most 80 characters")
    post.add_argument("--body", default="", help="One more line, at most 160 characters")
    post.add_argument(
        "--severity",
        choices=[str(severity) for severity in OPERATOR_NOTE.severities],
        default=str(Severity.INFO),
        help="info needs nothing from them, action asks them to act, alert is the product broken",
    )
    operations.add_parser(
        "rotate-push-key",
        help="Rotate the Web Push VAPID key pair and drop existing push subscriptions",
    )
    return parser


async def run_post(config: DlightragConfig, *, title: str, body: str, severity: Severity) -> bool:
    """Store one operator note; whether it was kept (it is not when the deployment is full)."""
    draft = OPERATOR_NOTE.draft(
        DEPLOYMENT,
        uuid.uuid4().hex,
        OperatorNoteParams(title=title, body=body),
        severity=severity,
    )
    pg_pool.bind(config)
    try:
        notices = Application(config, _compose(config)).notices
        await notices.start(validate_only=False)
        return await notices.keep(draft)
    finally:
        await pg_pool.close()


async def run_rotate_push_key(config: DlightragConfig) -> int:
    """Replace the VAPID key pair and drop every existing push subscription."""
    pg_pool.bind(config)
    try:
        app = Application(config, _compose(config))
        await app.notices.start(validate_only=False)
        return await app.push.rotate_vapid_key()
    finally:
        await pg_pool.close()


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = load_config(args.env_file) if args.env_file else get_config()
    set_config(config)
    if config.is_reader:
        raise SystemExit("This deployment is a read-only replica; run the command on a writer.")
    if args.operation == "rotate-push-key":
        try:
            dropped = asyncio.run(run_rotate_push_key(config))
        except PushDisabledError as exc:
            raise SystemExit(f"Refused: {exc}") from None
        print(f"Rotated VAPID key and dropped {dropped} push subscriptions.")
        return
    try:
        kept = asyncio.run(
            run_post(config, title=args.title, body=args.body, severity=Severity(args.severity))
        )
    except ValueError as exc:
        raise SystemExit(f"Refused: {exc}") from None
    if not kept:
        raise SystemExit("Not posted: the administrators already hold 200 open notices.")
    print("Posted.")


__all__ = ["build_parser", "main", "run_post", "run_rotate_push_key"]
