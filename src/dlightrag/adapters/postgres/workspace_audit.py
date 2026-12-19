# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Read-only workspace audit command: report orphan trees, delete nothing.

It reads the three kinds of tree the runtime's hourly orphan sweep judges by "no row names it": the
Agentspace's Run roots and Session head trees, and the Corpus Run stages past their grace. Where the
database holds no row of the kind beside trees on the volume, it says the database and the volume may
not belong together, which is the same question the sweep asks before it removes anything.
"""

import argparse
import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dlightrag.adapters.postgres.core._pool import pg_pool
from dlightrag.application.config.loading import get_config, load_config, set_config
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.corpus_admin.mutations import CorpusStageReclaimer
from dlightrag.engine.agent.run.agentspace import (
    audit_run_agentspaces,
    audit_session_heads,
    resolve_agentspace_root,
)
from dlightrag.engine.runtime.records import parse_run_id
from dlightrag.engine.runtime.sweep_gate import TreeAudit

DEFAULT_SAMPLE = 20


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for `dlightrag-workspace-audit`."""
    parser = argparse.ArgumentParser(
        description=(
            "Report Agent Workspace run roots whose Run row is gone, Session head trees whose "
            "Session row is gone, and Corpus Run stages past their grace whose Run row is gone. "
            "Read-only: this command never deletes; the runtime's orphan sweep is what removes them."
        ),
        suggest_on_error=True,
    )
    parser.add_argument("--env-file", help="Path to .env configuration file")
    parser.add_argument(
        "--root",
        help=(
            "Agent Workspace root to audit. Defaults to the configured one; name a path "
            "directly to audit trees an earlier configuration left behind. The Corpus Run "
            "stages are always the configured corpus directory's."
        ),
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=DEFAULT_SAMPLE,
        help=f"Orphan paths to list (default: {DEFAULT_SAMPLE}).",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    """Validate audit flags."""
    if args.sample < 0:
        raise SystemExit("--sample must be >= 0")
    if args.root is not None:
        root = Path(args.root).expanduser()
        if not root.is_absolute():
            raise SystemExit("--root must be an absolute path")


class ExistenceProbe:
    """The reads an audit needs, so it never composes the runtime stores.

    ``run_once`` runs one operation on a connection: the process pool's, or a test's own.
    """

    def __init__(
        self, run_once: Callable[[Callable[[Any], Awaitable[Any]]], Awaitable[Any]]
    ) -> None:
        self._run_once = run_once

    async def get_run_global(self, *, run_id: str) -> object | None:
        async def probe(conn: Any) -> object | None:
            return await conn.fetchval(
                "SELECT 1 FROM dlightrag_runs WHERE run_id = $1::uuid", uuid.UUID(run_id)
            )

        return await self._run_once(probe)

    async def any_run(self) -> bool:
        async def probe(conn: Any) -> bool:
            return bool(await conn.fetchval("SELECT EXISTS (SELECT 1 FROM dlightrag_runs)"))

        return await self._run_once(probe)

    async def agent_sessions_present(self, *, session_ids: Sequence[str]) -> frozenset[str]:
        parsed = sorted(
            {str(parsed) for parsed in map(parse_run_id, session_ids) if parsed is not None}
        )
        if not parsed:
            return frozenset()

        async def probe(conn: Any) -> frozenset[str]:
            rows = await conn.fetch(
                "SELECT DISTINCT session_id::text AS session_id "
                "FROM dlightrag_agent_sessions WHERE session_id = ANY($1::uuid[])",
                parsed,
            )
            return frozenset(str(row["session_id"]) for row in rows)

        return await self._run_once(probe)

    async def any_agent_session(self) -> bool:
        async def probe(conn: Any) -> bool:
            return bool(
                await conn.fetchval("SELECT EXISTS (SELECT 1 FROM dlightrag_agent_sessions)")
            )

        return await self._run_once(probe)


@dataclass(frozen=True, slots=True)
class WorkspaceAudit:
    """What one read-only pass observed; ``None`` for a kind of tree this deployment owns no root for."""

    run_roots: TreeAudit | None
    session_heads: TreeAudit | None
    corpus_stages: TreeAudit


async def run_audit(*, config: DlightragConfig, root: Path | None, sample: int) -> WorkspaceAudit:
    """Audit the Agent Workspace ``root`` (when there is one) and the Corpus Run stages against the operational store."""
    pg_pool.bind(config)
    probe = ExistenceProbe(pg_pool.run_once)
    try:
        run_roots = session_heads = None
        if root is not None:
            run_roots = await audit_run_agentspaces(workspace_root=root, store=probe, sample=sample)
            session_heads = await audit_session_heads(
                workspace_root=root, store=probe, sample=sample
            )
        corpus_stages = await CorpusStageReclaimer(config.corpus_dir_path).audit(
            probe, sample=sample
        )
        return WorkspaceAudit(run_roots, session_heads, corpus_stages)
    finally:
        await pg_pool.close()


def _print_tree_audit(label: str, audit: TreeAudit, *, without: str) -> None:
    print(
        f"  {label}: {audit.trees} found, {audit.orphan_count} without {without}, "
        f"{audit.unreadable} unreadable"
    )
    for path in audit.orphans:
        print(f"    orphan: {path}")
    if audit.mismatch is not None:
        print(f"    warning: {audit.mismatch}")


def main() -> None:
    """Entry point for `dlightrag-workspace-audit`."""
    parser = build_parser()
    args = parser.parse_args()
    validate_args(args)

    config = load_config(args.env_file) if args.env_file else get_config()
    set_config(config)
    logging.basicConfig(
        level=getattr(logging, config.observability.log_level.upper(), logging.INFO)
    )
    root = (
        Path(args.root).expanduser().resolve()
        if args.root
        else resolve_agentspace_root(
            execution_environment=config.answer.agent.execution_environment,
            workspace_root=config.answer.agent.workspace_root,
        )
    )
    report = asyncio.run(run_audit(config=config, root=root, sample=args.sample))
    if report.run_roots is None or report.session_heads is None:
        print(
            "No Agent Workspace root: this deployment has execution disabled and no "
            "named root, so it owns no workspace path. Pass --root to audit one."
        )
    else:
        print(f"Agent Workspace audit of {root}:")
        _print_tree_audit("run roots", report.run_roots, without="a Run row")
        _print_tree_audit(
            "Session head trees", report.session_heads, without="an Agent Session row"
        )
    print(f"Corpus Run stages under {config.corpus_dir_path}:")
    _print_tree_audit(
        "stages", report.corpus_stages, without="a Run row a day after their request began"
    )
    print("Nothing was deleted.")


__all__ = ["ExistenceProbe", "WorkspaceAudit", "build_parser", "main", "run_audit", "validate_args"]
