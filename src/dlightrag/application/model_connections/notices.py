# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What the Model Bindings tell the deployment's administrators through Notices (ADR 0042).

Two things can keep the models from serving, and they are told apart by who can see them:

- the head of the Model Bindings, which the database holds and every process follows. A process
  reads it, so any writer may state it: ``models.unavailable`` is raised while the head cannot
  serve and resolved once it can, and a writer reconciles it at its start, when the head
  changes, and every hour, from the head alone.
- a corpus the configured embedding cannot serve, which only the process that tried to build it
  has seen. Another process's reading of the head says nothing of it, so
  ``models.embedding_mismatch`` is raised where a build fails, resolved where one succeeds, and
  never reconciled: no process's pass can end what only another one found.
"""

from __future__ import annotations

import logging

from dlightrag.application.health import ApplicationHealth
from dlightrag.application.notices.core_types import (
    MODELS_EMBEDDING_MISMATCH,
    MODELS_UNAVAILABLE,
    EmbeddingMismatchParams,
    ModelsParams,
)
from dlightrag.application.notices.model import DEPLOYMENT, NoticeDraft, Severity, Target
from dlightrag.application.notices.sink import NoticeSink

logger = logging.getLogger(__name__)

#: The deployment has one set of Model Bindings, so its Notice has one key.
_SUBJECT = "bindings"


class ModelsNotices:
    def __init__(self, *, health: ApplicationHealth, notices: NoticeSink) -> None:
        self._health = health
        self._notices = notices

    async def reconcile(self) -> None:
        """Make the Notice say what the head says: there while the models cannot serve."""
        await self._notices.reconcile(MODELS_UNAVAILABLE.name, self._head_drafts)

    async def _head_drafts(self) -> list[NoticeDraft]:
        state = self._health.models_head_state
        if state == "ready":
            return []
        return [
            MODELS_UNAVAILABLE.draft(
                DEPLOYMENT,
                _SUBJECT,
                ModelsParams(state=state),
                # An unconfigured deployment waits on an administrator; any other state is the
                # product broken.
                severity=Severity.ACTION if state == "unconfigured" else Severity.ALERT,
                target=Target.settings("models"),
            )
        ]

    async def head_changed(self) -> None:
        """Follow the head once the process is up; startup's own settling is told by the first
        upkeep pass, not by the states it passes through."""
        if self._health.is_ready:
            await self.reconcile()

    async def embedding_mismatch(self, workspace: str) -> None:
        """A workspace build was refused because the embedding is not the one its vectors were
        made with. It never fails the build that found it."""
        try:
            await self._notices.raise_notice(
                MODELS_EMBEDDING_MISMATCH.draft(
                    DEPLOYMENT,
                    workspace,
                    EmbeddingMismatchParams(workspace=workspace),
                    target=Target.settings("models"),
                )
            )
        except Exception:
            logger.warning("Could not tell the administrators about a corpus", exc_info=True)

    async def embedding_cleared(self, workspace: str) -> None:
        """A workspace was built: whichever process found it unservable, it is not now."""
        try:
            await self._notices.resolve_notice(DEPLOYMENT, MODELS_EMBEDDING_MISMATCH.key(workspace))
        except Exception:
            logger.warning("Could not tell the administrators about a corpus", exc_info=True)


__all__ = ["ModelsNotices"]
