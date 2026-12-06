# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The first-start seed (ADR 0127, Decision 9).

No file is read on every boot: that would undo an administrator's change. A writer that starts and
finds no Model Bindings head looks for ``model-seed.yaml`` in the working directory, applies it as
`models apply` does (actor ``seed``), and deletes it once the publication commits. Of writers
starting together one applies it and the others find its head. Where a head exists the database is
the configuration: the file is deleted and said so, and the publication itself is an insert that
loses to a head published after the check, which it never replaces. A seed that fails its check
publishes nothing and stays for the operator to fix. Why goes to the log; health, which is open to
anyone, gets only where and at which step, and neither ever holds a key.
"""

import logging
import re
from pathlib import Path

from dlightrag.application.errors import ApplicationError
from dlightrag.application.health import SeedFailure
from dlightrag.application.model_connections.apply import ModelsApplier
from dlightrag.application.model_connections.bindings_store import ModelBindingsStore
from dlightrag.application.model_connections.document import (
    SeedDocument,
    load_mapping,
    parse_document,
    parse_secrets,
)
from dlightrag.application.model_connections.publication import ModelBindingsRevisionConflict
from dlightrag.application.model_connections.registry import ModelBindingsRegistry

logger = logging.getLogger(__name__)

SEED_FILE = "model-seed.yaml"

#: The sections of the document a failure may be placed in; any other word is the operator's own.
_SECTIONS = frozenset({"connections", "keys", "chat", "embedding", "rerank", "web", "document"})


class ModelSeed:
    def __init__(
        self,
        *,
        path: Path,
        store: ModelBindingsStore,
        registry: ModelBindingsRegistry,
        applier: ModelsApplier,
        read_only: bool = False,
    ) -> None:
        self._path = path
        self._store = store
        self._registry = registry
        self._applier = applier
        self._read_only = read_only

    async def apply(self) -> tuple[SeedFailure, ...]:
        """Apply the seed if there is one and no head. Where it was not applied, the places it
        failed, or none: it was applied, there was none, or a head made it moot. A reader leaves
        it to a writer."""
        if self._read_only or not self._path.is_file():
            return ()
        return await self._store.exclusive_seed(self._apply)

    async def _apply(self) -> tuple[SeedFailure, ...]:
        await self._registry.reload_head()
        if self._registry.head_revision is not None:
            # Of writers starting together, the one that held the lock first applied the file and
            # deleted it, and there is nothing to say; a file that is still here was not used.
            if self._path.is_file():
                logger.warning(
                    "%s is not applied and is deleted: Model Bindings are already published, by "
                    "an administrator or by another writer that applied it, and the database is "
                    "the configuration",
                    SEED_FILE,
                )
                self._delete()
            return ()
        try:
            text = self._path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ()
        except (OSError, UnicodeDecodeError) as exc:
            # The exception's own text can hold a path or a stretch of the file: only its class.
            return self._failed(
                [
                    (
                        SeedFailure("seed", "read"),
                        f"{SEED_FILE} could not be read ({type(exc).__name__})",
                    )
                ]
            )
        try:
            seed = parse_document(SeedDocument, load_mapping(text, what=SEED_FILE), what=SEED_FILE)
            secrets = parse_secrets(seed.secrets)
        except ApplicationError as exc:
            return self._failed([(SeedFailure("seed", "parse"), str(exc))])
        try:
            result = await self._applier.apply(seed, secrets, actor="seed", require_no_head=True)
        except ModelBindingsRevisionConflict:
            logger.warning(
                "%s was applied as far as its Connections and no further: Model Bindings were "
                "published meanwhile, and the database is the configuration; it is deleted",
                SEED_FILE,
            )
            self._delete()
            return ()
        except ApplicationError as exc:
            return self._failed([(SeedFailure("seed", "apply"), str(exc))])
        if result.refused:
            return self._failed(
                [
                    (SeedFailure(_section(item.where), item.step), f"{item.where}: {item.reason}")
                    for item in result.refused
                ]
            )
        self._delete()
        return ()

    def _failed(self, failures: list[tuple[SeedFailure, str]]) -> tuple[SeedFailure, ...]:
        """The reasons go to the log in full; health is told only where and at which step."""
        logger.warning(
            "%s was not applied: %s", SEED_FILE, "; ".join(reason for _, reason in failures)
        )
        return tuple(failure for failure, _ in failures)

    def _delete(self) -> None:
        try:
            self._path.unlink(missing_ok=True)
        except OSError:
            logger.warning("%s could not be deleted; delete it by hand", SEED_FILE, exc_info=True)


def _section(where: str) -> str:
    """The section of the document a place is in: ``chat`` for ``chat.roles.extract.connection``."""
    section = re.split(r"[.\[]", where, maxsplit=1)[0]
    return section if section in _SECTIONS else "bindings"


__all__ = ["SEED_FILE", "ModelSeed"]
