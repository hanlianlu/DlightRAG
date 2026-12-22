# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Who changed the deployment's model configuration, and when (ADR 0127, Decision 6).

The audit says who moved what and when; the revisions say what was bound. It never holds a
secret, a key tag or a response body, so a row is as safe to read as the log line written beside
it.
"""

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from dlightrag.application.model_connections.models import LastCheck

logger = logging.getLogger(__name__)

type AuditAction = Literal[
    "create",
    "rename",
    "rotate",
    "retire",
    "revoke",
    "check",
    "publish",
    "restore",
    "delete",
    "prune",
    "catalogue",
]

#: What a publication of the Model Bindings or of the catalogue changed, as an audit row's subject.
BINDINGS_SUBJECT = "model-bindings"
CATALOGUE_SUBJECT = "model-catalogue"


@dataclass(frozen=True, slots=True)
class PublicationChecks:
    """How a publication was checked: the live calls it made, and those it did not repeat because
    the head it replaced already held them."""

    called: int
    reused: int


@dataclass(frozen=True, slots=True)
class AuditEntry:
    """One change to the model configuration. ``subject`` is what changed: a Connection's id, or
    the Model Bindings or the catalogue, whose ``from_revision`` and ``to_revision`` say how."""

    at: datetime
    actor: str
    action: AuditAction
    subject: str
    #: The Connection's ``secret_version`` after the change, where there is one.
    secret_version: int | None = None
    #: The outcome of the test call the change made or recorded, never its response.
    check: LastCheck | None = None
    #: The live calls a publication made; a publication commits only when every one passed.
    checks: PublicationChecks | None = None
    from_revision: str | None = None
    to_revision: str | None = None

    def check_outcome(self) -> dict[str, object] | None:
        """What of the checks the audit keeps: how they went, and never a response."""
        if self.check is not None:
            return {
                "outcome": self.check.outcome,
                "latency_ms": self.check.latency_ms,
                "error_class": self.check.error_class,
            }
        if self.checks is not None:
            return {"called": self.checks.called, "reused": self.checks.reused}
        return None

    def record(self) -> None:
        """Write the one structured log line this entry owes, with the row's own fields."""
        fields = {
            "at": self.at.isoformat(),
            "actor": self.actor,
            "action": self.action,
            "subject": self.subject,
            "from_revision": self.from_revision,
            "to_revision": self.to_revision,
            "secret_version": self.secret_version,
            "check_result": self.check_outcome(),
        }
        logger.info("model_config_audit %s", json.dumps(fields, sort_keys=True))


__all__ = [
    "BINDINGS_SUBJECT",
    "CATALOGUE_SUBJECT",
    "AuditAction",
    "AuditEntry",
    "PublicationChecks",
]
