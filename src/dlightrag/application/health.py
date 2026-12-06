# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Bounded process/component health and Operational State readiness."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

type ReadinessProbe = Callable[[], Awaitable[str | None]]
#: How far a process's Model Bindings head goes. ``unreadable``: a head is published, and this
#: release cannot read it (an option a later release removed, say); publishing a new one recovers.
#: ``sealed_unreadable``: the head reads, and the key ring cannot open the keys of a Connection it
#: names; restoring the ring, or entering the keys again, recovers.
type HeadState = Literal["unconfigured", "ready", "unreadable", "sealed_unreadable"]
#: Whether the deployment's Model Bindings can serve: the head's state, or what keeps it from it.
#: ``seed_failed`` is an unconfigured deployment whose first-start seed did not pass its check, and
#: ``embedding_mismatch`` a corpus the configured embedding cannot serve.
type ModelsState = Literal[
    "ready", "unconfigured", "unreadable", "sealed_unreadable", "seed_failed", "embedding_mismatch"
]
_EMBEDDING_MISMATCH = (
    "The embedding differs from what a corpus holds; rebuild it with dlightrag-rebuild-vdb"
)
_SEED_FAILURES_SHOWN = 10


@dataclass(frozen=True, slots=True)
class SeedFailure:
    """One place the first-start seed was not applied, in the fixed words ``/health`` may say:
    the section of the document and the step that refused. Why is for the log: /health is open."""

    where: str
    step: str


type HealthComponentName = Literal[
    "process",
    "operational_state",
    "run_coordinator",
    "cancellation_listener",
    "corpus_storage",
    "parser",
    "providers",
    "agent_workspace",
    "agent_sandbox",
    "database",
]
type HealthComponentStatus = Literal["healthy", "degraded", "starting", "unknown", "stopped"]

_COMPONENT_ORDER: tuple[HealthComponentName, ...] = (
    "process",
    "operational_state",
    "run_coordinator",
    "cancellation_listener",
    "corpus_storage",
    "parser",
    "providers",
    "agent_workspace",
    "agent_sandbox",
    "database",
)
_COMPONENT_DETAILS: dict[HealthComponentName, str] = {
    "process": "Process is stopping",
    "operational_state": "Operational State unavailable",
    "run_coordinator": "Run coordinator unavailable",
    "cancellation_listener": "Run cancellation listener unavailable",
    "corpus_storage": "Corpus storage unavailable",
    "parser": "Document parser unavailable",
    "providers": "Model providers unavailable",
    "agent_workspace": "Agent Workspace unavailable",
    "agent_sandbox": "Agent sandbox service unavailable",
    "database": "Operational database unavailable",
}


class _ReadinessCache:
    def __init__(self, ttl_seconds: float) -> None:
        self._ttl = max(0.0, float(ttl_seconds))
        self._deadline = 0.0
        self._detail: str | None = None
        self._probe: asyncio.Task[str | None] | None = None
        self._generation = 0

    async def detail(self, probe: ReadinessProbe) -> str | None:
        if time.monotonic() < self._deadline:
            return self._detail
        probing = self._probe
        if probing is None:
            generation = self._generation
            probing = self._probe = asyncio.ensure_future(probe())
            probing.add_done_callback(
                lambda task, generation=generation: self._memoize(task, generation)
            )
        return await asyncio.shield(probing)

    def _memoize(self, probing: asyncio.Task[str | None], generation: int) -> None:
        if self._probe is probing:
            self._probe = None
        if probing.cancelled() or probing.exception() is not None:
            return
        if generation != self._generation:
            return
        self._detail = probing.result()
        self._deadline = time.monotonic() + self._ttl

    def invalidate(self) -> None:
        self._generation += 1
        self._deadline = 0.0
        self._probe = None


class ApplicationHealth:
    """Own liveness, a fixed component view, and control-plane readiness."""

    def __init__(
        self,
        *,
        readiness_probe: ReadinessProbe | None,
        readiness_cache_seconds: float = 2.0,
    ) -> None:
        self._readiness_probe = readiness_probe
        self._readiness = _ReadinessCache(readiness_cache_seconds)
        self._ready = False
        self._closed = False
        self._components: dict[HealthComponentName, HealthComponentStatus] = {
            "process": "healthy",
            "operational_state": "starting",
            "run_coordinator": "starting",
            "cancellation_listener": "starting",
            "corpus_storage": "unknown",
            "parser": "unknown",
            "providers": "unknown",
            "agent_workspace": "unknown",
            "agent_sandbox": "unknown",
            "database": "unknown",
        }
        self._answer_image_capability: dict[str, object] = {
            "status": "unknown",
            "effective_max_images": 0,
            "configured_ceiling": 0,
            "model": None,
        }
        #: What an Agent's processes run in: `disabled` when the deployment runs no Agent
        #: environment, otherwise the sandbox runtime (`opensandbox:docker`, or
        #: `opensandbox:kubernetes`, with `+kata` when a secure runtime is configured).
        #: Composition declares it, and a Run records the same value (ADR 0122).
        self._agent_shell_confinement: str = "disabled"
        #: How many Agent Browser endpoints the deployment configures, whether it asks for
        #: Chromium's own sandbox, whether Agent Accounts and an Agent Mailbox are composed, and
        #: whether the deployment allows the Agent to register. Health reports the configuration
        #: alone and never reaches the pool or the bucket (ADR 0032, ADR 0034).
        self._agent_browser_endpoints = 0
        self._agent_browser_sandbox = True
        self._agent_accounts = False
        self._agent_registration_allowed = False
        self._agent_mailbox = False
        self._model_bindings_head: tuple[HeadState, str | None] = ("unconfigured", None)
        self._model_seed_failures: tuple[SeedFailure, ...] = ()
        self._embedding_mismatches: set[str] = set()

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def is_degraded(self) -> bool:
        return any(status == "degraded" for status in self._components.values())

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def warnings(self) -> tuple[str, ...]:
        """Return at most one fixed public detail for each known component."""
        return tuple(
            _COMPONENT_DETAILS[name]
            for name in _COMPONENT_ORDER
            if self._components[name] == "degraded"
        )

    @property
    def components(self) -> Mapping[str, Mapping[str, str]]:
        """Return the bounded, I/O-free public component projection."""
        return {
            name: {
                "status": status,
                **(
                    {"detail": _COMPONENT_DETAILS[name]}
                    if status in {"degraded", "stopped"}
                    else {}
                ),
            }
            for name in _COMPONENT_ORDER
            if (status := self._components[name])
        }

    @property
    def answer_image_capability(self) -> Mapping[str, object]:
        return dict(self._answer_image_capability)

    @property
    def agent_shell_confinement(self) -> str:
        return self._agent_shell_confinement

    def set_agent_shell_confinement(self, state: str) -> None:
        self._agent_shell_confinement = state

    @property
    def agent_browser(self) -> Mapping[str, object]:
        """The Agent Browser as configured: its state, endpoint count, sandbox, and whether it
        has Agent Accounts, may register them, and has an Agent Mailbox; no I/O."""
        return {
            "state": "configured" if self._agent_browser_endpoints else "disabled",
            "endpoints": self._agent_browser_endpoints,
            "sandbox": self._agent_browser_sandbox,
            "accounts": self._agent_accounts,
            "registration": self._agent_registration_allowed,
            "mailbox": self._agent_mailbox,
        }

    def set_agent_browser(
        self,
        *,
        endpoints: int,
        sandbox: bool,
        accounts: bool,
        registration_allowed: bool,
        mailbox: bool,
    ) -> None:
        self._agent_browser_endpoints = endpoints
        self._agent_browser_sandbox = sandbox
        self._agent_accounts = accounts
        self._agent_registration_allowed = registration_allowed
        self._agent_mailbox = mailbox

    @property
    def models_head_state(self) -> HeadState:
        """How far the Model Bindings head goes, as the process's registry holds it: what the
        database says and every process follows, and so the one reading of the models that two
        processes share. ``models_state`` adds what only this process sees."""
        state, _ = self._model_bindings_head
        return state

    @property
    def models_state(self) -> ModelsState:
        """Whether the Model Bindings can serve: the head's state, or what keeps it from it.

        The head says how far the deployment is configured, and the more basic state is the one
        reported: a corpus the embedding cannot serve shows once there is a head to serve it from.
        """
        state = self.models_head_state
        if state == "unconfigured" and self._model_seed_failures:
            return "seed_failed"
        if state == "ready" and self._embedding_mismatches:
            return "embedding_mismatch"
        return state

    @property
    def models(self) -> Mapping[str, object]:
        """Whether the Model Bindings can serve, with what an administrator does about it; no I/O."""
        state = self.models_state
        if state == "seed_failed":
            shown = self._model_seed_failures[:_SEED_FAILURES_SHOWN]
            return {
                "state": state,
                "failures": [{"where": item.where, "step": item.step} for item in shown],
                "failure_count": len(self._model_seed_failures),
            }
        if state == "embedding_mismatch":
            return {"state": state, "detail": _EMBEDDING_MISMATCH}
        _, revision = self._model_bindings_head
        return {
            "state": state,
            **({"revision": revision} if state in ("ready", "sealed_unreadable") else {}),
        }

    def set_model_bindings_head(self, state: HeadState, revision: str | None) -> None:
        """The head's state and revision as the process's registry holds them, set each time it
        moves."""
        self._model_bindings_head = (state, revision)

    def set_model_seed_failures(self, failures: Sequence[SeedFailure]) -> None:
        """What kept the first-start seed from being applied; none once it was."""
        self._model_seed_failures = tuple(failures)

    def mark_embedding_mismatch(self, workspace: str) -> None:
        self._embedding_mismatches.add(workspace)

    def clear_embedding_mismatch(self, workspace: str) -> None:
        self._embedding_mismatches.discard(workspace)

    def mark_component_degraded(self, component: HealthComponentName) -> None:
        if self._closed or component == "process":
            return
        self._components[component] = "degraded"
        if component == "operational_state":
            self._ready = False
            self._readiness.invalidate()

    def mark_component_healthy(self, component: HealthComponentName) -> None:
        if self._closed:
            return
        self._components[component] = "healthy"

    def mark_ready(self) -> None:
        """Mark only Operational State admission ready; keep dependency degradation."""
        if self._closed:
            return
        self._ready = True
        self._components["operational_state"] = "healthy"
        self._readiness.invalidate()

    def mark_not_ready(self) -> None:
        if self._closed:
            return
        self._ready = False
        self._components["operational_state"] = "degraded"
        self._readiness.invalidate()

    def mark_closed(self) -> None:
        self._ready = False
        self._closed = True
        self._components["process"] = "stopped"
        self._readiness.invalidate()

    def set_answer_image_capability(self, summary: Mapping[str, object]) -> None:
        self._answer_image_capability = dict(summary)

    async def readiness_detail(self) -> str | None:
        if not self._ready or self._closed:
            self._readiness.invalidate()
            return "RAG service is not ready"
        if self._readiness_probe is None:
            return None
        return await self._readiness.detail(self._readiness_probe)


__all__ = [
    "ApplicationHealth",
    "HealthComponentName",
    "HealthComponentStatus",
    "HeadState",
    "ModelsState",
    "ReadinessProbe",
    "SeedFailure",
]
