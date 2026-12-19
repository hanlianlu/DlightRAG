# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The paths an Agent's processes may see beyond their own Agentspace, declared in code.

An Agentspace is already the only place an Agent writes; the sandbox makes it the only place its
processes read, besides the layers capabilities declare. A capability declares what it reads
where it is composed, so the set of visible paths is reviewable beside the capability that asked
for it rather than configurable per deployment, and the sandbox is built from exactly that list
([ADR 0024](../../../../docs/adr/0024-the-agent-sees-only-its-workspace.md),
[ADR 0122](../../../../docs/adr/0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)).
The corpus working directory and the project tree are paths to refuse rather than paths to grant.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class DeclaredLayer:
    """One read-only path a capability needs beyond the Agentspace.

    ``environment`` names the layer to the capability's own scripts, set on every command beside
    the mount so the two come from one declaration and cannot drift apart.
    """

    path: Path
    capability: str
    environment: tuple[tuple[str, str], ...] = ()
    #: The volume a deployment that mounts its trees from volumes takes the layer from, for the
    #: capabilities that declare one of their own.
    volume: str = ""

    def resolved(self) -> Path:
        return self.path.expanduser().resolve()


@dataclass(frozen=True, slots=True)
class DeclaredLayers:
    """What a deployment declares once; one declaration serves every Run it answers.

    ``forbidden`` is a validation set rather than a mechanism: the corpus working directory and
    the project tree are absent from every mount by construction, and this is what refuses a
    declared layer that would put one of them back.
    """

    forbidden: tuple[Path, ...] = ()
    declared: tuple[DeclaredLayer, ...] = ()

    def __post_init__(self) -> None:
        for layer in self.declared:
            self.refuse(layer.path, layer.capability)

    def refuse(self, path: Path, capability: str) -> None:
        """Refuse one path a capability intends to serve, and say which tree it hit.

        Composition calls this for every root a capability *may* serve, not only the
        ones this Run mounts: a root nobody declares today is still a root an operator
        can misconfigure, and this is the line where that fails the process instead of
        leaking it into one Run.
        """
        resolved = path.expanduser().resolve()
        for forbidden in self.forbidden:
            refused = forbidden.expanduser().resolve()
            if (
                resolved == refused
                or resolved.is_relative_to(refused)
                or refused.is_relative_to(resolved)
            ):
                raise ValueError(
                    f"declared capability layer {path} ({capability}) "
                    f"overlaps {forbidden}, which the Agent may never see"
                )


__all__ = ["DeclaredLayer", "DeclaredLayers"]
