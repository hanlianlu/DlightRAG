# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a sandbox's ``execd`` says is enforced inside it, judged against what the image asks of it.

The application image carries ``execd``'s isolation configuration (``docker/opensandbox-isolation.toml``),
so every sandbox starts with a privilege floor on the processes the Agent runs, and Landlock once
that is turned on. ``execd`` reports each layer as ``active``, ``disabled``, ``degraded`` or
``unsupported``. Some states follow from the image and are no fault, so the one place that says what
the file asks for, and what that makes expected, is ``IMAGE_PROFILE`` (ADR 0122).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from opensandbox.models.isolated import HardeningLayerState, IsolatedCapabilities

_ACTIVE = "active"
#: What ``execd`` names when it cannot trim the capability bounding set.
_NEEDS_SETPCAP = "CAP_SETPCAP"


@dataclass(frozen=True, slots=True)
class IsolationProfile:
    """What ``docker/opensandbox-isolation.toml`` asks for, and what that makes expected."""

    #: How ``execd`` supervises the sandbox: it is the container's init (1.3.0's default).
    init_mode: str = "pid1"
    #: ``[hardening] enabled``: ``no_new_privs`` and the seccomp deny-list, which must hold.
    hardening: bool = True
    #: ``[landlock] enabled``: when off, a ``disabled`` Landlock is the profile, not a fault.
    landlock: bool = False
    #: The image runs ``execd`` as its unprivileged user, which has no ``CAP_SETPCAP`` in effect,
    #: so the capability layer cannot trim the bounding set and reports ``degraded``. The
    #: processes have no capability in effect either way (``CapEff`` is 0 with ``no_new_privs``).
    unprivileged_execd: bool = True


#: Kept in step with the file by a test, so turning a layer on there fails here until it is judged.
IMAGE_PROFILE = IsolationProfile()


def _state(layer: HardeningLayerState | None) -> str:
    return (layer.state if layer else None) or "unreported"


def _expected_cap_drop(profile: IsolationProfile, layer: HardeningLayerState | None) -> bool:
    """Whether the capability layer is active, or degraded for the reason the profile expects."""
    state = _state(layer)
    if state == _ACTIVE:
        return True
    return (
        profile.unprivileged_execd
        and state == "degraded"
        and _NEEDS_SETPCAP in ((layer.message if layer else None) or "")
    )


def hardening_report(
    capabilities: IsolatedCapabilities, profile: IsolationProfile = IMAGE_PROFILE
) -> tuple[int, str]:
    """The log level and line for ``execd``'s state: a warning only if the profile is not met.

    A layer the profile expects active (the init, seccomp, and Landlock when the file turns it on)
    that is anything else is a warning, and so is a capability layer that is neither active nor
    degraded for the reason the profile expects. A Landlock the file leaves off, and the expected
    capability state, are information.
    """
    hardening = capabilities.hardening
    if hardening is None:
        return logging.WARNING, "The sandbox does not report its in-sandbox hardening state"
    layers = {
        "cap_drop": hardening.cap_drop,
        "seccomp": hardening.seccomp,
        "landlock": hardening.landlock,
    }
    unmet = [
        name
        for name, met in (
            ("init", hardening.init_mode == profile.init_mode),
            ("cap_drop", not profile.hardening or _expected_cap_drop(profile, layers["cap_drop"])),
            ("seccomp", not profile.hardening or _state(layers["seccomp"]) == _ACTIVE),
            ("landlock", not profile.landlock or _state(layers["landlock"]) == _ACTIVE),
        )
        if not met
    ]
    parts = [f"init={hardening.init_mode or 'unreported'}"]
    for name, layer in layers.items():
        reason = (
            f" ({layer.message})" if layer and layer.message and _state(layer) != _ACTIVE else ""
        )
        parts.append(f"{name}={_state(layer)}{reason}")
    if unmet:
        return (
            logging.WARNING,
            f"Sandbox hardening is not what the image asks for ({', '.join(unmet)}): "
            + ", ".join(parts),
        )
    return logging.INFO, "Sandbox hardening, as the image asks for it: " + ", ".join(parts)


__all__ = ["IMAGE_PROFILE", "IsolationProfile", "hardening_report"]
