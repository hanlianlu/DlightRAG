# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a sandbox's hardening state means against what the image's isolation file asks for."""

from __future__ import annotations

import logging
import tomllib
from pathlib import Path

import pytest
from opensandbox.models.isolated import HardeningLayerState, HardeningStatus, IsolatedCapabilities

from dlightrag.adapters.opensandbox.hardening import (
    IMAGE_PROFILE,
    IsolationProfile,
    hardening_report,
)

_ACTIVE = HardeningLayerState(state="active")
_NO_SETPCAP = HardeningLayerState(
    state="degraded", message="cap_drop skipped: execd lacks CAP_SETPCAP (bounding-set trim)"
)
_LANDLOCK_OFF = HardeningLayerState(state="disabled", message="landlock not enabled")


def _state(
    *,
    init: str = "pid1",
    cap_drop: HardeningLayerState | None = _NO_SETPCAP,
    seccomp: HardeningLayerState | None = _ACTIVE,
    landlock: HardeningLayerState | None = _LANDLOCK_OFF,
) -> IsolatedCapabilities:
    status = HardeningStatus(init_mode=init, cap_drop=cap_drop, seccomp=seccomp, landlock=landlock)
    return IsolatedCapabilities(available=True, hardening=status)


def _degraded(reason: str) -> HardeningLayerState:
    return HardeningLayerState(state="degraded", message=reason)


def test_the_profile_is_what_the_images_isolation_file_asks_for() -> None:
    """Turning a layer on in the file fails here until the expectation is judged with it."""
    file = Path(__file__).resolve().parents[2] / "docker" / "opensandbox-isolation.toml"
    asked = tomllib.loads(file.read_text(encoding="utf-8"))

    assert IMAGE_PROFILE.hardening is asked["hardening"]["enabled"]
    assert IMAGE_PROFILE.landlock is asked["landlock"]["enabled"]


def test_the_state_the_image_makes_expected_is_information_not_a_warning() -> None:
    """The capability layer degraded for want of SETPCAP, and Landlock off, are the profile."""
    level, message = hardening_report(_state())

    assert level == logging.INFO
    assert message.startswith("Sandbox hardening, as the image asks for it: init=pid1")
    assert "cap_drop=degraded (cap_drop skipped: execd lacks CAP_SETPCAP" in message
    assert "landlock=disabled (landlock not enabled)" in message
    assert hardening_report(_state(cap_drop=_ACTIVE))[0] == logging.INFO  # a root execd


@pytest.mark.parametrize(
    ("capabilities", "unmet"),
    [
        # A layer the profile expects active, and is not.
        (_state(seccomp=_degraded("no seccomp")), "seccomp"),
        (_state(seccomp=HardeningLayerState(state="unsupported")), "seccomp"),
        (_state(seccomp=HardeningLayerState(state="disabled")), "seccomp"),
        (_state(seccomp=None), "seccomp"),
        (_state(init="subreaper"), "init"),
        # The capability layer neither active nor degraded for the reason the profile expects.
        (_state(cap_drop=_degraded("the bounding set is read-only")), "cap_drop"),
        (_state(cap_drop=HardeningLayerState(state="unsupported")), "cap_drop"),
    ],
)
def test_a_layer_the_image_expects_that_does_not_hold_is_a_warning(
    capabilities: IsolatedCapabilities, unmet: str
) -> None:
    level, message = hardening_report(capabilities)

    assert level == logging.WARNING
    assert f"({unmet})" in message


def test_landlock_is_judged_only_when_the_file_turns_it_on() -> None:
    on = IsolationProfile(landlock=True)
    broken = _state(landlock=_degraded("/opt/x does not exist"))

    assert hardening_report(broken)[0] == logging.INFO  # off in the file: not asked for
    assert hardening_report(_state(landlock=_ACTIVE), on)[0] == logging.INFO
    level, message = hardening_report(broken, on)
    assert level == logging.WARNING
    assert "(landlock)" in message and "landlock=degraded (/opt/x does not exist)" in message


def test_a_sandbox_that_reports_no_hardening_state_is_a_warning() -> None:
    assert hardening_report(IsolatedCapabilities())[0] == logging.WARNING
