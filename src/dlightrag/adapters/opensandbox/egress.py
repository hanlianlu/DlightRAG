# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The network policy every sandbox is created with.

Without a policy a sandbox reaches the Docker host's published ports, every container on the
bridge and on other Compose networks, other sandboxes' unauthenticated ``execd`` and, on a cloud
host, the metadata service. So every sandbox gets one, and the non-public floor is part of every
policy: the profile only decides what the rest of the network is (ADR 0122).
"""

from __future__ import annotations

from collections.abc import Sequence

from opensandbox.models.sandboxes import NetworkPolicy, NetworkRule

from dlightrag.engine.agent.environment.sandbox import EgressProfile

#: The destinations no profile may reach: this host and the networks around it (RFC 1918, link-local
#: including the metadata address, loopback, CGNAT, documentation, benchmarking, multicast, reserved,
#: IPv6 unspecified, loopback, IPv4-mapped, NAT64 well-known prefix, unique-local, link-local, and
#: multicast). It is a constant in code, not a setting, so a deployment cannot trade the property
#: away.
NON_PUBLIC_DENY: tuple[str, ...] = (
    "0.0.0.0/8",
    "10.0.0.0/8",
    "100.64.0.0/10",
    "127.0.0.0/8",
    "169.254.0.0/16",
    "172.16.0.0/12",
    "192.0.0.0/24",
    "192.0.2.0/24",
    "192.168.0.0/16",
    "198.18.0.0/15",
    "198.51.100.0/24",
    "203.0.113.0/24",
    "224.0.0.0/4",
    "240.0.0.0/4",
    "::/128",
    "::1/128",
    "::ffff:0:0/96",
    "64:ff9b::/96",
    "fc00::/7",
    "fe80::/10",
    "ff00::/8",
)


def network_policy(profile: EgressProfile, allow: Sequence[str]) -> NetworkPolicy:
    """The policy one profile means: the floor first, then the profile's own rules.

    ``open`` allows everything the floor does not deny. ``allowlist`` denies everything but the
    operator's domains, and the floor is still ahead of them, so a name that resolves to a
    non-public address (DNS rebinding) is refused whatever the list allows.
    """
    floor = [NetworkRule(action="deny", target=target) for target in NON_PUBLIC_DENY]
    if profile == "open":
        return NetworkPolicy(defaultAction="allow", egress=floor)
    return NetworkPolicy(
        defaultAction="deny",
        egress=[*floor, *(NetworkRule(action="allow", target=domain) for domain in allow)],
    )


__all__ = ["NON_PUBLIC_DENY", "network_policy"]
