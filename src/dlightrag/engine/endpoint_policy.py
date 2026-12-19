# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Which endpoints a deployment lets an operator-chosen URL name.

An administrator may choose an endpoint (a Personal MCP Connection's server, a Model Connection's
gateway); only the deployment decides which hosts are reachable, so one single operator can allow
the host name ``host.docker.internal`` (a name, never a port) for a local server while a
multi-tenant deployment refuses private hosts.
"""

from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict

from dlightrag.engine.network_admission import (
    avalidate_public_http_url,
    refuse_numeric_host_shorthand,
    validate_credential_free_query,
    validate_public_http_url,
)


class EndpointPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)
    allow_private_hosts: tuple[str, ...] = ()
    require_https: bool = True

    def admit(self, endpoint: str) -> None:
        """Raise ``ValueError`` unless the text of ``endpoint`` may be called under this policy.

        What the text names is judged here, not where the name leads: ``admit_resolved`` asks
        the resolver too. The error names no part of the URL: a refused value may be anything.
        """
        validate_public_http_url(endpoint, allow_private_hosts=self.allow_private_hosts)
        refuse_numeric_host_shorthand(endpoint, self.allow_private_hosts)
        validate_credential_free_query(endpoint)
        if (
            "#" in endpoint
            or any(ord(char) < 32 or char.isspace() for char in endpoint)
            or (self.require_https and urlsplit(endpoint).scheme != "https")
        ):
            raise ValueError("endpoint rejected by network policy")

    async def admit_resolved(self, endpoint: str) -> None:
        """Raise unless ``endpoint`` is admitted and every address its host resolves to is too.

        A name that leads to a private address (``nip.io`` names, ``host.docker.internal``,
        ``metadata.google.internal``) is refused unless the policy allow-lists the host. The
        answer is the resolver's of this moment: pinning the address a call connects to, against
        a name that changes its answer, is not done here or by any client; the deployment's
        network decides what a Run's process may reach (ADR 0127, ``docs/security.md``).
        """
        self.admit(endpoint)
        await avalidate_public_http_url(endpoint, allow_private_hosts=self.allow_private_hosts)


__all__ = ["EndpointPolicy"]
