# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A conversation's history as the server sends it, for a test that serves its own.

A page that reads a history differently from how the server wrote it says the history is
unavailable, which a test sees only as an answer that never draws. A test that routes ``/history``
to a payload of its own therefore writes what the test is about, and the server's own models fill
and check the rest: a field they carry that the test leaves out takes its default, and one they no
longer have is refused here, by name, before the browser reads it.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from dlightrag.adapters.http.browser.conversation_models import ConversationHistory


def history_wire(
    conversation: Mapping[str, Any], turns: Sequence[Mapping[str, Any]] = ()
) -> dict[str, Any]:
    """The response of ``GET /web/api/conversations/{id}/history`` for these turns."""
    return ConversationHistory.model_validate(
        {"conversation": conversation, "turns": list(turns)}
    ).model_dump(mode="json")
