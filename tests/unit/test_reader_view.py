# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""An administrator is shown a protected Skill's text as the record holds it (ADR 0046, ADR 0061).

The mask guards a proprietary Skill from a reader who is not its operator; the administrator can read
the Skill's own files on the server, so it protects them from nothing and only hinders debugging. The
gate is one per-request view, handed to every surface a reader reads through, and these tests pin the
three things that make it safe: who is an administrator, that each surface shows an administrator the
record and anyone else the placeholder, and that no surface reaches for the process's mask itself.
"""

import ast
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from dlightrag.adapters.http.browser.answer_events import ReaderFrameRenderer
from dlightrag.adapters.http.rest.routes.runs import run_event_renderer
from dlightrag.application.access.control import (
    AccessAction,
    AccessControl,
    AccessRule,
    AccessSettings,
    AllowAllAccessControl,
    access_control_from_settings,
)
from dlightrag.application.access.principal import UserContext
from dlightrag.application.answer.results import project_answer_result, store_answer_result
from dlightrag.application.runs import RunEvent
from dlightrag.application.skills import identity_protection, reader_view
from dlightrag.engine.agent.skill_protection import (
    MASK_PLACEHOLDER,
    ProtectedTextIndex,
    ReaderView,
)
from tests.support.standing import age_of, utc_now

_PROTECTED = (
    "The run ledger is the first thing a calculation states: every input carries the period "
    "it was observed in, the source that stated it, and the mechanism by which it reaches "
    "the conclusion. An input nobody can date is an input nobody can defend."
)
_INDEX = ProtectedTextIndex.build([("skill", "references/method.md", _PROTECTED.encode())])
_ORDINARY = ReaderView(mask=_INDEX.mask, index=_INDEX)
_ADMINISTRATOR = ReaderView.administrator()


class _NoCreators:
    async def workspace_creators(self, workspaces: Sequence[str]) -> dict[str, str]:
        return {}


class _Unreachable(AllowAllAccessControl):
    async def check(self, *_args: Any, **_kwargs: Any) -> None:
        raise ConnectionError("the access store is down")


def _rules(**roles: tuple[str, ...]) -> AccessControl:
    return access_control_from_settings(
        AccessSettings(
            rules=tuple(
                AccessRule(claim="role", value=role, workspaces=("*",), actions=actions)
                for role, actions in roles.items()
            ),
        ),
        creators=_NoCreators(),
        standing_age=age_of(),
        clock=utc_now,
    )


def _user(role: str | None = None, *, mode: str = "jwt") -> UserContext:
    return UserContext(
        user_id="someone", auth_mode=mode, claims={} if role is None else {"role": role}
    )


@pytest.mark.parametrize(
    ("access", "subject", "administrator"),
    [
        # A deployment with no rules has one operator, who holds every Action.
        (AllowAllAccessControl(), _user(mode="none"), True),
        (AllowAllAccessControl(), _user(mode="simple"), True),
        (AllowAllAccessControl(), None, True),
        # With rules, the admin preset carries the Action and no other preset does.
        (_rules(boss=("admin",), staff=("common_user",)), _user("boss"), True),
        (_rules(boss=("admin",), staff=("common_user",)), _user("staff"), False),
        (_rules(boss=("admin",), staff=("common_user",)), _user(), False),
        (_rules(boss=("admin",), staff=("common_user",)), None, False),
        # An Action named over every workspace grants it by itself.
        (_rules(auditor=(AccessAction.PROTECTED_SKILL_TEXT_READ,)), _user("auditor"), True),
        # A check that cannot be made is no grant.
        (_Unreachable(), _user("boss"), False),
    ],
)
async def test_an_administrator_is_the_caller_who_holds_the_action(
    access: AccessControl, subject: UserContext | None, administrator: bool
) -> None:
    view = await reader_view(identity_protection(), access, subject)

    assert view.withholds is not administrator
    assert view(_PROTECTED) == _PROTECTED


async def test_an_ordinary_reader_is_handed_the_process_gate_and_an_administrator_none() -> None:
    protection = identity_protection()

    ordinary = protection.reader(administrator=False)
    administrator = protection.reader(administrator=True)

    assert ordinary.withholds and ordinary.mask == protection.mask
    assert not administrator.withholds
    assert administrator("any text") == "any text"
    assert not administrator.index, "an administrator's stream is held back by nothing"


def _event(sequence: int, event_type: str, payload: dict[str, Any]) -> RunEvent:
    return RunEvent(
        sequence=sequence, event_type=event_type, payload=payload, created_at=datetime.now(UTC)
    )


def _frame_data(frame: str) -> Any:
    return json.loads(frame.split("data: ", 1)[1].strip())


async def test_a_browser_stream_releases_the_passage_to_an_administrator_and_masks_it_for_others() -> (
    None
):
    text = f"I read: {_PROTECTED} That is all."
    pieces = [text[offset : offset + 11] for offset in range(0, len(text), 11)]

    shown: dict[str, str] = {}
    for name, view in (("ordinary", _ORDINARY), ("administrator", _ADMINISTRATOR)):
        renderer = ReaderFrameRenderer(view)
        frames = [
            _frame_data(await renderer(_event(number, "token", {"text": piece})))
            for number, piece in enumerate(pieces, start=1)
        ]
        shown[name] = "".join(frame for frame in frames)

    # The stream holds back the last few words until its end, as it does for anyone; what it has
    # released of the passage is the passage itself.
    assert _PROTECTED[:100] in shown["administrator"]
    assert _PROTECTED[:40] not in shown["ordinary"] and MASK_PLACEHOLDER in shown["ordinary"]


def test_a_rest_stream_releases_the_passage_to_an_administrator_and_masks_it_for_others() -> None:
    text = f"I read: {_PROTECTED} That is all."
    pieces = [text[offset : offset + 11] for offset in range(0, len(text), 11)]

    shown: dict[str, str] = {}
    for name, view in (("ordinary", _ORDINARY), ("administrator", _ADMINISTRATOR)):
        render = run_event_renderer(
            downloadable_workspaces=None,
            visual_workspaces=None,
            run_id="run-1",
            run_kind="answer",
            reader=view,
        )
        frames = [
            _frame_data(render(_event(number, "token", {"text": piece})))["text"]
            for number, piece in enumerate(pieces, start=1)
        ]
        shown[name] = "".join(frames)

    # The stream holds back the last few words until its end, as it does for anyone; what it has
    # released of the passage is the passage itself.
    assert _PROTECTED[:100] in shown["administrator"]
    assert _PROTECTED[:40] not in shown["ordinary"] and MASK_PLACEHOLDER in shown["ordinary"]


def test_a_stored_answer_is_projected_whole_for_an_administrator_and_masked_for_others() -> None:
    stored = store_answer_result(
        answer=f"The method:\n\n{_PROTECTED}\n\nThat is it.",
        contexts={},
        sources=[],
        evidence_images=[],
        trace={},
        image_descriptions=[],
    )

    ordinary = project_answer_result(stored, reader=_ORDINARY)
    administrator = project_answer_result(stored, reader=_ADMINISTRATOR)

    assert _PROTECTED not in ordinary["answer"] and MASK_PLACEHOLDER in ordinary["answer"]
    assert _PROTECTED in administrator["answer"]


#: The modules that turn a request into a view, which is the one place the process's gate is asked.
_REQUEST_HELPERS = frozenset(
    {
        "http/browser/deps.py",
        "http/rest/routes/deps.py",
        "mcp/server.py",
    }
)

#: The ways an adapter could make a view of its own instead of the one its request resolved to: the
#: process's protection (its mask, its index, or a reader made for a chosen role), and the view an
#: administrator is shown. Building a ``ReaderView`` is the third, told apart from naming the type.
_VIEW_MAKERS = frozenset({"skill_protection", "administrator"})


def _makes_a_view(node: ast.AST) -> str | None:
    """What a syntax node makes a view of, if it is one of the ways: an attribute, a variable, an
    import, a keyword or a parameter named for it, or a call of the ``ReaderView`` constructor."""
    if isinstance(node, ast.Call) and _identifier(node.func) == "ReaderView":
        return "ReaderView(...)"
    name = _identifier(node)
    return name if name in _VIEW_MAKERS else None


def _identifier(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.alias):
        return node.name.rsplit(".", 1)[-1]
    if isinstance(node, (ast.keyword, ast.arg)):
        return node.arg
    return None


def test_no_transport_makes_a_view_except_the_helper_that_resolves_a_request_to_one() -> None:
    """Showing the text on one surface and a placeholder on another would be inconsistent.

    Every reader surface of a transport takes the view its request resolved to, and the type checker
    holds that every projection is handed one. What it cannot hold is a route that makes its own: it
    reads the process's gate (``application.skill_protection.mask``), asks for the administrator's
    view, or builds a ``ReaderView``. Any of those can show the text on one page and the placeholder
    on the next, or to a caller the access rules named a reader. The check reads the syntax, so an
    alias (``important = app.skill_protection.mask``) is as visible as the plain name.
    """
    root = Path(__file__).resolve().parents[2] / "src" / "dlightrag" / "adapters"
    offenders = [
        f"{path.relative_to(root).as_posix()}:{getattr(node, 'lineno', 0)}: {made}"
        for path in sorted(root.rglob("*.py"))
        if path.relative_to(root).as_posix() not in _REQUEST_HELPERS
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if (made := _makes_a_view(node)) is not None
    ]

    assert offenders == []


def test_the_guard_sees_an_alias_of_the_process_gate_and_the_other_ways_to_make_a_view() -> None:
    """The check would pass over a file that hides the name behind an assignment, so it is proved."""
    source = (
        "important = app.skill_protection.mask\n"
        "shown = ReaderView.administrator()\n"
        "made = ReaderView(mask=lambda text: text, index=index)\n"
        "def route(reader: ReaderView) -> None: ...\n"
    )

    made = {_makes_a_view(node) for node in ast.walk(ast.parse(source))} - {None}

    assert made == {"skill_protection", "administrator", "ReaderView(...)"}
