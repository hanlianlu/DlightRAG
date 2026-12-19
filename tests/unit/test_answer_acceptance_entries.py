# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Every way an Answer is accepted asks the access rules, and a new way cannot skip it.

The one acceptance (``AnswerRuns.accept``, which ``create`` and every transport and path call) asks the rules
about the workspaces it is given, in one of two ways. A person's own submission (no ``policies``) is asked
whether they may query them: whichever transport named them, and however (the composer's choice, a
conversation's last selection, a Schedule's). An acceptance given the values it is accepted under (``policies``:
a queued message's turn, a goal's round, a wake, a resume) is not a person's own: the rules are asked what its
standing may read now. So a path that forgets to ask the rules still asks them, and the one way to skip the
person's question is to pass ``policies=``, which this test holds to the paths that are meant to: a new
caller that passes it fails here until it is listed with the reason it is no person's own submission.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dlightrag.application.access.control import AccessDeniedError
from dlightrag.application.answer.accepted_policies import AcceptedPolicies
from dlightrag.application.errors import WorkspaceAccessRevokedError
from tests.support.answer_service import (
    ANSWER_OWNER,
    FakeRunStore,
    answer_run_request,
    build_answer_service,
)

SOURCE = Path(__file__).resolve().parents[2] / "src" / "dlightrag"

#: Where an acceptance is given the values it is accepted under, and why that is no person's own submission.
GIVEN_THE_VALUES = {
    ("application/answer/service/runs.py", "create"): "passes the caller's values on to ``accept``",
    ("application/answer/continuation/goal_rounds.py", "_start_round"): (
        "a goal's next round with no conversation: the record of the Run it continues, narrowed by a resume"
    ),
    ("application/web_conversations/service.py", "_drop_or_deliver_goal_round"): (
        "a goal round delivered: the record, narrowed by what the person who made it was under"
    ),
    ("application/web_conversations/service.py", "_start_held_turn"): (
        "queued words delivered: the record, narrowed by what the reader was under when they queued them"
    ),
    ("application/web_conversations/service.py", "_start_wake"): (
        "a turn a message woke: the record, narrowed by the Runs that sent the wakes"
    ),
    ("application/web_conversations/service.py", "accept_goal_round_now"): (
        "a goal round a person's command made starts as theirs (no ``policies``), and one nobody "
        "triggered (the recovery of a lost first round) is given the record's"
    ),
}


def _acceptances_given_values() -> Iterator[tuple[str, str]]:
    """Each (module, function) that calls ``accept`` or ``create`` with a ``policies`` keyword."""
    for path in sorted(SOURCE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for function in ast.walk(tree):
            if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            for call in ast.walk(function):
                if (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr in {"accept", "create"}
                    and any(keyword.arg == "policies" for keyword in call.keywords)
                ):
                    yield str(path.relative_to(SOURCE)), function.name
                    break


def test_only_the_paths_that_are_no_persons_own_submission_pass_the_values_an_acceptance_takes() -> (
    None
):
    found = set(_acceptances_given_values())

    assert found == set(GIVEN_THE_VALUES), (
        "an acceptance that is given its values (policies=) skips the question whether a person may query "
        "what it reads: list it in GIVEN_THE_VALUES with why it is not a person's own submission, or "
        "leave the values out so the person is asked. "
        f"unlisted: {sorted(found - set(GIVEN_THE_VALUES))}; listed but gone: "
        f"{sorted(set(GIVEN_THE_VALUES) - found)}"
    )


class Rules:
    """Access rules that refuse one workspace, and record what they were asked."""

    def __init__(self) -> None:
        self.required: list[tuple[str, ...]] = []
        self.readable_asked: list[tuple[str, ...]] = []

    async def require_query(self, caller: Any, /, *, workspaces: Any) -> None:
        self.required.append(tuple(workspaces))
        if "secret" in workspaces:
            raise AccessDeniedError("Access denied for action=workspace.query workspace=secret")

    async def standing(self, caller: Any, /, *, confirmed_at: Any = None) -> dict[str, Any]:
        return {"auth_mode": "jwt", "claims": {}, "confirmed_at": confirmed_at}

    async def readable(self, standing: Any, /, *, owner_id: str, workspaces: Any) -> list[str]:
        self.readable_asked.append(tuple(workspaces))
        return [workspace for workspace in workspaces if workspace != "secret"]

    async def fingerprint(self) -> str:
        return "rules"


CALLER: Any = SimpleNamespace(user_id="rita", auth_mode="jwt", claims={})
VALUES = AcceptedPolicies(effort_ceiling="max", active_run_limit=None, sandbox_egress="open")


async def test_a_persons_own_submission_is_refused_a_workspace_they_may_not_query_before_anything_is_stored() -> (
    None
):
    rules, store = Rules(), FakeRunStore()
    service = build_answer_service(store=store, access=rules)

    with pytest.raises(AccessDeniedError):
        await service.runs.create(
            request=answer_run_request(workspaces=("default", "secret")),
            owner_id=ANSWER_OWNER,
            caller=CALLER,
        )

    assert rules.required == [("default", "secret")]
    assert store.created == []


async def test_an_acceptance_given_its_values_asks_what_the_standing_may_read_now_and_not_the_person() -> (
    None
):
    rules, store = Rules(), FakeRunStore()
    service = build_answer_service(store=store, access=rules)

    with pytest.raises(WorkspaceAccessRevokedError):
        await service.runs.create(
            request=answer_run_request(workspaces=("secret",)),
            owner_id=ANSWER_OWNER,
            caller=None,
            policies=VALUES,
        )

    assert rules.required == []
    assert rules.readable_asked == [("secret",)]
    assert store.created == []
