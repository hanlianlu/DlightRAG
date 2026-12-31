# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for WebGUI route endpoints."""

import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import jwt
import pytest
from httpx import ASGITransport, AsyncClient

from dlightrag.adapters.http.server import create_app
from dlightrag.application.access.control import (
    AccessAction,
    access_control_from_settings,
)
from dlightrag.application.access.principal import (
    DEPLOYMENT_OWNER_ID,
    owner_id_from_principal,
)
from dlightrag.application.access.workspaces import AccessGate, WorkspaceRecord
from dlightrag.application.answer.image_capability import AnswerImageCapability
from dlightrag.application.answer.service.contracts import AgentEffortOffer
from dlightrag.application.config.sections import (
    AccessControlConfig,
    AccessControlRuleConfig,
    DlightragConfig,
)
from dlightrag.application.corpus_admin.errors import WorkspaceNotFoundError
from dlightrag.application.corpus_admin.file_panel import (
    FilePanelCursor,
    FilePanelCursorCodec,
    FilePanelPageRequest,
)
from dlightrag.application.corpus_admin.mutations import UploadLimits
from dlightrag.application.corpus_admin.workspace_catalog import (
    WorkspaceCatalogCursor,
    WorkspaceCatalogCursorCodec,
    WorkspaceCatalogPage,
)
from dlightrag.application.runs import RunAdmissionLimitExceededError
from dlightrag.application.settings.projections import access_settings
from dlightrag.engine.agent.skills import SkillCatalog, builtin_skills_root, owner_skill_root
from tests.support.application_double import application_double
from tests.support.config_helpers import mutate_config
from tests.support.standing import age_of, utc_now
from tests.unit.conftest import answer_capabilities

CONVERSATION_ID = "11111111-1111-4111-8111-111111111111"
SUBMISSION_ID = "22222222-2222-4222-8222-222222222222"
#: The document types an Answer Run reads, which the Web composer offers.
_READABLE_EXTENSIONS = (
    "conf",
    "css",
    "csv",
    "docx",
    "htm",
    "html",
    "ini",
    "js",
    "json",
    "log",
    "md",
    "pdf",
    "pptx",
    "properties",
    "py",
    "rtf",
    "scss",
    "sh",
    "sql",
    "tex",
    "ts",
    "txt",
    "xlsx",
    "xml",
    "yaml",
    "yml",
)


def _builtin_skills() -> list[dict[str, str]]:
    """The listing entries the packaged SKILL.md files declare."""
    catalog = SkillCatalog.discover(builtin_root=builtin_skills_root())
    return [
        {"name": skill.name, "description": skill.description, "source": "builtin"}
        for skill in catalog.metadata
    ]


def _listing(*others: dict[str, str]) -> dict[str, list[dict[str, str]]]:
    """What /web/api/skills lists: every Skill, ordered by name."""
    return {"skills": sorted([*_builtin_skills(), *others], key=lambda skill: skill["name"])}


# Allow-all deployments offer every Corpus Mutation, and the default is never deleted.
_EVERY_CHANGE = ["ingest", "replace", "delete", "retry", "reset", "delete_workspace"]
_DEFAULT_CHANGES = ["ingest", "replace", "delete", "retry", "reset"]
# Read-only is no preset: a deployment that wants it names the read Actions.
_READ_ONLY_ACTIONS = [
    AccessAction.WORKSPACE_QUERY,
    AccessAction.WORKSPACE_LIST_FILES,
    AccessAction.WORKSPACE_DOWNLOAD_SOURCE,
    AccessAction.WORKSPACE_READ_METADATA,
    AccessAction.WORKSPACE_READ_VISUAL_ASSET,
]


class _Creators:
    """The registry's creator column, as the access policy reads it."""

    def __init__(self, creators: dict[str, str]) -> None:
        self._creators = creators

    async def workspace_creators(self, workspaces) -> dict[str, str]:
        return {name: self._creators[name] for name in workspaces if name in self._creators}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_application(test_config: DlightragConfig):
    """Create an Application-shaped Web route test double."""
    application = application_double(test_config)
    application.answers.runs.capabilities.return_value = answer_capabilities(
        AnswerImageCapability(
            status="supported",
            configured_ceiling=8,
            effective_max_images=8,
            provider="test",
            base_url=None,
            model="test-model",
            failure_kind=None,
        )
    )
    # The bootstrap offers exactly what this deployment can apply.
    application.answers.runs.agent_effort_offer.return_value = AgentEffortOffer(
        ("low", "high", "max"), None
    )
    # Answer feedback is offered, as in a deployment whose policy nobody has edited.
    application.policies.value_for.return_value = True
    corpora = application.corpora
    corpora.list_workspaces.return_value = ["default", "test_ws"]
    corpora.workspace_exists.return_value = True
    corpora.file_panel_cursor_codec = FilePanelCursorCodec(b"web-file-panel-test-secret")
    corpora.alist_workspace_records.return_value = [
        {
            "workspace": "default",
            "display_name": "Default",
            "embedding_model": "voyage-multimodal-3.5",
        },
        {
            "workspace": "test_ws",
            "display_name": "Test Workspace",
            "embedding_model": "voyage-multimodal-3.5",
        },
    ]
    corpora.list_workspace_records_page.return_value = WorkspaceCatalogPage(
        items=(
            {
                "workspace": "default",
                "display_name": "Default",
                "embedding_model": "voyage-multimodal-3.5",
                "created_at": None,
                "updated_at": None,
            },
            {
                "workspace": "test_ws",
                "display_name": "Test Workspace",
                "embedding_model": "voyage-multimodal-3.5",
                "created_at": None,
                "updated_at": None,
            },
        ),
        next_cursor=None,
        fetched_rows=2,
    )
    corpora.workspace_catalog_cursor_codec = WorkspaceCatalogCursorCodec(
        b"web-workspace-catalog-test-secret"
    )
    corpora.file_panel_snapshot.return_value = {
        "files": [{"filename": "test.pdf", "file_path": "/tmp/test.pdf"}],
        "next_cursor": None,
        "fetched_rows": 1,
    }
    corpora.failed_file_snapshot.return_value = {
        "failed": [],
        "next_cursor": None,
        "fetched_rows": 0,
    }
    corpus_run = SimpleNamespace(
        run_id="0199a0a0-0000-7000-8000-0000000000bb",
        run_kind="corpus_mutation",
        lane="corpus_mutation",
        status="queued",
    )
    corpus_mutations = application.corpus_mutations
    for accept in (
        corpus_mutations.create_retry,
        corpus_mutations.create_staged_batch,
        corpus_mutations.create_delete,
        corpus_mutations.create_reset,
        corpus_mutations.create_workspace_delete,
    ):
        accept.return_value = SimpleNamespace(run=corpus_run)
    corpus_mutations.upload_limits = UploadLimits(
        file_bytes=100 * 1024 * 1024, request_bytes=512 * 1024 * 1024
    )
    application.runs.get.return_value = None
    application.runs.get_global.return_value = None
    application.runs.resume_repair.return_value = True
    return application


@pytest.fixture
def web_app(mock_application):
    """Create the FastAPI app with its Application-shaped double installed."""
    application = create_app()
    application.state.application = mock_application
    return application


@pytest.fixture
async def client(web_app):
    """Create httpx async client for web route testing."""
    transport = ASGITransport(app=web_app)
    async with AsyncClient(
        transport=transport,
        base_url="http://test",
        cookies={"dlightrag_workspace": "default"},
        follow_redirects=False,
    ) as c:
        yield c


async def test_web_lifespan_initializes_one_app_scoped_conversation_service(
    monkeypatch: pytest.MonkeyPatch, test_config: DlightragConfig
) -> None:
    from dlightrag.adapters.http import server as api_server

    application = application_double(test_config)
    conversation_service = application.web_conversations
    app = create_app()
    create_application = AsyncMock(return_value=application)
    monkeypatch.setattr(api_server, "create_application", create_application)

    async with app.router.lifespan_context(app):
        assert app.state.application.web_conversations is conversation_service

    # The API process is the one that serves the Web: it keeps the conversation retention and the
    # writer-only upkeep, which the MCP process (composed without it) leaves off.
    assert create_application.await_args is not None
    assert create_application.await_args.kwargs["web_enabled"] is True
    conversation_service.aclose.assert_not_awaited()
    application.aclose.assert_awaited_once_with()


async def test_skills_endpoint_merges_owner_skills(
    client, test_config: DlightragConfig, tmp_path: Path
) -> None:
    mutate_config(test_config, "answer.agent.skills_root", str(tmp_path / "global"))
    mutate_config(test_config, "answer.agent.owner_skills_root", str(tmp_path / "owners"))
    (tmp_path / "global" / "review").mkdir(parents=True)
    (tmp_path / "global" / "review" / "SKILL.md").write_text(
        "---\nname: review\ndescription: Global review.\n---\nbody",
        encoding="utf-8",
    )
    owner_dir = owner_skill_root(tmp_path / "owners", DEPLOYMENT_OWNER_ID)
    (owner_dir / "mine").mkdir(parents=True)
    (owner_dir / "mine" / "SKILL.md").write_text(
        "---\nname: mine\ndescription: My skill.\n---\nbody",
        encoding="utf-8",
    )

    response = await client.get("/web/api/skills")

    assert response.status_code == 200
    assert response.json() == _listing(
        {"name": "mine", "description": "My skill.", "source": "owner"},
        {"name": "review", "description": "Global review.", "source": "global"},
    )


async def test_skills_endpoint_lists_discovered_global_skills(
    client, test_config: DlightragConfig, tmp_path: Path
) -> None:
    mutate_config(test_config, "answer.agent.skills_root", str(tmp_path / "global"))
    mutate_config(test_config, "answer.agent.owner_skills_root", str(tmp_path / "owners"))
    review = tmp_path / "global" / "review"
    review.mkdir(parents=True)
    (review / "SKILL.md").write_text(
        "---\nname: review\ndescription: Review plans.\n---\nbody",
        encoding="utf-8",
    )

    response = await client.get("/web/api/skills")

    assert response.status_code == 200
    assert response.json() == _listing(
        {"name": "review", "description": "Review plans.", "source": "global"},
    )


async def test_skills_endpoint_lists_builtin_for_empty_filesystem_roots(
    client, test_config: DlightragConfig, tmp_path: Path
) -> None:
    mutate_config(test_config, "answer.agent.skills_root", str(tmp_path / "global"))
    mutate_config(test_config, "answer.agent.owner_skills_root", str(tmp_path / "owners"))

    response = await client.get("/web/api/skills")

    assert response.status_code == 200
    assert response.json() == _listing()


async def test_answer_rejects_unknown_requested_skill(
    client, test_config: DlightragConfig, tmp_path: Path
) -> None:
    mutate_config(test_config, "answer.agent.skills_root", str(tmp_path / "global"))
    mutate_config(test_config, "answer.agent.owner_skills_root", str(tmp_path / "owners"))

    response = await client.post(
        "/web/api/answer",
        json={
            "query": "Check this plan",
            "workspaces": ["default"],
            "submission_id": SUBMISSION_ID,
            "requested_skill": "does-not-exist",
        },
    )

    assert response.status_code == 422
    assert response.json()["kind"] == "invalid_request"


async def test_answer_with_requested_skill_hands_the_skill_to_the_service(
    client, mock_application, test_config: DlightragConfig, tmp_path: Path
) -> None:
    mutate_config(test_config, "answer.agent.skills_root", str(tmp_path / "global"))
    mutate_config(test_config, "answer.agent.owner_skills_root", str(tmp_path / "owners"))
    review = tmp_path / "global" / "review"
    review.mkdir(parents=True)
    (review / "SKILL.md").write_text(
        "---\nname: review\ndescription: Review plans.\n---\nbody",
        encoding="utf-8",
    )
    mock_application.web_conversations.start_answer.return_value = None

    response = await client.post(
        "/web/api/answer",
        json={
            "query": "Check this plan",
            "workspaces": ["default"],
            "submission_id": SUBMISSION_ID,
            "requested_skill": "review",
        },
    )

    assert response.status_code == 404  # service returns None → conversation_missing
    call = mock_application.web_conversations.start_answer.await_args
    assert call.kwargs["requested_skill"] == "review"


async def test_without_an_execution_environment_the_list_and_the_admission_offer_the_same_skills(
    client, mock_application, test_config: DlightragConfig, tmp_path: Path
) -> None:
    """A Skill that needs a workspace is neither listed nor admitted where the Run has none."""
    mutate_config(test_config, "answer.agent.skills_root", str(tmp_path / "global"))
    mutate_config(test_config, "answer.agent.owner_skills_root", str(tmp_path / "owners"))
    for name, extra in (
        ("plain", ""),
        ("with-kit", "kit: scripts\n"),
        ("with-read", "required_reads:\n  - path: references/a.md\n    when: before\n"),
    ):
        skill = tmp_path / "global" / name
        (skill / "references").mkdir(parents=True)
        (skill / "scripts").mkdir()
        (skill / "references" / "a.md").write_text("a", encoding="utf-8")
        (skill / "scripts" / "run.py").write_text("print(1)", encoding="utf-8")
        (skill / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: d\n{extra}---\nbody", encoding="utf-8"
        )
    mock_application.web_conversations.start_answer.return_value = None

    async def admitted(name: str) -> bool:
        from dlightrag.adapters.http.browser.auth import CSRF_HEADER, WEB_CSRF_COOKIE

        headers = {CSRF_HEADER: csrf} if (csrf := client.cookies.get(WEB_CSRF_COOKIE)) else {}
        response = await client.post(
            "/web/api/answer",
            headers=headers,
            json={
                "query": "Check this plan",
                "workspaces": ["default"],
                "submission_id": SUBMISSION_ID,
                "requested_skill": name,
            },
        )
        return response.status_code != 422

    async def listed() -> set[str]:
        skills = (await client.get("/web/api/skills")).json()["skills"]
        return {skill["name"] for skill in skills if skill["source"] == "global"}

    assert await listed() == {"plain", "with-kit", "with-read"}
    assert all([await admitted(name) for name in ("plain", "with-kit", "with-read")])

    mutate_config(test_config, "answer.agent.execution_environment", "disabled")

    assert await listed() == {"plain"}
    assert await admitted("plain")
    assert not await admitted("with-kit") and not await admitted("with-read")


@pytest.fixture
def skill_roots(test_config: DlightragConfig, tmp_path: Path) -> tuple[Path, Path]:
    """The operator-global and the per-owner Skill roots of this deployment, both empty."""
    global_root, owners_root = tmp_path / "global", tmp_path / "owners"
    mutate_config(test_config, "answer.agent.skills_root", str(global_root))
    mutate_config(test_config, "answer.agent.owner_skills_root", str(owners_root))
    return global_root, owners_root


def _write_skill(root: Path, name: str, description: str, body: str = "body") -> None:
    (root / name).mkdir(parents=True)
    (root / name / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n{body}", encoding="utf-8"
    )


async def test_the_owner_lists_only_their_own_skills_on_or_off_with_the_quota(
    client, skill_roots: tuple[Path, Path]
) -> None:
    global_root, owners_root = skill_roots
    mine = owner_skill_root(owners_root, DEPLOYMENT_OWNER_ID)
    _write_skill(global_root, "triage", "Global triage.")
    _write_skill(mine, "weekly-report", "Weekly report.")
    _write_skill(mine, "review", "My review.")
    await client.put("/web/api/skills/mine/review/enabled", json={"enabled": False})

    response = await client.get("/web/api/skills/mine")

    assert response.status_code == 200
    # The owner's own tier only, by name, whatever the tiers below hold and whether or not a
    # Skill is on; the route must not be taken for a Skill called `mine`.
    assert response.json() == {
        "skills": [
            {"name": "review", "description": "My review.", "enabled": False},
            {"name": "weekly-report", "description": "Weekly report.", "enabled": True},
        ],
        "limit": 20,
    }


async def test_turning_an_owners_skill_off_takes_only_its_own_name_out_of_completion(
    client, skill_roots: tuple[Path, Path]
) -> None:
    global_root, owners_root = skill_roots
    mine = owner_skill_root(owners_root, DEPLOYMENT_OWNER_ID)
    _write_skill(global_root, "review", "Global review.")
    _write_skill(mine, "review", "My review.")
    _write_skill(mine, "weekly-report", "Weekly report.")

    off = await client.put("/web/api/skills/mine/review/enabled", json={"enabled": False})
    off_again = await client.put("/web/api/skills/mine/review/enabled", json={"enabled": False})
    lonely = await client.put("/web/api/skills/mine/weekly-report/enabled", json={"enabled": False})

    assert off.status_code == off_again.status_code == lonely.status_code == 200
    assert off.json() == off_again.json()
    assert off.json() == {"name": "review", "description": "My review.", "enabled": False}
    # Settings still lists what is off, marked; completion offers only what can be loaded, and
    # the Skill an override had hidden is back.
    assert [
        (skill["name"], skill["enabled"])
        for skill in (await client.get("/web/api/skills/mine")).json()["skills"]
    ] == [("review", False), ("weekly-report", False)]
    assert (await client.get("/web/api/skills")).json() == _listing(
        {"name": "review", "description": "Global review.", "source": "global"}
    )

    from dlightrag.adapters.http.browser.auth import CSRF_HEADER, WEB_CSRF_COOKIE

    on = await client.put(
        "/web/api/skills/mine/weekly-report/enabled",
        headers={CSRF_HEADER: client.cookies[WEB_CSRF_COOKIE]},
        json={"enabled": True},
    )

    assert on.json() == {"name": "weekly-report", "description": "Weekly report.", "enabled": True}
    # The name an owner holds is theirs to offer; `review` is the operator's either way.
    assert (await client.get("/web/api/skills")).json() == _listing(
        {"name": "review", "description": "Global review.", "source": "global"},
        {"name": "weekly-report", "description": "Weekly report.", "source": "owner"},
    )


@pytest.mark.parametrize("body", [{}, {"enabled": "false"}, {"enabled": None}, {"on": True}])
async def test_the_enabled_switch_is_a_boolean_and_nothing_else(
    client, skill_roots: tuple[Path, Path], body: dict[str, Any]
) -> None:
    mine = owner_skill_root(skill_roots[1], DEPLOYMENT_OWNER_ID)
    _write_skill(mine, "review", "My review.")

    response = await client.put("/web/api/skills/mine/review/enabled", json=body)

    assert response.status_code == 422
    assert not (mine / "review" / ".disabled").exists()


async def test_the_owner_reads_a_skill_document_as_text_and_deletes_a_skill_with_its_marker(
    client, skill_roots: tuple[Path, Path]
) -> None:
    global_root, owners_root = skill_roots
    mine = owner_skill_root(owners_root, DEPLOYMENT_OWNER_ID)
    _write_skill(global_root, "review", "Global review.", body="GLOBAL <script>alert(1)</script>")
    _write_skill(mine, "review", "My review.", body="MINE <script>alert(1)</script>")
    await client.put("/web/api/skills/mine/review/enabled", json={"enabled": False})

    document = await client.get("/web/api/skills/mine/review/document")

    # A Skill that is off is still the owner's to read; the text is shown, never run.
    assert document.status_code == 200
    assert document.headers["content-type"] == "text/plain; charset=utf-8"
    assert document.headers["x-content-type-options"] == "nosniff"
    assert document.text == (mine / "review" / "SKILL.md").read_text(encoding="utf-8")
    assert "MINE" in document.text and "GLOBAL" not in document.text

    from dlightrag.adapters.http.browser.auth import CSRF_HEADER, WEB_CSRF_COOKIE

    deleted = await client.delete(
        "/web/api/skills/mine/review",
        headers={CSRF_HEADER: client.cookies[WEB_CSRF_COOKIE]},
    )

    assert deleted.status_code == 204 and deleted.content == b""
    assert not mine.joinpath("review").exists()
    assert (await client.get("/web/api/skills/mine")).json()["skills"] == []
    # Nothing of the owner's is left to hide the global Skill.
    assert (await client.get("/web/api/skills")).json() == _listing(
        {"name": "review", "description": "Global review.", "source": "global"}
    )


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("PUT", "/web/api/skills/mine/{name}/enabled"),
        ("GET", "/web/api/skills/mine/{name}/document"),
        ("DELETE", "/web/api/skills/mine/{name}"),
    ],
)
async def test_a_name_that_is_not_one_of_the_owners_own_skills_is_not_found(
    client, skill_roots: tuple[Path, Path], method: str, path: str
) -> None:
    global_root, owners_root = skill_roots
    _write_skill(global_root, "triage", "Global triage.")
    _write_skill(owner_skill_root(owners_root, DEPLOYMENT_OWNER_ID), "weekly-report", "Mine.")

    async def send(name: str):
        return await client.request(
            method, path.format(name=name), json={"enabled": False} if method == "PUT" else None
        )

    # Unknown, global, built-in, and not even a name.
    for name in ("nope", "triage", "skill-creator", "Bad_Name", "-x-"):
        response = await send(name)

        assert response.status_code == 404, name
        assert response.json()["error_type"] == "not_found"
    assert (global_root / "triage" / "SKILL.md").is_file()
    assert list(global_root.rglob(".disabled")) == []
    assert len(list(owners_root.rglob("SKILL.md"))) == 1
    # The route is there: the owner's own Skill is served by the very same request.
    assert (await send("weekly-report")).status_code in {200, 204}


async def test_one_owner_cannot_list_turn_off_read_or_delete_another_owners_skills(
    client, test_config: DlightragConfig, skill_roots: tuple[Path, Path]
) -> None:
    from dlightrag.adapters.http.browser.auth import WEB_CSRF_COOKIE

    key, team = "test-only-web-jwt-key-32-bytes!!", "https://team.cloudflareaccess.com"
    mutate_config(test_config, "access.auth_mode", "jwt")
    mutate_config(test_config, "access.jwt_verification_key", key)

    def token(subject: str) -> dict[str, str]:
        expires = datetime.datetime.now(datetime.UTC) + datetime.timedelta(hours=1)
        claims = {"iss": team, "sub": subject, "exp": expires}
        return {"Authorization": f"Bearer {jwt.encode(claims, key, algorithm='HS256')}"}

    def owner(subject: str) -> dict[str, str]:
        """What the browser of one signed-in owner sends, the double-submit token included."""
        headers = token(subject)
        if csrf := client.cookies.get(WEB_CSRF_COOKIE):
            headers["X-CSRF-Token"] = csrf
        return headers

    alice = owner_skill_root(
        skill_roots[1], owner_id_from_principal(auth_mode="jwt", user_id="alice", issuer=team)
    )
    _write_skill(alice, "weekly-report", "Alice's weekly report.", body="ALICE")

    assert (await client.get("/web/api/skills/mine", headers=owner("bob"))).json() == {
        "skills": [],
        "limit": 20,
    }
    for method, path, body in (
        ("PUT", "/web/api/skills/mine/weekly-report/enabled", {"enabled": False}),
        ("GET", "/web/api/skills/mine/weekly-report/document", None),
        ("DELETE", "/web/api/skills/mine/weekly-report", None),
    ):
        response = await client.request(method, path, json=body, headers=owner("bob"))
        assert response.status_code == 404, method
    assert (await client.get("/web/api/skills", headers=owner("bob"))).json() == _listing()
    assert (alice / "weekly-report" / "SKILL.md").is_file()
    assert not (alice / "weekly-report" / ".disabled").exists()

    # The double-submit token guards these writes as it does every other owner write.
    unguarded = await client.put(
        "/web/api/skills/mine/weekly-report/enabled",
        json={"enabled": False},
        headers=token("alice"),
    )
    assert (
        unguarded.status_code == 403 and unguarded.json()["error_kind"] == "cross_origin_rejected"
    )

    mine = await client.put(
        "/web/api/skills/mine/weekly-report/enabled",
        json={"enabled": False},
        headers=owner("alice"),
    )
    assert mine.json() == {
        "name": "weekly-report",
        "description": "Alice's weekly report.",
        "enabled": False,
    }
    assert (await client.get("/web/api/skills/mine", headers=owner("alice"))).json()["skills"] == [
        {"name": "weekly-report", "description": "Alice's weekly report.", "enabled": False}
    ]


async def test_an_explicit_request_for_a_disabled_skill_is_refused_and_points_to_settings(
    client, mock_application, skill_roots: tuple[Path, Path]
) -> None:
    global_root, owners_root = skill_roots
    mine = owner_skill_root(owners_root, DEPLOYMENT_OWNER_ID)
    _write_skill(global_root, "review", "Global review.")
    _write_skill(mine, "review", "My review.")
    _write_skill(mine, "weekly-report", "Weekly report.")
    for name in ("review", "weekly-report"):
        await client.put(f"/web/api/skills/mine/{name}/enabled", json={"enabled": False})
    mock_application.web_conversations.start_answer.return_value = None

    async def request(skill: str):
        return await client.post(
            "/web/api/answer",
            json={
                "query": "Check this plan",
                "workspaces": ["default"],
                "submission_id": SUBMISSION_ID,
                "requested_skill": skill,
            },
        )

    refused = await request("weekly-report")

    # The same refusal as an unknown Skill, in the same envelope, saying what to do about it.
    assert refused.status_code == 422
    assert refused.json()["kind"] == "invalid_request"
    assert "weekly-report is disabled" in refused.json()["message"]
    assert "Settings" in refused.json()["message"]
    # A Skill the tier below serves is requestable: it reaches the service, which finds no
    # conversation to continue and answers 404 as in the request test above.
    assert (await request("review")).status_code == 404
    assert (await request("nope")).json()["message"] == "Unknown Agent Skill: nope"


async def test_vite_hashed_assets_are_immutable(client):
    from dlightrag.adapters.http.browser.static_files import APP_DIR

    asset = next((APP_DIR / "assets").glob("app-*.js"))
    response = await client.get(f"/static/app/assets/{asset.name}")

    assert response.status_code == 200
    assert response.headers["cache-control"] == "public, max-age=31536000, immutable"


async def test_vendored_assets_allow_revalidation_caching(client):
    resp = await client.get("/static/vendor/mathjax/tex-mml-svg.js")

    assert resp.status_code == 200
    # Immutable vendored assets are not marked no-store, so the browser can
    # revalidate (304) instead of re-downloading the multi-MB MathJax payload.
    assert "no-store" not in resp.headers.get("cache-control", "")


async def test_code_highlight_stylesheet_is_built_from_pygments_and_revalidates(client):
    first = await client.get("/static/pygments.css")

    assert first.status_code == 200
    assert first.headers["content-type"].startswith("text/css")
    # One palette per colour mode, scoped to it, with no background paint of its own.
    assert '[data-color-mode="light"] .highlight' in first.text
    assert '[data-color-mode="dark"] .highlight' in first.text
    assert "background" not in first.text

    again = await client.get(
        "/static/pygments.css", headers={"If-None-Match": first.headers["etag"]}
    )
    assert again.status_code == 304
    assert not again.content


async def test_an_uncaught_browser_error_is_logged_as_one_line(
    client: AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING"):
        response = await client.post(
            "/web/api/client-errors", json={"detail": "boom\n2026-10-05 ERROR forged line"}
        )

    assert response.status_code == 204
    [record] = [r for r in caplog.records if r.name.endswith("client_errors")]
    assert record.levelname == "WARNING"
    assert record.getMessage() == "Uncaught browser error: 'boom\\n2026-10-05 ERROR forged line'"


async def test_a_browser_error_report_over_the_limit_is_refused_without_echoing_it(
    client: AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING"):
        response = await client.post("/web/api/client-errors", json={"detail": "x" * 2001})

    assert response.status_code == 422
    assert "x" * 100 not in response.text
    assert not [r for r in caplog.records if r.name.endswith("client_errors")]


def _web_client_for(application: Any) -> AsyncClient:
    app = create_app()
    app.state.application = application
    transport = ASGITransport(app=app)
    return AsyncClient(
        transport=transport,
        base_url="http://test",
        cookies={"dlightrag_workspace": "default"},
        follow_redirects=False,
    )


# ---------------------------------------------------------------------------
# TestWebAuth
# ---------------------------------------------------------------------------


class TestWebAuth:
    """Web routes follow global auth_mode."""

    async def test_simple_missing_auth_redirects_browser_get(
        self, test_config: DlightragConfig, mock_application
    ) -> None:
        mutate_config(test_config, "access.auth_mode", "simple")
        mutate_config(test_config, "access.api_token", "secret-token")

        async with _web_client_for(mock_application) as c:
            resp = await c.get("/web/")

        assert resp.status_code == 303
        assert resp.headers["location"].startswith("/web/login")

    async def test_conversation_route_login_redirect_preserves_deep_link(
        self, test_config: DlightragConfig, mock_application
    ) -> None:
        from urllib.parse import parse_qs, urlsplit

        mutate_config(test_config, "access.auth_mode", "simple")
        mutate_config(test_config, "access.api_token", "secret-token")
        path = f"/web/conversations/{CONVERSATION_ID}"

        async with _web_client_for(mock_application) as client:
            response = await client.get(path)

        assert response.status_code == 303
        query = parse_qs(urlsplit(response.headers["location"]).query)
        assert query["next"] == [path]

    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("GET", "/web/api/bootstrap"),
            ("POST", "/web/api/conversations"),
            ("POST", "/web/api/client-errors"),
            # Without fetch metadata the path decides, so even a download link is refused.
            ("GET", "/web/api/files/raw/doc-report?workspace=finance"),
        ],
    )
    async def test_web_api_refuses_a_missing_session_in_the_error_envelope(
        self, test_config: DlightragConfig, mock_application, method: str, path: str
    ) -> None:
        mutate_config(test_config, "access.auth_mode", "simple")
        mutate_config(test_config, "access.api_token", "secret-token")

        async with _web_client_for(mock_application) as client:
            response = await client.request(method, path)

        assert response.status_code == 401
        assert response.json() == {"detail": "Authentication required", "error_type": "auth"}
        assert "location" not in response.headers

    async def test_a_navigation_goes_to_sign_in_wherever_it_points_and_a_fetch_never_does(
        self, test_config: DlightragConfig, mock_application
    ) -> None:
        import base64
        from urllib.parse import parse_qs, urlsplit

        mutate_config(test_config, "access.auth_mode", "simple")
        mutate_config(test_config, "access.api_token", "secret-token")
        download = "/web/api/files/raw/doc-report?workspace=finance"

        async with _web_client_for(mock_application) as client:
            client.cookies.set(
                "dlightrag_web_auth",
                base64.urlsafe_b64encode(b"stale-token").decode().rstrip("="),
            )
            fetched = await client.get(
                download, headers={"Sec-Fetch-Mode": "cors", "Sec-Fetch-Dest": "empty"}
            )
            page_fetched = await client.get(
                "/web/", headers={"Sec-Fetch-Mode": "cors", "Sec-Fetch-Dest": "empty"}
            )
            # A nested frame is no top-level page: a login form inside it could never work.
            framed = await client.get(
                download, headers={"Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "iframe"}
            )
            clicked = await client.get(
                download, headers={"Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "document"}
            )

        for refused in (fetched, page_fetched, framed):
            assert refused.status_code == 401
            assert refused.json() == {"detail": "Invalid token", "error_type": "auth"}
            assert "location" not in refused.headers
            assert "set-cookie" not in refused.headers
        assert clicked.status_code == 303
        assert parse_qs(urlsplit(clicked.headers["location"]).query)["next"] == [download]
        assert "dlightrag_web_auth=" in clicked.headers["set-cookie"]

    @pytest.mark.parametrize("method", ["GET", "POST"])
    async def test_expired_session_cookie_is_a_401_for_the_app_and_a_login_for_a_page(
        self, test_config: DlightragConfig, mock_application, method: str
    ) -> None:
        import base64
        from urllib.parse import parse_qs, urlsplit

        key = "test-jwt-verification-key-for-web-route-tests"
        mutate_config(test_config, "access.auth_mode", "jwt")
        mutate_config(test_config, "access.jwt_verification_key", key)
        expired = jwt.encode(
            {
                "sub": "user-1",
                "exp": datetime.datetime.now(datetime.UTC) - datetime.timedelta(minutes=1),
            },
            key,
            algorithm="HS256",
        )
        page = f"/web/conversations/{CONVERSATION_ID}"

        async with _web_client_for(mock_application) as client:
            client.cookies.set(
                "dlightrag_web_auth",
                base64.urlsafe_b64encode(expired.encode()).decode().rstrip("="),
            )
            api = await client.request(method, "/web/api/conversations")
            navigation = await client.get(page)

        assert api.status_code == 401
        assert api.json() == {"detail": "Token expired", "error_type": "auth"}
        # Only a page load drops the cookie, so a request in flight cannot sign out another tab.
        assert "set-cookie" not in api.headers
        assert navigation.status_code == 303
        assert parse_qs(urlsplit(navigation.headers["location"]).query)["next"] == [page]
        assert "dlightrag_web_auth=" in navigation.headers["set-cookie"]

    @pytest.mark.parametrize(
        ("mode", "valid", "status"),
        [("simple", False, 401), ("simple", True, 200), ("jwt", False, 401), ("jwt", True, 200)],
        ids=["simple-invalid", "simple-valid", "jwt-invalid", "jwt-valid"],
    )
    async def test_a_bearer_header_grants_web_access_only_when_it_is_valid(
        self,
        test_config: DlightragConfig,
        mock_application,
        mode: str,
        valid: bool,
        status: int,
    ) -> None:
        key = "test-jwt-verification-key-for-web-route-tests"
        mutate_config(test_config, "access.auth_mode", mode)
        if mode == "simple":
            mutate_config(test_config, "access.api_token", "secret-token")
            token = "secret-token" if valid else "wrong-token"
        else:
            mutate_config(test_config, "access.jwt_verification_key", key)
            token = (
                jwt.encode(
                    {
                        "sub": "user-1",
                        "exp": datetime.datetime.now(datetime.UTC) + datetime.timedelta(minutes=5),
                    },
                    key,
                    algorithm="HS256",
                )
                if valid
                else "not-a-jwt"
            )

        async with _web_client_for(mock_application) as c:
            resp = await c.get("/web/api/files", headers={"Authorization": f"Bearer {token}"})

        assert resp.status_code == status

    async def test_simple_login_page_is_static_and_no_store(
        self, test_config: DlightragConfig, mock_application
    ) -> None:
        mutate_config(test_config, "access.auth_mode", "simple")
        mutate_config(test_config, "access.api_token", "secret-token")

        async with _web_client_for(mock_application) as client:
            response = await client.get(
                "/web/login",
                params={"next": f"/web/conversations/{CONVERSATION_ID}"},
            )

        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-cache, no-store, must-revalidate"
        assert response.headers["content-security-policy"] == "frame-ancestors 'none'"
        assert 'action="/web/login"' in response.text
        assert "/static/app/assets/login-" in response.text
        assert "secret-token" not in response.text

    async def test_invalid_paste_token_redirects_to_generic_static_error(
        self, test_config: DlightragConfig, mock_application
    ) -> None:
        from urllib.parse import parse_qs, urlsplit

        mutate_config(test_config, "access.auth_mode", "simple")
        mutate_config(test_config, "access.api_token", "secret-token")
        target = f"/web/conversations/{CONVERSATION_ID}"

        async with _web_client_for(mock_application) as client:
            response = await client.post(
                "/web/login",
                data={"token": "wrong-token", "next": target},
            )

        assert response.status_code == 303
        query = parse_qs(urlsplit(response.headers["location"]).query)
        assert query == {"next": [target], "error": ["Authentication failed"]}

    async def test_simple_login_sets_cookie_and_grants_access(
        self, test_config: DlightragConfig, mock_application
    ) -> None:
        mutate_config(test_config, "access.auth_mode", "simple")
        mutate_config(test_config, "access.api_token", "secret-token")

        async with _web_client_for(mock_application) as c:
            login = await c.post(
                "/web/login",
                data={"token": "secret-token", "next": "/web/"},
            )
            resp = await c.get("/web/")

        assert login.status_code == 303
        assert "dlightrag_web_auth=" in login.headers["set-cookie"]
        assert resp.status_code == 200

    async def test_simple_login_cookie_downloads_source_without_bearer(
        self, test_config: DlightragConfig, mock_application
    ) -> None:
        from dlightrag.application.corpus_admin.errors import LocalDownloadTarget

        mutate_config(test_config, "access.auth_mode", "simple")
        mutate_config(test_config, "access.api_token", "secret-token")
        source = test_config.input_dir_path / "default" / "notes.md"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("downloadable notes", encoding="utf-8")
        mock_application.corpora.prepare_source_download.return_value = LocalDownloadTarget(
            path=source.resolve(),
            media_type="text/markdown",
            filename="notes.md",
        )

        async with _web_client_for(mock_application) as c:
            await c.post(
                "/web/login",
                data={"token": "secret-token", "next": "/web/"},
            )
            response = await c.get(
                "/web/api/files/raw/doc-notes",
                params={"workspace": "default"},
            )
            rest_response = await c.get(
                "/files/raw/doc-notes",
                params={"workspace": "default"},
            )

        assert response.status_code == 200
        assert response.content == b"downloadable notes"
        assert rest_response.status_code == 401
        mock_application.corpora.prepare_source_download.assert_awaited_once_with(
            "default", "doc-notes"
        )

    async def test_login_redirect_rejects_external_next(
        self, test_config: DlightragConfig, mock_application
    ) -> None:
        mutate_config(test_config, "access.auth_mode", "simple")
        mutate_config(test_config, "access.api_token", "secret-token")

        async with _web_client_for(mock_application) as c:
            resp = await c.post(
                "/web/login",
                data={"token": "secret-token", "next": "https://evil.example/"},
            )

        assert resp.status_code == 303
        assert resp.headers["location"] == "/web/"

    async def test_invalid_auth_cookie_is_cleared(
        self, test_config: DlightragConfig, mock_application
    ) -> None:
        mutate_config(test_config, "access.auth_mode", "simple")
        mutate_config(test_config, "access.api_token", "secret-token")

        async with _web_client_for(mock_application) as c:
            c.cookies.set("dlightrag_web_auth", "not base64!")
            resp = await c.get("/web/")

        assert resp.status_code == 303
        assert resp.headers["location"].startswith("/web/login")
        assert "dlightrag_web_auth=" in resp.headers["set-cookie"]


# ---------------------------------------------------------------------------
# TestWebIndex
# ---------------------------------------------------------------------------


class TestWebIndex:
    """Tests for the Vite-owned application document."""

    async def test_returns_no_store_vite_html(self, client: AsyncClient) -> None:
        response = await client.get("/web/")

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        assert response.headers["cache-control"] == "no-cache, no-store, must-revalidate"
        assert "DlightRAG" in response.text
        assert "<dl-app>" in response.text
        assert "/static/app/assets/app-" in response.text
        assert "__THEME_INIT__" not in response.text

    @pytest.mark.parametrize(
        "path",
        [
            "/web/",
            f"/web/conversations/{CONVERSATION_ID}",
            "/web/design-system",
        ],
    )
    async def test_every_web_document_refuses_to_be_framed(
        self, client: AsyncClient, path: str
    ) -> None:
        response = await client.get(path)

        assert response.status_code == 200
        assert response.headers["content-security-policy"] == "frame-ancestors 'none'"

    async def test_the_static_mount_serves_no_document_of_the_web(
        self, client: AsyncClient
    ) -> None:
        # An unauthenticated, unprotected twin of the application document would be framable.
        for entry in ("index", "login", "design-system"):
            assert (await client.get(f"/static/app/{entry}.html")).status_code == 404

    async def test_explicit_conversation_route_serves_the_same_application_document(
        self, client: AsyncClient
    ) -> None:
        index = await client.get("/web/")
        conversation = await client.get(f"/web/conversations/{CONVERSATION_ID}")

        assert conversation.status_code == 200
        assert conversation.text == index.text

    async def test_design_system_route_serves_its_vite_entry(self, client: AsyncClient) -> None:
        response = await client.get("/web/design-system")

        assert response.status_code == 200
        assert "DlightRAG Design System" in response.text
        assert "/static/app/assets/design-system-" in response.text
        assert "<dl-app>" not in response.text

    async def test_unknown_web_page_does_not_fall_through_to_the_shell(
        self, client: AsyncClient
    ) -> None:
        response = await client.get("/web/not-a-page")

        assert response.status_code == 404

    def test_vite_app_source_keeps_behavior_out_of_static_html(self) -> None:
        frontend = Path(__file__).parents[2] / "frontend"
        checked = [frontend / "index.html", frontend / "login.html"]

        offenders: list[str] = []
        for path in checked:
            text = path.read_text()
            for marker in ("onclick=", "onchange=", "style="):
                if marker in text:
                    offenders.append(f"{path.name}:{marker}")

        assert offenders == []


# ---------------------------------------------------------------------------
# TestWebBootstrap
# ---------------------------------------------------------------------------


async def test_a_person_lists_the_default_and_their_own_workspaces_with_their_changes(
    client: AsyncClient, test_config: DlightragConfig, mock_application
) -> None:
    """Everyone reads the default; a person changes only what they created; nobody else's shows."""
    team = "https://team.cloudflareaccess.com"
    mutate_config(test_config, "access.auth_mode", "jwt")
    mutate_config(test_config, "access.jwt_verification_key", "test-only-web-jwt-key-32-bytes!!")
    mutate_config(
        test_config,
        "access.control",
        AccessControlConfig(
            rules=[
                AccessControlRuleConfig(
                    claim="iss",
                    value=team,
                    workspaces=["default"],
                    actions=_READ_ONLY_ACTIONS,
                )
            ],
        ),
    )
    alice = owner_id_from_principal(auth_mode="jwt", user_id="alice", issuer=team)
    mock_application.access_control = access_control_from_settings(
        access_settings(test_config),
        creators=_Creators({"alice_notes": alice, "bob_notes": "bob"}),
        standing_age=age_of(),
        clock=utc_now,
    )
    mock_application.corpora.list_workspace_records_page.return_value = WorkspaceCatalogPage(
        items=tuple(
            {"workspace": name, "display_name": name, "embedding_model": "e"}
            for name in ("alice_notes", "bob_notes", "default")
        ),
        next_cursor=None,
        fetched_rows=3,
    )
    token = jwt.encode(
        {
            "iss": team,
            "sub": "alice",
            "exp": datetime.datetime.now(datetime.UTC) + datetime.timedelta(hours=1),
        },
        "test-only-web-jwt-key-32-bytes!!",
        algorithm="HS256",
    )

    resp = await client.get("/web/api/workspaces", headers={"Authorization": f"Bearer {token}"})

    assert resp.status_code == 200
    assert [(item["workspace"], item["changes"]) for item in resp.json()["workspaces"]] == [
        ("alice_notes", _EVERY_CHANGE),
        ("default", []),
    ]


class TestWebBootstrap:
    async def test_returns_one_typed_authorized_startup_snapshot(
        self, client: AsyncClient, test_config: DlightragConfig
    ) -> None:
        response = await client.get("/web/api/bootstrap")

        assert response.status_code == 200
        assert response.json() == {
            "contract_version": 7,
            "workspaces": [
                {
                    "workspace": "default",
                    "display_name": "Default",
                    "embedding_model": "voyage-multimodal-3.5",
                    "changes": _DEFAULT_CHANGES,
                },
                {
                    "workspace": "test_ws",
                    "display_name": "Test Workspace",
                    "embedding_model": "voyage-multimodal-3.5",
                    "changes": _EVERY_CHANGE,
                },
            ],
            "workspaces_next_cursor": None,
            "primary_workspace": "default",
            "active_workspaces": ["default", "test_ws"],
            "known_workspaces": ["default", "test_ws"],
            "default_workspace": "default",
            "answer_attachments": {
                "count_limit": 6,
                "image_max_bytes": 104_857_600,
                "document_max_bytes": 104_857_600,
                # What an Answer Run reads, as the Engine declares it: no packaged
                # format such as odt, epub, or textpack that no path could read.
                "extensions": list(_READABLE_EXTENSIONS),
                "image_capability": "supported",
                "image_limit": 8,
                "accept": ",".join(
                    ["image/*", *(f".{extension}" for extension in _READABLE_EXTENSIONS)]
                ),
            },
            "active_html_preview_enabled": True,
            "agent_effort": {
                "levels": ["low", "high", "max"],
                "default": None,
            },
            "answer_feedback_enabled": True,
            "can_manage_models": True,
            "can_manage_runtime_policies": True,
            "push_enabled": False,
            "push_vapid_public_key": None,
        }

    async def test_offers_the_models_page_only_to_a_caller_who_holds_models_manage(
        self, client: AsyncClient, test_config: DlightragConfig, mock_application
    ) -> None:
        """Under `jwt` the page is a hint of what the routes grant: a reader's rule does not name it."""
        team = "https://team.cloudflareaccess.com"
        mutate_config(test_config, "access.auth_mode", "jwt")
        mutate_config(
            test_config, "access.jwt_verification_key", "test-only-web-jwt-key-32-bytes!!"
        )
        token = jwt.encode(
            {
                "iss": team,
                "sub": "alice",
                "exp": datetime.datetime.now(datetime.UTC) + datetime.timedelta(hours=1),
            },
            "test-only-web-jwt-key-32-bytes!!",
            algorithm="HS256",
        )

        async def offered(actions: list[str], workspaces: list[str]) -> bool:
            mutate_config(
                test_config,
                "access.control",
                AccessControlConfig(
                    rules=[
                        AccessControlRuleConfig(
                            claim="iss", value=team, workspaces=workspaces, actions=actions
                        )
                    ],
                ),
            )
            mock_application.access_control = access_control_from_settings(
                access_settings(test_config),
                creators=_Creators({}),
                standing_age=age_of(),
                clock=utc_now,
            )
            response = await client.get(
                "/web/api/bootstrap", headers={"Authorization": f"Bearer {token}"}
            )
            assert response.status_code == 200
            return response.json()["can_manage_models"]

        every_action = [*_READ_ONLY_ACTIONS, AccessAction.MODELS_MANAGE]
        assert await offered(_READ_ONLY_ACTIONS, ["*"]) is False
        # The action is deployment-wide: a rule that names one workspace does not grant it.
        assert await offered(every_action, ["default"]) is False
        assert await offered(every_action, ["*"]) is True

    async def test_a_check_that_fails_offers_no_models_page_and_does_not_fail_the_snapshot(
        self,
        client: AsyncClient,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        check = AccessGate.check

        async def failing(self: AccessGate, action: str, **kwargs: Any) -> None:
            if action == AccessAction.MODELS_MANAGE:
                raise RuntimeError("the access source is unreachable")
            await check(self, action, **kwargs)

        monkeypatch.setattr(AccessGate, "check", failing)

        with caplog.at_level("WARNING"):
            response = await client.get("/web/api/bootstrap")

        assert response.status_code == 200
        assert response.json()["can_manage_models"] is False
        assert any("Models page is not offered" in record.message for record in caplog.records)

    async def test_carries_the_browser_channel_where_both_its_settings_are_set(
        self, client: AsyncClient, test_config: DlightragConfig
    ) -> None:
        """The page is handed a destination and a key together, and a snapshot no cache may keep."""
        mutate_config(test_config, "observability.browser_otlp_url", "http://collector:4318")
        mutate_config(test_config, "observability.browser_api_key", "team-ingestion-key")

        response = await client.get("/web/api/bootstrap")

        assert response.status_code == 200
        assert response.json()["observability"] == {
            "url": "http://collector:4318",
            "apiKey": "team-ingestion-key",
            "service": "dlightrag-web",
            # Every session is recorded unless the deployment says otherwise.
            "replay_sample_rate": 1.0,
        }
        assert response.headers["cache-control"] == "private, no-store"

    async def test_hands_the_page_the_replay_sample_rate(
        self, client: AsyncClient, test_config: DlightragConfig
    ) -> None:
        """Replay is the sampled signal; the page makes the coin flip, so it needs the rate."""
        mutate_config(test_config, "observability.browser_otlp_url", "http://collector:4318")
        mutate_config(test_config, "observability.browser_api_key", "team-ingestion-key")
        mutate_config(test_config, "observability.browser_replay_sample_rate", 0.1)

        response = await client.get("/web/api/bootstrap")

        assert response.json()["observability"]["replay_sample_rate"] == 0.1

    async def test_omits_the_browser_channel_when_half_of_it_is_configured(
        self, client: AsyncClient, test_config: DlightragConfig
    ) -> None:
        """A destination alone would send unauthenticated telemetry; a key alone has nowhere to go."""
        mutate_config(test_config, "observability.browser_otlp_url", "http://collector:4318")
        without_key = await client.get("/web/api/bootstrap")
        mutate_config(test_config, "observability.browser_otlp_url", None)
        mutate_config(test_config, "observability.browser_api_key", "team-ingestion-key")
        without_url = await client.get("/web/api/bootstrap")

        assert "observability" not in without_key.json()
        assert "observability" not in without_url.json()

    async def test_advertises_the_deployment_attachment_limits(
        self, client: AsyncClient, test_config: DlightragConfig
    ) -> None:
        """The composer refuses what acceptance would, so it reads the configured limits."""
        mutate_config(test_config, "answer.generation.max_attachments", 3)
        mutate_config(test_config, "answer.generation.max_attachment_bytes", 2_000_000)

        response = await client.get("/web/api/bootstrap")

        assert response.status_code == 200
        limits = response.json()["answer_attachments"]
        assert limits["count_limit"] == 3
        assert limits["image_max_bytes"] == limits["document_max_bytes"] == 2_000_000

    async def test_filters_saved_scope_and_primary_through_authorized_workspaces(
        self, client: AsyncClient
    ) -> None:
        client.cookies.set("dlightrag_workspace", "deleted")
        client.cookies.set("dlightrag_workspace_ids", "test_ws,deleted")

        response = await client.get("/web/api/bootstrap")

        assert response.status_code == 200
        assert response.json()["primary_workspace"] == "default"
        assert response.json()["active_workspaces"] == ["test_ws"]

    async def test_machine_snapshot_fails_closed_when_workspace_inventory_is_unavailable(
        self, client: AsyncClient, mock_application
    ) -> None:
        mock_application.corpora.alist_workspace_records.side_effect = RuntimeError("database down")

        bootstrap = await client.get("/web/api/bootstrap")
        app_page = await client.get("/web/")

        assert bootstrap.status_code == 503
        assert bootstrap.json() == {
            "detail": "Web application bootstrap is unavailable",
            "error_type": "unavailable",
        }
        assert app_page.status_code == 200
        assert "<dl-app>" in app_page.text
        # The 503 is the inventory's outage, not a call the real signature refused.
        mock_application.corpora.alist_workspace_records.assert_awaited_once_with()


# ---------------------------------------------------------------------------
# TestWebFiles
# ---------------------------------------------------------------------------


class TestWebFiles:
    """Tests for GET /web/api/files and DELETE /web/api/files."""

    async def test_file_list_returns_typed_json(
        self,
        client: AsyncClient,
        test_config: DlightragConfig,
        mock_application,
    ) -> None:
        resp = await client.get("/web/api/files")

        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/json")
        assert resp.json()["workspace"] == "default"
        assert resp.json()["files"] == [{"file_name": "test.pdf", "file_path": "/tmp/test.pdf"}]
        assert resp.json()["next_cursor"] is None
        mock_application.corpora.file_panel_snapshot.assert_awaited_once_with(
            "default", page=FilePanelPageRequest()
        )
        mock_application.corpora.workspace_exists.assert_awaited_once_with("default")
        mock_application.corpora.list_workspaces.assert_not_awaited()

    @pytest.mark.parametrize("limit", [1, 100])
    async def test_file_list_accepts_bounded_explicit_limits(
        self,
        client: AsyncClient,
        mock_application,
        limit: int,
    ) -> None:
        response = await client.get("/web/api/files", params={"limit": limit})

        assert response.status_code == 200
        mock_application.corpora.file_panel_snapshot.assert_awaited_once_with(
            "default", page=FilePanelPageRequest(limit=limit)
        )

    @pytest.mark.parametrize("limit", ["0", "101", "not-an-int"])
    async def test_file_list_rejects_invalid_limits_before_route_storage(
        self,
        client: AsyncClient,
        mock_application,
        limit: str,
    ) -> None:
        response = await client.get("/web/api/files", params={"limit": limit})

        assert response.status_code == 422
        mock_application.corpora.workspace_exists.assert_not_awaited()
        mock_application.corpora.file_panel_snapshot.assert_not_awaited()

    async def test_file_list_cursor_round_trip_and_cross_workspace_rejection(
        self, client: AsyncClient, mock_application
    ) -> None:
        timestamp = datetime.datetime(2026, 3, 4, 5, 6, 7, 123456)
        continuation = FilePanelCursor(
            workspace="default",
            updated_at=timestamp,
            doc_id="doc-50",
        )
        mock_application.corpora.file_panel_snapshot.return_value = {
            "files": [],
            "next_cursor": continuation,
            "fetched_rows": 51,
        }

        first = await client.get("/web/api/files")
        token = first.json()["next_cursor"]
        assert isinstance(token, str)

        mock_application.corpora.file_panel_snapshot.reset_mock()
        second = await client.get("/web/api/files", params={"cursor": token})
        assert second.status_code == 200
        mock_application.corpora.file_panel_snapshot.assert_awaited_once_with(
            "default",
            page=FilePanelPageRequest(cursor=continuation),
        )

        mock_application.corpora.file_panel_snapshot.reset_mock()
        foreign = mock_application.corpora.file_panel_cursor_codec.encode(
            FilePanelCursor(workspace="finance", updated_at=None, doc_id="doc")
        )
        response = await client.get("/web/api/files", params={"cursor": foreign})
        assert response.status_code == 422
        mock_application.corpora.file_panel_snapshot.assert_not_awaited()

        failed_view = mock_application.corpora.file_panel_cursor_codec.encode(
            FilePanelCursor(
                workspace="default", updated_at=None, doc_id="doc-failed", view="failed"
            )
        )
        response = await client.get("/web/api/files", params={"cursor": failed_view})
        assert response.status_code == 422
        mock_application.corpora.file_panel_snapshot.assert_not_awaited()

    async def test_file_list_rejects_tampered_cursor_before_storage(
        self, client: AsyncClient, mock_application
    ) -> None:
        token = mock_application.corpora.file_panel_cursor_codec.encode(
            FilePanelCursor(workspace="default", updated_at=None, doc_id="doc")
        )

        response = await client.get("/web/api/files", params={"cursor": token + "x"})

        assert response.status_code == 422
        mock_application.corpora.file_panel_snapshot.assert_not_awaited()

    async def test_file_workspace_registry_outage_fails_open_without_catalog_scan(
        self, client: AsyncClient, mock_application
    ) -> None:
        mock_application.corpora.workspace_exists.side_effect = RuntimeError("registry down")

        response = await client.get("/web/api/files", params={"workspace": "cold-ws"})

        assert response.status_code == 200
        # The route failed open on the registry's outage, not on a refused call.
        mock_application.corpora.workspace_exists.assert_awaited_once_with("cold_ws")
        mock_application.corpora.file_panel_snapshot.assert_awaited_once()
        mock_application.corpora.list_workspaces.assert_not_awaited()

    async def test_file_list_fails_closed_when_snapshot_is_unavailable(
        self, client: AsyncClient, mock_application
    ) -> None:
        mock_application.corpora.file_panel_snapshot.side_effect = RuntimeError("database down")

        response = await client.get("/web/api/files")

        assert response.status_code == 503
        assert response.json() == {
            "detail": "Files are temporarily unavailable",
            "error_type": "unavailable",
        }
        # The 503 is the snapshot's outage, not a call the real signature refused.
        mock_application.corpora.file_panel_snapshot.assert_awaited_once()

    async def test_file_list_derives_display_name_from_path(
        self, client: AsyncClient, test_config: DlightragConfig, mock_application
    ) -> None:
        mock_application.corpora.file_panel_snapshot.return_value = {
            "files": [{"doc_id": "d1", "file_path": "/tmp/reports/q4.pdf", "status": "processed"}],
        }

        resp = await client.get("/web/api/files")

        assert resp.status_code == 200
        assert resp.json()["files"] == [{"file_name": "q4.pdf", "file_path": "/tmp/reports/q4.pdf"}]

    async def test_file_list_uses_file_panel_snapshot_for_cold_workspace(
        self, client: AsyncClient, test_config: DlightragConfig, mock_application
    ) -> None:
        mock_application.corpora.workspace_exists.return_value = True
        mock_application.corpora.file_panel_snapshot.return_value = {
            "files": [{"doc_id": "d1", "file_path": "/tmp/cold/report.pdf", "status": "processed"}],
        }

        resp = await client.get("/web/api/files", params={"workspace": "cold-ws"})

        assert resp.status_code == 200
        assert resp.json()["files"] == [
            {"file_name": "report.pdf", "file_path": "/tmp/cold/report.pdf"}
        ]
        mock_application.corpora.file_panel_snapshot.assert_awaited_once_with(
            "cold_ws", page=FilePanelPageRequest()
        )

    async def test_file_list_rejects_stale_workspace(
        self, client: AsyncClient, test_config: DlightragConfig, mock_application
    ) -> None:
        mock_application.corpora.workspace_exists.return_value = False

        resp = await client.get("/web/api/files", params={"workspace": "deleted_ws"})

        assert resp.status_code == 409
        assert "Workspace no longer exists" in resp.text
        mock_application.corpora.file_panel_snapshot.assert_not_awaited()

    async def test_file_list_rejects_stale_workspace_even_with_registered_cookie(
        self, client: AsyncClient, test_config: DlightragConfig, mock_application
    ) -> None:
        mock_application.corpora.workspace_exists.return_value = False
        client.cookies.set("dlightrag_workspace", "test_ws")

        resp = await client.get("/web/api/files", params={"workspace": "deleted_ws"})

        assert resp.status_code == 409
        assert "Workspace no longer exists" in resp.text
        mock_application.corpora.file_panel_snapshot.assert_not_awaited()

    async def test_file_list_canonicalizes_requested_workspace(
        self, client: AsyncClient, test_config: DlightragConfig, mock_application
    ) -> None:
        mock_application.corpora.workspace_exists.return_value = True

        resp = await client.get("/web/api/files", params={"workspace": "test-fallback-ws"})

        assert resp.status_code == 200
        mock_application.corpora.file_panel_snapshot.assert_awaited_once_with(
            "test_fallback_ws", page=FilePanelPageRequest()
        )

    async def test_file_list_rejects_stale_workspace_without_default(
        self, client: AsyncClient, test_config: DlightragConfig, mock_application
    ) -> None:
        mock_application.corpora.workspace_exists.return_value = False

        resp = await client.get("/web/api/files", params={"workspace": "deleted_ws"})

        assert resp.status_code == 409
        assert "Workspace no longer exists" in resp.text
        mock_application.corpora.file_panel_snapshot.assert_not_awaited()

    async def test_failed_files_page_projects_bounded_rows(
        self, client: AsyncClient, mock_application
    ) -> None:
        timestamp = datetime.datetime(2026, 8, 31, 21, 36, 15)
        continuation = FilePanelCursor(
            workspace="default",
            updated_at=timestamp,
            doc_id="doc-failed",
            view="failed",
        )
        mock_application.corpora.failed_file_snapshot.return_value = {
            "failed": [
                {
                    "doc_id": "doc-failed",
                    "file_path": "/books/failed.pdf",
                    "error": "embedding failed: public diagnostic",
                    "updated_at": timestamp.isoformat(),
                }
            ],
            "next_cursor": continuation,
            "fetched_rows": 2,
        }
        response = await client.get("/web/api/files/failed")

        assert response.status_code == 200
        payload = response.json()
        assert payload["failed"] == [
            {
                "document_id": "doc-failed",
                "file_name": "failed.pdf",
                "error": payload["failed"][0]["error"],
                "updated_at": timestamp.isoformat(),
            }
        ]
        diagnostic = payload["failed"][0]["error"]
        assert diagnostic.startswith("embedding failed")
        assert "secret" not in diagnostic
        assert "password" not in diagnostic
        assert "/srv/private" not in diagnostic
        assert len(diagnostic) <= 512
        assert isinstance(payload["next_cursor"], str)
        assert "active_recovery" not in payload
        mock_application.corpora.failed_file_snapshot.assert_awaited_once_with(
            "default",
            page=FilePanelPageRequest(limit=5),
        )

    async def test_failed_file_retry_accepts_a_durable_run(
        self, client: AsyncClient, mock_application
    ) -> None:
        response = await client.post("/web/api/files/retry")

        assert response.status_code == 202
        assert response.json()["run_kind"] == "corpus_mutation"
        mock_application.corpus_mutations.create_retry.assert_awaited_once_with(
            workspace="default",
            selector="all_retryable",
            submitted_by=DEPLOYMENT_OWNER_ID,
        )

    async def test_failed_file_retry_projects_the_admission_limit(
        self, client: AsyncClient, mock_application
    ) -> None:
        mock_application.corpus_mutations.create_retry.side_effect = (
            RunAdmissionLimitExceededError()
        )

        response = await client.post("/web/api/files/retry")

        assert response.status_code == 503
        assert response.json()["detail"] == "Deployment-wide nonterminal admission limit reached"

    async def test_corpus_receipt_uses_same_origin_browser_run_urls(
        self, client: AsyncClient
    ) -> None:
        response = await client.post("/web/api/files/retry")

        assert response.status_code == 202
        run_id = response.json()["run_id"]
        assert response.json()["status_url"] == f"/web/api/corpus-runs/{run_id}"
        assert response.json()["events_url"] == f"/web/api/corpus-runs/{run_id}/events"
        assert response.json()["cancel_url"] == f"/web/api/corpus-runs/{run_id}"

    async def test_browser_reads_authorized_corpus_status_with_repair_guidance(
        self, client: AsyncClient, mock_application
    ) -> None:
        now = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
        record = SimpleNamespace(
            run_id="0199a0a0-0000-7000-8000-0000000000bb",
            run_kind="corpus_mutation",
            lane="corpus_mutation",
            status="running",
            phase="waiting_for_repair",
            durable_progress_version=3,
            cancel_requested=False,
            result=None,
            error_kind=None,
            error_message=None,
            repair_reason="Upstream outcome is uncertain.",
            repair_remedy="Inspect and repair, then resume.",
            created_at=now,
            started_at=now,
            finished_at=None,
            access_scope_kind="workspace",
            submitted_by=DEPLOYMENT_OWNER_ID,
            access_scope_id="default",
            events_trimmed_at=None,
            request_input=lambda: {"action": "delete"},
        )
        mock_application.runs.get_global.return_value = record

        response = await client.get(f"/web/api/corpus-runs/{record.run_id}")

        assert response.status_code == 200
        assert response.json()["phase"] == "waiting_for_repair"
        assert response.json()["repair_reason"] == "Upstream outcome is uncertain."
        assert response.json()["repair_remedy"] == "Inspect and repair, then resume."
        assert response.json()["resume_url"] == f"/web/api/corpus-runs/{record.run_id}/resume"

    async def test_browser_resumes_the_same_authorized_corpus_run(
        self, client: AsyncClient, mock_application
    ) -> None:
        now = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
        waiting = SimpleNamespace(
            run_id="0199a0a0-0000-7000-8000-0000000000bb",
            run_kind="corpus_mutation",
            lane="corpus_mutation",
            status="running",
            phase="waiting_for_repair",
            durable_progress_version=3,
            cancel_requested=False,
            result=None,
            error_kind=None,
            error_message=None,
            repair_reason="Inspect upstream state.",
            repair_remedy="Repair it, then resume.",
            created_at=now,
            started_at=now,
            finished_at=None,
            access_scope_kind="workspace",
            submitted_by=DEPLOYMENT_OWNER_ID,
            access_scope_id="default",
            events_trimmed_at=None,
            request_input=lambda: {"action": "delete"},
        )
        queued = SimpleNamespace(**{**waiting.__dict__, "status": "queued", "phase": None})
        mock_application.runs.get_global.return_value = waiting
        mock_application.runs.get.return_value = queued

        response = await client.post(f"/web/api/corpus-runs/{waiting.run_id}/resume")

        assert response.status_code == 202
        assert response.json()["run_id"] == waiting.run_id
        assert response.json()["status"] == "queued"
        mock_application.runs.resume_repair.assert_awaited_once_with(
            owner_id="default", run_id=waiting.run_id
        )

    async def test_failed_files_rejects_processed_view_cursor(
        self, client: AsyncClient, mock_application
    ) -> None:
        token = mock_application.corpora.file_panel_cursor_codec.encode(
            FilePanelCursor(workspace="default", updated_at=None, doc_id="doc-processed")
        )
        mock_application.corpora.failed_file_snapshot.reset_mock()

        response = await client.get("/web/api/files/failed", params={"cursor": token})

        assert response.status_code == 422
        mock_application.corpora.failed_file_snapshot.assert_not_awaited()

    async def test_upload_accepts_one_durable_batch_run(
        self, client: AsyncClient, mock_application, tmp_path: Path
    ) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"%PDF-fake")
        mock_application.corpus_mutations.stage_uploads.return_value = [
            SimpleNamespace(
                path=source, filename="report.pdf", size_bytes=9, content_sha256="a" * 64
            )
        ]

        response = await client.post(
            "/web/api/files/upload",
            files=[("files", ("report.pdf", b"%PDF-fake", "application/pdf"))],
        )

        assert response.status_code == 202
        body = response.json()
        assert body["run_kind"] == "corpus_mutation"
        assert body["file_count"] == 1
        mock_application.corpus_mutations.stage_uploads.assert_awaited_once()
        mock_application.corpus_mutations.create_staged_batch.assert_awaited_once()
        # The Run is accepted under the id its files were staged for, never one
        # derived from their paths.
        staged_for = mock_application.corpus_mutations.stage_uploads.await_args.kwargs["run_id"]
        accepted = mock_application.corpus_mutations.create_staged_batch.await_args.kwargs
        assert accepted["run_id"] == staged_for
        mock_application.corpus_mutations.discard_staged_run.assert_not_awaited()

    async def test_single_upload_forwards_digest_verification_to_the_shared_stager(
        self, client: AsyncClient, mock_application, tmp_path: Path
    ) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"content")
        digest = "a" * 64
        mock_application.corpus_mutations.stage_uploads.return_value = [
            SimpleNamespace(path=source, filename="report.pdf", size_bytes=7, content_sha256=digest)
        ]

        response = await client.post(
            "/web/api/files/upload",
            data={"content_sha256": digest},
            files=[("files", ("report.pdf", b"content", "application/pdf"))],
        )

        assert response.status_code == 202
        assert (
            mock_application.corpus_mutations.stage_uploads.await_args.kwargs["content_sha256"]
            == digest
        )

    async def test_upload_maps_a_cap_refusal_to_413_and_discards_the_stage(
        self, client: AsyncClient, mock_application
    ) -> None:
        from dlightrag.application.corpus_admin.errors import UploadTooLargeError

        mock_application.corpus_mutations.stage_uploads.side_effect = UploadTooLargeError(
            "upload exceeds 536870912 bytes"
        )

        response = await client.post(
            "/web/api/files/upload",
            files=[
                ("files", ("first.pdf", b"first", "application/pdf")),
                ("files", ("second.pdf", b"second", "application/pdf")),
            ],
        )

        assert response.status_code == 413
        assert response.json()["detail"] == (
            "Upload exceeds limit (100 MB per file, 512 MB per request)"
        )
        mock_application.corpus_mutations.create_staged_batch.assert_not_awaited()
        mock_application.corpus_mutations.discard_staged_run.assert_awaited_once()

    async def test_upload_projects_the_admission_limit_and_discards_the_stage(
        self, client: AsyncClient, mock_application, tmp_path: Path
    ) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"content")
        mock_application.corpus_mutations.stage_uploads.return_value = [
            SimpleNamespace(
                path=source, filename="report.pdf", size_bytes=7, content_sha256="a" * 64
            )
        ]
        mock_application.corpus_mutations.create_staged_batch.side_effect = (
            RunAdmissionLimitExceededError()
        )

        response = await client.post(
            "/web/api/files/upload",
            files=[("files", ("report.pdf", b"content", "application/pdf"))],
        )

        assert response.status_code == 503
        assert response.json()["detail"] == "Deployment-wide nonterminal admission limit reached"
        mock_application.corpus_mutations.discard_staged_run.assert_awaited_once()

    async def test_upload_discards_the_stage_when_run_acceptance_fails(
        self, client: AsyncClient, mock_application, tmp_path: Path
    ) -> None:
        source = tmp_path / "report.pdf"
        source.write_bytes(b"content")
        mock_application.corpus_mutations.stage_uploads.return_value = [
            SimpleNamespace(
                path=source, filename="report.pdf", size_bytes=7, content_sha256="a" * 64
            )
        ]
        mock_application.corpus_mutations.create_staged_batch.side_effect = RuntimeError(
            "admission unavailable"
        )

        response = await client.post(
            "/web/api/files/upload",
            files=[("files", ("report.pdf", b"content", "application/pdf"))],
        )

        assert response.status_code == 503
        # An untyped failure never shows its own text.
        assert response.json()["detail"] == "Upload could not be accepted. Please retry."
        # The failure is acceptance's, not a call the real signature refused.
        mock_application.corpus_mutations.create_staged_batch.assert_awaited_once()
        mock_application.corpus_mutations.discard_staged_run.assert_awaited_once()

    async def test_upload_rejects_stale_workspace(
        self, client: AsyncClient, test_config: DlightragConfig, mock_application
    ) -> None:
        mock_application.corpora.workspace_exists.return_value = False

        resp = await client.post(
            "/web/api/files/upload",
            data={"workspace": "deleted_ws"},
            files=[("files", ("report.pdf", b"%PDF-fake", "application/pdf"))],
        )

        assert resp.status_code == 409
        assert "Workspace no longer exists" in resp.text
        mock_application.corpus_mutations.stage_uploads.assert_not_awaited()

    @pytest.mark.parametrize(
        "filename",
        [
            "/tmp/evil.pdf",
            "../evil.pdf",
            r"..\evil.pdf",
            r"folder\..\evil.pdf",
            r"C:\Users\me\secret.pdf",
        ],
    )
    def test_safe_relative_path_rejects_unsafe_paths(self, filename: str) -> None:
        from dlightrag.engine.rag.corpus.ingestion.uploads import safe_upload_relative_path

        with pytest.raises(ValueError):
            safe_upload_relative_path(filename)

    async def test_delete_files_accepts_a_durable_run(
        self, client: AsyncClient, mock_application
    ) -> None:
        response = await client.request(
            "DELETE",
            "/web/api/files",
            params={"file_path": "/tmp/test.pdf"},
        )
        assert response.status_code == 202
        assert response.json()["run_kind"] == "corpus_mutation"
        mock_application.corpus_mutations.create_delete.assert_awaited_once_with(
            workspace="default",
            file_paths=["/tmp/test.pdf"],
            submitted_by=DEPLOYMENT_OWNER_ID,
        )

    async def test_delete_files_accepts_multiple_file_paths_deduplicated(
        self, client: AsyncClient, mock_application
    ) -> None:
        response = await client.request(
            "DELETE",
            "/web/api/files",
            params=[
                ("file_path", "/tmp/first.pdf"),
                ("file_path", "/tmp/second.pdf"),
                ("file_path", "/tmp/first.pdf"),
                ("file_path", ""),
            ],
        )
        assert response.status_code == 202
        assert response.json()["run_kind"] == "corpus_mutation"
        mock_application.corpus_mutations.create_delete.assert_awaited_once_with(
            workspace="default",
            file_paths=["/tmp/first.pdf", "/tmp/second.pdf"],
            submitted_by=DEPLOYMENT_OWNER_ID,
        )

    async def test_delete_files_reports_an_invalid_identifier_as_a_client_error(
        self, client: AsyncClient, mock_application
    ) -> None:
        mock_application.corpus_mutations.create_delete.side_effect = ValueError(
            "delete requires an exact identifier"
        )

        response = await client.request("DELETE", "/web/api/files", params={"file_path": " "})

        assert response.status_code == 400
        assert response.json()["detail"] == "delete requires an exact identifier"

    async def test_delete_files_projects_the_admission_limit(
        self, client: AsyncClient, mock_application
    ) -> None:
        mock_application.corpus_mutations.create_delete.side_effect = (
            RunAdmissionLimitExceededError()
        )

        response = await client.request(
            "DELETE",
            "/web/api/files",
            params={"file_path": "/tmp/test.pdf"},
        )

        assert response.status_code == 503
        assert response.json()["detail"] == "Deployment-wide nonterminal admission limit reached"

    async def test_delete_files_rejects_stale_workspace(
        self, client: AsyncClient, test_config: DlightragConfig, mock_application
    ) -> None:
        mock_application.corpora.workspace_exists.return_value = False

        resp = await client.request(
            "DELETE",
            "/web/api/files",
            params={"workspace": "deleted_ws", "file_path": "/tmp/test.pdf"},
        )

        assert resp.status_code == 409
        assert "Workspace no longer exists" in resp.text
        mock_application.corpus_mutations.create_delete.assert_not_awaited()


# ---------------------------------------------------------------------------
# TestWebWorkspaceCreateDelete
# ---------------------------------------------------------------------------


class TestWebWorkspaceCreate:
    """Tests for POST /web/api/workspaces/create."""

    async def test_create_workspace(
        self, client: AsyncClient, test_config: DlightragConfig, mock_application
    ) -> None:
        # The registry owns uniqueness; the catalog is read once, for the cookies.
        mock_application.corpora.list_workspaces.return_value = [
            "default",
            "test_ws",
            "new_workspace",
        ]
        mock_application.corpora.create_workspace.return_value = {
            "workspace": "new_workspace",
            "display_name": "new workspace",
            "embedding_model": "voyage-multimodal-3.5",
        }
        resp = await client.post(
            "/web/api/workspaces/create",
            data={"workspace_name": "new workspace"},
        )
        assert resp.status_code == 200
        assert resp.json() == {
            "workspace": "new_workspace",
            "display_name": "new workspace",
            "embedding_model": "voyage-multimodal-3.5",
            "changes": _EVERY_CHANGE,
        }
        set_cookies = resp.headers.get_list("set-cookie")
        assert any(
            cookie.startswith("dlightrag_workspace=new_workspace;") for cookie in set_cookies
        )
        assert any(
            cookie.startswith("dlightrag_workspace_ids=new_workspace;") for cookie in set_cookies
        )
        mock_application.corpora.create_workspace.assert_awaited_once_with(
            "new_workspace",
            display_name="new workspace",
            created_by=DEPLOYMENT_OWNER_ID,
        )

    async def test_create_workspace_duplicate(
        self, client: AsyncClient, test_config: DlightragConfig, mock_application
    ) -> None:
        from dlightrag.application.corpus_admin.errors import WorkspaceExistsError

        mock_application.corpora.create_workspace.side_effect = WorkspaceExistsError(
            "Workspace 'default' already exists"
        )
        resp = await client.post(
            "/web/api/workspaces/create",
            data={"workspace_name": "default"},
        )
        assert resp.status_code == 409
        assert resp.json()["detail"] == "Workspace 'default' already exists"

    @pytest.mark.parametrize(
        "workspace_name",
        [
            pytest.param("", id="empty_name"),
            pytest.param("bad/name", id="forbidden_chars"),
            pytest.param("a" * 65, id="too_long"),
        ],
    )
    async def test_create_workspace_invalid_name(
        self,
        client: AsyncClient,
        test_config: DlightragConfig,
        workspace_name: str,
    ) -> None:
        resp = await client.post(
            "/web/api/workspaces/create",
            data={"workspace_name": workspace_name},
        )
        assert resp.status_code == 400
        assert resp.json()["detail"]


async def test_bootstrap_falls_back_to_the_configured_default_workspace(
    client: AsyncClient, test_config: DlightragConfig
) -> None:
    """A deployment whose default is not literally "default" must not scope to "default"."""
    mutate_config(test_config, "deployment.workspace", "Test WS")
    client.cookies.delete("dlightrag_workspace")

    unscoped = (await client.get("/web/api/bootstrap")).json()
    client.cookies.set("dlightrag_workspace", "deleted_ws")
    stale = (await client.get("/web/api/bootstrap")).json()

    assert unscoped["default_workspace"] == "test_ws"
    assert unscoped["primary_workspace"] == "test_ws"
    assert stale["primary_workspace"] == "test_ws"


async def test_bootstrap_carries_the_primary_beyond_the_first_page(
    client: AsyncClient, mock_application
) -> None:
    """The Files panel targets the primary and offers only what its record allows."""
    catalog: list[WorkspaceRecord] = [
        {"workspace": name, "display_name": name, "embedding_model": "e"}
        for name in ("default", "finance", "research")
    ]
    mock_application.corpora.list_workspace_records_page.return_value = WorkspaceCatalogPage(
        items=(catalog[0],),
        next_cursor=WorkspaceCatalogCursor(after_workspace="default"),
        fetched_rows=2,
    )
    mock_application.corpora.alist_workspace_records.return_value = catalog
    client.cookies.set("dlightrag_workspace", "research")

    body = (await client.get("/web/api/bootstrap")).json()

    assert body["primary_workspace"] == "research"
    assert [(item["workspace"], item["changes"]) for item in body["workspaces"]] == [
        ("default", _DEFAULT_CHANGES),
        ("research", _EVERY_CHANGE),
    ]


async def test_bootstrap_bounds_the_visible_array_but_keeps_full_authorization_inputs(
    client: AsyncClient, mock_application
) -> None:
    mock_application.corpora.list_workspace_records_page.return_value = WorkspaceCatalogPage(
        items=(
            {
                "workspace": "default",
                "display_name": "Default",
                "embedding_model": "voyage-multimodal-3.5",
                "created_at": None,
                "updated_at": None,
            },
        ),
        next_cursor=WorkspaceCatalogCursor(after_workspace="default"),
        fetched_rows=2,
    )
    mock_application.corpora.alist_workspace_records.return_value = [
        {
            "workspace": "default",
            "display_name": "Default",
            "embedding_model": "voyage-multimodal-3.5",
        },
        {
            "workspace": "finance",
            "display_name": "Finance",
            "embedding_model": "voyage-multimodal-3.5",
        },
        {
            "workspace": "research",
            "display_name": "Research",
            "embedding_model": "voyage-multimodal-3.5",
        },
    ]
    client.cookies.delete("dlightrag_workspace")

    resp = await client.get("/web/api/bootstrap")

    assert resp.status_code == 200
    body = resp.json()
    assert [item["workspace"] for item in body["workspaces"]] == ["default"]
    assert body["workspaces_next_cursor"] is not None
    # The full catalog still powers the authorization inputs: without cookies,
    # every visible workspace is active, not just the bounded display page.
    assert body["active_workspaces"] == ["default", "finance", "research"]
    assert body["known_workspaces"] == ["default", "finance", "research"]
    assert body["primary_workspace"] == "default"


async def test_web_workspaces_page_roundtrips_an_opaque_cursor(
    client: AsyncClient, mock_application
) -> None:
    mock_application.corpora.list_workspace_records_page.return_value = WorkspaceCatalogPage(
        items=(
            {
                "workspace": "finance",
                "display_name": "Finance",
                "embedding_model": "voyage-multimodal-3.5",
                "created_at": None,
                "updated_at": None,
            },
        ),
        next_cursor=WorkspaceCatalogCursor(after_workspace="finance"),
        fetched_rows=2,
    )

    resp = await client.get("/web/api/workspaces")

    assert resp.status_code == 200
    body = resp.json()
    assert body["workspaces"] == [
        {
            "workspace": "finance",
            "display_name": "Finance",
            "embedding_model": "voyage-multimodal-3.5",
            "changes": _EVERY_CHANGE,
        }
    ]
    assert body["next_cursor"] is not None

    second = await client.get("/web/api/workspaces", params={"cursor": body["next_cursor"]})
    assert second.status_code == 200
    assert second.json()["workspaces"][0]["workspace"] == "finance"


async def test_web_workspaces_page_rejects_tampered_cursor_before_storage(
    client: AsyncClient, mock_application
) -> None:
    resp = await client.get("/web/api/workspaces", params={"cursor": "AAAA.tampered"})

    assert resp.status_code == 422
    mock_application.corpora.list_workspace_records_page.assert_not_awaited()


async def test_reset_workspace_accepts_a_durable_corpus_run(
    client: AsyncClient, mock_application
) -> None:
    response = await client.post(
        "/web/api/workspaces/reset",
        data={"workspace_name": "test-ws", "confirm_name": "test-ws"},
    )

    assert response.status_code == 202
    assert response.json()["run_kind"] == "corpus_mutation"
    assert response.json()["workspace"] == "test_ws"
    mock_application.corpus_mutations.create_reset.assert_awaited_once_with(
        workspace="test_ws",
        submitted_by=DEPLOYMENT_OWNER_ID,
    )


@pytest.mark.parametrize(
    "path",
    ["/web/api/workspaces/create", "/web/api/workspaces/reset", "/web/api/workspaces/delete"],
    ids=["create", "reset", "delete"],
)
async def test_workspace_commands_on_a_read_only_replica_pass_the_refusal_through(
    client: AsyncClient, mock_application, path: str
) -> None:
    from dlightrag.application.corpus_admin.errors import CorpusMutationUnavailableError

    refusal = CorpusMutationUnavailableError(request="the request")
    mock_application.corpora.create_workspace.side_effect = refusal
    mock_application.corpus_mutations.create_reset.side_effect = refusal
    mock_application.corpus_mutations.create_workspace_delete.side_effect = refusal

    response = await client.post(
        path, data={"workspace_name": "test-ws", "confirm_name": "test-ws"}
    )

    assert response.status_code == 503
    assert response.json() == {"detail": str(refusal), "error_type": "unavailable"}


@pytest.mark.parametrize(
    ("path", "failing", "status", "detail", "logged"),
    [
        (
            "/web/api/workspaces/create",
            "create_workspace",
            500,
            "Failed to create workspace; see server logs for details.",
            "Workspace creation failed",
        ),
        (
            "/web/api/workspaces/reset",
            "create_reset",
            503,
            "Failed to accept Corpus Reset; see server logs for details.",
            "Workspace reset Run acceptance failed",
        ),
        (
            "/web/api/workspaces/delete",
            "create_workspace_delete",
            503,
            "Failed to accept Workspace Delete; see server logs for details.",
            "Workspace Delete Run acceptance failed",
        ),
    ],
    ids=["create", "reset", "delete"],
)
async def test_workspace_commands_hide_untyped_failures_behind_logged_advice(
    client: AsyncClient,
    mock_application,
    caplog: pytest.LogCaptureFixture,
    path: str,
    failing: str,
    status: int,
    detail: str,
    logged: str,
) -> None:
    failure = RuntimeError("socket closed at 10.0.0.7")
    service = (
        mock_application.corpora
        if failing == "create_workspace"
        else mock_application.corpus_mutations
    )
    getattr(service, failing).side_effect = failure

    with caplog.at_level("ERROR"):
        response = await client.post(
            path, data={"workspace_name": "test-ws", "confirm_name": "test-ws"}
        )

    assert response.status_code == status
    assert response.json()["detail"] == detail
    assert "10.0.0.7" not in response.text
    assert logged in caplog.text
    # The advice covers the service's own failure, not a call the real signature refused.
    getattr(service, failing).assert_awaited_once()


async def test_workspace_commands_require_a_name(client: AsyncClient) -> None:
    response = await client.post("/web/api/workspaces/reset", data={"workspace_name": " "})

    assert response.status_code == 400
    assert response.json() == {
        "detail": "Workspace name cannot be empty",
        "error_type": "validation",
    }


async def test_reset_workspace_projects_the_admission_limit(
    client: AsyncClient, mock_application
) -> None:
    mock_application.corpus_mutations.create_reset.side_effect = RunAdmissionLimitExceededError()

    response = await client.post(
        "/web/api/workspaces/reset",
        data={"workspace_name": "test-ws", "confirm_name": "test-ws"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Deployment-wide nonterminal admission limit reached"


async def test_delete_workspace_accepts_a_durable_run_behind_the_delete_permission(
    client: AsyncClient, mock_application, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dlightrag.adapters.http.browser.routes import workspaces as workspace_routes

    checked: list[tuple[str, str]] = []

    async def record_access(_request: Any, action: str, workspace: str) -> None:
        checked.append((action, workspace))

    monkeypatch.setattr(workspace_routes, "enforce_web_access", record_access)

    response = await client.post(
        "/web/api/workspaces/delete",
        data={"workspace_name": "test-ws", "confirm_name": "test-ws"},
    )

    assert response.status_code == 202
    assert response.json()["run_kind"] == "corpus_mutation"
    assert response.json()["workspace"] == "test_ws"
    assert checked == [("workspace.delete", "test_ws")]
    mock_application.corpus_mutations.create_workspace_delete.assert_awaited_once_with(
        workspace="test_ws",
        submitted_by=DEPLOYMENT_OWNER_ID,
    )
    mock_application.corpus_mutations.create_reset.assert_not_awaited()


async def test_delete_workspace_requires_a_matching_confirmation(
    client: AsyncClient, mock_application
) -> None:
    response = await client.post(
        "/web/api/workspaces/delete",
        data={"workspace_name": "test-ws", "confirm_name": "other"},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Confirmation name does not match"
    mock_application.corpus_mutations.create_workspace_delete.assert_not_awaited()


async def test_delete_workspace_reports_a_workspace_that_is_already_gone(
    client: AsyncClient, mock_application
) -> None:
    # Corpus Mutation acceptance owns the existence check; the route only maps it.
    mock_application.corpus_mutations.create_workspace_delete.side_effect = WorkspaceNotFoundError(
        "Workspace no longer exists"
    )

    response = await client.post(
        "/web/api/workspaces/delete",
        data={"workspace_name": "test-ws", "confirm_name": "test-ws"},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Workspace no longer exists", "error_type": "not_found"}


async def test_delete_workspace_explains_why_the_default_is_kept(
    client: AsyncClient, mock_application
) -> None:
    mock_application.corpus_mutations.create_workspace_delete.side_effect = ValueError(
        "The default workspace cannot be deleted; reset its corpus instead."
    )

    response = await client.post(
        "/web/api/workspaces/delete",
        data={"workspace_name": "default", "confirm_name": "default"},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "The default workspace cannot be deleted; reset its corpus instead."
    )


class TestSourcePresentation:
    """Tests for structured source presentation contracts."""

    def test_page_number_and_download_are_projected(self) -> None:
        from dlightrag.adapters.http.browser.presentation import build_answer_presentation
        from dlightrag.engine.evidence.citations.contracts import (
            ChunkSnippet,
            SourceReferencePayload,
        )

        presentation = build_answer_presentation(
            answer="Answer [1].",
            sources=[
                SourceReferencePayload(
                    id="1",
                    title="notes.md",
                    source_uri="local://default/notes.md",
                    download_url="/web/api/files/raw/doc-notes?workspace=default",
                    chunks=[
                        ChunkSnippet(
                            chunk_id="chunk-1",
                            chunk_idx=1,
                            page_number=1,
                            content="first page",
                        )
                    ],
                )
            ],
            evidence_images=[],
        )

        source = presentation.sources[0]
        assert source.title == "notes.md"
        assert source.download_url == "/web/api/files/raw/doc-notes?workspace=default"
        assert source.chunks[0].page_number == 1
        assert "first page" in source.chunks[0].content_html

    async def test_the_effort_offer_states_exactly_what_the_deployment_offers(
        self, client: AsyncClient, web_app: Any
    ) -> None:
        """The control renders the deployment's own offer, never a fixed three levels."""
        application = web_app.state.application
        application.answers.runs.agent_effort_offer.return_value = AgentEffortOffer(("low",), None)

        response = await client.get("/web/api/bootstrap")

        assert response.status_code == 200
        assert response.json()["agent_effort"] == {"levels": ["low"], "default": None}

    @pytest.mark.parametrize(
        ("method", "path", "body"),
        [
            ("POST", "/web/api/files/upload", None),
            ("POST", "/web/api/files/retry", {"workspace": "default"}),
            (
                "DELETE",
                "/web/api/files?workspace=default&file_path=report.pdf",
                None,
            ),
        ],
        ids=["upload", "retry", "delete"],
    )
    async def test_a_read_only_replica_reports_the_role_not_a_generic_failure(
        self,
        client: AsyncClient,
        mock_application,
        method: str,
        path: str,
        body: dict[str, object] | None,
    ) -> None:
        """The Files panel's write controls meet the role refusal, not a 500.

        Every write route catches broadly to turn infrastructure failures into advice.
        A read-only replica's typed refusal must pass through those catches, so the panel
        can say why the deployment declined instead of "please try again".
        """
        from dlightrag.application.corpus_admin.errors import CorpusMutationUnavailableError

        refusal = CorpusMutationUnavailableError(request="the upload")
        mock_application.corpus_mutations.stage_uploads.side_effect = refusal
        mock_application.corpus_mutations.create_retry.side_effect = refusal
        mock_application.corpus_mutations.create_delete.side_effect = refusal

        if method == "POST" and path.endswith("upload"):
            response = await client.post(
                path, files=[("files", ("report.pdf", b"%PDF-fake", "application/pdf"))]
            )
        elif body is None:
            response = await client.request(method, path)
        else:
            response = await client.request(method, path, json=body)

        assert response.status_code == 503
        payload = response.json()
        assert payload["error_type"] == "unavailable"
        assert "read-only replica" in payload["detail"]


_NO_CANONICAL_ID = "1" * 64  # gains a leading underscore: 65 characters


@pytest.mark.parametrize(
    ("path", "params"),
    [
        (f"/web/api/images/{_NO_CANONICAL_ID}/chunk-1", None),
        ("/web/api/files", {"workspace": _NO_CANONICAL_ID}),
        ("/web/api/files/raw/doc-1", {"workspace": _NO_CANONICAL_ID}),
    ],
    ids=["image", "files", "download"],
)
async def test_browser_routes_refuse_a_workspace_name_without_a_canonical_id(
    client: AsyncClient, mock_application, path: str, params: dict[str, str] | None
) -> None:
    """Refused as a validation error: the name normalizes but yields no canonical id."""
    response = await client.get(path, params=params)

    assert response.status_code == 422
    assert response.json()["error_type"] == "validation"
    assert _NO_CANONICAL_ID not in response.text
    mock_application.corpora.workspace_exists.assert_not_awaited()


async def test_a_workspace_cookie_without_a_canonical_id_falls_back_to_the_default(
    client: AsyncClient, mock_application
) -> None:
    client.cookies.set("dlightrag_workspace", _NO_CANONICAL_ID)

    response = await client.get("/web/api/files")

    assert response.status_code == 200
    assert response.json()["workspace"] == "default"
