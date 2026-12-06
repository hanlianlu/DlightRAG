# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The OpenSandbox adapter's own decisions: egress, mounts, failures and the sweeper (ADR 0122)."""

from __future__ import annotations

import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from opensandbox.exceptions import (
    InvalidArgumentException,
    SandboxApiException,
    SandboxConnectionException,
    SandboxError,
    SandboxReadyTimeoutException,
)
from opensandbox.models.sandboxes import SandboxInfo

from dlightrag.adapters.opensandbox import (
    HostSource,
    OpenSandboxProvider,
    SandboxSweeper,
    VolumeSource,
    run_holds_sandbox,
)
from dlightrag.adapters.opensandbox.egress import NON_PUBLIC_DENY, network_policy
from dlightrag.adapters.opensandbox.errors import classify_lifecycle, is_missing
from dlightrag.adapters.opensandbox.mounts import MountRefused, build_volumes, require_mountable
from dlightrag.adapters.opensandbox.provider import sandbox_metadata
from dlightrag.adapters.opensandbox.sweeper import orphans
from dlightrag.engine.agent.environment.layers import DeclaredLayer
from dlightrag.engine.agent.environment.sandbox import (
    EGRESS_PROFILE_PIN,
    SandboxBinding,
    SandboxRefused,
    SandboxSpec,
    SandboxUnavailable,
    pinned_egress,
)
from tests.support.sandbox_settings import host_settings


# -- egress -----------------------------------------------------------------------------------
@pytest.mark.parametrize("profile", ["open", "allowlist"])
def test_every_profile_denies_the_non_public_floor_ahead_of_everything_else(profile: Any) -> None:
    policy = network_policy(profile, ("pypi.org",))

    floor = [rule.target for rule in (policy.egress or []) if rule.action == "deny"]
    assert floor == list(NON_PUBLIC_DENY)
    # The metadata address, the Docker host's ranges and IPv6 unique-local are all in the floor.
    for target in ("169.254.0.0/16", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7"):
        assert target in floor
    # Every deny rule comes before any allow rule, so an allowed name that resolves to a private
    # address is still refused.
    actions = [rule.action for rule in policy.egress or []]
    assert actions == sorted(actions, key=lambda action: action != "deny")


def test_the_open_profile_allows_the_rest_and_the_allowlist_denies_it() -> None:
    open_policy = network_policy("open", ("pypi.org",))
    assert open_policy.default_action == "allow"
    assert all(rule.action == "deny" for rule in open_policy.egress or [])

    allowlist = network_policy("allowlist", ("pypi.org", "files.pythonhosted.org"))
    assert allowlist.default_action == "deny"
    assert [rule.target for rule in allowlist.egress or [] if rule.action == "allow"] == [
        "pypi.org",
        "files.pythonhosted.org",
    ]


@pytest.mark.parametrize(
    ("pinned", "expected"),
    [
        ("open", "open"),
        ("allowlist", "allowlist"),
        (None, "allowlist"),
        ("anything else", "allowlist"),
    ],
)
def test_a_run_is_pinned_to_its_egress_and_a_missing_or_unreadable_pin_never_widens_it(
    pinned: Any, expected: str
) -> None:
    prepared = {} if pinned is None else {EGRESS_PROFILE_PIN: pinned}
    assert pinned_egress(prepared) == expected


# -- mounts -----------------------------------------------------------------------------------
def _spec(workspace: Path, *layers: DeclaredLayer) -> SandboxSpec:
    binding = SandboxBinding(run_id="run-1", owner_id="alice", fencing_epoch=4, egress="open")
    return SandboxSpec(binding=binding, workspace=workspace.resolve(), layers=layers)


def test_the_host_backend_mounts_every_tree_at_its_own_path_read_only_but_the_workspace(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    skills = tmp_path / "skills"
    data = tmp_path / "data"
    spec = _spec(
        workspace,
        DeclaredLayer(path=skills, capability="skills"),
        DeclaredLayer(path=data, capability="data"),
    )

    volumes = build_volumes(spec, host_settings())

    assert [(v.mount_path, v.read_only) for v in volumes] == [
        (str(workspace.resolve()), False),
        (str(skills.resolve()), True),
        (str(data.resolve()), True),
    ]
    assert all(v.host is not None and v.host.path == v.mount_path for v in volumes)
    assert len({v.name for v in volumes}) == 3
    # The application, not the server, creates what is missing, so it is the application's.
    assert skills.is_dir() and data.is_dir()


def test_the_volume_backend_mounts_a_subpath_of_a_volume_that_must_already_exist(
    tmp_path: Path,
) -> None:
    spaces = tmp_path / "agentspaces"
    owners = tmp_path / "owner_skills"
    store = tmp_path / "store"
    workspace = spaces / "ab" / "run-1" / "epochs" / "4" / "workspace"
    workspace.mkdir(parents=True)
    owners.mkdir()
    store.mkdir()
    settings = host_settings(
        backend="volume",
        volumes=(
            VolumeSource("dlightrag-agentspaces", spaces),
            VolumeSource("dlightrag-owner-skills", owners),
            VolumeSource("shared-data", store),
        ),
    )
    spec = _spec(
        workspace,
        DeclaredLayer(path=owners / "alice-shard", capability="skills (this owner)"),
        DeclaredLayer(path=store, capability="data"),
    )

    agentspace, owner, data = build_volumes(spec, settings)

    assert agentspace.pvc is not None
    assert agentspace.pvc.claim_name == "dlightrag-agentspaces"
    assert agentspace.pvc.create_if_not_exists is False
    assert agentspace.sub_path == "ab/run-1/epochs/4/workspace"
    assert agentspace.mount_path == str(workspace.resolve())
    # Only the owner's own shard is mounted, never the volume's root, and it was created for them.
    assert owner.sub_path == "alice-shard" and owner.read_only is True
    assert (owners / "alice-shard").is_dir()
    # A layer that is the whole volume mounts it whole.
    assert data.sub_path is None and data.read_only is True


def test_a_link_on_the_way_down_to_a_subpath_is_refused(tmp_path: Path) -> None:
    owners = tmp_path / "owner_skills"
    owners.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (owners / "alice-shard").symlink_to(elsewhere, target_is_directory=True)
    workspace = tmp_path / "agentspaces" / "ws"
    workspace.mkdir(parents=True)
    settings = host_settings(
        backend="volume",
        volumes=(
            VolumeSource("agentspaces", tmp_path / "agentspaces"),
            VolumeSource("owners", owners),
        ),
    )
    spec = _spec(workspace, DeclaredLayer(path=owners / "alice-shard", capability="skills"))

    with pytest.raises(MountRefused, match="link"):
        build_volumes(spec, settings)


def test_the_host_backend_refuses_a_link_in_a_trees_path_as_the_volume_backend_does(
    tmp_path: Path,
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real, target_is_directory=True)
    (real / "ws").mkdir()
    spec = SandboxSpec(
        binding=SandboxBinding(run_id="r", owner_id="alice", fencing_epoch=1, egress="open"),
        # Not resolved, as the adapter's own path is: a link anywhere in it is refused.
        workspace=tmp_path / "link" / "ws",
        layers=(),
    )

    with pytest.raises(MountRefused, match="link"):
        build_volumes(spec, host_settings())
    assert [v.mount_path for v in build_volumes(_spec(real / "ws"), host_settings())] == [
        str((real / "ws").resolve())
    ]


def test_a_tree_no_volume_or_host_source_holds_is_refused_at_startup(tmp_path: Path) -> None:
    settings = host_settings(backend="volume", volumes=(VolumeSource("a", tmp_path / "a"),))

    require_mountable(tmp_path / "a" / "inside", settings)
    with pytest.raises(MountRefused, match="no configured volume"):
        require_mountable(tmp_path / "elsewhere", settings)


def test_a_tree_the_host_provides_is_bound_from_the_docker_hosts_own_path(tmp_path: Path) -> None:
    app_skills = tmp_path / "skills"
    app_skills.mkdir()
    workspace = tmp_path / "agentspaces" / "ws"
    workspace.mkdir(parents=True)
    settings = host_settings(
        backend="volume",
        volumes=(VolumeSource("agentspaces", tmp_path / "agentspaces"),),
        hosts=(HostSource(app_skills, Path("/Users/me/.dlightrag/skills")),),
    )
    spec = _spec(workspace, DeclaredLayer(path=app_skills / "pack", capability="skills"))

    _, skills = build_volumes(spec, settings)

    assert skills.host is not None and skills.host.path == "/Users/me/.dlightrag/skills/pack"
    assert skills.mount_path == str((app_skills / "pack").resolve())


def test_a_layer_the_deployment_provides_no_source_for_is_left_out_of_every_sandbox(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    absent = (tmp_path / "global-skills").resolve()
    spec = _spec(workspace, DeclaredLayer(path=absent, capability="skills (operator-global)"))

    volumes = build_volumes(spec, host_settings(unmounted=frozenset({absent})))

    assert [v.name for v in volumes] == ["agentspace"]


# -- failures ---------------------------------------------------------------------------------
def _api(status: int, code: str) -> SandboxApiException:
    return SandboxApiException(
        "failed", status_code=status, error=SandboxError(code, "the service said so")
    )


@pytest.mark.parametrize(
    ("failure", "outage"),
    [
        (_api(500, "DOCKER::SANDBOX_START_FAILED"), True),
        (_api(503, ""), True),
        (_api(429, ""), True),
        # A create that lost to a delete: the sandbox was deleted before it was ready (1.3.0).
        (_api(409, ""), True),
        (SandboxConnectionException("cannot reach"), True),
        (SandboxReadyTimeoutException("not ready"), True),
        # A refusal is configuration: a missing volume, a rejected policy, a wrong key.
        (_api(400, "VOLUME::PVC_NOT_FOUND"), False),
        (_api(401, "UNAUTHORIZED"), False),
        (InvalidArgumentException("bad"), False),
        # A request the server finds invalid: 422 in 1.3.0, 400 with these codes from 1.3.1.
        (_api(422, ""), False),
        (_api(400, "SANDBOX::INVALID_PARAMETER"), False),
        (_api(400, "KUBERNETES::POD_PLATFORM_UNSCHEDULABLE"), False),
    ],
)
def test_a_service_outage_defers_the_run_and_a_refusal_does_not(failure: Any, outage: bool) -> None:
    classified = classify_lifecycle(failure)
    assert isinstance(classified, SandboxUnavailable if outage else SandboxRefused)


def test_a_sandbox_the_service_does_not_know_or_that_no_longer_runs_is_missing() -> None:
    assert is_missing(_api(404, "DOCKER::SANDBOX_NOT_FOUND"))
    assert is_missing(_api(404, ""))
    # 1.3.1 answers a stopped container with a 409 of its own, and the next call creates another.
    assert is_missing(_api(409, "DOCKER::SANDBOX_NOT_RUNNING"))
    assert not is_missing(_api(409, ""))
    assert not is_missing(_api(500, "DOCKER::SANDBOX_START_FAILED"))
    assert not is_missing(SandboxConnectionException("cannot reach"))


def test_the_unavailable_failure_is_the_agent_sandbox_dependency_outage() -> None:
    from dlightrag.engine.dependencies import classify_transient_dependency

    assert classify_transient_dependency(SandboxUnavailable()) == "agent_sandbox"


# -- the sweeper ------------------------------------------------------------------------------
def _info(sandbox_id: str, metadata: dict[str, str] | None) -> SandboxInfo:
    return SandboxInfo.model_validate(
        {
            "id": sandbox_id,
            "status": {"state": "Running"},
            "entrypoint": ["tail"],
            "created_at": datetime.datetime.now(datetime.UTC),
            "metadata": metadata,
        }
    )


async def test_a_sandbox_is_killed_exactly_when_its_run_no_longer_holds_it() -> None:
    held = {("run-live", 3)}

    async def holds(run_id: str, epoch: int) -> bool:
        return (run_id, epoch) in held

    binding = SandboxBinding(run_id="run-live", owner_id="o", fencing_epoch=3, egress="open")
    infos = [
        _info("live", sandbox_metadata(binding, host_settings())),
        # The same Run, recovered at a later epoch: the earlier attempt's sandbox is an orphan.
        _info(
            "earlier-attempt", {**sandbox_metadata(binding, host_settings()), "fencing_epoch": "2"}
        ),
        _info("finished", {**sandbox_metadata(binding, host_settings()), "run_id": "run-done"}),
        _info("no-epoch", {"dlightrag": "agent-run", "run_id": "run-live"}),
        _info("no-metadata", None),
    ]

    assert await orphans(infos, holds) == [
        "earlier-attempt",
        "finished",
        "no-epoch",
        "no-metadata",
    ]


async def test_the_sweeper_lists_by_the_role_sandboxes_are_made_with_and_production_is_agent_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binding = SandboxBinding(run_id="run-1", owner_id="o", fencing_epoch=1, egress="open")
    assert sandbox_metadata(binding, host_settings())["dlightrag"] == "agent-run"
    settings = host_settings(role="integration-test")
    assert sandbox_metadata(binding, settings)["dlightrag"] == "integration-test"

    filters: list[Any] = []

    class Manager:
        async def __aenter__(self) -> Manager:
            return self

        async def __aexit__(self, *_exc: object) -> None:
            return None

        async def list_sandbox_infos(self, sandbox_filter: Any) -> Any:
            filters.append(sandbox_filter)
            return SimpleNamespace(
                sandbox_infos=[], pagination=SimpleNamespace(has_next_page=False)
            )

    provider = OpenSandboxProvider(settings)

    async def manager() -> Any:
        return Manager()

    monkeypatch.setattr(provider, "manager", manager)

    async def holds(_run_id: str, _epoch: int) -> bool:
        return True

    await SandboxSweeper(provider, holds).sweep_once()

    assert [f.metadata for f in filters] == [{"dlightrag": "integration-test"}]


async def test_a_run_holds_its_sandbox_only_while_running_with_a_live_lease_at_that_epoch() -> None:
    now = datetime.datetime(2026, 12, 4, 12, 0, tzinfo=datetime.UTC)

    def record(**fields: Any) -> Any:
        base: dict[str, Any] = {
            "status": "running",
            "fencing_epoch": 3,
            "lease_expires_at": now + datetime.timedelta(seconds=30),
        }
        return SimpleNamespace(**{**base, **fields})

    class Runs:
        def __init__(self, stored: Any) -> None:
            self.stored = stored

        async def get_run_global(self, *, run_id: str) -> Any:
            return self.stored

    def holds(stored: Any) -> Any:
        return run_holds_sandbox(Runs(stored), now=lambda: now)

    assert await holds(record())("run-1", 3) is True
    assert await holds(record())("run-1", 2) is False
    assert await holds(record(status="queued"))("run-1", 3) is False
    assert await holds(record(status="succeeded"))("run-1", 3) is False
    assert await holds(record(lease_expires_at=now))("run-1", 3) is False
    assert await holds(record(lease_expires_at=None))("run-1", 3) is False
    assert await holds(None)("run-1", 3) is False


# -- composition ------------------------------------------------------------------------------
def test_composition_projects_the_compose_volume_layout(
    test_config: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Compose layout: each tree is the mount point of a volume, and the Skills are the host's."""
    from dlightrag._compose import agent_layers, sandbox_settings
    from dlightrag.application.config.sections import SandboxStorageConfig
    from tests.support.config_helpers import replace_config

    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    storage = SandboxStorageConfig(
        backend="volume", global_skills_host_path="/Users/me/.dlightrag/skills"
    )
    replace_config(test_config, "answer.agent.sandbox.storage", storage)

    settings = sandbox_settings(test_config, agent_layers(test_config, ()))

    mounts = {volume.name: volume.root.resolve() for volume in settings.volumes}
    assert mounts["dlightrag-agentspaces"] == (home / ".dlightrag/agent_workspaces").resolve()
    assert mounts["dlightrag-owner-skills"] == (home / ".dlightrag/owner_skills").resolve()
    (host,) = settings.hosts
    assert host.root == (home / ".dlightrag/skills").resolve()
    assert host.host_root == Path("/Users/me/.dlightrag/skills")
    assert settings.unmounted == frozenset()
    assert settings.state == "opensandbox:docker"

    # Without the host's path the operator-global Skills have no source: they are left out, stated.
    replace_config(
        test_config, "answer.agent.sandbox.storage", SandboxStorageConfig(backend="volume")
    )
    assert sandbox_settings(test_config, agent_layers(test_config, ())).unmounted == frozenset(
        {(home / ".dlightrag/skills").resolve()}
    )


@pytest.mark.parametrize(
    ("runtime", "secure", "state"),
    [
        ("docker", None, "opensandbox:docker"),
        ("kubernetes", None, "opensandbox:kubernetes"),
        ("kubernetes", "kata", "opensandbox:kubernetes+kata"),
        ("docker", "kata", "opensandbox:docker+kata"),
    ],
)
def test_the_reported_state_is_a_closed_value(runtime: Any, secure: Any, state: str) -> None:
    from pydantic import TypeAdapter

    from dlightrag.adapters.http.rest.routes.status import AgentShellConfinementState

    settings = host_settings(runtime=runtime, secure_runtime=secure)

    assert settings.state == state
    # The wire contract `/health` validates the value against accepts every state a deployment reports.
    assert TypeAdapter(AgentShellConfinementState).validate_python(settings.state) == state
    for refused in ("landlock:abi4", "opensandbox:kubernetes+gvisor"):
        with pytest.raises(ValueError, match="pattern"):
            TypeAdapter(AgentShellConfinementState).validate_python(refused)
