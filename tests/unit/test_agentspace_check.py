# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A check: a command run in a Session's carried workspace with no Run behind it (ADR 0103 Decision 17)."""

from __future__ import annotations

import hashlib
import os
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from dlightrag.engine.agent.environment.execution import SandboxExecutionAdapter
from dlightrag.engine.agent.environment.layers import DeclaredLayers
from dlightrag.engine.agent.environment.sandbox import SandboxSpec, SandboxUnavailable
from dlightrag.engine.agent.run.agentspace import (
    AgentspaceIntegrityError,
    AgentspaceSeed,
    AgentspaceUnavailable,
    carried_manifest_digest,
    head_run_agentspace,
    prune_session_head_trees,
    seed_epoch_from_head,
    session_heads_root,
    stage_session_head,
)
from dlightrag.engine.agent.run.agentspace_check import (
    STDOUT_MAX_BYTES,
    WITHHELD_OUTPUT,
    AgentspaceChecker,
    CheckOutcome,
    CheckTarget,
    OutputProtection,
    _read_carried,
)
from dlightrag.engine.agent.run.check_state import (
    CHECKS_DIRECTORY,
    MAX_OVERLAY_FILES,
    CheckOverlay,
    PendingOverlay,
    lane_directory,
    load_overlay,
)
from tests.support.host_sandbox import HostProcessSandbox, HostSandboxProvider

OWNER = "owner-1"
SESSION = "11111111-1111-4111-8111-111111111111"
LANE = "main"
HEAD = "22222222-2222-4222-8222-222222222222"
NEXT_HEAD = "33333333-3333-4333-8333-333333333333"


class Harness:
    """A workspace root with one Session head holding a script, and a checker over host sandboxes."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.provider = HostSandboxProvider()
        self.checker = AgentspaceChecker(
            workspace_root=root,
            adapter=SandboxExecutionAdapter(DeclaredLayers(), self.provider),
        )
        self.heads_root = session_heads_root(root, OWNER, SESSION)
        self.protection: OutputProtection | None = None
        self.current = True
        self.target = self.commit(HEAD, {"watch/check.sh": "echo hello\n", "notes.txt": "kept\n"})

    def commit(self, run_id: str, files: dict[str, str]) -> CheckTarget:
        """Stage ``files`` as the head the Session commits at ``run_id``, as a Run's settlement does."""
        source = self.root / f"source-{run_id}"
        for relative, text in files.items():
            (source / relative).parent.mkdir(parents=True, exist_ok=True)
            (source / relative).write_text(text)
        staged = stage_session_head(workspace=source, heads_root=self.heads_root, run_id=run_id)
        return CheckTarget(OWNER, SESSION, LANE, run_id, staged.manifest_digest)

    async def current_always(self) -> bool:
        return self.current

    async def run(
        self,
        command: str,
        *,
        target: CheckTarget | None = None,
        timeout: float = 20,
        egress: str = "open",
    ) -> CheckOutcome:
        """One check, as its caller makes it: run, then keep what it changed."""
        target = target or self.target
        outcome = await self.checker.run(
            target,
            command,
            egress="allowlist" if egress == "allowlist" else "open",
            timeout_seconds=timeout,
            still_current=self.current_always,
            protection=self.protection,
        )
        if outcome.failure is None and not outcome.voided:
            assert await self.checker.keep(target, outcome, still_current=self.current_always)
        return outcome

    @property
    def lane(self) -> Path:
        return lane_directory(self.heads_root, LANE)

    def seeded(self, target: CheckTarget, destination: Path) -> None:
        """What a Run that starts from this head is given, with the check state laid over it."""
        destination.mkdir(parents=True, exist_ok=True)
        assert target.head_run_id is not None and target.head_manifest_digest is not None
        seed_epoch_from_head(
            AgentspaceSeed(
                head_run_id=target.head_run_id,
                manifest_digest=target.head_manifest_digest,
                workspace=head_run_agentspace(self.heads_root, target.head_run_id),
                overlay=load_overlay(self.lane, target.head_run_id),
            ),
            destination,
        )


@pytest.fixture
def harness(tmp_path: Path) -> Harness:
    return Harness(tmp_path / "workspaces")


async def test_a_command_runs_in_the_carried_workspace_and_its_output_is_what_it_printed(
    harness: Harness,
) -> None:
    outcome = await harness.run("bash watch/check.sh; cat notes.txt")

    assert replace(outcome, pending=None) == CheckOutcome(stdout="hello\nkept", exit_code=0)


async def test_a_check_runs_in_the_sandbox_a_runs_shell_does_under_the_egress_it_is_given(
    harness: Harness,
) -> None:
    await harness.run("true", egress="allowlist")

    (spec,) = harness.provider.opened
    assert spec.binding.holder == "check"
    assert spec.binding.egress == "allowlist"
    assert spec.binding.run_id.startswith("check-")
    # The command starts in the root of a copy, never in the head itself.
    assert spec.workspace != head_run_agentspace(harness.heads_root, HEAD)
    assert spec.workspace.is_relative_to(harness.lane)


async def test_a_run_sandbox_binding_still_names_a_run_and_no_holder_but_run() -> None:
    from dlightrag.engine.agent.environment.sandbox import SandboxBinding

    binding = SandboxBinding(run_id="r", owner_id="o", fencing_epoch=3, egress="open")

    assert binding.holder == "run"


async def test_the_head_is_never_written_and_the_scratch_copy_is_gone_afterwards(
    harness: Harness,
) -> None:
    head = head_run_agentspace(harness.heads_root, HEAD)
    before = {path: path.read_bytes() for path in head.rglob("*") if path.is_file()}

    await harness.run("echo changed >> notes.txt; echo new > created.txt; rm watch/check.sh")

    after = {path: path.read_bytes() for path in head.rglob("*") if path.is_file()}
    assert after == before
    assert not [entry for entry in harness.lane.iterdir() if entry.name.startswith("work-")]


async def test_what_a_check_writes_is_there_for_the_next_check_and_for_the_next_run(
    harness: Harness, tmp_path: Path
) -> None:
    first = await harness.run("echo 7 > seen.txt; echo created > watch/new.txt")
    assert first.failure is None and first.stdout == ""

    second = await harness.run("cat seen.txt watch/new.txt; cat notes.txt")
    assert second.stdout == "7\ncreated\nkept"

    seeded = tmp_path / "run-workspace"
    harness.seeded(harness.target, seeded)
    assert (seeded / "seen.txt").read_text() == "7\n"
    assert (seeded / "watch" / "new.txt").read_text() == "created\n"
    assert (seeded / "notes.txt").read_text() == "kept\n"


async def test_a_file_a_check_removes_stays_removed_for_the_next_check_and_the_next_run(
    harness: Harness, tmp_path: Path
) -> None:
    await harness.run("rm watch/check.sh")

    assert (await harness.run("ls watch 2>/dev/null; echo end")).stdout == "end"
    seeded = tmp_path / "run-workspace"
    harness.seeded(harness.target, seeded)
    assert not (seeded / "watch" / "check.sh").exists()
    assert (seeded / "notes.txt").exists()


async def test_a_check_that_changes_nothing_leaves_no_state_and_drops_an_older_one(
    harness: Harness,
) -> None:
    await harness.run("echo 1 > seen.txt")
    assert load_overlay(harness.lane, HEAD) is not None

    await harness.run("rm seen.txt")

    assert load_overlay(harness.lane, HEAD) is None


async def test_the_state_a_check_left_is_the_old_heads_and_a_run_that_moved_the_head_ends_it(
    harness: Harness,
) -> None:
    await harness.run("echo 1 > seen.txt")
    assert load_overlay(harness.lane, HEAD) is not None

    moved = harness.commit(NEXT_HEAD, {"notes.txt": "kept\n", "seen.txt": "from the run\n"})

    # Over the head the Run committed, the old state is stale: it is not read, and it is removed.
    assert load_overlay(harness.lane, NEXT_HEAD) is None
    assert not [e for e in harness.lane.iterdir() if e.name.startswith("state-")]
    assert (await harness.run("cat seen.txt", target=moved)).stdout == "from the run"


async def test_state_a_check_kept_survives_the_prune_of_a_sessions_head_trees(
    harness: Harness,
) -> None:
    await harness.run("echo 1 > seen.txt")

    prune_session_head_trees(harness.heads_root, keep_run_ids=frozenset({HEAD}))

    assert (harness.heads_root / CHECKS_DIRECTORY).is_dir()
    assert (await harness.run("cat seen.txt")).stdout == "1"


async def test_a_check_that_printed_nothing_and_exited_nonzero_failed_and_keeps_nothing(
    harness: Harness,
) -> None:
    outcome = await harness.run("echo boom >&2; echo 1 > seen.txt; exit 3")

    assert outcome.failure == "it exited with status 3 and printed nothing"
    assert outcome.stderr == "boom"
    assert outcome.stdout == ""
    assert load_overlay(harness.lane, HEAD) is None


async def test_a_nonzero_exit_with_output_is_output_not_a_failure(harness: Harness) -> None:
    outcome = await harness.run("echo 'source down'; echo 1 > seen.txt; exit 2")

    assert outcome.failure is None
    assert outcome.stdout == "source down"
    assert outcome.exit_code == 2
    assert load_overlay(harness.lane, HEAD) is not None


async def test_a_check_that_does_not_end_in_time_failed_and_keeps_nothing(harness: Harness) -> None:
    outcome = await harness.run("echo partial; echo 1 > seen.txt; sleep 30", timeout=1)

    assert outcome.failure is not None and outcome.failure.startswith("it did not end within")
    assert outcome.stdout == ""
    assert load_overlay(harness.lane, HEAD) is None


async def test_a_check_that_left_a_link_in_the_workspace_failed_and_keeps_nothing(
    harness: Harness,
) -> None:
    outcome = await harness.run("echo 1 > seen.txt; ln -s /etc/passwd leak")

    assert outcome.failure is not None and "leak" in outcome.failure
    assert load_overlay(harness.lane, HEAD) is None


async def test_a_check_the_workspace_moved_under_is_void_and_keeps_nothing(
    harness: Harness,
) -> None:
    harness.current = False

    outcome = await harness.run("echo printed; echo 1 > seen.txt")

    assert outcome == CheckOutcome(voided=True)
    assert load_overlay(harness.lane, HEAD) is None


async def test_a_check_changing_more_files_than_a_state_holds_failed(harness: Harness) -> None:
    outcome = await harness.run(
        f"for i in $(seq 1 {MAX_OVERLAY_FILES + 1}); do echo $i > f$i; done"
    )

    assert outcome.failure is not None and "too much" in outcome.failure
    assert load_overlay(harness.lane, HEAD) is None


async def test_output_is_read_up_to_a_bound_and_says_it_was_cut(harness: Harness) -> None:
    outcome = await harness.run(f"head -c {STDOUT_MAX_BYTES * 2} /dev/zero | tr '\\0' 'x'")

    assert outcome.stdout_truncated is True
    assert len(outcome.stdout.encode()) == STDOUT_MAX_BYTES


async def test_only_the_end_of_the_standard_error_is_kept(harness: Harness) -> None:
    outcome = await harness.run("echo ok; head -c 20000 /dev/zero | tr '\\0' 'e' >&2; echo END >&2")

    assert outcome.stderr.endswith("END") and len(outcome.stderr) <= 8 * 1024


async def test_a_conversation_with_no_committed_head_runs_in_an_empty_workspace_and_keeps_nothing(
    harness: Harness,
) -> None:
    empty = CheckTarget(OWNER, SESSION, LANE)

    files = "find . -type f -not -path './tmp/*' | wc -l"

    outcome = await harness.run(f"{files}; echo 1 > seen.txt", target=empty)

    assert outcome.stdout == "0"
    assert load_overlay(harness.lane, HEAD) is None
    assert (await harness.run(files, target=empty)).stdout == "0"


async def test_a_head_that_does_not_match_its_digest_is_not_run_in(harness: Harness) -> None:
    head = head_run_agentspace(harness.heads_root, HEAD)
    target = CheckTarget(OWNER, SESSION, LANE, HEAD, hashlib.sha256(b"other").hexdigest())
    assert head.is_dir()

    outcome = await harness.run("echo should-not-run", target=target)

    assert outcome.failure == "its workspace failed its integrity check"
    assert harness.provider.opened == []


async def test_a_head_that_was_collected_while_the_check_started_is_a_retry_not_a_failure(
    harness: Harness,
) -> None:
    gone = CheckTarget(OWNER, SESSION, LANE, NEXT_HEAD, "0" * 64)
    harness.current = False

    outcome = await harness.run("echo x", target=gone)

    assert outcome.voided is True and outcome.failure is None


# -- review: what a check cannot do to the lane, to a Run, or to the host ---------------------------


@pytest.mark.parametrize(
    ("before", "command"),
    [
        ("file", "rm state && mkdir state && echo 1 > state/last"),  # a file becomes a directory
        ("dir", "rm -r state && echo 1 > state"),  # a directory becomes a file
        ("deep", "rm -r a && echo 1 > a"),  # a directory with a directory in it becomes a file
    ],
)
async def test_a_check_that_swaps_a_file_and_a_directory_leaves_a_state_that_lays_over_its_head(
    tmp_path: Path, before: str, command: str
) -> None:
    harness = Harness(tmp_path / "workspaces")
    source = tmp_path / "carried"
    source.mkdir()
    if before == "file":
        (source / "state").write_text("0")
    elif before == "dir":
        (source / "state").mkdir()
        (source / "state" / "last").write_text("0")
    else:
        (source / "a" / "b").mkdir(parents=True)
        (source / "a" / "b" / "c").write_text("0")
    staged = stage_session_head(workspace=source, heads_root=harness.heads_root, run_id=NEXT_HEAD)
    target = CheckTarget(OWNER, SESSION, LANE, NEXT_HEAD, staged.manifest_digest)

    first = await harness.run(command, target=target)
    assert first.failure is None, first

    # The next check prepares its workspace, and sees what the first one left.
    second = await harness.run("find . -type f -not -path './tmp/*' | sort", target=target)
    assert second.failure is None, second
    assert second.stdout.split() == (
        ["./state/last"] if before == "file" else ["./a"] if before == "deep" else ["./state"]
    )
    # So does a Run of the lane, seeded from the same head with the same state.
    seeded = tmp_path / "epoch"
    harness.seeded(target, seeded)
    assert sorted(
        path.relative_to(seeded).as_posix() for path in seeded.rglob("*") if path.is_file()
    ) == [item.removeprefix("./") for item in second.stdout.split()]


async def test_a_check_state_that_cannot_be_laid_is_dropped_and_the_run_starts_from_the_head(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await harness.run("echo 1 > seen.txt; echo extra > watch/extra.txt")
    overlay = load_overlay(harness.lane, HEAD)
    assert overlay is not None

    def broken(self: object, workspace: Path) -> None:
        # What a full disk does half way: some of the state is written, then the write fails.
        (workspace / "seen.txt").write_text("partial")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(CheckOverlay, "apply", broken)
    seeded = tmp_path / "epoch"
    harness.seeded(harness.target, seeded)

    # The Run's workspace is the head exactly, with nothing of the half-laid state, and the state is gone.
    assert sorted(
        path.relative_to(seeded).as_posix() for path in seeded.rglob("*") if path.is_file()
    ) == ["notes.txt", "watch/check.sh"]
    assert not list(harness.lane.glob("state-*"))


async def test_a_check_state_whose_generation_vanishes_before_it_is_laid_is_dropped(
    harness: Harness, tmp_path: Path
) -> None:
    await harness.run("echo 1 > seen.txt")
    overlay = load_overlay(harness.lane, HEAD)
    assert overlay is not None
    shutil.rmtree(overlay.directory)  # a check replaced it between the read and the laying

    seeded = tmp_path / "epoch"
    seed_epoch_from_head(
        AgentspaceSeed(
            HEAD,
            harness.target.head_manifest_digest or "",
            head_run_agentspace(harness.heads_root, HEAD),
            overlay,
        ),
        seeded,
    )

    assert not (seeded / "seen.txt").exists() and (seeded / "notes.txt").exists()


async def test_a_run_that_undoes_what_a_check_left_commits_the_head_it_comes_to(
    harness: Harness, tmp_path: Path
) -> None:
    await harness.run("echo 1 > seen.txt")
    overlay = load_overlay(harness.lane, HEAD)
    seeded = tmp_path / "epoch"
    seeded.mkdir()
    tree = seed_epoch_from_head(
        AgentspaceSeed(
            HEAD,
            harness.target.head_manifest_digest or "",
            head_run_agentspace(harness.heads_root, HEAD),
            overlay,
        ),
        seeded,
    )

    # The baseline is the head with the state over it, not the head: the Run that deletes seen.txt
    # is back at the head's own files, and that differs from where it started.
    assert tree.overlay_laid and tree.manifest_digest != harness.target.head_manifest_digest
    (seeded / "seen.txt").unlink()
    assert carried_manifest_digest(seeded) == harness.target.head_manifest_digest
    assert carried_manifest_digest(seeded) != tree.manifest_digest
    # And one that changes nothing is at the baseline.
    (seeded / "seen.txt").write_text("1\n")
    assert carried_manifest_digest(seeded) == tree.manifest_digest


async def test_a_state_is_not_kept_unless_its_caller_keeps_it_and_the_conversation_stands(
    harness: Harness,
) -> None:
    outcome = await harness.checker.run(
        harness.target,
        "echo 1 > seen.txt",
        egress="open",
        timeout_seconds=20,
        still_current=harness.current_always,
    )
    assert outcome.failure is None and outcome.pending is not None
    # Nothing is kept until the caller says its record is made.
    assert load_overlay(harness.lane, HEAD) is None

    harness.current = False
    assert (
        await harness.checker.keep(harness.target, outcome, still_current=harness.current_always)
        is False
    )
    assert load_overlay(harness.lane, HEAD) is None

    harness.current = True
    assert await harness.checker.keep(harness.target, outcome, still_current=harness.current_always)
    assert load_overlay(harness.lane, HEAD) is not None


class _LeakyProvider(HostSandboxProvider):
    """A sandbox service that cannot confirm it killed a sandbox."""

    def open(self, spec: SandboxSpec) -> HostProcessSandbox:
        sandbox = super().open(spec)
        ended = sandbox.aclose

        async def unconfirmed() -> bool:
            await ended()
            return False

        sandbox.aclose = unconfirmed  # type: ignore[method-assign]
        return sandbox


async def test_a_check_whose_sandbox_is_not_confirmed_ended_reads_and_keeps_nothing(
    tmp_path: Path,
) -> None:
    harness = Harness(tmp_path / "workspaces")
    harness.checker = AgentspaceChecker(
        workspace_root=harness.root,
        adapter=SandboxExecutionAdapter(DeclaredLayers(), _LeakyProvider()),
    )

    with pytest.raises(SandboxUnavailable):
        await harness.run("echo printed; echo 1 > seen.txt")

    # It is nobody's failure and nothing of it is kept, so the next slot makes it again.
    assert load_overlay(harness.lane, HEAD) is None


async def test_what_a_check_changed_is_read_without_following_a_link(harness: Harness) -> None:
    # A process that outlives the check could swap a file for a link to another file after the
    # command ended: the read of the copy opens each entry without following, and refuses a link.
    secret = harness.root.parent / "secret.txt"
    secret.write_text("not the workspace's")
    outcome = await harness.run(f"ln -s {secret} seen.txt")

    assert outcome.failure is not None and "seen.txt" in outcome.failure
    assert load_overlay(harness.lane, HEAD) is None
    with pytest.raises(AgentspaceIntegrityError):
        scratch = harness.root.parent / "scratch"
        scratch.mkdir()
        os.symlink(secret, scratch / "link")
        list(_read_carried(scratch))
    swapped = harness.root.parent / "swapped"
    (swapped / "sub").mkdir(parents=True)
    os.symlink(secret.parent, swapped / "sub" / "dir")
    with pytest.raises(AgentspaceIntegrityError):
        list(_read_carried(swapped))


async def test_text_a_process_prints_that_a_column_cannot_hold_is_replaced(
    harness: Harness,
) -> None:
    printed = await harness.run(r"printf 'a\0b' >&2; printf 'x\0y'")
    failed = await harness.run(r"printf 'a\0b' >&2; exit 3")

    assert (printed.stdout, printed.stderr) == ("x\ufffdy", "a\ufffdb")
    assert failed.failure == "it exited with status 3 and printed nothing"
    assert failed.stderr == "a\ufffdb"


async def test_nothing_of_the_host_reaches_what_a_refusal_says(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dlightrag.engine.agent.run import agentspace_check as module

    def broken(*args: object, **kwargs: object) -> object:
        raise OSError(13, "Permission denied", "/srv/agentspaces/ab/1234/_session-heads")

    monkeypatch.setattr(module, "seed_epoch_from_head", broken)

    outcome = await harness.run("true")

    assert outcome.failure == "its workspace could not be read"
    assert "/srv" not in repr(outcome)


async def test_a_volume_with_no_room_for_a_copy_is_nobodys_failure(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dlightrag.engine.agent.run import agentspace_check as module

    def full(*args: object, **kwargs: object) -> None:
        raise AgentspaceUnavailable

    monkeypatch.setattr(module, "require_epoch_headroom", full)

    with pytest.raises(AgentspaceUnavailable):
        await harness.run("true")
    assert harness.provider.opened == []


class _Protection:
    def __init__(self) -> None:
        self.asked: list[tuple[str, str, str]] = []

    def withholds(self, command: str, text: str, root: str) -> bool:
        self.asked.append((command, text, root))
        return "skills/card/" in text or "skills/card/" in command

    def mask(self, text: str) -> str:
        return text.replace("the protected sentence of the card", "[...]")


async def test_a_checks_output_is_held_to_what_a_bash_result_is(
    harness: Harness, tmp_path: Path
) -> None:
    harness.protection = _Protection()

    masked = await harness.run("echo 'see the protected sentence of the card here'")
    named = await harness.run("echo skills/card/references/gate.md")
    errored = await harness.run('d=skills; echo "$d/card/x" >&2; echo ok')
    through_the_command = await harness.run("cat skills/card/references/gate.md || true; echo ok")

    assert masked.stdout == "see [...] here"
    assert named.stdout == WITHHELD_OUTPUT
    assert (errored.stdout, errored.stderr) == ("ok", WITHHELD_OUTPUT)
    # A command that names the file withholds all it prints, as one run in `bash` does.
    assert through_the_command.stdout == WITHHELD_OUTPUT
    # What the protection is asked is the command, the text and the workspace root it ran in.
    command, _text, root = harness.protection.asked[0]
    assert command.startswith("echo") and Path(root).is_dir() is False and "work-" in root


async def test_check_state_beside_the_heads_does_not_stop_the_collection_of_unreferenced_blobs(
    harness: Harness,
) -> None:
    from dlightrag.engine.agent.run.agentspace import _snapshot_blob_path

    gone = hashlib.sha256(b"echo hello\n").hexdigest()
    moved = harness.commit(NEXT_HEAD, {"other.txt": "something else\n"})
    await harness.run("echo 1 > seen.txt", target=moved)
    assert (harness.heads_root / CHECKS_DIRECTORY).is_dir()
    assert _snapshot_blob_path(harness.heads_root, gone).exists()

    # The first head is no longer named by anything: its tree goes, and so does the bytes only it held.
    prune_session_head_trees(harness.heads_root, keep_run_ids=frozenset({NEXT_HEAD}))

    assert not (harness.heads_root / HEAD).exists()
    assert not _snapshot_blob_path(harness.heads_root, gone).exists()
    assert load_overlay(harness.lane, NEXT_HEAD) is not None


async def test_two_checks_that_pick_the_same_generation_number_do_not_collide(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dlightrag.engine.agent.run import check_state

    first = PendingOverlay({"seen.txt": b"one\n"}, ())
    second = PendingOverlay({"seen.txt": b"two\n"}, ())
    harness.lane.mkdir(parents=True, exist_ok=True)
    # Both read the lane before either wrote: the same number, as two processes at once would.
    monkeypatch.setattr(check_state, "_generations", lambda lane_dir: [])

    first.write(harness.lane, HEAD)
    second.write(harness.lane, HEAD)

    monkeypatch.undo()
    assert len(list(harness.lane.glob("state-00000001-*"))) == 2
    # Reading it keeps the newest and lets the other go.
    assert load_overlay(harness.lane, HEAD) is not None
    assert len(list(harness.lane.glob("state-*"))) == 1
