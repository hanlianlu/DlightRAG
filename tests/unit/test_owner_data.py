# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Owner export and erasure: coverage, withholding, refusal and the receipt."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import itertools
import json
import re
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import asyncpg
import httpx
import pytest

from dlightrag.adapters.postgres.owner_data import (
    OwnerEraseRefused,
    OwnerEraseUnauthorized,
    build_parser,
    clickhouse_telemetry_eraser,
    erase_owner,
    export_owner,
    owner_planes,
    resolve_owner,
)
from dlightrag.application.access.principal import owner_id_from_principal

_OWNER = "a" * 64

_PLANES: dict[str, tuple[str, ...]] = {
    "dlightrag_runs": ("run_id", "owner_id", "status"),
    "dlightrag_memory_records": ("memory_id", "owner_id", "body"),
    "dlightrag_agent_accounts": ("account_id", "owner_id", "site", "encrypted_envelope"),
    "dlightrag_connection_heads": ("connection_id", "owner_id", "label", "endpoint_headers"),
    "web_conversations": ("conversation_id", "principal_id", "title"),
    "web_conversation_turns": ("turn_id", "principal_id", "conversation_id"),
    "web_conversation_commands": ("command_id", "principal_id", "conversation_id"),
    "web_conversation_messages": ("message_id", "principal_id", "conversation_id", "body"),
    "web_conversation_queue": ("message_id", "principal_id", "conversation_id", "content"),
    "web_conversation_goal_rounds": ("principal_id", "conversation_id", "content"),
    "dlightrag_notice_reads": ("notice_id", "reader_owner_id", "read_at"),
    "dlightrag_owner_data_requests": ("request_id", "owner_id", "operation"),
    "dlightrag_blobs": ("owner_id", "digest", "byte_size"),
    "dlightrag_blob_chunks": ("owner_id", "digest", "chunk_index", "content"),
}

_ROWS: dict[str, list[dict[str, Any]]] = {
    "dlightrag_runs": [{"run_id": "run-1", "owner_id": _OWNER, "status": "succeeded"}],
    "dlightrag_memory_records": [
        {"memory_id": "m-1", "owner_id": _OWNER, "body": "The owner prefers Chinese."}
    ],
    "dlightrag_agent_accounts": [
        {
            "account_id": "acct-1",
            "owner_id": _OWNER,
            "site": "example.com",
            "encrypted_envelope": b"sealed",
        }
    ],
    "dlightrag_connection_heads": [
        {
            "connection_id": "conn-1",
            "owner_id": _OWNER,
            "label": "Notion",
            "endpoint_headers": {"Authorization": "Bearer x"},
        }
    ],
    "web_conversations": [{"conversation_id": "c-1", "principal_id": _OWNER, "title": "hi"}],
    "web_conversation_commands": [
        {"command_id": "cmd-1", "principal_id": _OWNER, "conversation_id": "c-1"}
    ],
    "web_conversation_messages": [
        {
            "message_id": "msg-1",
            "principal_id": _OWNER,
            "conversation_id": "c-1",
            "body": "The case is sealed.",
        }
    ],
    "dlightrag_blobs": [{"owner_id": _OWNER, "digest": "d" * 64, "byte_size": 3}],
    "dlightrag_blob_chunks": [
        {"owner_id": _OWNER, "digest": "d" * 64, "chunk_index": 0, "content": b"abc"}
    ],
}


class FakeConnection:
    """Answers the queries the two operations make, and records what it was asked.

    Deletes decay: a table that held rows reports them removed once, then reports
    nothing left, which is what makes the erase loop terminate the way the real one does.
    """

    def __init__(
        self,
        *,
        in_flight: int = 0,
        rows: dict[str, int] | None = None,
        fk_once: str | None = None,
        workspaces: tuple[str, ...] = (),
        documents: int = 0,
    ) -> None:
        self.in_flight = in_flight
        self.workspaces = workspaces
        self.documents = documents
        self.remaining = dict(rows or {})
        self.fk_once = fk_once
        self.statements: list[str] = []
        self.receipts: list[tuple[Any, ...]] = []

    @contextlib.asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        yield

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.statements.append(query)
        if "information_schema.columns" in query and "column_name = ANY($1::text[])" in query:
            return [
                {"table_name": table, "column_name": column}
                for table, columns in sorted(_PLANES.items())
                for column in sorted(columns)
                if column in args[0]
            ]
        if "information_schema.columns" in query and "table_name = $1" in query:
            return [{"column_name": column} for column in _PLANES.get(str(args[0]), ())]
        if "FROM dlightrag_blobs" in query:
            return list(_ROWS.get("dlightrag_blobs", ()))
        if "FROM dlightrag_blob_chunks" in query:
            return list(_ROWS.get("dlightrag_blob_chunks", ()))
        if "SELECT run_id FROM dlightrag_runs" in query:
            return [{"run_id": "run-1"}]
        if "FROM dlightrag_workspace_meta" in query:
            return [
                {"workspace": name, "ingested_docs_total": self.documents}
                for name in self.workspaces
            ]
        for table in _PLANES:
            if f'FROM "{table}"' in query:
                selected = re.findall(r'"([a-z_]+)"', query.split(" FROM ")[0])
                return [
                    {column: row[column] for column in selected if column in row}
                    for row in _ROWS.get(table, ())
                ]
        return []

    async def fetchval(self, query: str, *args: Any) -> Any:
        self.statements.append(query)
        if "FROM dlightrag_runs" in query:
            return self.in_flight
        if "information_schema.columns" in query:
            return 1  # the corpus table exists and records its creator
        return None

    async def execute(self, query: str, *args: Any) -> str:
        self.statements.append(query)
        if query.strip().startswith("DELETE FROM"):
            table = query.split('"')[1]
            if self.fk_once == table:
                self.fk_once = None
                raise asyncpg.ForeignKeyViolationError("child rows still reference this owner")
            left = self.remaining.get(table, 0)
            if left <= 0:
                return "DELETE 0"
            self.remaining[table] = left - 1
            return "DELETE 1"
        if query.strip().startswith("INSERT INTO dlightrag_owner_data_requests"):
            self.receipts.append(args)
        return "INSERT 0 1"


async def _no_telemetry(*, owner_id: str) -> int:
    return 0


def _parser_args(*argv: str) -> Any:
    return build_parser().parse_args(list(argv))


async def test_discovery_covers_owner_columns_and_the_principal_tables() -> None:
    """What the schema can name is found; what it cannot is written down, not forgotten."""
    planes = await owner_planes(FakeConnection())
    named = {plane.table: plane.column for plane in planes}
    assert named["dlightrag_agent_accounts"] == "owner_id"
    assert {table for table, column in named.items() if column == "principal_id"} == {
        "web_conversations",
        "web_conversation_turns",
        "web_conversation_commands",
        "web_conversation_messages",
        "web_conversation_queue",
        "web_conversation_goal_rounds",
    }
    assert named["dlightrag_notice_reads"] == "reader_owner_id"
    # The record of an erasure is not itself erased.
    assert "dlightrag_owner_data_requests" not in named


async def test_export_withholds_credentials_and_says_so(tmp_path: Path) -> None:
    conn = FakeConnection()
    outcome = await export_owner(
        conn, owner_id=_OWNER, out_dir=tmp_path, owner_skills_root=tmp_path / "skills"
    )
    manifest = json.loads((outcome.path / "manifest.json").read_text())
    assert manifest["withheld_columns"]["dlightrag_agent_accounts"] == ["encrypted_envelope"]
    assert manifest["withheld_columns"]["dlightrag_connection_heads"] == ["endpoint_headers"]
    assert "sealed" not in (outcome.path / "dlightrag_agent_accounts.jsonl").read_text()
    assert "Bearer x" not in (outcome.path / "dlightrag_connection_heads.jsonl").read_text()
    assert (
        "The owner prefers Chinese."
        in (outcome.path / "dlightrag_memory_records.jsonl").read_text()
    )
    assert manifest["left_in_place"] == list(outcome.left_in_place)
    # The request ledger is neither exported as content nor erased with it.
    assert "dlightrag_owner_data_requests" not in outcome.rows


async def test_export_includes_persisted_command_events(tmp_path: Path) -> None:
    """A command is the owner's transcript data; the export carries it like a turn."""
    outcome = await export_owner(
        FakeConnection(), owner_id=_OWNER, out_dir=tmp_path, owner_skills_root=tmp_path / "skills"
    )

    assert outcome.rows["web_conversation_commands"] == 1
    exported = (outcome.path / "web_conversation_commands.jsonl").read_text()
    assert '"command_id": "cmd-1"' in exported


async def test_export_includes_the_messages_between_the_owners_conversations(
    tmp_path: Path,
) -> None:
    """A message is words the owner's conversations kept for each other: theirs, so exported."""
    outcome = await export_owner(
        FakeConnection(), owner_id=_OWNER, out_dir=tmp_path, owner_skills_root=tmp_path / "skills"
    )

    assert outcome.rows["web_conversation_messages"] == 1
    assert "The case is sealed." in (outcome.path / "web_conversation_messages.jsonl").read_text()


def test_an_export_states_when_the_package_must_go(tmp_path: Path) -> None:
    outcome = asyncio.run(
        export_owner(
            FakeConnection(),
            owner_id=_OWNER,
            out_dir=tmp_path / "packages",
            owner_skills_root=tmp_path / "skills",
        )
    )
    manifest = json.loads((outcome.path / "manifest.json").read_text())
    assert manifest["expires_at"] == outcome.expires_at.isoformat()
    assert outcome.expires_at > datetime.now(UTC) + timedelta(days=6)


async def test_export_reassembles_blob_bytes_by_digest(tmp_path: Path) -> None:
    outcome = await export_owner(
        FakeConnection(), owner_id=_OWNER, out_dir=tmp_path, owner_skills_root=tmp_path / "skills"
    )
    assert (outcome.path / "blobs" / ("d" * 64)).read_bytes() == b"abc"
    assert outcome.blob_count == 1


async def test_erase_refuses_while_the_owner_has_runs_in_flight(tmp_path: Path) -> None:
    conn = FakeConnection(in_flight=2)
    with pytest.raises(OwnerEraseRefused):
        await erase_owner(
            conn,
            owner_id=_OWNER,
            telemetry=_no_telemetry,
            workspace_root=tmp_path,
            owner_skills_root=tmp_path / "skills",
        )
    assert any(
        "INSERT INTO dlightrag_owner_data_requests" in statement for statement in conn.statements
    )
    assert conn.receipts[0][6] == "refused"
    assert conn.receipts[0][7] == json.dumps({"in_flight_runs": 2})


async def test_erase_repeats_until_a_pass_changes_nothing(tmp_path: Path) -> None:
    """A foreign key is an ordering problem: the next pass finds the parent gone."""
    conn = FakeConnection(
        rows={table: 1 for table in _PLANES if table != "dlightrag_owner_data_requests"}
    )
    erased: list[str] = []

    async def telemetry(*, owner_id: str) -> int:
        erased.append(owner_id)
        return 9

    outcome = await erase_owner(
        conn,
        owner_id=_OWNER,
        telemetry=telemetry,
        workspace_root=tmp_path,
        owner_skills_root=tmp_path / "skills",
        line="b2c",
        region="eu",
    )
    deletes = [s for s in conn.statements if s.startswith("DELETE FROM")]
    planes = len(_PLANES) - 1  # the request ledger is not erased
    assert len(deletes) > planes  # the last pass deleted nothing
    assert outcome.telemetry_rows == 9
    assert erased == [_OWNER]
    assert outcome.left_in_place  # the customer's corpus stays
    receipt = conn.receipts[-1]
    assert (receipt[2], receipt[4], receipt[5], receipt[6]) == ("erase", "b2c", "eu", "completed")
    assert json.loads(receipt[8]) == list(outcome.left_in_place)
    counts = json.loads(receipt[7])
    assert counts["telemetry"] == "erased" and counts["telemetry_rows"] == 9
    assert counts["owner_skill_trees"] == 0
    # The one number the DPA states: the deadline the whole promise fits inside.
    assert counts["erase_due_at"] > receipt[9].isoformat()


async def test_a_failed_erase_leaves_a_receipt_that_says_so(tmp_path: Path) -> None:
    """A request that fails is still a request: the ledger must not stay silent."""
    conn = FakeConnection(rows={"dlightrag_runs": 1})

    async def broken_telemetry(*, owner_id: str) -> int:
        raise RuntimeError("clickhouse refused the mutation")

    with pytest.raises(RuntimeError):
        await erase_owner(
            conn,
            owner_id=_OWNER,
            telemetry=broken_telemetry,
            workspace_root=tmp_path,
            owner_skills_root=tmp_path / "skills",
        )
    receipt = conn.receipts[-1]
    assert receipt[6] == "failed"
    counts = json.loads(receipt[7])
    assert counts["dlightrag_runs"] == 1  # what did happen is recorded
    assert "clickhouse refused the mutation" in counts["error"]


async def test_an_erase_names_the_corpus_workspaces_the_requester_created(tmp_path: Path) -> None:
    """A customer's corpus is the customer's decision, so the receipt says which ones."""
    conn = FakeConnection(rows={"dlightrag_runs": 1}, workspaces=("acme-contracts", "shared-kb"))
    outcome = await erase_owner(
        conn,
        owner_id=_OWNER,
        telemetry=_no_telemetry,
        workspace_root=None,
        owner_skills_root=tmp_path / "skills",
    )
    named = [entry for entry in outcome.left_in_place if "created" in entry]
    assert named and "acme-contracts" in named[0] and "shared-kb" in named[0]


class FakeCorpusDeletions:
    """The Corpus Mutation port, narrowed to what an erase says to it."""

    def __init__(self, *, already_gone: tuple[str, ...] = ()) -> None:
        self.already_gone = already_gone
        self.delivered: list[str] = []
        self.submitters: list[str] = []

    async def __call__(self, *, workspace: str, submitted_by: str) -> str | None:
        self.submitters.append(submitted_by)
        if workspace in self.already_gone:
            return None
        self.delivered.append(workspace)
        return f"run-{workspace}"


async def test_the_corpus_workspaces_the_requester_created_are_covered_by_default(
    tmp_path: Path,
) -> None:
    """On B2C the creator is the data subject: erasing them covers what they built."""
    conn = FakeConnection(rows={"dlightrag_runs": 1}, workspaces=("acme-contracts", "shared-kb"))
    deletions = FakeCorpusDeletions()
    outcome = await erase_owner(
        conn,
        owner_id=_OWNER,
        telemetry=_no_telemetry,
        workspace_root=None,
        owner_skills_root=tmp_path / "skills",
        corpora=deletions,
        line="b2c",
    )
    assert deletions.delivered == ["acme-contracts", "shared-kb"]
    assert outcome.corpora_deletion_runs == ("run-acme-contracts", "run-shared-kb")
    counts = json.loads(conn.receipts[-1][7])
    assert counts["corpora_deletion_runs"] == ["run-acme-contracts", "run-shared-kb"]
    assert counts["customer_approval"] is None
    # A Workspace being deleted is not also "left in place": two claims that disagree
    # are worse than none.
    assert not [entry for entry in outcome.left_in_place if "created" in entry]
    # Creation, not membership, is what an erase may act on: the created_by listing is
    # the only corpus listing it makes, and exactly that listing's rows are delivered.
    listings = [s for s in conn.statements if "FROM dlightrag_workspace_meta" in s]
    assert listings and all("created_by = $1" in statement for statement in listings)
    assert deletions.delivered == ["acme-contracts", "shared-kb"]


async def test_keep_corpora_names_them_and_delivers_nothing(tmp_path: Path) -> None:
    """A Workspace judged a shared asset stays, and the receipt says so."""
    conn = FakeConnection(rows={"dlightrag_runs": 1}, workspaces=("acme-contracts",))
    deletions = FakeCorpusDeletions()
    outcome = await erase_owner(
        conn,
        owner_id=_OWNER,
        telemetry=_no_telemetry,
        workspace_root=None,
        owner_skills_root=tmp_path / "skills",
        corpora=deletions,
        keep_corpora=True,
    )
    assert deletions.delivered == [] and outcome.corpora_deletion_runs == ()
    assert any("acme-contracts" in entry for entry in outcome.left_in_place)
    assert json.loads(conn.receipts[-1][7])["corpora_deletion_runs"] == []


async def test_a_workspace_delete_run_is_submitted_by_the_executor_not_the_subject(
    tmp_path: Path,
) -> None:
    """The Run is the deployment's act: submitting it as the person would leave the
    person's id in a table the erase does not clean, and name them in a Run that
    outlives the request."""
    conn = FakeConnection(rows={"dlightrag_runs": 1}, workspaces=("acme-contracts",))
    deletions = FakeCorpusDeletions()
    await erase_owner(
        conn,
        owner_id=_OWNER,
        telemetry=_no_telemetry,
        workspace_root=None,
        owner_skills_root=tmp_path / "skills",
        corpora=deletions,
        executor="dsr-bot",
    )
    assert deletions.submitters == ["dsr-bot"]


async def test_a_b2b_erase_without_a_customer_approval_is_refused_before_anything(
    tmp_path: Path,
) -> None:
    """The customer is the controller of the corpus, so their yes comes first."""
    conn = FakeConnection(rows={"dlightrag_runs": 1}, workspaces=("acme-contracts",))
    deletions = FakeCorpusDeletions()
    with pytest.raises(OwnerEraseUnauthorized):
        await erase_owner(
            conn,
            owner_id=_OWNER,
            telemetry=_no_telemetry,
            workspace_root=None,
            owner_skills_root=tmp_path / "skills",
            corpora=deletions,
            line="b2b",
        )
    assert conn.statements == [] and deletions.delivered == []


async def test_a_b2b_erase_records_the_customer_approval_it_ran_on(tmp_path: Path) -> None:
    """An audit has to be able to answer "who approved this"."""
    conn = FakeConnection(rows={"dlightrag_runs": 1}, workspaces=("acme-contracts",))
    deletions = FakeCorpusDeletions()
    await erase_owner(
        conn,
        owner_id=_OWNER,
        telemetry=_no_telemetry,
        workspace_root=None,
        owner_skills_root=tmp_path / "skills",
        corpora=deletions,
        line="b2b",
        customer_approval="  ACME-4711  ",
    )
    counts = json.loads(conn.receipts[-1][7])
    assert conn.receipts[-1][4] == "b2b" and counts["customer_approval"] == "ACME-4711"
    assert deletions.delivered == ["acme-contracts"]


async def test_a_workspace_a_concurrent_deletion_already_took_is_not_a_delivery(
    tmp_path: Path,
) -> None:
    """The Workspace row is gone, so the deletion happened; there is no Run to name,
    and a second one that keeps the erase from finishing the rest would be a bug."""
    conn = FakeConnection(rows={"dlightrag_runs": 1}, workspaces=("acme-contracts", "shared-kb"))
    deletions = FakeCorpusDeletions(already_gone=("acme-contracts",))
    outcome = await erase_owner(
        conn,
        owner_id=_OWNER,
        telemetry=_no_telemetry,
        workspace_root=None,
        owner_skills_root=tmp_path / "skills",
        corpora=deletions,
    )
    assert outcome.corpora_already_gone == ("acme-contracts",)
    assert outcome.corpora_deletion_runs == ("run-shared-kb",)
    counts = json.loads(conn.receipts[-1][7])
    assert counts["corpora_already_gone"] == ["acme-contracts"]


async def test_a_reader_names_the_corpus_it_cannot_reach(tmp_path: Path) -> None:
    """No Corpus Mutation port means no delivery, and the receipt still says which
    Workspaces the requester created rather than staying silent about them."""
    conn = FakeConnection(rows={"dlightrag_runs": 1}, workspaces=("acme-contracts",))
    outcome = await erase_owner(
        conn,
        owner_id=_OWNER,
        telemetry=_no_telemetry,
        workspace_root=None,
        owner_skills_root=tmp_path / "skills",
        corpora=None,
    )
    assert outcome.corpora_deletion_runs == ()
    assert any("acme-contracts" in entry for entry in outcome.left_in_place)


def test_erase_requires_a_line_and_a_b2b_line_requires_the_customer_reference() -> None:
    from dlightrag.adapters.postgres.owner_data import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(["--owner", _OWNER, "erase"])
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--owner", _OWNER, "erase", "--line", "smoke"])
    args = build_parser().parse_args(
        ["--owner", _OWNER, "erase", "--line", "b2b", "--customer-approval", "ACME-1"]
    )
    assert args.line == "b2b" and args.customer_approval == "ACME-1"
    assert args.keep_corpora is False and args.dry_run is False


def test_a_b2b_dry_run_still_needs_the_customer_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dry run rehearses the command that will run, so it answers to the same rule
    — and a refusal must not reach the database."""
    import sys
    from types import SimpleNamespace

    from dlightrag.adapters.postgres import owner_data

    monkeypatch.setattr(
        owner_data,
        "get_config",
        lambda: SimpleNamespace(observability=SimpleNamespace(log_level="info")),
    )
    monkeypatch.setattr(owner_data, "set_config", lambda config: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["dlightrag-owner-data", "--owner", _OWNER, "erase", "--line", "b2b", "--dry-run"],
    )
    with pytest.raises(SystemExit) as refusal:
        owner_data.main()
    assert refusal.value.code not in (0, None)
    assert "--customer-approval" in str(refusal.value.code)


async def test_a_skipped_telemetry_erase_says_skipped_not_zero(tmp_path: Path) -> None:
    """`0 rows` and `never looked` are different facts, and the ledger keeps them apart."""
    conn = FakeConnection(rows={"dlightrag_runs": 1})
    await erase_owner(
        conn,
        owner_id=_OWNER,
        telemetry=None,
        workspace_root=tmp_path,
        owner_skills_root=tmp_path / "skills",
    )
    counts = json.loads(conn.receipts[-1][7])
    assert counts["telemetry"] == "skipped" and counts["telemetry_rows"] == 0


async def test_export_carries_the_owners_own_skills(tmp_path: Path) -> None:
    from dlightrag.engine.agent.skills import owner_skill_root

    skills = tmp_path / "skills"
    skill = owner_skill_root(skills, _OWNER) / "mine" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: mine\ndescription: mine\n---\n\nBody.\n")

    outcome = await export_owner(
        FakeConnection(), owner_id=_OWNER, out_dir=tmp_path / "out", owner_skills_root=skills
    )
    assert (outcome.path / "skills" / "mine" / "SKILL.md").is_file()
    manifest = json.loads((outcome.path / "manifest.json").read_text())
    assert manifest["skill_files"] == 1 and "key ring" in manifest["note"]


async def test_the_export_command_gives_the_exporter_the_owner_skills_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`dlightrag-owner-data export` carries the Skill files its ADR promises.

    The function took the root and its own test passed it, while the command did not, so a
    package the command wrote had no Skills in it. This runs the command's own path with the
    deployment's configured root, and the one connection the pool would lend.
    """
    from types import SimpleNamespace

    from dlightrag.adapters.postgres import owner_data
    from dlightrag.engine.agent.skills import owner_skill_root

    skills = tmp_path / "skills"
    skill = owner_skill_root(skills, _OWNER) / "mine" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: mine\ndescription: mine\n---\n\nBody.\n")
    other = owner_skill_root(skills, "b" * 64) / "theirs" / "SKILL.md"
    other.parent.mkdir(parents=True)
    other.write_text("---\nname: theirs\ndescription: theirs\n---\n\nBody.\n")
    conn = FakeConnection()

    async def lend_the_connection(config: Any, operation: Any) -> Any:
        return await operation(conn)

    monkeypatch.setattr(owner_data, "_on_domain_pool", lend_the_connection)
    config = SimpleNamespace(
        answer=SimpleNamespace(agent=SimpleNamespace(owner_skills_root=skills))
    )
    args = _parser_args("--owner", _OWNER, "export", "--out", str(tmp_path / "out"))
    await owner_data._run_export(args, config)  # type: ignore[arg-type]

    (package,) = (tmp_path / "out").iterdir()
    assert (package / "skills" / "mine" / "SKILL.md").is_file()
    # Only the requester's own shard goes in the package.
    assert not (package / "skills" / "theirs").exists()
    manifest = json.loads((package / "manifest.json").read_text())
    assert manifest["skill_files"] == 1
    assert "skill files: 1" in capsys.readouterr().out
    counts = json.loads(conn.receipts[-1][7])
    assert counts["skill_files"] == 1


def _unconfigured(tmp_path: Path, *, workspace_root: Path | None = None) -> Any:
    """A deployment that sets no `owner_skills_root`, whose home is a scratch directory."""
    from types import SimpleNamespace

    return SimpleNamespace(
        answer=SimpleNamespace(
            agent=SimpleNamespace(
                owner_skills_root=None,
                execution_environment="sandbox",
                workspace_root=str(workspace_root) if workspace_root else None,
            )
        ),
        is_reader=True,
    )


def _publish_default_skill(home: Path, owner: str) -> Path:
    """One Skill under the directory the runtime resolves an unset `owner_skills_root` to."""
    from dlightrag.engine.agent.skills import owner_skill_root

    skill = owner_skill_root(home / ".dlightrag" / "owner_skills", owner) / "mine" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: mine\ndescription: mine\n---\n\nBody.\n")
    return skill


async def test_an_export_without_a_configured_owner_skills_root_carries_the_default_roots_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unset means the directory the runtime publishes into, not "no Skills": the command and
    the runtime resolve the root in one place, so a default deployment's package is not short."""
    from dlightrag.adapters.postgres import owner_data

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    _publish_default_skill(tmp_path / "home", _OWNER)
    conn = FakeConnection()

    async def lend_the_connection(config: Any, operation: Any) -> Any:
        return await operation(conn)

    monkeypatch.setattr(owner_data, "_on_domain_pool", lend_the_connection)
    args = _parser_args("--owner", _OWNER, "export", "--out", str(tmp_path / "out"))
    await owner_data._run_export(args, _unconfigured(tmp_path))

    (package,) = (tmp_path / "out").iterdir()
    assert (package / "skills" / "mine" / "SKILL.md").is_file()
    assert json.loads((package / "manifest.json").read_text())["skill_files"] == 1


async def test_an_erase_without_a_configured_owner_skills_root_removes_the_default_roots_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dlightrag.adapters.postgres import owner_data
    from dlightrag.engine.agent.skills import owner_skill_root

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    mine = _publish_default_skill(tmp_path / "home", _OWNER)
    theirs = _publish_default_skill(tmp_path / "home", "b" * 64)
    conn = FakeConnection()

    class _Pool:
        def bind(self, config: Any) -> None:
            return None

        async def run_once(self, operation: Any) -> Any:
            return await operation(conn)

        async def close(self) -> None:
            return None

    monkeypatch.setattr(owner_data, "pg_pool", _Pool())
    args = _parser_args("--owner", _OWNER, "erase", "--line", "b2c", "--no-telemetry")
    await owner_data._run_erase(args, _unconfigured(tmp_path, workspace_root=tmp_path / "ws"))

    assert not owner_skill_root(tmp_path / "home" / ".dlightrag" / "owner_skills", _OWNER).exists()
    assert not mine.exists() and theirs.is_file()
    assert json.loads(conn.receipts[-1][7])["owner_skill_trees"] == 1


async def test_an_erase_of_an_owner_with_no_skills_directory_receipts_zero(
    tmp_path: Path,
) -> None:
    """A directory that was never there is 0 trees, said as a count: there is no "not configured"
    left to be confused with it, because the root always resolves."""
    conn = FakeConnection()
    await erase_owner(
        conn,
        owner_id=_OWNER,
        telemetry=None,
        workspace_root=None,
        owner_skills_root=tmp_path / "never-created",
    )
    assert json.loads(conn.receipts[-1][7])["owner_skill_trees"] == 0


async def test_erase_tolerates_a_foreign_key_and_finishes(tmp_path: Path) -> None:
    conn = FakeConnection(rows={"dlightrag_runs": 1}, fk_once="dlightrag_runs")
    outcome = await erase_owner(
        conn,
        owner_id=_OWNER,
        telemetry=_no_telemetry,
        workspace_root=tmp_path,
        owner_skills_root=tmp_path / "skills",
    )
    assert outcome.deleted["dlightrag_runs"] == 1


async def test_erase_removes_the_workspace_trees_and_the_owner_skills(tmp_path: Path) -> None:
    from dlightrag.engine.agent.run.agentspace import run_root
    from dlightrag.engine.agent.skills import owner_skill_root

    root = tmp_path / "workspaces"
    tree = run_root(root, _OWNER, "run-1")
    tree.mkdir(parents=True)
    (tree / "notes").mkdir()
    skills = tmp_path / "skills"
    owner_skill_root(skills, _OWNER).mkdir(parents=True)

    outcome = await erase_owner(
        FakeConnection(),
        owner_id=_OWNER,
        telemetry=_no_telemetry,
        workspace_root=root,
        owner_skills_root=skills,
    )
    assert outcome.workspace_roots == 1
    assert not tree.exists()
    # The shard the tree lived in goes too, or an erase leaves a directory per owner.
    assert not tree.parent.exists()
    assert not owner_skill_root(skills, _OWNER).exists()


def _neighbour_in_the_shard_of(owner: str) -> str:
    """Another owner whose workspace shard is the same hash prefix, under a different owner tag."""
    from dlightrag.engine.agent.run.agentspace import owner_shard, owner_tag

    return next(
        candidate
        for candidate in (
            hashlib.sha256(f"neighbour-{index}".encode()).hexdigest() for index in itertools.count()
        )
        if owner_shard(candidate) == owner_shard(owner) and owner_tag(candidate) != owner_tag(owner)
    )


def _head_tree(root: Path, owner: str, session_id: str) -> Path:
    from dlightrag.engine.agent.run.agentspace import session_heads_root

    files = session_heads_root(root, owner, session_id) / "run-1" / "workspace"
    files.mkdir(parents=True)
    (files / "model.py").write_text("the owner's file", encoding="utf-8")
    return session_heads_root(root, owner, session_id)


async def test_erase_removes_the_owners_session_head_trees_and_no_one_elses(
    tmp_path: Path,
) -> None:
    """The files a Session carries between Runs are the owner's: an erase takes every Session's
    trees under the owner's own directory, and a neighbour's trees, in the same shard or not, stay."""
    from dlightrag.engine.agent.run.agentspace import owner_shard, owner_tag

    root = tmp_path / "workspaces"
    mine = [_head_tree(root, _OWNER, "session-1"), _head_tree(root, _OWNER, "session-2")]
    neighbour = _neighbour_in_the_shard_of(_OWNER)
    assert owner_shard(neighbour) == owner_shard(_OWNER)
    theirs = _head_tree(root, neighbour, "session-1")
    assert owner_tag(neighbour) != owner_tag(_OWNER)
    conn = FakeConnection()

    outcome = await erase_owner(
        conn,
        owner_id=_OWNER,
        telemetry=_no_telemetry,
        workspace_root=root,
        owner_skills_root=tmp_path / "skills",
    )

    assert outcome.session_head_trees == 2
    assert all(not tree.exists() for tree in mine)
    assert (theirs / "run-1" / "workspace" / "model.py").is_file()
    counts = json.loads(conn.receipts[-1][7])
    assert counts["session_head_trees"] == 2
    # The owner's own directory is gone too, so an erase leaves nothing named for the owner.
    assert not (root / owner_shard(_OWNER) / owner_tag(_OWNER)).exists()
    assert not any("could not be removed" in entry for entry in outcome.left_in_place)
    # Nor does the neighbour's presence in the shard read as the erased owner's leftovers.
    assert counts["workspace_roots_left"] == 0
    assert not any("Agent Workspace" in entry for entry in outcome.left_in_place)


async def test_trees_of_other_owners_in_the_same_shard_are_not_the_erased_owners_leftovers(
    tmp_path: Path,
) -> None:
    """A shard is a hash prefix owners share: a neighbour's Run tree, a neighbour's own directory
    and a tree no row attributes to anyone sit beside the owner's, stay where they are, and are
    not counted (the review saw the receipt report them as orphans on nearly every erase)."""
    from dlightrag.engine.agent.run.agentspace import owner_shard, run_root

    root = tmp_path / "workspaces"
    neighbour = _neighbour_in_the_shard_of(_OWNER)
    mine = run_root(root, _OWNER, "run-1")
    mine.mkdir(parents=True)
    theirs = run_root(root, neighbour, "neighbour-run")
    theirs.mkdir()
    unattributed = root / owner_shard(_OWNER) / "no-row-names-this"
    unattributed.mkdir()
    their_heads = _head_tree(root, neighbour, "session-1")
    conn = FakeConnection(rows={"dlightrag_runs": 1})

    outcome = await erase_owner(
        conn,
        owner_id=_OWNER,
        telemetry=_no_telemetry,
        workspace_root=root,
        owner_skills_root=tmp_path / "skills",
    )

    assert outcome.workspace_roots == 1 and not mine.exists()
    assert theirs.is_dir() and unattributed.is_dir() and their_heads.is_dir()
    assert json.loads(conn.receipts[-1][7])["workspace_roots_left"] == 0
    assert not any("Agent Workspace" in entry for entry in outcome.left_in_place)
    # Nothing of the owner is left, and the shard stays because it is not empty.
    assert (root / owner_shard(_OWNER)).is_dir()


async def test_a_run_tree_of_the_owner_that_could_not_be_removed_is_left_in_place_and_said_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from dlightrag.adapters.postgres import owner_data
    from dlightrag.engine.agent.run.agentspace import run_root

    root = tmp_path / "workspaces"
    mine = run_root(root, _OWNER, "run-1")
    mine.mkdir(parents=True)

    def refuse(path: Path, *args: Any, **kwargs: Any) -> None:
        raise PermissionError("simulated undeletable tree")

    monkeypatch.setattr(owner_data, "shutil", SimpleNamespace(rmtree=refuse))
    conn = FakeConnection(rows={"dlightrag_runs": 1})
    outcome = await erase_owner(
        conn,
        owner_id=_OWNER,
        telemetry=_no_telemetry,
        workspace_root=root,
        owner_skills_root=tmp_path / "skills",
    )

    assert outcome.workspace_roots == 0 and mine.is_dir()
    assert any("Agent Workspace tree" in entry for entry in outcome.left_in_place)
    assert json.loads(conn.receipts[-1][7])["workspace_roots_left"] == 1


async def test_an_erase_repeated_after_the_rows_are_gone_still_finishes_the_head_trees(
    tmp_path: Path,
) -> None:
    """No Run row and no Session row is needed to find the trees: the path is the owner's."""
    root = tmp_path / "workspaces"
    tree = _head_tree(root, _OWNER, "session-9")

    outcome = await erase_owner(
        FakeConnection(),  # nothing left to delete: the first erase took every row
        owner_id=_OWNER,
        telemetry=_no_telemetry,
        workspace_root=root,
        owner_skills_root=tmp_path / "skills",
    )

    assert outcome.session_head_trees == 1 and not tree.exists()


async def test_head_trees_that_could_not_be_removed_are_left_in_place_and_said_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dlightrag.adapters.postgres import owner_data

    root = tmp_path / "workspaces"
    tree = _head_tree(root, _OWNER, "session-1")

    def fail(root: Path, owner_id: str) -> int:
        raise PermissionError("simulated undeletable tree")

    monkeypatch.setattr(owner_data, "reclaim_owner_session_heads", fail)
    conn = FakeConnection()
    outcome = await erase_owner(
        conn,
        owner_id=_OWNER,
        telemetry=_no_telemetry,
        workspace_root=root,
        owner_skills_root=tmp_path / "skills",
    )

    assert outcome.session_head_trees == 0 and tree.is_dir()
    assert any("Session head trees" in entry for entry in outcome.left_in_place)
    assert json.loads(conn.receipts[-1][7])["session_head_trees"] == 0


def test_resolve_owner_derives_the_id_the_runtime_projects() -> None:
    args = _parser_args(
        "--principal",
        "alice@acme.test",
        "--issuer",
        "https://idp.test",
        "export",
        "--out",
        "/tmp/x",
    )
    assert resolve_owner(args) == owner_id_from_principal(
        auth_mode="jwt", user_id="alice@acme.test", issuer="https://idp.test"
    )
    with pytest.raises(SystemExit):
        resolve_owner(_parser_args("--principal", "alice@acme.test", "export", "--out", "/tmp/x"))
    with pytest.raises(SystemExit):
        resolve_owner(_parser_args("export", "--out", "/tmp/x"))


_NOT_AN_OWNER_ID = (
    "..",
    ".",
    "",
    "../" + "a" * 61,
    "a" * 32 + "/" + "a" * 31,
    "a" * 63 + "\0",
    "a" * 65,
    "a" * 63,
    "A" * 64,
    "z" * 64,
    "a" * 63 + "\n",
    " " + "a" * 63,
)


@pytest.mark.parametrize("owner", _NOT_AN_OWNER_ID)
def test_the_command_refuses_an_owner_that_is_not_an_owner_id(owner: str) -> None:
    """`--owner` names directories on disk; only the projected form (64 lowercase hex digits) is
    one, so `..` and the like never reach a path."""
    with pytest.raises(SystemExit) as refusal:
        resolve_owner(_parser_args("--owner", owner, "export", "--out", "/tmp/x"))
    assert "64 lowercase hex" in str(refusal.value.code)


def test_the_command_accepts_the_deployments_owner_and_a_derived_one() -> None:
    from dlightrag.application.access.principal import DEPLOYMENT_OWNER_ID

    for owner in (DEPLOYMENT_OWNER_ID, _OWNER, "0123456789abcdef" * 4):
        assert resolve_owner(_parser_args("--owner", owner, "export", "--out", "/tmp/x")) == owner


@pytest.mark.parametrize("owner", ["..", ".", "", "a/b", "a\\b", "a\0b", "a\nb", "x" * 256])
def test_a_skills_directory_is_named_by_one_path_component(tmp_path: Path, owner: str) -> None:
    from dlightrag.engine.agent.skills import owner_skill_root

    with pytest.raises(ValueError, match="one path component"):
        owner_skill_root(tmp_path, owner)


def test_a_skills_directory_lies_directly_under_its_shard(tmp_path: Path) -> None:
    from dlightrag.engine.agent.skills import owner_skill_root

    path = owner_skill_root(tmp_path, _OWNER)
    assert path.relative_to(tmp_path.resolve()).parts[1] == _OWNER
    assert len(path.relative_to(tmp_path.resolve()).parts) == 2
    assert owner_skill_root(tmp_path, "x" * 255).name == "x" * 255  # the longest name an entry has


async def test_export_and_erase_of_dot_dot_touch_no_one_elses_skills(tmp_path: Path) -> None:
    """Reproduces the review: `..` resolved to the whole root, so an export copied every owner's
    Skills and an erase removed them. Both refuse before they begin."""
    from dlightrag.engine.agent.skills import owner_skill_root

    skills = tmp_path / "skills"
    others = [
        owner_skill_root(skills, owner) / "mine" / "SKILL.md" for owner in ("a" * 64, "b" * 64)
    ]
    for skill in others:
        skill.parent.mkdir(parents=True)
        skill.write_text("someone's Skill")
    conn = FakeConnection(rows={"dlightrag_runs": 1})

    with pytest.raises(ValueError, match="one path component"):
        await export_owner(conn, owner_id="..", out_dir=tmp_path / "out", owner_skills_root=skills)
    assert not (tmp_path / "out").exists()
    with pytest.raises(ValueError, match="one path component"):
        await erase_owner(
            conn,
            owner_id="..",
            telemetry=_no_telemetry,
            workspace_root=tmp_path / "ws",
            owner_skills_root=skills,
        )

    assert all(skill.is_file() for skill in others)
    # Nothing was deleted or receipted: the refusal came before the erase began.
    assert not any(statement.startswith("DELETE") for statement in conn.statements)
    assert conn.receipts == []


async def test_the_clickhouse_eraser_counts_then_deletes_with_a_bound_parameter() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if "SELECT count()" in request.url.params["query"]:
            return httpx.Response(200, text="3\n")
        return httpx.Response(200, text="")

    transport = httpx.MockTransport(handler)
    eraser = clickhouse_telemetry_eraser(url="http://clickhouse:8123/", user="u", password="p")
    with httpx.Client(transport=transport):
        pass
    import httpx as _httpx

    original = _httpx.AsyncClient

    class _Patched(original):  # type: ignore[misc, valid-type]
        def __init__(self, **kwargs: Any) -> None:
            kwargs["transport"] = transport
            super().__init__(**kwargs)

    _httpx.AsyncClient = _Patched  # type: ignore[misc]
    try:
        removed = await eraser(owner_id=_OWNER)
    finally:
        _httpx.AsyncClient = original
    assert removed == 6  # two tables, three rows each
    assert all(request.url.params["param_owner"] == _OWNER for request in seen)
    assert not any(_OWNER in request.url.params["query"] for request in seen)
