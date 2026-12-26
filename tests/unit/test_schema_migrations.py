# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for DlightRAG-owned PostgreSQL schema migrations."""

import re
from collections.abc import Sequence
from typing import Any

import pytest

from dlightrag.adapters.postgres.core._migrations import (
    ForeignKeyRequirement,
    IndexRequirement,
    Migration,
    TableRequirement,
)
from dlightrag.adapters.postgres.core._migrations import (
    apply_migrations as _apply_migrations,
)
from dlightrag.adapters.postgres.core._migrations import (
    verify_migrations as _verify_migrations,
)


class _SchemaError(RuntimeError):
    """Owner-selected schema error exercising the shared primitive."""


async def apply_migrations(conn: Any, **kwargs: Any) -> None:
    await _apply_migrations(conn, schema_error=_SchemaError, **kwargs)


async def verify_migrations(conn: Any, **kwargs: Any) -> None:
    await _verify_migrations(conn, schema_error=_SchemaError, **kwargs)


class _Tx:
    def __init__(self, conn: _Conn) -> None:
        self._conn = conn

    async def __aenter__(self) -> None:
        self._conn.transaction_events.append("begin")
        return None

    async def __aexit__(self, exc_type: object, *args: object) -> None:
        self._conn.transaction_events.append("rollback" if exc_type else "commit")
        return None


class _Record:
    def __init__(self, version: str) -> None:
        self._version = version

    def __getitem__(self, key: str) -> str:
        if key != "version":
            raise KeyError(key)
        return self._version


class _Conn:
    def __init__(
        self,
        *,
        row_shape: str = "dict",
        ledger_exists: bool = True,
        catalog: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.applied: set[tuple[str, str]] = set()
        self.executed: list[tuple[str, tuple[Any, ...]]] = []
        self.fetches: list[tuple[str, tuple[Any, ...]]] = []
        self.transaction_events: list[str] = []
        self.failures: dict[str, int] = {}
        self.row_shape = row_shape
        self.ledger_exists = ledger_exists
        self.catalog = dict(catalog or {})
        self._oids = {name: 900 + index for index, name in enumerate(self.catalog)}
        self._by_oid = {oid: name for name, oid in self._oids.items()}

    def transaction(self) -> _Tx:
        return _Tx(self)

    async def fetchval(self, query: str, *args: Any) -> Any:
        self.fetches.append((query, args))
        if "dlightrag_schema_migrations" in query:
            return self.ledger_exists
        if "pg_catalog.pg_class" in query:
            return self._oids.get(str(args[0]))
        raise AssertionError(f"unexpected fetchval: {query}")

    async def fetch(self, query: str, *args: Any) -> Sequence[dict[str, Any] | _Record]:
        self.fetches.append((query, args))
        if "pg_catalog" in query:
            return self._catalog_rows(query, self.catalog[self._by_oid[int(args[0])]])
        scope = str(args[0])
        versions = sorted(
            version for applied_scope, version in self.applied if applied_scope == scope
        )
        if self.row_shape == "record":
            return [_Record(version) for version in versions]
        return [{"version": version} for version in versions]

    @staticmethod
    def _catalog_rows(query: str, table: dict[str, Any]) -> list[dict[str, Any]]:
        if "attnotnull" in query:
            # The columns the table holds beyond what it declares that no insert can leave empty.
            return [{"name": name} for name in table.get("undeclared_required_columns", ())]
        if "attisdropped" in query:
            return [{"name": name} for name in table.get("columns", ())]
        if "pg_index" in query:
            unique = list(table.get("unique_indexes", ()))
            if "indisunique" in query:
                return [{"name": name} for name in unique]
            return [{"name": name} for name in (*table.get("indexes", ()), *unique)]
        if "contype = 'c'" in query:
            return [{"name": name} for name in table.get("checks", ())]
        if "contype IN ('p', 'u')" in query:
            return [
                {"contype": contype, "columns": list(columns)}
                for contype, columns in table.get("keys", ())
            ]
        if "contype = 'f'" in query:
            return [
                {"columns": list(columns), "referenced": referenced}
                for columns, referenced in table.get("fks", ())
            ]
        if "pg_trigger" in query:
            return [{"name": name} for name in table.get("triggers", ())]
        raise AssertionError(f"unexpected catalog fetch: {query}")

    async def execute(self, query: str, *args: Any) -> str:
        self.executed.append((query, args))
        remaining_failures = self.failures.get(query, 0)
        if remaining_failures > 0:
            self.failures[query] = remaining_failures - 1
            raise RuntimeError(f"boom: {query}")
        if query.startswith("INSERT INTO dlightrag_schema_migrations"):
            self.applied.add((str(args[0]), str(args[1])))
            return "INSERT 0 1"
        if query.startswith("SELECT pg_advisory_lock"):
            return "SELECT 1"
        if query.startswith("SELECT pg_advisory_unlock"):
            return "SELECT 1"
        return "OK"


def _example_migrations() -> tuple[Migration, ...]:
    return (
        Migration("create_table", "first", ("CREATE TABLE example (id TEXT)",)),
        Migration("add_name", "second", ("ALTER TABLE example ADD COLUMN name TEXT",)),
    )


def _three_migrations() -> tuple[Migration, ...]:
    return (
        Migration("create_table", "first", ("CREATE TABLE example (id TEXT)",)),
        Migration("add_name", "second", ("ALTER TABLE example ADD COLUMN name TEXT",)),
        Migration("create_index", "third", ("CREATE INDEX example_name_idx ON example (name)",)),
    )


async def test_apply_migrations_skips_versions_already_recorded_for_scope() -> None:
    conn = _Conn()
    migrations = _example_migrations()

    await apply_migrations(conn, scope="example", migrations=migrations, tables=())
    await apply_migrations(conn, scope="example", migrations=migrations, tables=())

    executed_sql = [query for query, _ in conn.executed]
    assert executed_sql.count("CREATE TABLE example (id TEXT)") == 1
    assert executed_sql.count("ALTER TABLE example ADD COLUMN name TEXT") == 1
    assert conn.applied == {("example", "create_table"), ("example", "add_name")}


def _every_scope_migrations() -> dict[str, tuple[Migration, ...]]:
    from dlightrag.adapters.postgres import (
        connections,
        model_bindings,
        model_catalogue,
        model_connections,
        notices,
    )
    from dlightrag.adapters.postgres.corpus import pg_metadata_index, promotion_jobs, workspaces
    from dlightrag.adapters.postgres.runtime import run_store
    from dlightrag.adapters.postgres.web import web_conversations

    return {
        "runs": run_store.RUN_MIGRATIONS,
        "web_conversations": web_conversations.WEB_CONVERSATION_MIGRATIONS,
        "connections": connections._MIGRATIONS,
        "doc_metadata": pg_metadata_index._SCHEMA_MIGRATIONS,
        "promotion_jobs": promotion_jobs._SCHEMA_MIGRATIONS,
        "workspace_registry": workspaces._SCHEMA_MIGRATIONS,
        "model_bindings": model_bindings.MODEL_BINDINGS_MIGRATIONS,
        "model_catalogue": model_catalogue.MODEL_CATALOGUE_MIGRATIONS,
        "model_connections": model_connections.MODEL_CONNECTIONS_MIGRATIONS,
        "notices": notices.NOTICES_MIGRATIONS,
    }


def test_every_scope_declares_baseline_first_and_runs_incremental_upgrade() -> None:
    """Every scope starts at ``baseline``; ``runs`` carries its idempotent incremental upgrade."""
    expected: dict[str, tuple[str, ...]] = {
        scope: ("baseline",) for scope in _every_scope_migrations()
    }
    expected["runs"] = ("baseline", "20261227_control_plane_scaling_and_human_wait")
    assert {
        scope: tuple(migration.version for migration in migrations)
        for scope, migrations in _every_scope_migrations().items()
    } == expected


async def test_apply_migrations_does_not_record_failed_versions() -> None:
    conn = _Conn()
    migrations = (
        Migration("create_table", "first", ("CREATE TABLE example (id TEXT)",)),
        Migration("add_name", "second", ("ALTER TABLE example ADD COLUMN name TEXT",)),
    )
    conn.failures["ALTER TABLE example ADD COLUMN name TEXT"] = 1

    with pytest.raises(RuntimeError, match="ALTER TABLE example ADD COLUMN name TEXT"):
        await apply_migrations(conn, scope="example", migrations=migrations, tables=())

    assert conn.applied == {("example", "create_table")}
    assert ("example", "add_name") not in conn.applied
    assert conn.transaction_events == ["begin", "commit", "begin", "rollback"]
    assert not any(
        query.startswith("INSERT INTO dlightrag_schema_migrations")
        and args[:2] == ("example", "add_name")
        for query, args in conn.executed
    )


async def test_apply_migrations_isolates_applied_versions_per_scope() -> None:
    conn = _Conn()
    migrations = _example_migrations()

    await apply_migrations(conn, scope="alpha", migrations=migrations, tables=())
    await apply_migrations(conn, scope="beta", migrations=migrations, tables=())

    assert conn.applied == {
        ("alpha", "create_table"),
        ("alpha", "add_name"),
        ("beta", "create_table"),
        ("beta", "add_name"),
    }
    applied_reads = [
        args[0] for query, args in conn.fetches if "dlightrag_schema_migrations" in query
    ]
    assert applied_reads == ["alpha", "beta"]


async def test_apply_migrations_rejects_gapped_current_ledger_before_running_migrations() -> None:
    conn = _Conn()
    conn.applied.add(("example", "add_name"))
    migrations = _example_migrations()

    with pytest.raises(
        RuntimeError,
        match=r"scope 'example'.*not a prefix of the declared versions.*reset the development",
    ):
        await apply_migrations(conn, scope="example", migrations=migrations, tables=())

    executed_sql = [query for query, _ in conn.executed]
    assert "CREATE TABLE example (id TEXT)" not in executed_sql
    assert "ALTER TABLE example ADD COLUMN name TEXT" not in executed_sql
    assert not any(
        query.startswith("INSERT INTO dlightrag_schema_migrations") for query in executed_sql
    )
    assert conn.applied == {("example", "add_name")}
    assert conn.transaction_events == []


async def test_apply_migrations_rejects_undeclared_ledger_versions() -> None:
    conn = _Conn()
    conn.applied.update({("example", "create_table"), ("example", "0999")})
    migrations = _example_migrations()

    with pytest.raises(
        RuntimeError,
        match=r"scope 'example'.*undeclared versions: 0999.*reset the development database",
    ):
        await apply_migrations(conn, scope="example", migrations=migrations, tables=())

    executed_sql = [query for query, _ in conn.executed]
    assert executed_sql.count("CREATE TABLE example (id TEXT)") == 0
    assert executed_sql.count("ALTER TABLE example ADD COLUMN name TEXT") == 0
    assert conn.applied == {("example", "create_table"), ("example", "0999")}


async def test_a_database_from_an_earlier_revision_is_refused_before_any_ddl() -> None:
    """Its ledger names versions this revision no longer declares: reset it, never upgrade it."""
    from dlightrag.adapters.postgres.runtime.run_store import RUN_MIGRATIONS

    conn = _Conn()
    conn.applied.update({("runs", "run_runtime_v1"), ("runs", "child_roster_index")})

    with pytest.raises(
        RuntimeError,
        match=(
            r"scope 'runs'.*undeclared versions: child_roster_index, run_runtime_v1.*"
            r"reset the development database"
        ),
    ):
        await apply_migrations(conn, scope="runs", migrations=RUN_MIGRATIONS, tables=())

    statements = {statement for migration in RUN_MIGRATIONS for statement in migration.statements}
    assert not statements & {query for query, _ in conn.executed}
    assert conn.transaction_events == []
    assert conn.applied == {("runs", "run_runtime_v1"), ("runs", "child_roster_index")}


async def test_apply_migrations_rejects_duplicate_versions_before_mutating_db() -> None:
    conn = _Conn()
    duplicate = (
        Migration("create_table", "first", ("CREATE TABLE example (id TEXT)",)),
        Migration("create_table", "first again", ("ALTER TABLE example ADD COLUMN name TEXT",)),
    )

    with pytest.raises(ValueError, match="Duplicate schema migration version: create_table"):
        await apply_migrations(conn, scope="example", migrations=duplicate, tables=())

    assert conn.executed == []


def _example_table() -> TableRequirement:
    return TableRequirement(
        name="example",
        columns=("id", "name"),
        primary_key=("id",),
        unique=(("name",),),
        foreign_keys=(ForeignKeyRequirement(columns=("id",), references="parent"),),
        checks=("example_name_check",),
        indexes=("example_name_idx",),
        unique_indexes=("example_key_idx",),
        triggers=("example_guard",),
    )


def _example_catalog() -> dict[str, dict[str, Any]]:
    """A migrated ``example`` table containing every required object."""
    return {
        "example": {
            "columns": ["id", "name"],
            "indexes": ["example_name_idx"],
            "unique_indexes": ["example_key_idx"],
            "checks": ["example_name_check"],
            "keys": [("p", ["id"]), ("u", ["name"])],
            "fks": [(["id"], "parent")],
            "triggers": ["example_guard"],
        }
    }


async def test_verify_migrations_accepts_a_fully_applied_scope_without_any_ddl() -> None:
    conn = _Conn(catalog=_example_catalog())
    migrations = _example_migrations()
    await apply_migrations(conn, scope="example", migrations=migrations, tables=(_example_table(),))
    conn.executed.clear()

    await verify_migrations(
        conn, scope="example", migrations=migrations, tables=(_example_table(),)
    )

    assert conn.executed == []


async def test_verify_migrations_rejects_undeclared_ledger_versions() -> None:
    conn = _Conn(row_shape="record", catalog=_example_catalog())
    conn.applied.update({("example", "create_table"), ("example", "add_name"), ("example", "0999")})

    with pytest.raises(RuntimeError, match=r"scope 'example'.*undeclared versions: 0999"):
        await verify_migrations(
            conn, scope="example", migrations=_example_migrations(), tables=(_example_table(),)
        )


async def test_verify_migrations_reports_every_missing_version() -> None:
    conn = _Conn()
    conn.applied.add(("example", "create_table"))

    with pytest.raises(RuntimeError, match=r"scope 'example'.*add_name, create_index"):
        await verify_migrations(conn, scope="example", migrations=_three_migrations(), tables=())

    assert conn.executed == []


async def test_verify_migrations_reports_a_missing_ledger() -> None:
    conn = _Conn(ledger_exists=False)

    with pytest.raises(RuntimeError, match="dlightrag_schema_migrations"):
        await verify_migrations(conn, scope="example", migrations=_example_migrations(), tables=())

    assert conn.executed == []


_DAMAGED_CATALOGS: list[tuple[str, str]] = [
    ("table", "table example"),
    ("column", "column example.name"),
    ("index", "index example_name_idx"),
    ("unique_index", "unique index example_key_idx"),
    ("check", "constraint example_name_check"),
    ("primary_key", "primary key example (id)"),
    ("unique", "unique key example (name)"),
    ("foreign_key", "foreign key example (id) -> parent"),
    ("trigger", "trigger example_guard"),
]


def _damaged_catalog(kind: str) -> dict[str, dict[str, Any]]:
    catalog = _example_catalog()
    if kind == "table":
        return {}
    table = catalog["example"]
    if kind == "column":
        table["columns"] = ["id", "legacy_column"]
    elif kind == "index":
        table["indexes"] = ["example_legacy_idx"]
    elif kind == "unique_index":
        # The name survives a rebuild that dropped uniqueness; only the catalog
        # flag proves the invariant the index is required to enforce.
        table["indexes"] = [*table["indexes"], "example_key_idx"]
        table["unique_indexes"] = []
    elif kind == "check":
        table["checks"] = ["example_legacy_check"]
    elif kind == "primary_key":
        table["keys"] = [("u", ["name"]), ("u", ["legacy_column"])]
    elif kind == "unique":
        table["keys"] = [("p", ["id"]), ("u", ["legacy_column"])]
    elif kind == "foreign_key":
        table["fks"] = []
    elif kind == "trigger":
        # A disabled or dropped guard trigger lets writes skip the invariant it enforces.
        table["triggers"] = []
    return catalog


@pytest.mark.parametrize(("kind", "expected"), _DAMAGED_CATALOGS)
async def test_verify_migrations_rejects_a_fully_recorded_ledger_missing_an_object(
    kind: str, expected: str
) -> None:
    """A ledger row survives a dropped object, so the ledger alone cannot be trusted."""
    conn = _Conn(catalog=_damaged_catalog(kind))
    conn.applied.update({("example", "create_table"), ("example", "add_name")})

    with pytest.raises(_SchemaError) as excinfo:
        await verify_migrations(
            conn,
            scope="example",
            migrations=_example_migrations(),
            tables=(_example_table(),),
        )

    assert expected in str(excinfo.value)
    assert "example" in str(excinfo.value)
    assert conn.executed == []


def _earlier_revisions_catalog() -> dict[str, dict[str, Any]]:
    """The ``example`` table as a revision that still had a ``mode`` column created it: every
    object this revision requires is there, and so is a column it does not write."""
    catalog = _example_catalog()
    catalog["example"]["undeclared_required_columns"] = ["mode"]
    return catalog


async def test_a_table_holding_a_required_column_this_revision_does_not_declare_is_refused_by_a_reader() -> (
    None
):
    """No inserted row of this revision names the column, so each one would fail, long after
    start; the refusal says which column and where the statements that alter the table are."""
    conn = _Conn(catalog=_earlier_revisions_catalog())
    conn.applied.update({("example", "create_table"), ("example", "add_name")})

    with pytest.raises(_SchemaError) as excinfo:
        await verify_migrations(
            conn,
            scope="example",
            migrations=_example_migrations(),
            tables=(_example_table(),),
        )

    assert "example.mode" in str(excinfo.value)
    assert "docs/upgrading.md" in str(excinfo.value)
    assert conn.executed == []


async def test_a_table_holding_a_required_column_this_revision_does_not_declare_is_refused_by_a_writer() -> (
    None
):
    conn = _Conn(catalog=_earlier_revisions_catalog())
    conn.applied.update({("example", "create_table"), ("example", "add_name")})

    with pytest.raises(_SchemaError) as excinfo:
        await apply_migrations(
            conn,
            scope="example",
            migrations=_example_migrations(),
            tables=(_example_table(),),
        )

    assert "example.mode" in str(excinfo.value)
    assert "docs/upgrading.md" in str(excinfo.value)


async def test_a_table_that_declares_no_columns_is_not_judged_by_the_columns_it_holds() -> None:
    conn = _Conn(catalog=_earlier_revisions_catalog())
    conn.applied.update({("example", "create_table"), ("example", "add_name")})
    table = TableRequirement(name="example", primary_key=("id",))

    await verify_migrations(
        conn, scope="example", migrations=_example_migrations(), tables=(table,)
    )


def test_an_index_is_declared_once_for_its_ddl_and_its_verification() -> None:
    unique = IndexRequirement("example_key_idx", "example", "(name) WHERE name <> ''", unique=True)
    plain = IndexRequirement("example_name_idx", "example", "(name)")
    elsewhere = IndexRequirement("other_idx", "other", "(id)")

    assert unique.ddl == (
        "CREATE UNIQUE INDEX IF NOT EXISTS example_key_idx ON example (name) WHERE name <> ''"
    )
    assert plain.ddl == "CREATE INDEX IF NOT EXISTS example_name_idx ON example (name)"
    declared = TableRequirement(name="example").with_indexes((unique, plain, elsewhere))
    assert declared.indexes == ("example_name_idx",)
    assert declared.unique_indexes == ("example_key_idx",)


def test_every_runs_index_statement_comes_from_its_declaration() -> None:
    """A migration that writes its own index DDL could create what no reader verifies."""
    from dlightrag.adapters.postgres.runtime import run_store

    declared = {index.ddl for index in run_store._RUN_INDEXES}
    statements = {
        part.strip()
        for migration in run_store.RUN_MIGRATIONS
        for statement in migration.statements
        for part in statement.split(";")
        if re.search(r"CREATE (UNIQUE )?INDEX", part)
    }

    assert statements == declared
    verified = {
        name
        for table in run_store.RUN_SCHEMA_TABLES
        for name in (*table.indexes, *table.unique_indexes)
    }
    assert verified == {index.name for index in run_store._RUN_INDEXES}


async def test_apply_migrations_refuses_a_recorded_scope_missing_a_declared_object() -> None:
    """A recorded version never re-runs, so a baseline that later grew an object is refused."""
    conn = _Conn(catalog=_damaged_catalog("column"))
    conn.applied.update({("example", "create_table"), ("example", "add_name")})

    with pytest.raises(_SchemaError, match=r"column example\.name.*reset the development database"):
        await apply_migrations(
            conn, scope="example", migrations=_example_migrations(), tables=(_example_table(),)
        )

    executed_sql = [query for query, _ in conn.executed]
    assert "ALTER TABLE example ADD COLUMN name TEXT" not in executed_sql
    assert executed_sql[-1] == "SELECT pg_advisory_unlock($1)"


def test_the_web_conversation_goal_round_table_requirement_is_pinned() -> None:
    """A continuation's goal identity is part of the table's schema proof, not a loose column."""
    from dlightrag.adapters.postgres.web.web_conversations import (
        WEB_CONVERSATION_SCHEMA_TABLES,
    )

    table = next(
        requirement
        for requirement in WEB_CONVERSATION_SCHEMA_TABLES
        if requirement.name == "web_conversation_goal_rounds"
    )
    assert table.columns == (
        "principal_id",
        "conversation_id",
        "request_id",
        "content",
        "prompt_digest",
        "workspaces",
        "goal_id",
        "goal_revision",
        "goal_round",
        "created_at",
        "policies",
        "timezone",
    )
    assert table.primary_key == ("principal_id", "conversation_id")
    assert table.checks == (
        "web_conversation_goal_rounds_policies_check",
        "web_conversation_goal_rounds_content_check",
        "web_conversation_goal_rounds_digest_check",
    )
    assert table.foreign_keys == (
        ForeignKeyRequirement(
            columns=("principal_id", "conversation_id"),
            references="web_conversations",
        ),
    )


def test_the_web_conversation_command_table_requirement_is_pinned() -> None:
    """The reader's catalog proof names every column and invariant the table carries."""
    from dlightrag.adapters.postgres.web.web_conversations import (
        WEB_CONVERSATION_SCHEMA_TABLES,
    )

    table = next(
        requirement
        for requirement in WEB_CONVERSATION_SCHEMA_TABLES
        if requirement.name == "web_conversation_commands"
    )
    assert table.columns == (
        "principal_id",
        "conversation_id",
        "command_id",
        "sequence",
        "name",
        "input",
        "result",
        "tone",
        "created_at",
        "result_data",
    )
    assert table.primary_key == ("principal_id", "conversation_id", "command_id")
    assert table.unique == (("principal_id", "conversation_id", "sequence"),)
    assert table.checks == ("web_conversation_commands_tone_check",)
    assert table.foreign_keys == (
        ForeignKeyRequirement(
            columns=("principal_id", "conversation_id"),
            references="web_conversations",
        ),
    )
    assert table.indexes == ("idx_web_conversation_commands_principal_conversation",)


def test_the_web_conversation_baseline_requires_the_messages_between_conversations() -> None:
    from dlightrag.adapters.postgres.core._migrations import ForeignKeyRequirement
    from dlightrag.adapters.postgres.web.web_conversations import (
        WEB_CONVERSATION_MIGRATIONS,
        WEB_CONVERSATION_SCHEMA_TABLES,
    )

    table = next(
        requirement
        for requirement in WEB_CONVERSATION_SCHEMA_TABLES
        if requirement.name == "web_conversation_messages"
    )
    assert table.columns == (
        "principal_id",
        "conversation_id",
        "message_id",
        "sequence",
        "direction",
        "other_conversation_id",
        "other_title",
        "sender_run_id",
        "body",
        "wake",
        "chain_step",
        "created_at",
    )
    assert table.primary_key == ("principal_id", "conversation_id", "message_id")
    assert table.unique == (("principal_id", "conversation_id", "sequence"),)
    assert table.foreign_keys == (
        ForeignKeyRequirement(
            columns=("principal_id", "conversation_id"), references="web_conversations"
        ),
    )
    assert table.indexes == ("idx_web_conversation_messages_wake",)
    baseline = "\n".join(WEB_CONVERSATION_MIGRATIONS[0].statements)
    assert "CREATE TABLE IF NOT EXISTS web_conversation_messages" in baseline
    assert "idx_web_conversation_messages_wake" in baseline
