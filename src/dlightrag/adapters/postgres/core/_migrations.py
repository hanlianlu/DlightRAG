# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Lightweight migrations for DlightRAG-owned PostgreSQL schemas."""

from dataclasses import dataclass, replace
from typing import Any

from dlightrag.adapters.postgres.core._locks import advisory_lock_key

_CREATE_LEDGER = """CREATE TABLE IF NOT EXISTS dlightrag_schema_migrations (
    scope       TEXT NOT NULL,
    version     TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    applied_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (scope, version)
)
"""

_INSERT_APPLIED = """INSERT INTO dlightrag_schema_migrations (scope, version, description)
VALUES ($1, $2, $3)
ON CONFLICT (scope, version) DO NOTHING
"""

_SELECT_APPLIED = """SELECT version
FROM dlightrag_schema_migrations
WHERE scope = $1
ORDER BY version
"""

_LEDGER_EXISTS = "SELECT to_regclass('dlightrag_schema_migrations') IS NOT NULL"

# Structured catalog reads: every required object is resolved through the same
# search_path the migration DDL used, then looked up by relation OID.
_TABLE_OID = """SELECT c.oid
FROM pg_catalog.pg_class c
WHERE c.oid = to_regclass($1) AND c.relkind IN ('r', 'p')
"""

_TABLE_COLUMNS = """SELECT a.attname AS name
FROM pg_catalog.pg_attribute a
WHERE a.attrelid = $1 AND a.attnum > 0 AND NOT a.attisdropped
"""

# A column the table holds that its requirement does not declare, which every insert must then
# fill: NOT NULL with no default, not generated, not an identity. The mark a database an earlier
# revision created carries once a revision drops a column from its baseline (a recorded version
# never re-runs, so the old column stays), found without naming the column.
_TABLE_REQUIRED_UNDECLARED_COLUMNS = """SELECT a.attname AS name
FROM pg_catalog.pg_attribute a
LEFT JOIN pg_catalog.pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
WHERE a.attrelid = $1 AND a.attnum > 0 AND NOT a.attisdropped
  AND a.attnotnull AND d.adbin IS NULL AND a.attgenerated = '' AND a.attidentity = ''
  AND NOT (a.attname = ANY($2::text[]))
ORDER BY a.attnum
"""

_TABLE_INDEXES = """SELECT c.relname AS name
FROM pg_catalog.pg_index i
JOIN pg_catalog.pg_class c ON c.oid = i.indexrelid
WHERE i.indrelid = $1 AND i.indisvalid AND i.indisready
"""

_TABLE_UNIQUE_INDEXES = """SELECT c.relname AS name
FROM pg_catalog.pg_index i
JOIN pg_catalog.pg_class c ON c.oid = i.indexrelid
WHERE i.indrelid = $1 AND i.indisvalid AND i.indisready AND i.indisunique
"""

_TABLE_CHECKS = """SELECT con.conname AS name
FROM pg_catalog.pg_constraint con
WHERE con.conrelid = $1 AND con.contype = 'c' AND con.convalidated
"""

_TABLE_KEYS = """SELECT con.contype::text AS contype,
       array_agg(a.attname ORDER BY k.ord) AS columns
FROM pg_catalog.pg_constraint con
JOIN LATERAL unnest(con.conkey) WITH ORDINALITY AS k(attnum, ord) ON TRUE
JOIN pg_catalog.pg_attribute a ON a.attrelid = con.conrelid AND a.attnum = k.attnum
WHERE con.conrelid = $1 AND con.contype IN ('p', 'u')
GROUP BY con.oid, con.contype
"""

_TABLE_PARTITION_KEYS = """SELECT array_agg(a.attname ORDER BY key.ord) AS columns
FROM pg_catalog.pg_partitioned_table pt
JOIN LATERAL unnest(pt.partattrs) WITH ORDINALITY AS key(attnum, ord) ON TRUE
JOIN pg_catalog.pg_attribute a ON a.attrelid = pt.partrelid AND a.attnum = key.attnum
WHERE pt.partrelid = $1
"""

_TABLE_CHILDREN = """SELECT c.relname AS name
FROM pg_catalog.pg_inherits i
JOIN pg_catalog.pg_class c ON c.oid = i.inhrelid
WHERE i.inhparent = $1
"""

_TABLE_RELKIND = "SELECT c.relkind::text FROM pg_catalog.pg_class c WHERE c.oid = $1"

_TABLE_TRIGGERS = """SELECT t.tgname AS name
FROM pg_catalog.pg_trigger t
WHERE t.tgrelid = $1 AND NOT t.tgisinternal AND t.tgenabled IN ('O', 'A')
"""

_TABLE_FOREIGN_KEYS = """SELECT cf.relname AS referenced,
       array_agg(a.attname ORDER BY k.ord) AS columns
FROM pg_catalog.pg_constraint con
JOIN pg_catalog.pg_class cf ON cf.oid = con.confrelid
JOIN LATERAL unnest(con.conkey) WITH ORDINALITY AS k(attnum, ord) ON TRUE
JOIN pg_catalog.pg_attribute a ON a.attrelid = con.conrelid AND a.attnum = k.attnum
WHERE con.conrelid = $1 AND con.contype = 'f'
GROUP BY con.oid, cf.relname
"""


@dataclass(frozen=True)
class Migration:
    """One idempotent DlightRAG-owned PostgreSQL schema migration."""

    version: str
    description: str
    statements: tuple[str, ...]


@dataclass(frozen=True)
class ForeignKeyRequirement:
    """Local columns that must still reference ``references``."""

    columns: tuple[str, ...]
    references: str


@dataclass(frozen=True)
class IndexRequirement:
    """One index a scope owns, declared once for both its DDL and its verification.

    ``definition`` is everything after the table name: the column list and any
    ``WHERE`` predicate. The baseline creates the index from :attr:`ddl` and a
    reader verifies it by name, so the two cannot drift.
    """

    name: str
    table: str
    definition: str
    unique: bool = False

    @property
    def ddl(self) -> str:
        kind = "UNIQUE INDEX" if self.unique else "INDEX"
        return f"CREATE {kind} IF NOT EXISTS {self.name} ON {self.table} {self.definition}"


@dataclass(frozen=True)
class TableRequirement:
    """Schema objects one revision requires on one table.

    ``unique_indexes`` names the partial unique indexes that enforce an invariant
    no constraint can express; the catalog must report them as unique, because a
    same-named index rebuilt without uniqueness would silently retire that invariant.

    ``triggers`` names row triggers that enforce an invariant; each must be
    present and fire in ordinary sessions (``tgenabled`` 'O' or 'A'): a disabled
    or replica-only trigger enforces nothing.

    ``partitioned_by`` names the LIST partition key columns: the catalog must
    report the table as partitioned on exactly those columns. ``required_child_partitions``
    names deterministic partition children that must be attached (the shared
    DEFAULT child); their absence means the table silently reverted to plain.
    """

    name: str
    columns: tuple[str, ...] = ()
    primary_key: tuple[str, ...] = ()
    unique: tuple[tuple[str, ...], ...] = ()
    foreign_keys: tuple[ForeignKeyRequirement, ...] = ()
    checks: tuple[str, ...] = ()
    indexes: tuple[str, ...] = ()
    unique_indexes: tuple[str, ...] = ()
    triggers: tuple[str, ...] = ()
    partitioned_by: tuple[str, ...] = ()
    required_child_partitions: tuple[str, ...] = ()

    def with_indexes(self, declared: tuple[IndexRequirement, ...]) -> TableRequirement:
        """Add every declared index on this table to what a reader verifies."""
        own = tuple(index for index in declared if index.table == self.name)
        return replace(
            self,
            indexes=(*self.indexes, *(index.name for index in own if not index.unique)),
            unique_indexes=(*self.unique_indexes, *(index.name for index in own if index.unique)),
        )


async def apply_migrations(
    conn: Any,
    *,
    scope: str,
    migrations: tuple[Migration, ...],
    tables: tuple[TableRequirement, ...],
    schema_error: type[RuntimeError],
) -> None:
    """Ensure idempotent migrations, record their versions, and read back ``tables``.

    A scope's first version is its ``baseline``, the whole schema, edited in place;
    a scope may declare later versions, which a database that lacks them gets. A
    recorded version never re-runs, so a database created by an earlier revision
    never gains what this one edited into it: the writer refuses it, before any DDL,
    exactly as the reader does, and the remedy is a development-data reset or an
    alteration by hand (``docs/upgrading.md``).

    A per-scope session advisory lock serializes concurrent callers (e.g. app
    replicas first-touching a lazily-initialized store), so they cannot race on
    the same ``IF NOT EXISTS`` DDL. WorkspaceRag startup already holds a broader
    init lock; this keeps ``apply_migrations`` safe on its own path too.

    The ledger must hold exactly a prefix of the declared versions.
    """
    _validate_unique_versions(migrations)
    lock_key = advisory_lock_key("dlightrag_schema_migration", scope)
    await conn.execute("SELECT pg_advisory_lock($1)", lock_key)
    try:
        await conn.execute(_CREATE_LEDGER)
        applied_versions = await _applied_versions_for_scope(conn, scope)
        _validate_applied_state(scope, migrations, applied_versions, schema_error=schema_error)
        for migration in migrations:
            if migration.version in applied_versions:
                continue
            async with conn.transaction():
                for statement in migration.statements:
                    await conn.execute(statement)
                await conn.execute(_INSERT_APPLIED, scope, migration.version, migration.description)
            applied_versions.add(migration.version)
        absent = [name for table in tables for name in await _absent_table_objects(conn, table)]
        if absent:
            raise schema_error(
                f"Schema migration scope '{scope}' is missing: {'; '.join(absent)}; reset the "
                "development database before starting this revision"
            )
        await _refuse_columns_of_an_earlier_revision(conn, scope, tables, schema_error)
    finally:
        await conn.execute("SELECT pg_advisory_unlock($1)", lock_key)


async def _applied_versions_for_scope(conn: Any, scope: str) -> set[str]:
    rows = await conn.fetch(_SELECT_APPLIED, scope)
    return {_version_from_row(row) for row in rows}


async def verify_migrations(
    conn: Any,
    *,
    scope: str,
    migrations: tuple[Migration, ...],
    tables: tuple[TableRequirement, ...],
    schema_error: type[RuntimeError],
) -> None:
    """Confirm this revision's schema is already present, issuing no DDL.

    Reader processes do not own schema: they must attach to a schema a writer
    already migrated. The ledger alone cannot prove that, because a recorded
    version survives a table, column, index, or constraint that was later
    dropped, so each scope also names the objects it requires and they are read
    back from the PostgreSQL catalog.
    """
    _validate_unique_versions(migrations)
    if not await conn.fetchval(_LEDGER_EXISTS):
        raise schema_error(
            "dlightrag_schema_migrations is missing; apply DlightRAG migrations "
            "on a writer instance before starting a reader"
        )
    applied_versions = await _applied_versions_for_scope(conn, scope)
    _validate_applied_state(scope, migrations, applied_versions, schema_error=schema_error)
    missing = [
        migration.version for migration in migrations if migration.version not in applied_versions
    ]
    if missing:
        raise schema_error(
            f"Schema migration scope '{scope}' is missing versions: {', '.join(missing)}; "
            "apply DlightRAG migrations on a writer instance before starting a reader"
        )

    absent: list[str] = []
    for table in tables:
        absent.extend(await _absent_table_objects(conn, table))
    if absent:
        raise schema_error(
            f"Schema migration scope '{scope}' records every version but is missing: "
            f"{'; '.join(absent)}; apply DlightRAG migrations on a writer instance "
            "before starting a reader"
        )
    await _refuse_columns_of_an_earlier_revision(conn, scope, tables, schema_error)


async def _refuse_columns_of_an_earlier_revision(
    conn: Any,
    scope: str,
    tables: tuple[TableRequirement, ...],
    schema_error: type[RuntimeError],
) -> None:
    """Refuse a table that holds a column this revision does not write and cannot leave empty.

    A baseline is edited in place, so a column a revision drops stays in the database an earlier
    revision created; when it is NOT NULL with no default, every insert this revision makes into
    the table fails, long after start. Only a table that declares its columns is judged, and
    only by what the catalog holds beyond them, so the rule names no column and needs no change
    when a revision drops another.
    """
    stale: list[str] = []
    for table in tables:
        if not table.columns:
            continue
        oid = await conn.fetchval(_TABLE_OID, table.name)
        if oid is None:
            continue
        undeclared = await _names(
            conn, _TABLE_REQUIRED_UNDECLARED_COLUMNS, oid, list(table.columns)
        )
        stale += [f"{table.name}.{name}" for name in sorted(undeclared)]
    if stale:
        raise schema_error(
            f"Schema migration scope '{scope}' finds columns this revision does not write and "
            f"that cannot stay empty: {', '.join(stale)}. The database was created by an earlier "
            "revision: alter it with the statements of docs/upgrading.md before starting this "
            "revision, or reset the development database"
        )


async def _absent_table_objects(conn: Any, table: TableRequirement) -> list[str]:
    """Name every declared object of ``table`` the catalog does not report."""
    oid = await conn.fetchval(_TABLE_OID, table.name)
    if oid is None:
        return [f"table {table.name}"]

    absent: list[str] = []
    if table.columns:
        present = await _names(conn, _TABLE_COLUMNS, oid)
        absent += [f"column {table.name}.{name}" for name in table.columns if name not in present]
    if table.indexes:
        present = await _names(conn, _TABLE_INDEXES, oid)
        absent += [f"index {name}" for name in table.indexes if name not in present]
    if table.unique_indexes:
        present = await _names(conn, _TABLE_UNIQUE_INDEXES, oid)
        absent += [f"unique index {name}" for name in table.unique_indexes if name not in present]
    if table.checks:
        present = await _names(conn, _TABLE_CHECKS, oid)
        absent += [f"constraint {name}" for name in table.checks if name not in present]
    if table.triggers:
        present = await _names(conn, _TABLE_TRIGGERS, oid)
        absent += [f"trigger {name}" for name in table.triggers if name not in present]
    if table.primary_key or table.unique:
        keys = [
            (str(row["contype"]), tuple(row["columns"]))
            for row in await conn.fetch(_TABLE_KEYS, oid)
        ]
        if table.primary_key and ("p", table.primary_key) not in keys:
            absent.append(f"primary key {_columns(table.name, table.primary_key)}")
        unique_keys = {columns for _contype, columns in keys}
        absent += [
            f"unique key {_columns(table.name, columns)}"
            for columns in table.unique
            if columns not in unique_keys
        ]
    if table.foreign_keys:
        present_keys = {
            (tuple(row["columns"]), str(row["referenced"]))
            for row in await conn.fetch(_TABLE_FOREIGN_KEYS, oid)
        }
        absent += [
            f"foreign key {_columns(table.name, key.columns)} -> {key.references}"
            for key in table.foreign_keys
            if (key.columns, key.references) not in present_keys
        ]
    if table.partitioned_by or table.required_child_partitions:
        absent.extend(await _absent_partition_objects(conn, table, oid))
    return absent


async def _absent_partition_objects(conn: Any, table: TableRequirement, oid: Any) -> list[str]:
    """Name every partition invariant the catalog does not report."""
    absent: list[str] = []
    relkind = await conn.fetchval(_TABLE_RELKIND, oid)
    if table.partitioned_by and str(relkind) != "p":
        absent.append(f"partitioned table {table.name} (catalog relkind={relkind!r})")
        return absent
    if table.partitioned_by:
        row = await conn.fetchrow(_TABLE_PARTITION_KEYS, oid)
        actual = tuple(row["columns"]) if row else ()
        if actual != table.partitioned_by:
            absent.append(
                f"partition key {_columns(table.name, table.partitioned_by)} "
                f"(catalog reports {_columns(table.name, actual)})"
            )
    if table.required_child_partitions:
        present = {str(row["name"]) for row in await conn.fetch(_TABLE_CHILDREN, oid)}
        absent += [
            f"partition child {name}"
            for name in table.required_child_partitions
            if name not in present
        ]
    return absent


async def _names(conn: Any, query: str, oid: Any, *arguments: Any) -> set[str]:
    return {str(row["name"]) for row in await conn.fetch(query, oid, *arguments)}


def _columns(table: str, columns: tuple[str, ...]) -> str:
    return f"{table} ({', '.join(columns)})"


def _version_from_row(row: Any) -> str:
    try:
        return str(row["version"])
    except (KeyError, TypeError) as exc:  # pragma: no cover - guarded by unit fakes
        raise TypeError("schema migration rows must expose a 'version' field") from exc


def _validate_unique_versions(migrations: tuple[Migration, ...]) -> None:
    seen: set[str] = set()
    for migration in migrations:
        if migration.version in seen:
            raise ValueError(f"Duplicate schema migration version: {migration.version}")
        seen.add(migration.version)


def _validate_applied_state(
    scope: str,
    migrations: tuple[Migration, ...],
    applied_versions: set[str],
    *,
    schema_error: type[RuntimeError],
) -> None:
    """Refuse a ledger that is not exactly the first ``k`` declared versions."""
    declared_versions = [migration.version for migration in migrations]
    undeclared_versions = sorted(applied_versions - set(declared_versions))
    if undeclared_versions:
        raise schema_error(
            f"Schema migration scope '{scope}' contains undeclared versions: "
            f"{', '.join(undeclared_versions)}; reset the development database "
            "before starting this revision"
        )
    if applied_versions != set(declared_versions[: len(applied_versions)]):
        raise schema_error(
            f"Schema migration ledger for scope '{scope}' is not a prefix of the declared "
            f"versions ({', '.join(declared_versions)}); reset the development database "
            "before starting this revision"
        )
