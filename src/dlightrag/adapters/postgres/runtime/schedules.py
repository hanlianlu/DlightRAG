# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Schedules and their Fires in PostgreSQL (ADR 0007).

The database is the queue. A due Schedule is a row whose ``next_fire_at`` has passed, claimed
``FOR UPDATE SKIP LOCKED`` by whichever process looks first; in the same transaction its Fires
are written under a unique ``(schedule_id, slot)`` and ``next_fire_at`` moves on, so a slot
fires at most once in any number of processes. A Fire's Run is linked by id, with no foreign key:
a Run is pruned by its own retention and a Fire keeps what it says. Rows carry ``owner_id``, so
export and erasure find them without a list.

This module owns the DDL, the schema declaration the ``runs`` scope verifies, and the adapter
the Application's Schedule service and look call.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any

from dlightrag.adapters.postgres.core._migrations import (
    ForeignKeyRequirement,
    IndexRequirement,
    TableRequirement,
)
from dlightrag.adapters.postgres.core._operations import ConnectionPool, PostgresOperationRunner
from dlightrag.application.access.principal import UserContext
from dlightrag.application.schedules.cadence import Cadence, CadenceError
from dlightrag.application.schedules.errors import (
    ScheduleLimitError,
    ScheduleTriggerLimitError,
)
from dlightrag.application.schedules.model import (
    STREAK_STATES,
    ChangedBy,
    CheckLog,
    CheckResult,
    ConfirmedIdentity,
    DuePlan,
    Fire,
    FireOrigin,
    FirePlan,
    FireState,
    PlanKind,
    Schedule,
    ScheduleState,
    Target,
    failure_streak_reached,
)
from dlightrag.application.schedules.store import (
    OWNER_IDENTITY_FRESH_FOR,
    CheckEntry,
    CheckRecorded,
    Claim,
    DueFire,
    TriggerRate,
)
from dlightrag.engine.ai.providers.base import (
    provider_input_tokens,
    provider_output_tokens,
    provider_total_tokens,
    usage_counters,
    usage_to_dict,
)

logger = logging.getLogger(__name__)

_CREATE_SCHEDULES = """
CREATE TABLE IF NOT EXISTS dlightrag_schedules (
    owner_id            TEXT        NOT NULL,
    schedule_id         UUID        NOT NULL,
    name                TEXT        NOT NULL,
    prompt              TEXT        NOT NULL,
    workspaces          TEXT[]      NOT NULL,
    target              TEXT        NOT NULL,
    conversation_id     UUID,
    zone                TEXT        NOT NULL,
    cron                TEXT,
    run_at              TIMESTAMPTZ,
    daily_ceiling       BIGINT      NOT NULL,
    goal_max_rounds     BIGINT,
    state               TEXT        NOT NULL,
    pause_reason        TEXT,
    next_fire_at        TIMESTAMPTZ,
    principal_user_id   TEXT        NOT NULL,
    principal_auth_mode TEXT        NOT NULL,
    principal_claims    JSONB       NOT NULL DEFAULT '{}'::jsonb,
    principal_stamped_at TIMESTAMPTZ NOT NULL,
    resumed_at          TIMESTAMPTZ,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    changed_by          TEXT        NOT NULL DEFAULT 'owner',
    change_reason       TEXT,
    check_command       TEXT,
    check_failures      INTEGER     NOT NULL DEFAULT 0,
    check_at            TIMESTAMPTZ,
    check_result        TEXT,
    check_note          TEXT,
    check_day           DATE,
    check_count         INTEGER     NOT NULL DEFAULT 0,
    check_held          TEXT,
    check_held_at       TIMESTAMPTZ,
    check_lease_until   TIMESTAMPTZ,
    check_seconds       INTEGER     NOT NULL DEFAULT 0,
    check_capped_day    DATE,
    check_paused        BOOLEAN     NOT NULL DEFAULT FALSE,
    external_triggers   TIMESTAMPTZ[] NOT NULL DEFAULT '{}',
    -- Fixed when the Schedule is made: every Run it starts is accepted independent of its owner's
    -- other conversations. No statement changes it.
    independent         BOOLEAN     NOT NULL DEFAULT FALSE,
    PRIMARY KEY (owner_id, schedule_id),
    CONSTRAINT dlightrag_schedules_target_check
        CHECK (target IN ('new_conversation', 'same_conversation')),
    CONSTRAINT dlightrag_schedules_state_check
        CHECK (state IN ('active', 'paused', 'completed')),
    CONSTRAINT dlightrag_schedules_cadence_check CHECK ((cron IS NULL) <> (run_at IS NULL)),
    CONSTRAINT dlightrag_schedules_name_check CHECK (char_length(name) BETWEEN 1 AND 120),
    CONSTRAINT dlightrag_schedules_prompt_check CHECK (char_length(prompt) BETWEEN 1 AND 20000),
    CONSTRAINT dlightrag_schedules_workspaces_check
        CHECK (COALESCE(array_length(workspaces, 1), 0) >= 1),
    CONSTRAINT dlightrag_schedules_ceiling_check CHECK (daily_ceiling >= 1),
    CONSTRAINT dlightrag_schedules_goal_check
        CHECK (goal_max_rounds IS NULL OR goal_max_rounds >= 1),
    CONSTRAINT dlightrag_schedules_waiting_check
        CHECK ((state <> 'active' OR next_fire_at IS NOT NULL OR run_at IS NOT NULL)
               AND (state <> 'completed' OR next_fire_at IS NULL)),
    CONSTRAINT dlightrag_schedules_pause_check
        CHECK ((state = 'paused') OR pause_reason IS NULL),
    CONSTRAINT dlightrag_schedules_changed_by_check CHECK (changed_by IN ('owner', 'agent', 'system')),
    CONSTRAINT dlightrag_schedules_change_reason_check
        CHECK (change_reason IS NULL OR char_length(change_reason) BETWEEN 1 AND 200),
    CONSTRAINT dlightrag_schedules_check_command_check
        CHECK (check_command IS NULL
               OR (char_length(check_command) BETWEEN 1 AND 2000
                   AND target = 'same_conversation'
                   AND cron IS NOT NULL AND goal_max_rounds IS NULL)),
    CONSTRAINT dlightrag_schedules_check_log_check
        CHECK (check_failures >= 0 AND check_count >= 0 AND check_seconds >= 0
               AND (check_result IS NULL
                    OR check_result IN ('quiet', 'started', 'held', 'failed', 'skipped'))
               AND (check_note IS NULL OR char_length(check_note) <= 2000)
               AND (check_held IS NULL OR char_length(check_held) <= 16000)),
    CONSTRAINT dlightrag_schedules_pause_reason_check
        CHECK (pause_reason IS NULL OR char_length(pause_reason) <= 500),
    CONSTRAINT dlightrag_schedules_triggers_check
        CHECK (cardinality(external_triggers) <= 100)
)
"""

_CREATE_FIRES = """
CREATE TABLE IF NOT EXISTS dlightrag_schedule_fires (
    owner_id        TEXT        NOT NULL,
    schedule_id     UUID        NOT NULL,
    fire_id         UUID        NOT NULL,
    slot            TIMESTAMPTZ NOT NULL,
    state           TEXT        NOT NULL,
    reason          TEXT,
    run_id          UUID,
    conversation_id UUID,
    missed_count    INTEGER,
    last_slot       TIMESTAMPTZ,
    origin          TEXT        NOT NULL DEFAULT 'clock',
    input_text      TEXT,
    last_error      TEXT,
    flag_message    TEXT,
    plan_kind       TEXT,
    plan_at         TIMESTAMPTZ,
    plan_reason     TEXT,
    claimed_at      TIMESTAMPTZ NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id, fire_id),
    CONSTRAINT dlightrag_schedule_fires_slot_key UNIQUE (schedule_id, slot),
    FOREIGN KEY (owner_id, schedule_id)
        REFERENCES dlightrag_schedules (owner_id, schedule_id) ON DELETE CASCADE,
    CONSTRAINT dlightrag_schedule_fires_state_check
        CHECK (state IN ('pending', 'started', 'succeeded', 'failed', 'cancelled', 'refused',
                         'skipped_busy', 'skipped_limit', 'skipped_standing', 'missed',
                         'check_failed')),
    CONSTRAINT dlightrag_schedule_fires_origin_check
        CHECK (origin IN ('clock', 'manual', 'external', 'check')),
    CONSTRAINT dlightrag_schedule_fires_input_check
        CHECK (input_text IS NULL OR char_length(input_text) BETWEEN 1 AND 16000),
    CONSTRAINT dlightrag_schedule_fires_run_check
        CHECK (state NOT IN ('started', 'succeeded') OR run_id IS NOT NULL),
    CONSTRAINT dlightrag_schedule_fires_missed_check
        CHECK (missed_count IS NULL OR (state = 'missed' AND missed_count >= 1)),
    CONSTRAINT dlightrag_schedule_fires_flag_check
        CHECK (flag_message IS NULL OR char_length(flag_message) BETWEEN 1 AND 200),
    CONSTRAINT dlightrag_schedule_fires_plan_check
        CHECK ((plan_kind IS NULL) = (plan_reason IS NULL)
               AND (plan_kind IS NULL
                    OR plan_kind IN ('next', 'recurrence', 'paused', 'ended', 'check', 'watch'))
               AND (plan_reason IS NULL OR char_length(plan_reason) BETWEEN 1 AND 200))
)
"""

# The identity the Agent's Schedules act under: the caller of the owner's latest human turn, one row
# per owner, kept for a day. It is never written into a Run's own input.
_CREATE_OWNER_PRINCIPALS = """
CREATE TABLE IF NOT EXISTS dlightrag_owner_principals (
    owner_id   TEXT        NOT NULL,
    user_id    TEXT        NOT NULL,
    auth_mode  TEXT        NOT NULL,
    claims     JSONB       NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id)
)
"""

_SCHEDULES_ACTIVE_INDEX = IndexRequirement(
    # The look's claim: the active Schedules whose time has come, earliest first.
    "idx_dlightrag_schedules_due",
    "dlightrag_schedules",
    "(next_fire_at) WHERE state = 'active'",
)
_FIRES_RUN_INDEX = IndexRequirement(
    # A settled Run finds its Fire, and the busy check finds a Schedule's latest started one.
    "idx_dlightrag_schedule_fires_run",
    "dlightrag_schedule_fires",
    "(owner_id, run_id) WHERE run_id IS NOT NULL",
)
_FIRES_OPEN_INDEX = IndexRequirement(
    # The look's two sweeps: pending Fires to retry and started ones whose settlement was lost.
    "idx_dlightrag_schedule_fires_open",
    "dlightrag_schedule_fires",
    "(state, updated_at) WHERE state IN ('pending', 'started')",
)
#: Declared here, created and verified with the Run scope's other indexes.
SCHEDULE_INDEXES = (_SCHEDULES_ACTIVE_INDEX, _FIRES_RUN_INDEX, _FIRES_OPEN_INDEX)

SCHEDULES_DDL = (_CREATE_SCHEDULES, _CREATE_FIRES, _CREATE_OWNER_PRINCIPALS)

SCHEDULES_SCHEMA_TABLES = (
    TableRequirement(
        name="dlightrag_schedules",
        columns=(
            "owner_id",
            "schedule_id",
            "name",
            "prompt",
            "workspaces",
            "target",
            "conversation_id",
            "zone",
            "cron",
            "run_at",
            "daily_ceiling",
            "goal_max_rounds",
            "state",
            "pause_reason",
            "next_fire_at",
            "principal_user_id",
            "principal_auth_mode",
            "principal_claims",
            "principal_stamped_at",
            "resumed_at",
            "created_at",
            "updated_at",
            "changed_by",
            "change_reason",
            "check_command",
            "check_failures",
            "check_at",
            "check_result",
            "check_note",
            "check_day",
            "check_count",
            "check_held",
            "check_held_at",
            "check_lease_until",
            "check_seconds",
            "check_capped_day",
            "check_paused",
            "external_triggers",
            "independent",
        ),
        primary_key=("owner_id", "schedule_id"),
        checks=(
            "dlightrag_schedules_target_check",
            "dlightrag_schedules_state_check",
            "dlightrag_schedules_cadence_check",
            "dlightrag_schedules_name_check",
            "dlightrag_schedules_prompt_check",
            "dlightrag_schedules_workspaces_check",
            "dlightrag_schedules_ceiling_check",
            "dlightrag_schedules_goal_check",
            "dlightrag_schedules_waiting_check",
            "dlightrag_schedules_pause_check",
            "dlightrag_schedules_changed_by_check",
            "dlightrag_schedules_change_reason_check",
            "dlightrag_schedules_check_command_check",
            "dlightrag_schedules_check_log_check",
            "dlightrag_schedules_pause_reason_check",
            "dlightrag_schedules_triggers_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_schedule_fires",
        columns=(
            "owner_id",
            "schedule_id",
            "fire_id",
            "slot",
            "state",
            "reason",
            "run_id",
            "conversation_id",
            "missed_count",
            "last_slot",
            "origin",
            "input_text",
            "last_error",
            "flag_message",
            "plan_kind",
            "plan_at",
            "plan_reason",
            "claimed_at",
            "created_at",
            "updated_at",
        ),
        primary_key=("owner_id", "fire_id"),
        unique=(("schedule_id", "slot"),),
        foreign_keys=(
            ForeignKeyRequirement(
                columns=("owner_id", "schedule_id"), references="dlightrag_schedules"
            ),
        ),
        checks=(
            "dlightrag_schedule_fires_state_check",
            "dlightrag_schedule_fires_origin_check",
            "dlightrag_schedule_fires_input_check",
            "dlightrag_schedule_fires_run_check",
            "dlightrag_schedule_fires_missed_check",
            "dlightrag_schedule_fires_flag_check",
            "dlightrag_schedule_fires_plan_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_owner_principals",
        columns=("owner_id", "user_id", "auth_mode", "claims", "updated_at"),
        primary_key=("owner_id",),
    ),
)

#: One owner's active Schedules are counted and added to under this lock, so two requests cannot
#: both take the last place.
_LOCK_OWNER = "SELECT pg_advisory_xact_lock(hashtextextended('dlightrag_schedules:' || $1, 0))"

_COUNT_ACTIVE = """
SELECT count(*) FROM dlightrag_schedules WHERE owner_id = $1 AND state = 'active'
"""

_INSERT_SCHEDULE = """
INSERT INTO dlightrag_schedules (
    owner_id, schedule_id, name, prompt, workspaces, target, conversation_id,
    zone, cron, run_at, daily_ceiling, goal_max_rounds, state, pause_reason, next_fire_at,
    principal_user_id, principal_auth_mode, principal_claims, principal_stamped_at,
    created_at, updated_at, changed_by, check_command, independent
) VALUES (
    $1, $2::uuid, $3, $4, $5, $6, $7::uuid,
    $8, $9, $10, $11, $12, $13, $14, $15,
    $16, $17, $18::jsonb, $19, $20, $20, $21, $22, $23
)
RETURNING *
"""

_SELECT_ONE = "SELECT * FROM dlightrag_schedules WHERE owner_id = $1 AND schedule_id = $2::uuid"

#: Keeping an identity also drops every other owner's record older than ``OWNER_IDENTITY_FRESH_FOR`` ($5),
#: which nothing reads any more (``_SELECT_PRINCIPAL``): the table holds the latest turns of the day and no more.
#: ``updated_at`` is when a human turn last presented the identity, which is when it was confirmed.
_UPSERT_PRINCIPAL = """
WITH expired AS (
    DELETE FROM dlightrag_owner_principals
    WHERE owner_id <> $1 AND updated_at <= NOW() - $5::interval
)
INSERT INTO dlightrag_owner_principals (owner_id, user_id, auth_mode, claims)
VALUES ($1, $2, $3, $4::jsonb)
ON CONFLICT (owner_id) DO UPDATE
SET user_id = EXCLUDED.user_id, auth_mode = EXCLUDED.auth_mode, claims = EXCLUDED.claims,
    updated_at = NOW()
"""

#: A record older than ``OWNER_IDENTITY_FRESH_FOR`` ($2) is not the identity of a turn someone just sent, so
#: the Agent acts under none: a person's latest turn is what the Agent's Schedules are made on behalf of.
_SELECT_PRINCIPAL = """
SELECT user_id, auth_mode, claims, updated_at FROM dlightrag_owner_principals
WHERE owner_id = $1 AND updated_at > NOW() - $2::interval
"""

_LIST = """
SELECT * FROM dlightrag_schedules WHERE owner_id = $1 ORDER BY created_at, schedule_id
"""

_LIST_PLATFORM_PAUSED = """
SELECT * FROM dlightrag_schedules
WHERE state = 'paused' AND pause_reason IS NOT NULL ORDER BY owner_id, schedule_id
"""

_EDIT = """
UPDATE dlightrag_schedules
SET name = $3, prompt = $4, workspaces = $5, daily_ceiling = $6,
    principal_user_id = $7, principal_auth_mode = $8, principal_claims = $9::jsonb,
    zone = $10, cron = $11, run_at = $12, goal_max_rounds = $13,
    next_fire_at = CASE WHEN $14 THEN $15 ELSE next_fire_at END,
    updated_at = $16, principal_stamped_at = $17, changed_by = $18, change_reason = $19,
    check_command = $20,
    check_failures = CASE WHEN $21 THEN 0 ELSE check_failures END,
    check_at = CASE WHEN $21 THEN NULL ELSE check_at END,
    check_result = CASE WHEN $21 THEN NULL ELSE check_result END,
    check_note = CASE WHEN $21 THEN NULL ELSE check_note END,
    check_day = CASE WHEN $21 THEN NULL ELSE check_day END,
    check_count = CASE WHEN $21 THEN 0 ELSE check_count END,
    check_held = CASE WHEN $21 THEN NULL ELSE check_held END,
    check_held_at = CASE WHEN $21 THEN NULL ELSE check_held_at END
WHERE owner_id = $1 AND schedule_id = $2::uuid AND state <> 'completed'
RETURNING *
"""

_PAUSE = """
UPDATE dlightrag_schedules
SET state = 'paused', pause_reason = left($3, 500), change_reason = NULL, updated_at = NOW(),
    check_paused = FALSE
WHERE owner_id = $1 AND schedule_id = $2::uuid AND state = 'active'
RETURNING *
"""

#: The same, for a Schedule whose checks failed one after another: its Notice says so.
_PAUSE_BY_CHECKS = """
UPDATE dlightrag_schedules
SET state = 'paused', pause_reason = left($3, 500), change_reason = NULL, updated_at = NOW(),
    check_paused = TRUE
WHERE owner_id = $1 AND schedule_id = $2::uuid AND state = 'active'
RETURNING *
"""

# A Schedule paused by its own Run: the owner's to resume, with no platform reason, which would raise
# the paused Notice, and the line the Run gave.
_PAUSE_BY_RUN = """
UPDATE dlightrag_schedules
SET state = 'paused', pause_reason = NULL, change_reason = $3, changed_by = 'agent',
    updated_at = NOW()
WHERE owner_id = $1 AND schedule_id = $2::uuid AND state = 'active'
RETURNING *
"""

_END = """
UPDATE dlightrag_schedules
SET state = 'completed', pause_reason = NULL, next_fire_at = NULL, change_reason = $3,
    changed_by = 'agent', updated_at = NOW()
WHERE owner_id = $1 AND schedule_id = $2::uuid AND state IN ('active', 'paused')
RETURNING *
"""

_RESUME = """
UPDATE dlightrag_schedules
SET state = 'active', pause_reason = NULL, change_reason = NULL,
    principal_user_id = $3, principal_auth_mode = $4, principal_claims = $5::jsonb,
    principal_stamped_at = COALESCE($7::timestamptz, NOW()), resumed_at = NOW(), updated_at = NOW(),
    changed_by = $6,
    check_failures = 0, check_paused = FALSE
WHERE owner_id = $1 AND schedule_id = $2::uuid AND state = 'paused'
RETURNING *
"""

_DELETE = """
DELETE FROM dlightrag_schedules WHERE owner_id = $1 AND schedule_id = $2::uuid
RETURNING schedule_id
"""

#: The one clock the Schedules read: the database's, as it is when asked rather than when the
#: transaction began, so every process that looks agrees on what is due.
_NOW = "SELECT clock_timestamp()"

_CLAIM_DUE = """
SELECT * FROM dlightrag_schedules
WHERE state = 'active' AND next_fire_at <= $1 AND check_command IS NULL
ORDER BY next_fire_at
LIMIT $2
FOR UPDATE SKIP LOCKED
"""

#: The Schedules that carry a check command and are due, as many as the process has room to check at
#: once, and none that a check still holds.
_CLAIM_DUE_CHECKS = """
SELECT * FROM dlightrag_schedules
WHERE state = 'active' AND next_fire_at <= $1 AND check_command IS NOT NULL
  AND (check_lease_until IS NULL OR check_lease_until <= $1)
ORDER BY next_fire_at
LIMIT $2
FOR UPDATE SKIP LOCKED
"""

#: One Schedule's external triggers of the last hour, under the row's lock: what a limit on how often
#: it may be triggered from outside counts. It is kept on the Schedule and not read off its Fires,
#: which are trimmed to the number kept and could drop a trigger from the count.
_LOCK_TRIGGERS = """
SELECT external_triggers FROM dlightrag_schedules
WHERE owner_id = $1 AND schedule_id = $2::uuid
FOR UPDATE
"""

_KEEP_TRIGGERS = """
UPDATE dlightrag_schedules SET external_triggers = $3::timestamptz[]
WHERE owner_id = $1 AND schedule_id = $2::uuid
"""

_INSERT_FIRE = """
INSERT INTO dlightrag_schedule_fires (
    owner_id, schedule_id, fire_id, slot, state, reason, missed_count, last_slot,
    claimed_at, created_at, updated_at, origin, input_text
) VALUES ($1, $2::uuid, $3::uuid, $4, $5, $6, $7, $8, $9, $9, $9, $10, $11)
ON CONFLICT (schedule_id, slot) DO NOTHING
RETURNING *
"""

_ADVANCE = """
UPDATE dlightrag_schedules
SET next_fire_at = $3::timestamptz, updated_at = $4
WHERE owner_id = $1 AND schedule_id = $2::uuid
RETURNING *
"""

#: The same, for a Schedule claimed for a check: it also holds the Schedule for the check's lease, so
#: no other look takes the next slot while this check is still running.
_ADVANCE_FOR_CHECK = """
UPDATE dlightrag_schedules
SET next_fire_at = $3::timestamptz, updated_at = $4, check_lease_until = $5
WHERE owner_id = $1 AND schedule_id = $2::uuid
RETURNING *
"""

#: What a check did, kept with its Schedule, and the lease it held let go. The Schedule keeps the
#: record of the command that ran: one the owner replaced meanwhile finds no row, and its result is
#: dropped with it.
_RECORD_CHECK = """
UPDATE dlightrag_schedules
SET check_at = $4,
    check_result = $5,
    check_note = $6,
    check_failures = CASE WHEN $5 = 'failed' THEN check_failures + 1
                          WHEN $5 = 'skipped' THEN check_failures ELSE 0 END,
    check_day = CASE WHEN $7 THEN $8::date ELSE check_day END,
    check_count = CASE WHEN NOT $7 THEN check_count
                       WHEN check_day = $8::date THEN check_count + 1 ELSE 1 END,
    check_seconds = CASE WHEN NOT $7 THEN check_seconds
                         WHEN check_day = $8::date THEN check_seconds + $10 ELSE $10 END,
    -- What waits for a Run is changed by the checks that hold more of it or hand it on, and by no
    -- other: one that was skipped, failed or void leaves it for the next that may start a Run.
    check_held = CASE WHEN $5 = 'held' THEN $9::text WHEN $5 = 'started' THEN NULL
                      ELSE check_held END,
    check_held_at = CASE WHEN $5 = 'held' THEN COALESCE(check_held_at, $4)
                         WHEN $5 = 'started' THEN NULL ELSE check_held_at END,
    check_capped_day = CASE WHEN $11 THEN $8::date ELSE check_capped_day END,
    check_lease_until = NULL
WHERE owner_id = $1 AND schedule_id = $2::uuid AND check_command = $3
RETURNING *
"""

#: The lease a claim took, taken again by the check that was handed it, so that a claim another
#: process took in the meantime (the lease ran out) is not worked on twice.
_RENEW_LEASE = """
UPDATE dlightrag_schedules SET check_lease_until = $4
WHERE owner_id = $1 AND schedule_id = $2::uuid AND check_command IS NOT NULL
  AND check_lease_until = $3
"""

_HOLD_EVENT = """
UPDATE dlightrag_schedules
SET check_held = CASE WHEN check_held IS NULL THEN $3
                      ELSE left(check_held || E'\n\n' || $3, 16000) END,
    check_held_at = COALESCE(check_held_at, $4), check_result = 'held'
WHERE owner_id = $1 AND schedule_id = $2::uuid AND check_command IS NOT NULL
"""

#: The newest ``$3`` Fires stay. Older ones are the history this Schedule no longer keeps.
_TRIM_FIRES = """
DELETE FROM dlightrag_schedule_fires
WHERE schedule_id = $1::uuid
  AND fire_id NOT IN (
      SELECT fire_id FROM dlightrag_schedule_fires
      WHERE schedule_id = $1::uuid
      ORDER BY slot DESC
      LIMIT $2
  )
"""

_CLAIM_PENDING = """
UPDATE dlightrag_schedule_fires
SET claimed_at = $1
WHERE fire_id IN (
    SELECT fire_id FROM dlightrag_schedule_fires
    WHERE state = 'pending' AND claimed_at < $2
    ORDER BY slot
    LIMIT $3
    FOR UPDATE SKIP LOCKED
)
RETURNING *
"""

_SCHEDULES_OF_FIRES = """
SELECT * FROM dlightrag_schedules
WHERE (owner_id, schedule_id) IN (
    SELECT owner_id, schedule_id FROM unnest($1::text[], $2::uuid[]) AS fire(owner_id, schedule_id)
)
"""

_FINISH_FIRE = """
UPDATE dlightrag_schedule_fires
SET state = $3, reason = $4, run_id = COALESCE($5::uuid, run_id),
    conversation_id = COALESCE($6::uuid, conversation_id), updated_at = NOW()
WHERE owner_id = $1 AND fire_id = $2::uuid AND state = ANY($7::text[])
RETURNING *
"""

_KEEP_CONVERSATION = """
UPDATE dlightrag_schedules
SET conversation_id = $3::uuid
WHERE owner_id = $1 AND schedule_id = $2::uuid
  AND target = 'same_conversation' AND conversation_id IS NULL
"""

#: A Fire's end locks its Schedule first and the Fire second, the order a delete takes them in
#: (the cascade), so the two cannot wait for each other.
_FIRE_SCHEDULE = """
SELECT schedule_id FROM dlightrag_schedule_fires WHERE owner_id = $1 AND fire_id = $2::uuid
"""

_LOCK_SCHEDULE = """
SELECT state, resumed_at, run_at, next_fire_at FROM dlightrag_schedules
WHERE owner_id = $1 AND schedule_id = $2::uuid
FOR UPDATE
"""

_COMPLETE = """
UPDATE dlightrag_schedules SET state = 'completed', updated_at = NOW()
WHERE owner_id = $1 AND schedule_id = $2::uuid AND state = 'active'
"""

#: The Fires that count toward a streak, newest first, since the Schedule last resumed. A Fire
#: missed after an error that stopped it counts as a failure; a missed gap or a skip does not.
_RECENT_OUTCOMES = """
SELECT CASE WHEN state = 'missed' THEN 'failed' ELSE state END AS state
FROM dlightrag_schedule_fires
WHERE owner_id = $1 AND schedule_id = $2::uuid
  AND created_at >= COALESCE($3::timestamptz, '-infinity'::timestamptz)
  AND (state = ANY($4::text[]) OR (state = 'missed' AND last_error IS NOT NULL))
ORDER BY slot DESC
LIMIT $5
"""

_RECORD_ERROR = """
UPDATE dlightrag_schedule_fires SET last_error = $3
WHERE owner_id = $1 AND fire_id = $2::uuid AND state = 'pending'
"""

_TOUCH_FIRE = """
UPDATE dlightrag_schedule_fires SET updated_at = NOW()
WHERE owner_id = $1 AND fire_id = $2::uuid AND state = 'started'
"""

_PENDING_BEFORE = """
SELECT * FROM dlightrag_schedule_fires
WHERE owner_id = $1 AND schedule_id = $2::uuid AND state = 'pending'
  AND slot < $3 AND fire_id <> $4::uuid
ORDER BY slot
LIMIT 1
"""

_OPEN_FIRE = """
SELECT 1 FROM dlightrag_schedule_fires
WHERE owner_id = $1 AND schedule_id = $2::uuid AND state IN ('pending', 'started')
LIMIT 1
"""

_FIRE_FOR_RUN = """
SELECT * FROM dlightrag_schedule_fires WHERE owner_id = $1 AND run_id = $2::uuid
"""

_RECORD_PLAN = """
UPDATE dlightrag_schedule_fires SET plan_kind = $3, plan_at = $4, plan_reason = $5
WHERE owner_id = $1 AND fire_id = $2::uuid
"""

_RECORD_FLAG = """
UPDATE dlightrag_schedule_fires SET flag_message = $3
WHERE owner_id = $1 AND fire_id = $2::uuid
"""

_GET_FIRE = """
SELECT * FROM dlightrag_schedule_fires WHERE owner_id = $1 AND fire_id = $2::uuid
"""

_PREVIOUS_FIRE = """
SELECT * FROM dlightrag_schedule_fires
WHERE owner_id = $1 AND schedule_id = $2::uuid AND run_id IS NOT NULL AND slot < $3
ORDER BY slot DESC
LIMIT 1
"""

_UNSETTLED_FIRES = """
SELECT * FROM dlightrag_schedule_fires
WHERE state = 'started' AND updated_at < $1
ORDER BY updated_at
LIMIT $2
"""

_LIST_FIRES = """
SELECT fire.* FROM dlightrag_schedule_fires AS fire
WHERE fire.owner_id = $1 AND fire.schedule_id = $2::uuid AND ($4::timestamptz IS NULL OR fire.slot < $4)
ORDER BY fire.slot DESC
LIMIT $3
"""

#: The Runs a Schedule's Fires spent tokens in since a moment: each Fire's Run, and the goal rounds
#: the Session went on to run after it. A round counts once, whichever Fire's Session it is in.
_SPENT_RUNS = """
WITH fired AS (
    SELECT fire.run_id, run.created_at, routing.agent_session_id
    FROM dlightrag_schedule_fires AS fire
    JOIN dlightrag_runs AS run
      ON run.owner_id = fire.owner_id AND run.run_id = fire.run_id
    LEFT JOIN dlightrag_answer_run_routing AS routing
      ON routing.owner_id = run.owner_id AND routing.run_id = run.run_id
    WHERE fire.owner_id = $1 AND fire.schedule_id = $2::uuid AND fire.run_id IS NOT NULL
)
SELECT run.run_id, run.result_json -> 'usage' AS usage
FROM dlightrag_runs AS run
WHERE run.owner_id = $1 AND run.created_at >= $3
  AND (
      run.run_id IN (SELECT run_id FROM fired)
      OR (
          COALESCE(run.accepted_input_json, run.prepared_input_json) ->> 'continuation_kind'
              = 'goal_round'
          AND EXISTS (
              SELECT 1
              FROM dlightrag_answer_run_routing AS routing
              JOIN fired
                ON fired.agent_session_id = routing.agent_session_id
              WHERE routing.owner_id = run.owner_id AND routing.run_id = run.run_id
                AND run.created_at > fired.created_at
          )
      )
  )
"""

#: What a Run that left no usage record of its own (one that failed or was cancelled) spent, read
#: from the model calls it did make: every assistant message of the Run and of its Children states
#: the usage of its call.
_RUN_CALL_USAGE = """
SELECT run_id, payload_json -> 'usage' AS usage
FROM dlightrag_agent_session_entries
WHERE owner_id = $1 AND run_id = ANY($2::uuid[]) AND entry_type = 'assistant_message'
  AND payload_json ? 'usage'
"""


def _usage_tokens(usage: Any) -> int | None:
    """The tokens one usage record states, in whatever dialect its provider speaks; None if none.

    A Run's record holds the counters of its agent, its Children and the two added up; the sum is
    the Inspector's total. A provider that states no total (Anthropic's native counters) is read
    as its prompt tokens, cache reads and writes included, plus its output tokens.
    """
    if isinstance(usage, str):
        usage = json.loads(usage)
    if not isinstance(usage, Mapping):
        return None
    inclusive = usage.get("inclusive_usage_details")
    counters = usage_to_dict(inclusive) if isinstance(inclusive, Mapping) else usage_counters(usage)
    if not counters:
        return None
    total = provider_total_tokens(counters)
    if total is None:
        total = (provider_input_tokens(counters) or 0) + (provider_output_tokens(counters) or 0)
    return total


def _principal_from_row(row: Any, claims_column: str, prefix: str = "") -> UserContext:
    claims = row[claims_column]
    return UserContext(
        user_id=str(row[f"{prefix}user_id"]),
        auth_mode=str(row[f"{prefix}auth_mode"]),
        claims=json.loads(claims) if isinstance(claims, str) else dict(claims),
    )


def _schedule_from_row(row: Any) -> Schedule:
    return Schedule(
        schedule_id=str(row["schedule_id"]),
        owner_id=str(row["owner_id"]),
        name=str(row["name"]),
        prompt=str(row["prompt"]),
        workspaces=tuple(str(item) for item in row["workspaces"]),
        target=Target(str(row["target"])),
        conversation_id=None if row["conversation_id"] is None else str(row["conversation_id"]),
        cadence=Cadence.load(zone_name=str(row["zone"]), cron=row["cron"], at=row["run_at"]),
        max_tokens_per_day=int(row["daily_ceiling"]),
        goal_max_rounds=None if row["goal_max_rounds"] is None else int(row["goal_max_rounds"]),
        state=ScheduleState(str(row["state"])),
        pause_reason=None if row["pause_reason"] is None else str(row["pause_reason"]),
        next_fire_at=row["next_fire_at"],
        principal=_principal_from_row(row, "principal_claims", "principal_"),
        principal_stamped_at=row["principal_stamped_at"],
        resumed_at=row["resumed_at"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        changed_by=_changed_by(str(row["changed_by"])),
        change_reason=None if row["change_reason"] is None else str(row["change_reason"]),
        check=None if row["check_command"] is None else str(row["check_command"]),
        log=CheckLog(
            failures=int(row["check_failures"]),
            last_at=row["check_at"],
            last_result=None if row["check_result"] is None else CheckResult(row["check_result"]),
            last_note=None if row["check_note"] is None else str(row["check_note"]),
            day=row["check_day"],
            count=int(row["check_count"]),
            seconds=int(row["check_seconds"]),
            held=None if row["check_held"] is None else str(row["check_held"]),
            held_at=row["check_held_at"],
            capped_day=row["check_capped_day"],
            paused=bool(row["check_paused"]),
            lease_until=row["check_lease_until"],
        ),
        independent=bool(row["independent"]),
    )


def _plan_kind(value: str) -> PlanKind:
    return (
        "recurrence"
        if value == "recurrence"
        else "paused"
        if value == "paused"
        else "ended"
        if value == "ended"
        else "check"
        if value == "check"
        else "watch"
        if value == "watch"
        else "next"
    )


def _changed_by(value: str) -> ChangedBy:
    return "agent" if value == "agent" else "system" if value == "system" else "owner"


def _fire_from_row(row: Any) -> Fire:
    return Fire(
        fire_id=str(row["fire_id"]),
        schedule_id=str(row["schedule_id"]),
        owner_id=str(row["owner_id"]),
        slot=row["slot"],
        state=FireState(str(row["state"])),
        reason=None if row["reason"] is None else str(row["reason"]),
        run_id=None if row["run_id"] is None else str(row["run_id"]),
        conversation_id=None if row["conversation_id"] is None else str(row["conversation_id"]),
        missed_count=None if row["missed_count"] is None else int(row["missed_count"]),
        last_slot=row["last_slot"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        origin=FireOrigin(str(row["origin"])),
        input_text=None if row["input_text"] is None else str(row["input_text"]),
        last_error=None if row["last_error"] is None else str(row["last_error"]),
        flag_message=None if row["flag_message"] is None else str(row["flag_message"]),
        plan=(
            None
            if row["plan_kind"] is None
            else FirePlan(
                kind=_plan_kind(str(row["plan_kind"])),
                at=row["plan_at"],
                reason=str(row["plan_reason"]),
            )
        ),
    )


def _claims_json(principal: UserContext) -> str:
    return json.dumps(principal.claims, default=str, sort_keys=True)


class PGScheduleStore(PostgresOperationRunner):
    """The Schedule service's and the look's durable storage."""

    def __init__(self, *, pool: ConnectionPool | None = None) -> None:
        super().__init__(pool=pool)

    async def now(self) -> datetime:
        async def operation(conn: Any) -> datetime:
            return await conn.fetchval(_NOW)

        return await self._run(operation)

    async def create(self, schedule: Schedule, *, max_active: int) -> Schedule:
        async def operation(conn: Any) -> Schedule:
            async with conn.transaction():
                await conn.execute(_LOCK_OWNER, schedule.owner_id)
                if int(await conn.fetchval(_COUNT_ACTIVE, schedule.owner_id)) >= max_active:
                    raise ScheduleLimitError(max_active)
                row = await conn.fetchrow(
                    _INSERT_SCHEDULE,
                    schedule.owner_id,
                    schedule.schedule_id,
                    schedule.name,
                    schedule.prompt,
                    list(schedule.workspaces),
                    str(schedule.target),
                    schedule.conversation_id,
                    schedule.cadence.zone_name,
                    schedule.cadence.cron,
                    schedule.cadence.at,
                    schedule.max_tokens_per_day,
                    schedule.goal_max_rounds,
                    str(schedule.state),
                    schedule.pause_reason,
                    schedule.next_fire_at,
                    schedule.principal.user_id,
                    schedule.principal.auth_mode,
                    _claims_json(schedule.principal),
                    schedule.principal_stamped_at,
                    schedule.created_at,
                    schedule.changed_by,
                    schedule.check,
                    schedule.independent,
                )
                return _schedule_from_row(row)

        return await self._run_once(operation)

    async def remember_principal(self, owner_id: str, principal: UserContext) -> None:
        async def operation(conn: Any) -> None:
            await conn.execute(
                _UPSERT_PRINCIPAL,
                owner_id,
                principal.user_id,
                principal.auth_mode,
                _claims_json(principal),
                OWNER_IDENTITY_FRESH_FOR,
            )

        await self._run(operation)

    async def principal_of(self, owner_id: str) -> ConfirmedIdentity | None:
        async def operation(conn: Any) -> ConfirmedIdentity | None:
            row = await conn.fetchrow(_SELECT_PRINCIPAL, owner_id, OWNER_IDENTITY_FRESH_FOR)
            if row is None:
                return None
            return ConfirmedIdentity(
                user=_principal_from_row(row, "claims"), confirmed_at=row["updated_at"]
            )

        return await self._run(operation)

    async def get(self, owner_id: str, schedule_id: str) -> Schedule | None:
        async def operation(conn: Any) -> Schedule | None:
            row = await conn.fetchrow(_SELECT_ONE, owner_id, schedule_id)
            return None if row is None else _schedule_from_row(row)

        return await self._run(operation)

    async def list(self, owner_id: str) -> tuple[Schedule, ...]:
        async def operation(conn: Any) -> tuple[Schedule, ...]:
            return tuple(_schedule_from_row(row) for row in await conn.fetch(_LIST, owner_id))

        return await self._run(operation)

    async def platform_paused(self) -> tuple[Schedule, ...]:
        async def operation(conn: Any) -> tuple[Schedule, ...]:
            return tuple(_schedule_from_row(row) for row in await conn.fetch(_LIST_PLATFORM_PAUSED))

        return await self._run(operation)

    async def edit(self, schedule: Schedule, *, reschedule: bool) -> Schedule | None:
        async def operation(conn: Any) -> Schedule | None:
            # The record of the checks is the command's: a different command starts it again.
            current = await conn.fetchrow(_SELECT_ONE, schedule.owner_id, schedule.schedule_id)
            changes_check = current is not None and current["check_command"] != schedule.check
            row = await conn.fetchrow(
                _EDIT,
                schedule.owner_id,
                schedule.schedule_id,
                schedule.name,
                schedule.prompt,
                list(schedule.workspaces),
                schedule.max_tokens_per_day,
                schedule.principal.user_id,
                schedule.principal.auth_mode,
                _claims_json(schedule.principal),
                schedule.cadence.zone_name,
                schedule.cadence.cron,
                schedule.cadence.at,
                schedule.goal_max_rounds,
                reschedule,
                schedule.next_fire_at,
                schedule.updated_at,
                schedule.principal_stamped_at,
                schedule.changed_by,
                schedule.change_reason,
                schedule.check,
                changes_check,
            )
            return None if row is None else _schedule_from_row(row)

        return await self._run_once(operation)

    async def pause(
        self, owner_id: str, schedule_id: str, *, reason: str | None, note: str | None = None
    ) -> Schedule | None:
        async def operation(conn: Any) -> Schedule | None:
            if note is None:
                row = await conn.fetchrow(_PAUSE, owner_id, schedule_id, reason)
            else:
                row = await conn.fetchrow(_PAUSE_BY_RUN, owner_id, schedule_id, note)
            return None if row is None else _schedule_from_row(row)

        return await self._run_once(operation)

    async def end(self, owner_id: str, schedule_id: str, *, note: str) -> Schedule | None:
        async def operation(conn: Any) -> Schedule | None:
            row = await conn.fetchrow(_END, owner_id, schedule_id, note)
            return None if row is None else _schedule_from_row(row)

        return await self._run_once(operation)

    async def resume(
        self,
        owner_id: str,
        schedule_id: str,
        *,
        principal: UserContext,
        max_active: int,
        changed_by: ChangedBy = "owner",
        confirmed_at: datetime | None = None,
    ) -> Schedule | None:
        async def operation(conn: Any) -> Schedule | None:
            async with conn.transaction():
                await conn.execute(_LOCK_OWNER, owner_id)
                if int(await conn.fetchval(_COUNT_ACTIVE, owner_id)) >= max_active:
                    raise ScheduleLimitError(max_active)
                row = await conn.fetchrow(
                    _RESUME,
                    owner_id,
                    schedule_id,
                    principal.user_id,
                    principal.auth_mode,
                    _claims_json(principal),
                    changed_by,
                    confirmed_at,
                )
                return None if row is None else _schedule_from_row(row)

        return await self._run_once(operation)

    async def delete(self, owner_id: str, schedule_id: str) -> bool:
        async def operation(conn: Any) -> bool:
            return await conn.fetchrow(_DELETE, owner_id, schedule_id) is not None

        return await self._run_once(operation)

    async def claim_due(
        self,
        now: datetime,
        *,
        limit: int,
        check_slots: int,
        fires_kept: int,
        check_lease: timedelta,
        plan: Callable[[Schedule], DuePlan],
    ) -> Claim:
        async def operation(conn: Any) -> Claim:
            due: list[DueFire] = []
            checks: list[Schedule] = []
            async with conn.transaction():
                rows = [
                    *await conn.fetch(_CLAIM_DUE, now, limit),
                    *(
                        await conn.fetch(_CLAIM_DUE_CHECKS, now, check_slots)
                        if check_slots > 0
                        else ()
                    ),
                ]
                for row in rows:
                    try:
                        schedule = _schedule_from_row(row)
                    except ValueError as error:
                        # A row that no longer loads must not hold every other Schedule.
                        logger.warning("Schedule %s cannot be read", row["schedule_id"])
                        await conn.execute(
                            _PAUSE,
                            str(row["owner_id"]),
                            str(row["schedule_id"]),
                            f"it can no longer be read: {error}",
                        )
                        continue
                    try:
                        decision = plan(schedule)
                    except CadenceError as error:
                        # A cadence that can no longer be read must not hold every other Schedule.
                        logger.warning("Schedule %s cannot be planned", schedule.schedule_id)
                        await conn.execute(
                            _PAUSE,
                            schedule.owner_id,
                            schedule.schedule_id,
                            f"its cadence can no longer be evaluated: {error}",
                        )
                        continue
                    pending: list[Fire] = []
                    for draft in decision.fires:
                        fire_row = await conn.fetchrow(
                            _INSERT_FIRE,
                            schedule.owner_id,
                            schedule.schedule_id,
                            str(uuid.uuid4()),
                            draft.slot,
                            str(draft.state),
                            draft.reason,
                            draft.missed_count,
                            draft.last_slot,
                            now,
                            str(FireOrigin.CLOCK),
                            None,
                        )
                        if fire_row is not None and draft.state is FireState.PENDING:
                            pending.append(_fire_from_row(fire_row))
                    if schedule.check is None:
                        advanced = await conn.fetchrow(
                            _ADVANCE,
                            schedule.owner_id,
                            schedule.schedule_id,
                            decision.next_fire_at,
                            now,
                        )
                    else:
                        advanced = await conn.fetchrow(
                            _ADVANCE_FOR_CHECK,
                            schedule.owner_id,
                            schedule.schedule_id,
                            decision.next_fire_at,
                            now,
                            now + check_lease,
                        )
                    await conn.execute(_TRIM_FIRES, schedule.schedule_id, fires_kept)
                    if decision.next_fire_at is None and not pending:
                        # A single time that started nothing waits for its owner to name another.
                        await conn.execute(
                            _PAUSE,
                            schedule.owner_id,
                            schedule.schedule_id,
                            decision.fires[-1].reason or "its time passed without a start",
                        )
                    moved = _schedule_from_row(advanced)
                    due.extend(DueFire(moved, fire) for fire in pending)
                    if schedule.check is not None:
                        checks.append(moved)
            return Claim(len(rows), tuple(due), tuple(checks))

        return await self._run_once(operation)

    async def claim_pending(
        self, now: datetime, *, lease: timedelta, limit: int
    ) -> tuple[DueFire, ...]:
        async def operation(conn: Any) -> tuple[DueFire, ...]:
            async with conn.transaction():
                fires = [
                    _fire_from_row(row)
                    for row in await conn.fetch(_CLAIM_PENDING, now, now - lease, limit)
                ]
                if not fires:
                    return ()
                schedules: dict[tuple[str, str], Schedule] = {}
                for row in await conn.fetch(
                    _SCHEDULES_OF_FIRES,
                    [fire.owner_id for fire in fires],
                    [fire.schedule_id for fire in fires],
                ):
                    try:
                        schedule = _schedule_from_row(row)
                    except ValueError:
                        logger.warning("Schedule %s cannot be read", row["schedule_id"])
                        continue
                    schedules[(schedule.owner_id, schedule.schedule_id)] = schedule
            return tuple(
                DueFire(schedules[(fire.owner_id, fire.schedule_id)], fire)
                for fire in fires
                if (fire.owner_id, fire.schedule_id) in schedules
            )

        return await self._run_once(operation)

    async def insert_fire(
        self,
        schedule: Schedule,
        slot: datetime,
        *,
        origin: FireOrigin,
        input_text: str | None,
        fires_kept: int,
        rate: TriggerRate | None = None,
    ) -> DueFire | None:
        async def operation(conn: Any) -> DueFire | None:
            async with conn.transaction():
                if rate is not None:
                    # The Schedule's row is locked for the count and the write, so two calls cannot
                    # both take the last place, and the count does not depend on how many Fires are kept.
                    locked = await conn.fetchrow(
                        _LOCK_TRIGGERS, schedule.owner_id, schedule.schedule_id
                    )
                    if locked is None:
                        return None
                    recent = sorted(
                        instant
                        for instant in locked["external_triggers"]
                        if instant > slot - rate.window
                    )
                    if len(recent) >= rate.limit:
                        raise ScheduleTriggerLimitError(rate.limit, recent[0] + rate.window - slot)
                    await conn.execute(
                        _KEEP_TRIGGERS, schedule.owner_id, schedule.schedule_id, [*recent, slot]
                    )
                row = await conn.fetchrow(
                    _INSERT_FIRE,
                    schedule.owner_id,
                    schedule.schedule_id,
                    str(uuid.uuid4()),
                    slot,
                    str(FireState.PENDING),
                    None,
                    None,
                    None,
                    slot,
                    str(origin),
                    input_text,
                )
                if row is None:
                    return None
                await conn.execute(_TRIM_FIRES, schedule.schedule_id, fires_kept)
                return DueFire(schedule, _fire_from_row(row))

        return await self._run_once(operation)

    async def record_check(
        self,
        owner_id: str,
        schedule_id: str,
        entry: CheckEntry,
        *,
        fires_kept: int,
        failure_streak: int,
    ) -> CheckRecorded | None:
        async def operation(conn: Any) -> CheckRecorded | None:
            async with conn.transaction():
                row = await conn.fetchrow(
                    _RECORD_CHECK,
                    owner_id,
                    schedule_id,
                    entry.command,
                    entry.at,
                    str(entry.result),
                    entry.note,
                    entry.counted,
                    entry.day,
                    entry.held,
                    entry.seconds,
                    entry.capped,
                )
                if row is None:
                    return None
                schedule = _schedule_from_row(row)
                fire: Fire | None = None
                if entry.event is not None:
                    fire = await self._write_check_fire(
                        conn, schedule, entry, state=FireState.PENDING, text=entry.event
                    )
                paused = False
                if entry.result is CheckResult.FAILED:
                    fire = await self._write_check_fire(
                        conn, schedule, entry, state=FireState.CHECK_FAILED, text=None
                    )
                    if (
                        schedule.state is ScheduleState.ACTIVE
                        and schedule.log.failures >= failure_streak
                    ):
                        paused_row = await conn.fetchrow(
                            _PAUSE_BY_CHECKS,
                            owner_id,
                            schedule_id,
                            f"its check command failed {schedule.log.failures} times in a row; "
                            f"the latest: {entry.note}",
                        )
                        if paused_row is not None:
                            schedule, paused = _schedule_from_row(paused_row), True
                if fire is not None:
                    await conn.execute(_TRIM_FIRES, schedule_id, fires_kept)
                return CheckRecorded(schedule, fire, paused)

        return await self._run_once(operation)

    async def _write_check_fire(
        self,
        conn: Any,
        schedule: Schedule,
        entry: CheckEntry,
        *,
        state: FireState,
        text: str | None,
    ) -> Fire | None:
        """Write a check's Fire at its instant, a microsecond later if that slot is taken."""
        for step in range(5):
            slot = entry.at + timedelta(microseconds=step)
            row = await conn.fetchrow(
                _INSERT_FIRE,
                schedule.owner_id,
                schedule.schedule_id,
                str(uuid.uuid4()),
                slot,
                str(state),
                entry.note if state is FireState.CHECK_FAILED else None,
                None,
                None,
                entry.at,
                str(FireOrigin.CHECK),
                text,
            )
            if row is not None:
                return _fire_from_row(row)
        return None

    async def renew_check_lease(
        self, owner_id: str, schedule_id: str, held: datetime, until: datetime
    ) -> bool:
        async def operation(conn: Any) -> bool:
            return (
                await conn.execute(_RENEW_LEASE, owner_id, schedule_id, held, until)
            ) == "UPDATE 1"

        return await self._run_once(operation)

    async def hold_event(self, owner_id: str, schedule_id: str, text: str, *, at: datetime) -> None:
        async def operation(conn: Any) -> None:
            await conn.execute(_HOLD_EVENT, owner_id, schedule_id, text, at)

        await self._run_once(operation)

    async def has_open_fire(self, owner_id: str, schedule_id: str) -> bool:
        async def operation(conn: Any) -> bool:
            return await conn.fetchrow(_OPEN_FIRE, owner_id, schedule_id) is not None

        return await self._run(operation)

    async def earlier_pending_fire(
        self, owner_id: str, schedule_id: str, before: datetime, *, exclude: str
    ) -> Fire | None:
        async def operation(conn: Any) -> Fire | None:
            row = await conn.fetchrow(_PENDING_BEFORE, owner_id, schedule_id, before, exclude)
            return None if row is None else _fire_from_row(row)

        return await self._run(operation)

    async def record_error(self, owner_id: str, fire_id: str, error: str) -> None:
        async def operation(conn: Any) -> None:
            await conn.execute(_RECORD_ERROR, owner_id, fire_id, error)

        await self._run_once(operation)

    async def touch_fire(self, owner_id: str, fire_id: str) -> None:
        async def operation(conn: Any) -> None:
            await conn.execute(_TOUCH_FIRE, owner_id, fire_id)

        await self._run_once(operation)

    async def finish_fire(
        self,
        owner_id: str,
        fire_id: str,
        *,
        expected: Sequence[FireState],
        state: FireState,
        reason: str | None = None,
        run_id: str | None = None,
        conversation_id: str | None = None,
        pause_reason: str | None = None,
        failure_streak: int,
    ) -> Fire | None:
        async def operation(conn: Any) -> Fire | None:
            async with conn.transaction():
                head = await conn.fetchrow(_FIRE_SCHEDULE, owner_id, fire_id)
                if head is None:
                    return None
                locked = await conn.fetchrow(_LOCK_SCHEDULE, owner_id, str(head["schedule_id"]))
                if locked is None:
                    return None
                row = await conn.fetchrow(
                    _FINISH_FIRE,
                    owner_id,
                    fire_id,
                    str(state),
                    reason,
                    run_id,
                    conversation_id,
                    [str(item) for item in expected],
                )
                if row is None:
                    return None
                fire = _fire_from_row(row)
                if conversation_id is not None:
                    await conn.execute(
                        _KEEP_CONVERSATION, owner_id, fire.schedule_id, conversation_id
                    )
                active = str(locked["state"]) == ScheduleState.ACTIVE
                if (
                    active
                    and locked["run_at"] is not None
                    and locked["next_fire_at"] is None
                    and not fire.manual
                    and FireState.PENDING in expected
                ):
                    # A single time's own Fire was decided: it is done only if a Run started, and
                    # otherwise waits, paused, for its owner to name another time.
                    if state is FireState.STARTED:
                        await conn.execute(_COMPLETE, owner_id, fire.schedule_id)
                    else:
                        await conn.execute(
                            _PAUSE, owner_id, fire.schedule_id, fire.reason or str(state)
                        )
                    active = False
                if active and _ended_badly(fire):
                    await self._pause_for_failure(
                        conn,
                        fire,
                        locked["resumed_at"],
                        pause_reason=pause_reason,
                        failure_streak=failure_streak,
                    )
                return fire

        return await self._run_once(operation)

    async def _pause_for_failure(
        self,
        conn: Any,
        fire: Fire,
        resumed_at: datetime | None,
        *,
        pause_reason: str | None,
        failure_streak: int,
    ) -> None:
        """Pause the Fire's active Schedule when this bad ending calls for it. Its row is locked."""
        reason = pause_reason
        if reason is None:
            outcomes = [
                FireState(str(row["state"]))
                for row in await conn.fetch(
                    _RECENT_OUTCOMES,
                    fire.owner_id,
                    fire.schedule_id,
                    resumed_at,
                    [str(item) for item in STREAK_STATES],
                    failure_streak,
                )
            ]
            if not failure_streak_reached(outcomes, failure_streak):
                return
            reason = f"the last {failure_streak} fires failed or were refused; the latest: " + (
                fire.reason or str(fire.state)
            )
        await conn.execute(_PAUSE, fire.owner_id, fire.schedule_id, reason)

    async def fire_for_run(self, owner_id: str, run_id: str) -> Fire | None:
        async def operation(conn: Any) -> Fire | None:
            row = await conn.fetchrow(_FIRE_FOR_RUN, owner_id, run_id)
            return None if row is None else _fire_from_row(row)

        return await self._run(operation)

    async def get_fire(self, owner_id: str, fire_id: str) -> Fire | None:
        async def operation(conn: Any) -> Fire | None:
            row = await conn.fetchrow(_GET_FIRE, owner_id, fire_id)
            return None if row is None else _fire_from_row(row)

        return await self._run(operation)

    async def record_flag(self, owner_id: str, fire_id: str, message: str) -> None:
        async def operation(conn: Any) -> None:
            await conn.execute(_RECORD_FLAG, owner_id, fire_id, message)

        await self._run(operation)

    async def record_plan(self, owner_id: str, fire_id: str, plan: FirePlan) -> None:
        async def operation(conn: Any) -> None:
            await conn.execute(_RECORD_PLAN, owner_id, fire_id, plan.kind, plan.at, plan.reason)

        await self._run(operation)

    async def previous_fire(self, owner_id: str, schedule_id: str, before: datetime) -> Fire | None:
        async def operation(conn: Any) -> Fire | None:
            row = await conn.fetchrow(_PREVIOUS_FIRE, owner_id, schedule_id, before)
            return None if row is None else _fire_from_row(row)

        return await self._run(operation)

    async def unsettled_fires(self, *, older_than: datetime, limit: int) -> tuple[Fire, ...]:
        async def operation(conn: Any) -> tuple[Fire, ...]:
            rows = await conn.fetch(_UNSETTLED_FIRES, older_than, limit)
            return tuple(_fire_from_row(row) for row in rows)

        return await self._run(operation)

    async def list_fires(
        self, owner_id: str, schedule_id: str, *, limit: int, before: datetime | None = None
    ) -> tuple[Fire, ...] | None:
        async def operation(conn: Any) -> tuple[Fire, ...] | None:
            if await conn.fetchrow(_SELECT_ONE, owner_id, schedule_id) is None:
                return None
            rows = await conn.fetch(_LIST_FIRES, owner_id, schedule_id, limit, before)
            return tuple(_fire_from_row(row) for row in rows)

        return await self._run(operation)

    async def spent_tokens(self, owner_id: str, schedule_id: str, *, since: datetime) -> int:
        async def operation(conn: Any) -> int:
            total = 0
            unstated: list[Any] = []
            for row in await conn.fetch(_SPENT_RUNS, owner_id, schedule_id, since):
                tokens = _usage_tokens(row["usage"])
                if tokens is None:
                    unstated.append(row["run_id"])
                else:
                    total += tokens
            if unstated:
                for row in await conn.fetch(_RUN_CALL_USAGE, owner_id, unstated):
                    total += _usage_tokens(row["usage"]) or 0
            return total

        return await self._run(operation)


#: The Run working in a Session, if one is, and the files a lane has committed: what a check reads of a
#: conversation before it runs a command in its workspace, and again before it keeps anything.
_SESSION_ACTIVE_RUN = """
SELECT active_run_id::text FROM dlightrag_session_work_heads
WHERE owner_id = $1 AND session_id = $2::uuid
"""

_LANE_HEAD = """
SELECT head_run_id::text, manifest_digest FROM dlightrag_session_workspace_heads
WHERE owner_id = $1 AND session_id = $2::uuid AND lane_id = $3
"""


class PGSessionWork(PostgresOperationRunner):
    """What a Schedule's check reads of a Session: the Run working in it and a lane's head."""

    def __init__(self, *, pool: ConnectionPool | None = None) -> None:
        super().__init__(pool=pool)

    async def active_run(self, owner_id: str, session_id: str) -> str | None:
        async def operation(conn: Any) -> str | None:
            value = await conn.fetchval(_SESSION_ACTIVE_RUN, owner_id, session_id)
            return None if value is None else str(value)

        return await self._run(operation)

    async def head(self, owner_id: str, session_id: str, lane_id: str) -> tuple[str, str] | None:
        async def operation(conn: Any) -> tuple[str, str] | None:
            row = await conn.fetchrow(_LANE_HEAD, owner_id, session_id, lane_id)
            return None if row is None else (str(row["head_run_id"]), str(row["manifest_digest"]))

        return await self._run(operation)


def _ended_badly(fire: Fire) -> bool:
    """Whether this ending counts against the Schedule: a failure, a refusal, or an error that ran out the time."""
    return fire.state in (FireState.FAILED, FireState.REFUSED) or (
        fire.state is FireState.MISSED and fire.last_error is not None
    )


usage_tokens = _usage_tokens

__all__ = [
    "SCHEDULES_DDL",
    "SCHEDULES_SCHEMA_TABLES",
    "SCHEDULE_INDEXES",
    "PGScheduleStore",
    "PGSessionWork",
    "usage_tokens",
]
