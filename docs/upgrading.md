# Upgrading A Deployment That Keeps Its Data

For a database created by DlightRAG `v4.0.0`, or by DlightRAG's `main` of 2026-12-05, or later. This is what
changed since: the settings that are gone, what clients and owners meet, and the statements that bring the
database to this release. A development deployment resets instead
([Full Development Reset](operations.md#full-development-reset)).

An older database, that of DlightRAG `v1.1.4` or earlier included, has no way up. Its migration ledger names
versions this release does not declare, or its tables are older than the first statement below, and a writer
refuses it at start. Take what must be kept out of it with the release that made it, then reset. One on
PostgreSQL 18 is also in another volume: rebuilding the image starts an empty PostgreSQL 19 beside it.

## The Order

1. Take a [backup](operations.md#backup-and-moving-to-another-machine).
2. Stop accepting Answer Runs and let every queued and running one settle (a drain).
3. Stop every process of the old release. A column dropped under a running one makes its next insert fail.
4. Run the [statements](#the-statements) the database lacks, in the order given. A writer and the readers
   refuse at start a database that lacks a table, column, index or constraint, or keeps a column an insert would
   have to fill, and name it. They compare constraints by name, not by what a check says: a database whose check
   is the old one starts, and the first write the old check forbids fails. So run every statement that applies.
5. Rebuild the PostgreSQL image and recreate its container ([extensions](#the-extensions)).
6. Remove what this release no longer reads from `config.yaml`, `.env` and the service environment
   ([settings](#settings-that-are-gone)). A process that still has one refuses to start and names it.
7. Start this release, a writer before readers, with `docker compose up -d --build`. The application
   image holds the Playwright client and the pool image its server, so both are rebuilt and the pool
   recreated in the same `up` ([Agent Browser Pool](operations.md#agent-browser-pool)). A build leaves
   the image before it without a name; `docker image prune` removes those no container uses.

## Settings That Are Gone

- Under `storage.lightrag`: `vector_storage`, `graph_storage`, `kv_storage`, `doc_status_storage`,
  `milvus_uri`, `milvus_token`, `milvus_db_name` and `vector_db_kwargs`, and their environment
  variables `DLIGHTRAG_STORAGE__LIGHTRAG__<KEY>` (with the nested forms of `VECTOR_DB_KWARGS`).
- The `milvus` extra: install without it.
- `schedules.principal_max_age_days` and its variable. The age is the Runtime Policy `standing` now
  ([Configuration](configuration.md), [ADR 0042](adr/0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)),
  written once the service is up (`PUT /web/api/runtime-policies/standing`, or Settings, Runtime
  policies); until then it is the default, 30 days. Past it nothing is paused for good: a Schedule's
  Fire is skipped with its reason and its owner told once, queued words and a woken turn wait, and a
  goal round is not started, which blocks the goal until its owner resumes it.

`vector_db_kwargs` had one option that did anything, `cosine_better_than_threshold`: set
`corpus.retrieval.vector_cosine_threshold` (`DLIGHTRAG_CORPUS__RETRIEVAL__VECTOR_COSINE_THRESHOLD`,
from 0 up to but not including 1, `0.2` by default) to the same value. It is read when LightRAG is
built, so a change takes a restart.

A browser pool whose members are all headed (`answer.agent.browser.headed_endpoints` naming every one
of `endpoints`) is refused at start: leave one of `endpoints` out of it.

## What A Client Or An Owner Meets

- **A DeepSeek role that says `structured_output: json_object`** asks only for valid JSON, with the
  reply's schema written into the prompt and nothing holding the reply to it. Publish it with `auto`
  (Settings, Models, or `dlightrag-models apply`), and its replies are held to their schema at
  DeepSeek's `/beta` address ([Structured Output](configuration.md#structured-output)).
- **A Run still queued or running at the upgrade** carries an Agent Plan of schema version 3. It fails
  as `incompatible_answer_run` when claimed, before any effect; its conversation is unharmed and the
  next Run on it works. A goal whose round it was is `blocked` until its owner resumes it, and a
  Schedule's Fire that started it records `failed`, counts toward `schedules.failure_streak` and
  notifies its owner.
- **A submission sent again with the idempotency key it had before the upgrade** is a conflict, not a
  replay (HTTP 409 on the Web, an idempotency conflict on REST): the request's fingerprint named its
  mode. A new key is a new turn.
- **A request that names `mode`** is refused where unknown fields are (REST, the Web's JSON and
  Schedule `POST` and `PATCH` answer 422, MCP rejects the call) and ignored where they are not (the
  Web's multipart form, the Agent's Schedule tools). An evidence image no longer carries
  `answer_image_sent`.
- **A Schedule that ran in the `fast` mode** runs the whole agent from its next Fire: it costs more, may
  reach `max_tokens_per_day` or the daily limit sooner, a `same_conversation` turn that tells its owner
  nothing is folded as a quiet one, and its Run may call `flag_for_owner`.
- **An Answer Run's progress phase**: `preparing` was `planning`, `working` was `researching`;
  `generating` stays, and a Retrieval Run keeps `planning` and `searching`.
- **Error kinds** are lower snake case on a refused request, on a Run's failure and as the `kind` of its
  terminal `error` event. Ten changed:

  | Before | Now |
  | --- | --- |
  | `CURRENT_IMAGES_UNSUPPORTED` | `current_images_unsupported` |
  | `CURRENT_IMAGE_LIMIT_EXCEEDED` | `current_image_limit_exceeded` |
  | `ANSWER_IMAGE_CAPABILITY_UNKNOWN` | `answer_image_capability_unknown` |
  | `ANSWER_INPUT_OVERFLOW` | `answer_input_overflow` |
  | `ANSWER_RESOURCE_INVALID` | `answer_resource_invalid` |
  | `UNSUPPORTED_ATTACHMENT_TYPE` | `unsupported_attachment_type` |
  | `ANSWER_OUTPUT_TRUNCATED` | `answer_output_truncated` |
  | `ANSWER_CONTEXT_OVERFLOW` | `answer_context_overflow` |
  | `ANSWER_COMPACTION_FAILED` | `answer_compaction_failed` |
  | `ANSWER_STREAM_FAILED` | `answer_stream_failed` |

- **An automatic Run of an old conversation** (a queued turn, a goal's round, a turn a message woke)
  waits for one person's turn in it, since a Run the old release accepted recorded no Runtime
  Policy values ([statement](#runtime-policy-values-in-a-runs-accepted-input)).
- **An empty or blank `timezone`** is no zone on REST and MCP, where it was refused. The Web leaves out
  a zone name the server does not know and states UTC, where it answered 422.
- **`GET /health`** has no `storage` object. A retrieval's `trace` has no `visibility_strategy` and
  `visibility_dropped`; `visibility_shortfall` stays.
- **The trace export** (schema 6) marks a Fast turn of the old release only by its step's
  `payload.call.answer_shape` (`fast`; `research` on an agent step); no step of this release states one.
- **Anthropic endpoints that keep a cache entry an hour** (Anthropic's own API, Claude Platform on AWS,
  Amazon Bedrock's `bedrock-mantle`, Microsoft Foundry) are asked for an hour where it was five minutes:
  a write costs 2 times the input price instead of 1.25, and a request after a pause of up to an hour
  reads the prefix it would have written again. Each live conversation writes its prefix once more on its
  first turn ([Observability](observability.md#reading-the-prompt-cache)).
- **Seldom-used tools are loaded when wanted** ([ADR 0137](adr/0137-seldom-used-tools-are-listed-by-name-and-loaded-when-wanted.md)) where the
  model can: there is nothing to do. Before going back to an earlier release, let the Runs that are
  going on end.

## Vectors That Were Kept In Milvus

The product depends on PostgreSQL alone. A deployment that selected `MilvusVectorDBStorage` has its
chunks, graph and document status in PostgreSQL and none of its vectors. Between steps 6 and 7:

1. Start one writer with the new configuration and stop it. It creates the vector tables, empty and
   workspace-partitioned.
2. For each workspace, with every writer stopped, run `dlightrag-rebuild-vdb --target all --yes`
   ([Offline Vector Storage Rebuild](operations.md#offline-vector-storage-rebuild)). It embeds every
   chunk, entity and relationship again with the published Model Bindings' embedding.
3. Start the services. Retrieval finds nothing through a workspace's vectors until its rebuild is done.

DlightRAG never created or dropped anything in Milvus; the collections stay until you remove them.


## The Statements

Each is for a database that lacks what it changes, and is run once, in the order given.


### Profile Memory's scope

Every existing record has no scope and is recalled as before
([ADR 0045](adr/0045-profile-memory-is-maintained-per-session-and-owned-across-them.md)):

```sql
ALTER TABLE dlightrag_memory_records ADD COLUMN IF NOT EXISTS scope TEXT;
```

### Schedules and their Fires

[ADR 0007](adr/0007-unified-durable-runs-and-execution-lanes.md) §3. A Fire keeps the line its Run told
its owner and what it decided of the Schedule's next look:

```sql
BEGIN;
ALTER TABLE dlightrag_schedule_fires ADD COLUMN IF NOT EXISTS flag_message TEXT;
ALTER TABLE dlightrag_schedule_fires
    ADD CONSTRAINT dlightrag_schedule_fires_flag_check
    CHECK (flag_message IS NULL OR char_length(flag_message) BETWEEN 1 AND 200);
ALTER TABLE dlightrag_schedules ADD COLUMN IF NOT EXISTS change_reason TEXT;
ALTER TABLE dlightrag_schedules
    ADD CONSTRAINT dlightrag_schedules_change_reason_check
    CHECK (change_reason IS NULL OR char_length(change_reason) BETWEEN 1 AND 200);
ALTER TABLE dlightrag_schedule_fires
    ADD COLUMN IF NOT EXISTS plan_kind   TEXT,
    ADD COLUMN IF NOT EXISTS plan_at     TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS plan_reason TEXT;
ALTER TABLE dlightrag_schedule_fires
    ADD CONSTRAINT dlightrag_schedule_fires_plan_check
    CHECK ((plan_kind IS NULL) = (plan_reason IS NULL)
           AND (plan_kind IS NULL OR plan_kind IN ('next', 'recurrence', 'paused', 'ended'))
           AND (plan_reason IS NULL OR char_length(plan_reason) BETWEEN 1 AND 200));
COMMIT;
```

A Schedule gains a check command and the record of its checks, and a Fire what started it (`origin`, in
place of the boolean `manual`: a Fire the owner asked for becomes `manual`, every other `clock`):

```sql
BEGIN;
ALTER TABLE dlightrag_schedules
    ADD COLUMN IF NOT EXISTS check_command     TEXT,
    ADD COLUMN IF NOT EXISTS check_failures    INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS check_at          TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS check_result      TEXT,
    ADD COLUMN IF NOT EXISTS check_note        TEXT,
    ADD COLUMN IF NOT EXISTS check_day         DATE,
    ADD COLUMN IF NOT EXISTS check_count       INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS check_held        TEXT,
    ADD COLUMN IF NOT EXISTS check_held_at     TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS check_lease_until TIMESTAMPTZ;
ALTER TABLE dlightrag_schedules
    ADD CONSTRAINT dlightrag_schedules_check_command_check
    CHECK (check_command IS NULL
           OR (char_length(check_command) BETWEEN 1 AND 2000
               AND target = 'same_conversation' AND mode = 'research'
               AND cron IS NOT NULL AND goal_max_rounds IS NULL));
ALTER TABLE dlightrag_schedules
    ADD CONSTRAINT dlightrag_schedules_check_log_check
    CHECK (check_failures >= 0 AND check_count >= 0
           AND (check_result IS NULL
                OR check_result IN ('quiet', 'started', 'held', 'failed', 'skipped'))
           AND (check_note IS NULL OR char_length(check_note) <= 2000)
           AND (check_held IS NULL OR char_length(check_held) <= 16000));
ALTER TABLE dlightrag_schedule_fires
    ADD COLUMN IF NOT EXISTS origin     TEXT NOT NULL DEFAULT 'clock',
    ADD COLUMN IF NOT EXISTS input_text TEXT;
UPDATE dlightrag_schedule_fires SET origin = 'manual' WHERE manual;
ALTER TABLE dlightrag_schedule_fires DROP COLUMN manual;
ALTER TABLE dlightrag_schedule_fires
    ADD CONSTRAINT dlightrag_schedule_fires_origin_check
    CHECK (origin IN ('clock', 'manual', 'external', 'check')),
    ADD CONSTRAINT dlightrag_schedule_fires_input_check
    CHECK (input_text IS NULL OR char_length(input_text) BETWEEN 1 AND 16000);
ALTER TABLE dlightrag_schedule_fires DROP CONSTRAINT dlightrag_schedule_fires_state_check;
ALTER TABLE dlightrag_schedule_fires
    ADD CONSTRAINT dlightrag_schedule_fires_state_check
    CHECK (state IN ('pending', 'started', 'succeeded', 'failed', 'cancelled', 'refused',
                     'skipped_busy', 'skipped_limit', 'missed', 'check_failed'));
ALTER TABLE dlightrag_schedule_fires DROP CONSTRAINT dlightrag_schedule_fires_plan_check;
ALTER TABLE dlightrag_schedule_fires
    ADD CONSTRAINT dlightrag_schedule_fires_plan_check
    CHECK ((plan_kind IS NULL) = (plan_reason IS NULL)
           AND (plan_kind IS NULL
                OR plan_kind IN ('next', 'recurrence', 'paused', 'ended', 'check'))
           AND (plan_reason IS NULL OR char_length(plan_reason) BETWEEN 1 AND 200));
COMMIT;
```

It gains the sandbox time its checks use and its record of outside calls; a pause reason longer than
500 characters is cut to them:

```sql
BEGIN;
ALTER TABLE dlightrag_schedules
    ADD COLUMN IF NOT EXISTS check_seconds     INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS check_capped_day  DATE,
    ADD COLUMN IF NOT EXISTS check_paused      BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS external_triggers TIMESTAMPTZ[] NOT NULL DEFAULT '{}';
ALTER TABLE dlightrag_schedules DROP CONSTRAINT dlightrag_schedules_check_log_check;
ALTER TABLE dlightrag_schedules
    ADD CONSTRAINT dlightrag_schedules_check_log_check
    CHECK (check_failures >= 0 AND check_count >= 0 AND check_seconds >= 0
           AND (check_result IS NULL
                OR check_result IN ('quiet', 'started', 'held', 'failed', 'skipped'))
           AND (check_note IS NULL OR char_length(check_note) <= 2000)
           AND (check_held IS NULL OR char_length(check_held) <= 16000));
UPDATE dlightrag_schedules SET pause_reason = left(pause_reason, 500)
    WHERE char_length(pause_reason) > 500;
ALTER TABLE dlightrag_schedules
    ADD CONSTRAINT dlightrag_schedules_pause_reason_check
    CHECK (pause_reason IS NULL OR char_length(pause_reason) <= 500),
    ADD CONSTRAINT dlightrag_schedules_triggers_check
    CHECK (cardinality(external_triggers) <= 100);
ALTER TABLE dlightrag_schedule_fires DROP CONSTRAINT dlightrag_schedule_fires_plan_check;
ALTER TABLE dlightrag_schedule_fires
    ADD CONSTRAINT dlightrag_schedule_fires_plan_check
    CHECK ((plan_kind IS NULL) = (plan_reason IS NULL)
           AND (plan_kind IS NULL
                OR plan_kind IN ('next', 'recurrence', 'paused', 'ended', 'check', 'watch'))
           AND (plan_reason IS NULL OR char_length(plan_reason) BETWEEN 1 AND 200));
COMMIT;
```

### Messages between an owner's conversations

[ADR 0019](adr/0019-turn-accurate-forking-and-the-carry-point.md). No existing conversation has one:

```sql
BEGIN;
CREATE TABLE IF NOT EXISTS web_conversation_messages (
    principal_id TEXT NOT NULL,
    conversation_id UUID NOT NULL,
    message_id UUID NOT NULL,
    sequence BIGINT NOT NULL,
    direction TEXT NOT NULL,
    other_conversation_id UUID,
    other_title TEXT,
    sender_run_id UUID,
    body TEXT NOT NULL,
    wake BOOLEAN NOT NULL,
    chain_step INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (principal_id, conversation_id, message_id),
    UNIQUE (principal_id, conversation_id, sequence),
    FOREIGN KEY (principal_id, conversation_id)
      REFERENCES web_conversations (principal_id, conversation_id)
      ON DELETE CASCADE,
    CONSTRAINT web_conversation_messages_direction_check
      CHECK (direction IN ('received', 'sent')),
    CONSTRAINT web_conversation_messages_body_check
      CHECK (char_length(body) BETWEEN 1 AND 20000),
    CONSTRAINT web_conversation_messages_step_check CHECK (chain_step >= 0)
);
CREATE INDEX IF NOT EXISTS idx_web_conversation_messages_wake
    ON web_conversation_messages (principal_id, created_at DESC)
    WHERE wake AND direction = 'received';
COMMIT;
```

### Runtime Policy values in a Run's accepted input

Optional, and no structure changes. A conversation whose newest Run recorded no policy values starts
nothing on its own until a person's turn in it records them
([ADR 0042](adr/0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)). A deployment
whose policies have no targeted rules, only defaults, and which has no access rules can write the
defaults (the built-in ones below) into every such conversation's newest Run:

```sql
UPDATE dlightrag_runs AS run SET accepted_input_json = jsonb_set(
    run.accepted_input_json, '{policies}',
    COALESCE(run.accepted_input_json -> 'policies',
             '{"effort_ceiling": "max", "active_run_limit": null, "sandbox_egress": "open"}'::jsonb)
    || '{"standing": {}}'::jsonb)
FROM web_conversation_turns AS turn
WHERE turn.principal_id = run.owner_id AND turn.answer_run_id = run.run_id
  AND turn.turn_number = (
      SELECT max(newest.turn_number) FROM web_conversation_turns AS newest
      WHERE newest.principal_id = turn.principal_id AND newest.conversation_id = turn.conversation_id
  )
  AND run.accepted_input_json IS NOT NULL
  AND jsonb_typeof(run.accepted_input_json #> '{policies,standing}') IS DISTINCT FROM 'object';
```

With rules, that statement would give a rule's group the default: leave those conversations to their
next person's turn, or write one Run's values by hand:

```sql
UPDATE dlightrag_runs SET accepted_input_json = jsonb_set(
    accepted_input_json, '{policies}',
    '{"effort_ceiling": "max", "active_run_limit": null, "sandbox_egress": "open",
      "standing": {"auth_mode": "jwt", "claims": {"groups": ["finance"]},
                   "confirmed_at": "2026-12-19T09:00:00+00:00"}}'::jsonb)
WHERE owner_id = '<owner id>' AND run_id = '<the conversation''s newest Run>';
```

### Which messages a turn read

The second statement gives each turn the messages between the turn before it and itself, so none is
shown twice:

```sql
BEGIN;
ALTER TABLE web_conversation_turns ADD COLUMN IF NOT EXISTS messages_read_through BIGINT;
UPDATE web_conversation_turns AS turn SET messages_read_through = window_of.through
FROM (
    SELECT t.principal_id, t.conversation_id, t.turn_number, max(m.sequence) AS through
    FROM web_conversation_turns AS t
    JOIN web_conversation_messages AS m
      ON m.principal_id = t.principal_id AND m.conversation_id = t.conversation_id
     AND m.direction = 'received' AND m.sequence < t.turn_number
     AND m.sequence > COALESCE((
         SELECT max(earlier.turn_number) FROM web_conversation_turns AS earlier
         WHERE earlier.principal_id = t.principal_id AND earlier.conversation_id = t.conversation_id
           AND earlier.turn_number < t.turn_number), 0)
    GROUP BY t.principal_id, t.conversation_id, t.turn_number
) AS window_of
WHERE turn.principal_id = window_of.principal_id AND turn.conversation_id = window_of.conversation_id
  AND turn.turn_number = window_of.turn_number AND turn.messages_read_through IS NULL;
COMMIT;
```

### Independent Schedules

Every existing Schedule stays not independent:

```sql
BEGIN;
ALTER TABLE dlightrag_schedules ADD COLUMN IF NOT EXISTS independent BOOLEAN NOT NULL DEFAULT FALSE;
COMMIT;
```

### Quiet turns

The second statement marks the clock's turns whose Fire carries no line for the owner:

```sql
BEGIN;
ALTER TABLE web_conversation_turns ADD COLUMN IF NOT EXISTS quiet BOOLEAN NOT NULL DEFAULT FALSE;
UPDATE web_conversation_turns AS turn SET quiet = TRUE
FROM dlightrag_runs AS run, dlightrag_schedule_fires AS fire, dlightrag_schedules AS schedule
WHERE run.owner_id = turn.principal_id AND run.run_id = turn.answer_run_id AND run.status = 'succeeded'
  AND fire.owner_id = turn.principal_id AND fire.run_id = turn.answer_run_id
  AND fire.origin = 'clock' AND fire.flag_message IS NULL
  AND schedule.owner_id = fire.owner_id AND schedule.schedule_id = fire.schedule_id
  AND schedule.target = 'same_conversation' AND schedule.mode = 'research'
  AND schedule.goal_max_rounds IS NULL;
COMMIT;
```

### The modes go

It drops the modes of the routing row and of the Schedule, and states the two checks that named them
without them. It follows the Schedule statements above:

```sql
BEGIN;

-- What an Answer Run records of where it runs holds no mode: not the one it was asked for, the ones
-- it might resolve to, or the one it did.
ALTER TABLE dlightrag_answer_run_routing
    DROP CONSTRAINT dlightrag_answer_run_routing_requested_check,
    DROP CONSTRAINT dlightrag_answer_run_routing_valid_check,
    DROP CONSTRAINT dlightrag_answer_run_routing_resolved_check,
    DROP COLUMN requested_mode,
    DROP COLUMN valid_modes,
    DROP COLUMN resolved_mode;

-- A Schedule has no mode: the two checks that named it are stated without it. A Schedule that ran in
-- the removed mode is an ordinary Schedule from here on.
ALTER TABLE dlightrag_schedules
    DROP CONSTRAINT dlightrag_schedules_mode_check,
    DROP CONSTRAINT dlightrag_schedules_goal_check,
    DROP CONSTRAINT dlightrag_schedules_check_command_check,
    DROP COLUMN mode;
ALTER TABLE dlightrag_schedules
    ADD CONSTRAINT dlightrag_schedules_goal_check
        CHECK (goal_max_rounds IS NULL OR goal_max_rounds >= 1),
    ADD CONSTRAINT dlightrag_schedules_check_command_check
        CHECK (check_command IS NULL
               OR (char_length(check_command) BETWEEN 1 AND 2000
                   AND target = 'same_conversation'
                   AND cron IS NOT NULL AND goal_max_rounds IS NULL));

COMMIT;
```

### The error kinds

The old names are converted exactly, and run again the statements change nothing. The Run comes first:
a trigger compares its `error` event with it. A database with no `dlightrag_notices` yet (the writer makes
that table when it starts) takes the block without its statement on it.

```sql
BEGIN;

CREATE TEMPORARY TABLE error_kind_respelling (
    old_kind TEXT PRIMARY KEY,
    new_kind TEXT NOT NULL
) ON COMMIT DROP;
INSERT INTO error_kind_respelling (old_kind, new_kind) VALUES
    ('CURRENT_IMAGES_UNSUPPORTED', 'current_images_unsupported'),
    ('CURRENT_IMAGE_LIMIT_EXCEEDED', 'current_image_limit_exceeded'),
    ('ANSWER_IMAGE_CAPABILITY_UNKNOWN', 'answer_image_capability_unknown'),
    ('ANSWER_INPUT_OVERFLOW', 'answer_input_overflow'),
    ('UNSUPPORTED_RESOURCE_CAPABILITY', 'unsupported_resource_capability'),
    ('ANSWER_RESOURCE_INVALID', 'answer_resource_invalid'),
    ('UNSUPPORTED_ATTACHMENT_TYPE', 'unsupported_attachment_type'),
    ('ANSWER_OUTPUT_TRUNCATED', 'answer_output_truncated'),
    ('ANSWER_CONTEXT_OVERFLOW', 'answer_context_overflow'),
    ('ANSWER_COMPACTION_FAILED', 'answer_compaction_failed'),
    ('ANSWER_STREAM_FAILED', 'answer_stream_failed');

-- The Run first: the trigger on its events compares an error event with it.
UPDATE dlightrag_runs AS run
SET error_kind = respelled.new_kind
FROM error_kind_respelling AS respelled
WHERE run.error_kind = respelled.old_kind;

UPDATE dlightrag_run_events AS event
SET payload = jsonb_set(event.payload, '{kind}', to_jsonb(respelled.new_kind))
FROM error_kind_respelling AS respelled
WHERE event.event_type = 'error' AND event.payload ->> 'kind' = respelled.old_kind;

UPDATE dlightrag_notices AS notice
SET params = jsonb_set(notice.params, '{error_kind}', to_jsonb(respelled.new_kind))
FROM error_kind_respelling AS respelled
WHERE notice.type = 'schedule.fire_failed' AND notice.params ->> 'error_kind' = respelled.old_kind;

UPDATE dlightrag_schedule_fires AS fire
SET reason = respelled.new_kind || substr(fire.reason, length(respelled.old_kind) + 1)
FROM error_kind_respelling AS respelled
WHERE fire.state = 'failed'
  AND (fire.reason = respelled.old_kind OR starts_with(fire.reason, respelled.old_kind || ' '));

UPDATE dlightrag_answer_goals AS goal
SET blocked_reason = 'the goal round failed (' || respelled.new_kind || ')'
        || substr(goal.blocked_reason, length('the goal round failed (' || respelled.old_kind || ')') + 1)
FROM error_kind_respelling AS respelled
WHERE starts_with(goal.blocked_reason, 'the goal round failed (' || respelled.old_kind || ')');

COMMIT;
```

A database that skips this still starts, and the Web shows a Run whose kind it does not know by its
message. Left as written: the immutable Entries of a Session, a failed Run's `error_message` (two image
refusals begin with an upper-case bracketed tag) and the observing stack's spans, which age out with its
TTL (a saved filter there that names an old kind must follow).

### The history of Runtime Policy changes

`previous` is the document a change replaced, and `value` what it wrote, or `NULL` where it restored the
default. The table is the deployment's and not an owner's, so an owner's export and erasure leave it:

```sql
CREATE TABLE IF NOT EXISTS dlightrag_runtime_policy_changes (
    change_id  BIGINT      GENERATED ALWAYS AS IDENTITY,
    key        TEXT        NOT NULL,
    changed_at TIMESTAMPTZ NOT NULL,
    changed_by TEXT        NOT NULL,
    previous   JSONB,
    value      JSONB,
    PRIMARY KEY (change_id),
    CONSTRAINT dlightrag_runtime_policy_changes_key_check CHECK (length(key) BETWEEN 1 AND 64),
    CONSTRAINT dlightrag_runtime_policy_changes_previous_check
        CHECK (previous IS NULL OR jsonb_typeof(previous) = 'object'),
    CONSTRAINT dlightrag_runtime_policy_changes_value_check
        CHECK (value IS NULL OR jsonb_typeof(value) = 'object')
);
```

A table an earlier build of this release made with `value` not null is altered:

```sql
BEGIN;
ALTER TABLE dlightrag_runtime_policy_changes ALTER COLUMN value DROP NOT NULL;
ALTER TABLE dlightrag_runtime_policy_changes DROP CONSTRAINT dlightrag_runtime_policy_changes_value_check;
ALTER TABLE dlightrag_runtime_policy_changes
    ADD CONSTRAINT dlightrag_runtime_policy_changes_value_check
    CHECK (value IS NULL OR jsonb_typeof(value) = 'object');
COMMIT;
```

### What waits in a conversation

Words queued and rounds held keep what their person was under, and a conversation when its oldest wake
began to wait; the last statement fills that from the messages that wait. Rows from before have no
`policies` and are accepted under the conversation's record alone:

```sql
BEGIN;
ALTER TABLE web_conversations
    ADD COLUMN IF NOT EXISTS wake_since TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS refused_run_id UUID,
    ADD COLUMN IF NOT EXISTS refused_under TEXT;
CREATE INDEX IF NOT EXISTS idx_web_conversations_wake_waiting
    ON web_conversations (principal_id, wake_since, conversation_id) WHERE wake_since IS NOT NULL;
ALTER TABLE web_conversation_queue
    ADD COLUMN IF NOT EXISTS policies JSONB,
    ADD CONSTRAINT web_conversation_queue_policies_check
    CHECK (policies IS NULL OR jsonb_typeof(policies) = 'object');
ALTER TABLE web_conversation_goal_rounds
    ADD COLUMN IF NOT EXISTS policies JSONB,
    ADD COLUMN IF NOT EXISTS timezone TEXT,
    ADD CONSTRAINT web_conversation_goal_rounds_policies_check
    CHECK (policies IS NULL OR jsonb_typeof(policies) = 'object');
UPDATE web_conversations AS c
SET wake_since = pending.since
FROM (
    SELECT m.principal_id, m.conversation_id, min(m.created_at) AS since
    FROM web_conversation_messages AS m
    WHERE m.direction = 'received' AND m.wake
      AND m.sequence > COALESCE((
          SELECT max(t.turn_number) FROM web_conversation_turns AS t
          WHERE t.principal_id = m.principal_id AND t.conversation_id = m.conversation_id
      ), 0)
      AND NOT COALESCE((
          SELECT COALESCE(run.accepted_input_json, run.prepared_input_json) ->> 'independent' = 'true'
          FROM web_conversation_turns AS turn
          JOIN dlightrag_runs AS run
            ON run.owner_id = turn.principal_id AND run.run_id = turn.answer_run_id
          WHERE turn.principal_id = m.principal_id AND turn.conversation_id = m.conversation_id
          ORDER BY turn.turn_number DESC
          LIMIT 1
      ), FALSE)
    GROUP BY m.principal_id, m.conversation_id
) AS pending
WHERE c.principal_id = pending.principal_id AND c.conversation_id = pending.conversation_id;
COMMIT;
```

### A Fire skipped for an identity nobody confirmed

```sql
BEGIN;
ALTER TABLE dlightrag_schedule_fires DROP CONSTRAINT dlightrag_schedule_fires_state_check;
ALTER TABLE dlightrag_schedule_fires
    ADD CONSTRAINT dlightrag_schedule_fires_state_check
    CHECK (state IN ('pending', 'started', 'succeeded', 'failed', 'cancelled', 'refused',
                     'skipped_busy', 'skipped_limit', 'skipped_standing', 'missed', 'check_failed'));
COMMIT;
```

### Contribution is on until its owner turns it off

An owner who has not chosen contributes
([ADR 0010](adr/0010-separate-run-blob-plane-from-operational-state.md)), and the check no longer wants a moment
beside a permission that was never withdrawn. A stored choice stays as it is:

```sql
BEGIN;
ALTER TABLE dlightrag_privacy_settings ALTER COLUMN contribute SET DEFAULT TRUE;
ALTER TABLE dlightrag_privacy_settings DROP CONSTRAINT dlightrag_privacy_settings_since_check;
ALTER TABLE dlightrag_privacy_settings
    ADD CONSTRAINT dlightrag_privacy_settings_since_check
    CHECK (contribute OR contribute_since IS NULL);
COMMIT;
```

### A connection that only reads

A personal MCP connection may be held to the tools its server marks as read-only, and a Run keeps the choice it began with.
Connections and Runs that exist are not held to it:

```sql
BEGIN;
ALTER TABLE dlightrag_connection_heads
    ADD COLUMN IF NOT EXISTS read_only BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE dlightrag_answer_connection_pins
    ADD COLUMN IF NOT EXISTS read_only BOOLEAN NOT NULL DEFAULT FALSE;
COMMIT;
```

### Run control-plane scaling indexes and human-wait trigger

The `runs` scope adds an incremental migration (`20261227_control_plane_scaling_and_human_wait`)
that a writer applies automatically at start: it adds `evidence_compacted_at` to `dlightrag_runs`,
creates five partial/lookup indexes for sweeps and live goals, rebuilds `idx_dlightrag_runs_claim`
and `idx_dlightrag_runs_cancel_pending` if they still carry their older definitions, and updates
`dlightrag_enforce_run_event_constraints()` so queued human-wait resolutions settle cleanly.

On a busy deployment with a large `dlightrag_runs`, `dlightrag_answer_child_sessions`,
`dlightrag_answer_child_operations`, or `dlightrag_answer_goals` table, apply the column and
indexes online **before** starting the writer (outside a transaction block, since PostgreSQL does
not allow `CONCURRENTLY` inside `BEGIN ... COMMIT`). The writer's migration skips every index that
already carries its new definition:

```sql
ALTER TABLE dlightrag_runs
    ADD COLUMN IF NOT EXISTS evidence_compacted_at TIMESTAMPTZ;

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_dlightrag_runs_evidence_compaction
    ON dlightrag_runs (finished_at)
    WHERE finished_at IS NOT NULL AND evidence_compacted_at IS NULL;

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_dlightrag_answer_child_sessions_child
    ON dlightrag_answer_child_sessions (owner_id, child_session_id);

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_dlightrag_answer_child_sessions_working_state
    ON dlightrag_answer_child_sessions (owner_id, run_id)
    WHERE host_state_json <> '{}'::jsonb;

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_dlightrag_answer_child_operations_working_state
    ON dlightrag_answer_child_operations (owner_id, run_id)
    WHERE outcome_json <> '{}'::jsonb;

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_dlightrag_answer_goals_live_phase
    ON dlightrag_answer_goals (phase)
    WHERE phase IN ('active', 'paused');

-- Rebuild the two changed partial indexes online without dropping coverage first:
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_dlightrag_runs_claim_v2
    ON dlightrag_runs (lane, created_at, run_id)
    WHERE status IN ('queued', 'running');
DROP INDEX CONCURRENTLY IF EXISTS idx_dlightrag_runs_claim;
ALTER INDEX idx_dlightrag_runs_claim_v2 RENAME TO idx_dlightrag_runs_claim;

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_dlightrag_runs_cancel_pending_v2
    ON dlightrag_runs (lease_owner, created_at, run_id)
    WHERE status IN ('queued', 'running') AND cancel_requested_at IS NOT NULL;
DROP INDEX CONCURRENTLY IF EXISTS idx_dlightrag_runs_cancel_pending;
ALTER INDEX idx_dlightrag_runs_cancel_pending_v2 RENAME TO idx_dlightrag_runs_cancel_pending;
```

## The Extensions

The image carries pgvector 1.0.0 and pg_textsearch 1.6.1. A database the previous image created keeps
the SQL objects of pgvector 0.8.7 and pg_textsearch 1.6.0, which the new libraries read as they are. A
writer whose role owns the extensions updates both at its next start
([Updating An Installed Extension](operations.md#updating-an-installed-extension)), so step 1 is all most
deployments need. The others are for one that wants the versions checked before any process starts, an
endpoint whose role does not own the extensions (its writer logs `stays at X while the server carries Y`
and starts), and Profile Memory's own stack, whose setup never updates `pgvector`:

1. Rebuild the image and recreate the container (Profile Memory's own stack takes
   `-f packages/memory/compose.yaml` on both commands):

   ```bash
   docker compose build postgres
   docker compose up -d --no-deps postgres
   ```

2. List the databases, and see in each which extensions it holds (`\dx`):

   ```bash
   docker compose exec -T postgres sh -c 'psql -U "$POSTGRES_USER" -d postgres -Atc "SELECT datname FROM pg_database WHERE datallowconn AND NOT datistemplate"'
   ```

3. In each that has them, run the updates (`-d <name>` for a database other than `POSTGRES_DB`). They
   are independent, and one for an extension the database lacks fails with
   `extension "…" does not exist`:

   ```bash
   docker compose exec -T postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1' <<'SQL'
   ALTER EXTENSION vector UPDATE;
   ALTER EXTENSION pg_textsearch UPDATE;
   SELECT extname, extversion FROM pg_extension WHERE extname IN ('vector', 'pg_textsearch', 'pg_jieba', 'pg_trgm') ORDER BY extname;
   SQL
   ```

   The result reads `pg_textsearch | 1.6.1` and `vector | 1.0.0`. `ALTER EXTENSION pg_textsearch
   UPDATE` needs the library in `shared_preload_libraries`.

Neither needs a `REINDEX`, except for an index an earlier release damaged (a parallel build on a table
with HOT updates, an interrupted `VACUUM`). pgvector's new defaults
([Iterative index scans](postgresql.md#iterative-index-scans)) hold from step 1. No extension script goes
back: once step 3 has run or a writer has started on the new image, the way back is the backup; before
either, the previous image reads the volume as it was.
