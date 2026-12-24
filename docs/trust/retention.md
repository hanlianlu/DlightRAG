# Retention Schedule

Every clock a DlightRAG deployment runs, what it bounds, who enforces it, and
the evidence. Numbers are the shipped defaults; a deployment that changes one
changes a promise, so the DPA states the configured value and not this file.

Three clocks are settings and the rest are constants: the Run clock
(`runtime.run_retention_days`, default 365), the telemetry TTL
(`HYPERDX_OTEL_EXPORTER_TABLES_TTL`, shipped 168h) and the resolved-Notice
clock (the Runtime Policy `notices`, `retention_days`, default 90, which an
administrator changes while the deployment runs). Everything else is hygiene
the code owns, and a deployment that wants a different span changes one number.

## Schedule

| Data | Clock | Enforced by | Evidence |
|---|---|---|---|
| Terminal Answer Runs: row, events, transcript, Agentspace Inventory | `runtime.run_retention_days` (365 default, ≥1) from `finished_at`, as the Run was accepted with it: a changed value reaches the Runs accepted after the change | Hourly retention pass, bounded `SKIP LOCKED` batches; deletes the rows and cascades | `docs/run-runtime.md` (Retention) |
| Messages between an owner's conversations (`web_conversation_messages`, two rows to a message) | The life of the conversation the row is in, not the Run's retention: kept while the conversation is, and not removed when the sender's Run is pruned | Deleting a conversation deletes only its own side's rows (the cascade on that conversation); the peer keeps its row, with the body and the title the other conversation had when the message was sent, until the peer is deleted itself. The empty-conversation sweep keeps a conversation that holds only messages. The owner erase removes every row of the owner's | `web_conversations` and `web_conversation_messages` in `adapters/postgres/web/`; `docs/postgresql.md`; ADR 0019 |
| Queued messages and a goal's pending round (`web_conversation_queue`, `web_conversation_goal_rounds`) | Until their turn starts or the reader removes them; with the conversation otherwise | Row cascade from the conversation; a pending round is deleted in the transaction that creates its Run | `adapters/postgres/web/web_conversations.py` |
| A Session's goal (`dlightrag_answer_goals`) | Until it is cleared or replaced, or its Agent Session goes | Row cascade from the Session | `adapters/postgres/answer/goals.py` |
| Runtime Policy changes (`dlightrag_runtime_policy_changes`: who changed which policy, when, and the document before and after) | A policy's newest **100** changes, and none older than **365 days** (`HISTORY_KEEP`, `HISTORY_KEEP_DAYS` in `application/policies/service.py`). The deployment's record, not an owner's: no `owner_id`, so an owner export and an owner erase do not touch it. A rule's value is often a person's address or group, so it may stay in the history up to a year after that person is erased | The write that adds a change removes what is older or beyond the newest 100 of that policy, in its transaction; a policy nobody writes again keeps what it has until it is written | `docs/security.md` (Runtime Policies) |
| Terminal Retrieval and Corpus Mutation Runs | 7 days | Same pass | `docs/run-runtime.md` |
| Agentspace tree (its files, `notes/`, `artifacts/`, `tmp/`, spills) | 7 days after `finished_at` by default (`working_tree_days` of the Runtime Policy `agentspace_retention`, 1 to 365), independently of the Run clock; at once when the Run's row is gone | Agentspace reclaimer sweep, guarded by the Run's row, and by the database holding at least one Run (an empty database beside run roots is taken for a mismatch: nothing is removed and a warning says so) | `application/policies/agentspace.py`; the sweep in `engine/agent/run/agentspace.py` |
| Agent Session and its entries | While a routed Run references it; the lane history follows the Run clock | Retention pass and the row cascade | `docs/domain-language.md` (Agent Session) |
| Session head trees (the files a Session carries between Runs) | Until the Session's row goes: the newest snapshots (32 by default, `snapshot_history` of the same policy, 1 to 200) and each branch's head are kept meanwhile | The deletion that removes the Session removes them once its transaction has committed: the conversation delete (when no fork shares the Session), the retention pass that prunes its last Run, the hourly sweep of empty conversations, the owner erase. A removal that fails or is interrupted is finished by the hourly orphan sweep once the directory has gone untouched for `working_tree_days` and no Session row names it, and only while the database holds some Session (an empty database beside a volume of head trees is taken for a mismatch, and the sweep removes nothing and logs it); until then the files remain | `reclaim_session_heads`, `list_session_head_trees` and `AgentspaceReclaimer` in `engine/agent/run/agentspace.py`; ADR 0010; `docs/trust/data-map.md` |
| Conversation | A turn lives with its Run; a conversation with no turns left is deleted | Hourly sweep | `docs/run-runtime.md` |
| Blobs (Artifacts, attachments, fetched bytes) | No clock of their own: removed when the last referencing row goes | Row cascade | ADR 0010 |
| Active Memory records | No clock: they stand until the owner changes, forgets or clears them | Owner actions, Memory tools, Settings | `packages/memory` |
| Superseded and forgotten Memory records (tombstones) and the operation journal | `superseded_retention_days` = `runtime.run_retention_days` (365), from `updated_at` for records and `created_at` for the journal | Memory janitor: once at startup, then hourly | `_PURGE_RECORDS` in `_storage/pg.py` |
| Schedules (`dlightrag_schedules`) | No clock of their own: until deleted, by the owner or by the Agent for them, or until the owner is erased; a finished one-time Schedule stays, completed | Owner and Agent actions; the owner erase | `adapters/postgres/runtime/schedules.py` |
| Fires of a Schedule (`dlightrag_schedule_fires`) | The newest `schedules.fires_kept` (200 default) of each Schedule; older ones are trimmed as new ones are recorded, and all go with their Schedule | The Schedule store, when it records a Fire | `_TRIM_FIRES` in `adapters/postgres/runtime/schedules.py` |
| The identity of an owner's latest turn (`dlightrag_owner_principals`) | One row per owner, replaced by each turn and read only while under a day old; each write deletes the other owners' rows older than a day | The write itself | `OWNER_IDENTITY_FRESH_FOR` in `application/schedules/store.py` |
| Identity kept for work with no one present | Trusted for `standing.max_age_days`, a Runtime Policy an administrator changes while the deployment runs (30 default, ≥1), from when the person last confirmed it, in all three places it is kept: a Schedule's identity, the access standing in a conversation's Runs, and a Web Push subscription's principal; past it the work waits for the person. The age does not delete the stored copy, which goes with its Schedule, its Run (the Run clock) or its subscription | The access rules at the door and at send time | `docs/configuration.md` (the Runtime Policy `standing`) |
| Notices (`dlightrag_notices`) and read receipts (`dlightrag_notice_reads`) | An open Notice stays until its producer ends it or a reader marks it Done (at most 200 are open for one audience). A resolved Notice stays `retention_days` (90 default, 7 to 3,650); a Notice of a type the deployment does not register is deleted at the next sweep. A receipt goes with its Notice | Hourly upkeep in every writer, which reads the Runtime Policy `notices` as it stands; an unreadable policy deletes nothing | `NoticeUpkeep` and `Notices.sweep` in `application/notices/`; ADR 0042 |
| Web Push subscriptions (`dlightrag_push_subscriptions`) | 90 days without a renewal by the browser. A subscription also goes when its push service answers that the endpoint is gone, after 5 failed deliveries in a row, when its endpoint's host is no longer on `notices.push.endpoint_hosts`, when its owner unsubscribes the device, and all at once when the deployment's VAPID key is rotated. A message is sent with a time-to-live of 86,400 seconds, which is the longest the push service is asked to hold it for a device that is offline | Hourly upkeep for the 90 days; the delivery loop for the push service's answer, the failures and the host check; the owner's unsubscribe; an operator's key rotation (`dlightrag-notices rotate-push-key`) | `PUSH_SUBSCRIPTION_MAX_AGE`, `PUSH_MAX_FAILURES` and `PUSH_TTL_SECONDS` in `application/notices/push.py` |
| Model Connections, Model Bindings revisions and their audit | No clock: a Connection is retired or revoked, and a revoked one keeps no secret, but its row stays; a revision is written once and kept; the audit keeps every row | Administrator actions | `adapters/postgres/model_connections.py`, `model_bindings.py`; ADR 0127 |
| Corpus Mutation stages | No clock of their own: removed when their Run ends, or by the next hourly pass once the Run is terminal; a stage with no Run, a day after its request began | Retention pass, unless the database holds no Run at all (taken for a mismatch: nothing is removed and a warning says so) | `docs/run-runtime.md` |
| Telemetry: traces, logs, metrics, session replay | **7 days** (`168h`, ClickHouse TTL on every `otel_*` table and `hyperdx_sessions`) | ClickHouse TTL | `packages/observability/compose.yaml`, `packages/observability/stack/.env.example`, live table DDL |
| Container logs | The deployment's log driver; not set by this repository | Deployment | — |
| Handover packages (`dlightrag-owner-data export`) | 7 days from export (`_EXPORT_TTL_DAYS`), stated in the package's own manifest and in the request ledger | An operator's timer runs `dlightrag-owner-data sweep-expired`; a package whose deadline cannot be read is left in place and reported | `_EXPORT_TTL_DAYS` in `owner_data.py`; `owner_data_sweep.py` reads the deadline the package states; the request ledger keeps one `sweep` receipt per package judged, saying whether the removal happened |
| Backups | The deployment's policy, and it may not outlast the erasure promise: **30 days** at the shipped promise | Deployment, verified against the promise | — |

## The two numbers a deployment must pin

1. **Telemetry TTL.** The stack's fallback is `168h` (7 days) when
   `HYPERDX_OTEL_EXPORTER_TABLES_TTL` is unset, in `compose.yaml` and in the
   standalone collector alike, and `bootstrap` writes the same `168h` into the
   generated stack environment. (The upstream collector image's own fallback is
   `720h`; the stack states its own and never reaches it.) A DPA that says seven
   days is only true if the environment says so: pin the variable per deployment
   and check the table DDL, which is what an auditor will read.
2. **Backup retention.** An erasure is only complete once the last backup
   holding the data has aged out, and a backup kept for R days keeps a copy
   alive until the request plus R. The promise is therefore one number, not two:
   **the backup horizon may not outlast the erasure promise** — 30 days for
   both. A deployment that wants a longer restore window raises the promise
   with it; it does not keep copies past what the DPA states.

## What each clock does not cover

- **Memory the owner keeps**: retention is not a licence to delete memories that
  are still active. Only the owner, their tools or their Settings change them.
- **Blobs referenced by a surviving Run**: a conversation delete releases only
  what nothing else references; an attachment another turn still uses stays.
- **Corpus documents**: they belong to a Corpus Workspace, not to one person's
  transcript, and they leave when the workspace is deleted — a decision the
  workspace's creator makes, not the retention sweep.
- **Telemetry under a shorter clock than the product**: a Run may live a year
  while its spans live a week. That is deliberate: the trace is for operating
  the service, and the durable record of the Run is PostgreSQL.

## Where this becomes a promise

The DPA and the privacy policy state: the configured Run clock, the days an
Agentspace tree is kept, the seven-day telemetry TTL, the deletion of tombstones at the
Run clock, the configured resolved-Notice clock, the 90 days a Web Push
subscription lives without a renewal, and the 30-day erasure promise the
backup horizon sits inside. Each
of those sentences has a row above and a line of code or a policy behind it; a
deployment that changes the configuration owes its customers a notice, and this
file is where the mapping is kept.
