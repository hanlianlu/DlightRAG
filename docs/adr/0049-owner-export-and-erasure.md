# One owner's data can be exported and erased

A hosted DlightRAG holds one person's conversations, transcripts, memory, connections, Agent
accounts, Skills, schedules, notices, products and telemetry across several stores. This decision
gives two owner-scoped operations — an export that says what we hold, and an erase that removes
it — each with an append-only receipt and a clock, because a data-subject request has to be
answered with evidence rather than by hand. `dlightrag-owner-data`
(`adapters/postgres/owner_data.py`) runs them.

## Status

**Accepted and implemented in part.** `dlightrag-owner-data` runs `export`, `erase` and
`sweep-expired` against one deployment; the coverage is discovered from the schema, the ledger is
`dlightrag_owner_data_requests`, and the acceptance test
(`tests/integration/test_owner_data_pg.py`) erases a seeded owner and then looks for them in every
column of every table. Not built, and stated here rather than implied:

- a signed time-limited download (the command writes a directory an operator hands over);
- a per-owner admission block for Runs admitted after the refusal;
- the self-service and customer-admin surfaces, and any HTTP route: the command is the only way in.

The B2C and B2B lines are separate deployments, each in one region (EU, APAC or China), so one
erase never spans regions: it runs where the data is.

## Context

Deletion surfaces other than this one are per object, not per person:

- Deleting a conversation deletes its turns and their Runs, cascading events, transcript entries
  and Artifact references, releasing blobs no surviving Run references and reclaiming the Runs'
  Agentspace trees, and the Session's head trees when the Session's row goes with them (a Session a
  fork still routes to keeps its trees).
- Memory has forget (a tombstone), fuse, undo and Clear Profile Memory (physical).
- Connections, Agent accounts, Skills and Corpus Workspaces each have their own delete.

What a conversation deletion leaves behind is the point of this ADR: Profile Memory (deliberately
— it is the owner's across conversations), sealed connection credentials, Agent accounts and
browser leases, published Skills, schedules, notices, telemetry in ClickStack, and backups. No
single action of the owner reaches them together, and the contribution switch
(`dlightrag_privacy_settings`, [ADR 0041](0041-a-conversation-improves-the-product-only-when-its-owner-asked.md))
is consent, not deletion.

The B2B line adds an asymmetry: the data subject is a person inside a customer, and a Corpus
Workspace's documents belong to that customer, not to the person. An owner erase must remove the
person's data without silently deleting the customer's knowledge base.

## Decision

**Two operations, one receipt, one clock.**

1. **`export`** writes one directory per request, `<out>/<request_id>/`:
   - a JSONL file for every table that names the owner, which `owner_planes` discovers from the
     schema: any table with an `owner_id` column, plus the tables that name the owner otherwise
     (`web_conversations`, `web_conversation_turns`, `web_conversation_commands` and
     `web_conversation_messages` by `principal_id`, `dlightrag_notice_reads` by `reader_owner_id`).
     Conversations and turns, Runs and their events, the agent transcript, memory records and their journal, the contribution
     setting, schedules, notices, goals, Agent accounts and connections (metadata) and the
     Agentspace inventory and snapshot manifests are all among them, because each is such a table;
   - the bytes of the blobs the owner owns, reassembled and addressed by digest (`blobs/<digest>`);
   - the owner's own Skill files (`skills/`), read from the deployment's owner-Skills root
     (`answer.agent.owner_skills_root`; unset, it is `~/.dlightrag/owner_skills`, the directory the
     runtime publishes into). The command takes the root from the one function the runtime uses, for
     the export and the erase alike, so a deployment that never set the key still exports its
     owners' Skills; an owner who published none has no directory and the package carries none
     (`skill_files: 0`);
   - `manifest.json`: the request id, the row count of each table, the withheld columns, what was
     left in place (the corpus tables), the blob and Skill-file counts, and `expires_at`, seven
     days after the export.

   `--owner` must be an owner id in the form the runtime projects, 64 lowercase hex digits
   (`--principal` with `--issuer` derives it): the id names the owner's Skills directory on disk,
   so any other value (`..`, a separator, an empty string) is refused before anything is looked
   for, and `owner_skill_root` itself refuses an id that is not one path component, so no caller
   can resolve it to another owner's directory or to the whole root.

   Credentials are **not** exported. A column whose name holds `secret`, `token`, `password`,
   `credential`, `envelope`, `cipher`, `encrypted`, `authorization` or `endpoint_headers` is
   withheld and named in the manifest and the receipt: they are sealed third-party credentials, and
   handing them over in clear would break the seal that protects the owner. The match is by name
   and deliberately lopsided: a false positive costs the subject a counter, a false negative hands
   out a working token. A key's identifier (`key_id`) stays, and the value it wrapped does not. The
   key ring is the deployment's file and is not in the package; neither is telemetry. The
   manifest's `note` states these omissions, so each is a stated answer rather than a silent one.
   The files an Agent left in its Agentspace, in Run trees and Session heads, are not in the
   package either: what the owner published from them is an Artifact, which is a Blob, and what the
   Session knows about them is inventory and snapshot rows.
2. **`erase`** refuses while the owner has a Run queued or running (a `refused` receipt records
   it), and otherwise:
   - deletes every row that names the owner, in repeated passes (at most eight) so foreign keys
     order themselves. The ledger table is the one it keeps;
   - removes each of the owner's Runs' Agentspace trees, the owner's Session head trees (the
     files their Sessions carried from Run to Run, under `<shard>/<owner_tag>/_session-heads`) and
     the owner's Skills shard;
   - deletes the owner's telemetry (decision 4);
   - and last, delivers the deletion of the Corpus Workspaces the requester created (decision 3).

   Rows go first so no reader can resolve the owner, and the filesystem after, so an interrupted
   erase leaves orphaned Run trees and head trees the reclaimer already knows how to sweep (a head
   tree once its Session has no row, the database holds some Session, and it has been untouched for
   seven days) rather than rows
   pointing at content that is gone; a second run of the erase removes them at once. It is idempotent: a failed erase writes a `failed` receipt with what it
   removed, and a second run finishes it.
3. **Corpus documents are the customer's, and the creator's own Workspace is the exception.** When
   the requester created the Corpus Workspace (`dlightrag_workspace_meta.created_by`), the erase
   covers it; when they did not, the erase removes the person's rows and the receipt names the
   documents left in place, whose deletion the customer's controller decides. Creation is the only
   relation that lets an erase act on a corpus: membership is not enumerable from here, and
   inferring it would let one person's request delete a colleague's knowledge base. Coverage is
   delivered, not performed: each covered Workspace becomes one `delete_workspace` Corpus Mutation
   Run, accepted through the same application service the browser's Workspace delete calls
   (`CorpusMutationService.create_workspace_delete`), so the Workspace write fence and the mutation
   window keep a concurrent ingest from writing back what the deletion removed. The erase therefore
   never runs `DELETE` against a corpus table itself. The deletion is asynchronous, and the receipt
   says so: `corpora_deletion_runs` holds the Run ids, the 30-day promise is checked against their
   terminal states, and until they run the Workspace row still names its creator. The Run is
   submitted by the executor, never by the data subject: it outlives the request, and the subject's
   id must not survive in it. A process that is a reader registers no Corpus Mutation executor, so
   there the erase names the Workspaces it cannot reach instead of accepting Runs nothing would
   run. Two product rules sit on top. On the B2C line the creator is the data subject, so coverage
   is the default and `--keep-corpora` is the explicit exception for a Workspace a human judged to
   be shared. On the B2B line the customer controls the Workspace, so `--line b2b` requires
   `--customer-approval <reference>`, which the receipt records beside the line and the executor.
   `--dry-run` lists what would be covered and writes nothing.
3b. **What "revoke" means here.** This deployment's authentication is stateless (JWT, edge identity
   or one deployment token) and it keeps no per-owner session store, so there is no session to
   revoke; what the erase does revoke is the owner's access to third parties, by deleting the sealed
   Connection grants, OAuth flows and Agent account envelopes. The key ring that sealed them is the
   deployment's one file and is not touched. A deployment that later holds per-owner tokens covers
   them by discovery, like any other table that names an owner.
4. **Telemetry is erased with the owner, not left to its seven-day TTL.** ClickHouse rows carrying the owner's `user.id`
   are deleted by the erase rather than left to the TTL: `ALTER TABLE ... DELETE` on
   `default.otel_traces` (`SpanAttributes`) and `default.otel_logs` (`LogAttributes`), with the
   owner id as a bound parameter. This needs a delete-capable ClickHouse credential
   (`observability.telemetry_erasure`), which the collector's write-only user does not have; without
   it the erase refuses, unless `--no-telemetry` says the deployment keeps none, and the receipt
   then says `telemetry: skipped`, which is not the same fact as erasing nothing. The seven-day
   TTL stays as the backstop.
5. **The clock is stated, then met, and the backup horizon fits inside it.** The operation starts
   when the request is accepted and finishes within 30 days (`_ERASE_PROMISE_DAYS`, the receipt's
   `erase_due_at`): active stores within the operation itself, and the last backup copy that still
   holds the data destroyed within the same 30 days. One promise, one number — a backup retained
   for R days keeps a copy alive until T+R, so a deployment that wants a longer restore window
   raises the promise with it, rather than keeping copies past what the DPA states
   (`docs/trust/retention.md`). Deletion is not "scheduled for the retention sweep".
6. **One audit trail.** `dlightrag_owner_data_requests` records, for each request, the owner, the
   operation (`export`, `erase` or `sweep`), the executor, the line, the region, the outcome
   (`completed`, `refused` or `failed`), per-class counts and what was left in place; it is the
   evidence an auditor and a customer's DPA audit clause read. It names the owner by id and holds
   no content, and it is the one table an erase does not delete.
6b. **The package sweep is maintenance, and it still leaves evidence.** An operator's timer runs
   `dlightrag-owner-data sweep-expired`, which removes a package past the deadline its own
   manifest states, names every package it judged on stdout, and exits non-zero when one survives
   its own removal. It touches only a directory carrying a manifest that says `export`, and leaves
   a package whose deadline cannot be read. It writes one ledger row per package it judged —
   `operation = 'sweep'`, outcome `completed` or `failed`, counts carrying the package's own
   request id, its `expires_at` and whether the removal happened — because the container log
   rotates, and a DPA audit reads durable evidence rather than a log line. A `--dry-run` writes
   nothing: a removal that was not performed was not promised.
7. **Where it is reached from.** The operator CLI, on both lines, on day one; a self-service
   surface for the B2C line and a customer-admin surface for the B2B line would follow, with the
   receipt as the shared contract either way.

## Consequences

- **The acceptance test is the deliverable's definition**: erase a seeded owner, then look for the
  owner in every text, uuid, array and JSON column of every table (`independent_residue` walks
  `information_schema`, not the list the erase itself uses), and assert the filesystem roots are
  gone; the package exported first holds the seeded rows. A table that gains an `owner_id` column
  is covered the day it appears; one that names the owner some other way is caught by the residue
  walk, which fails until `_OWNER_COLUMN_BY_TABLE` names it. A covered Corpus Workspace is the
  stated exception the test pins: until its delivered Run executes, the
  Workspace row still names its creator, and the receipt's run id is what makes that wait bounded
  and checkable.
- **A covered Workspace is deleted by the lane, not by the erase**: the erase accepts one
  `delete_workspace` Run per Workspace the requester created, so a concurrent ingest cannot write
  back what a delete removed, and a Workspace Delete that needs repair is repaired by the lane's own
  machinery rather than by re-running the erase.
- **A delivery is not a deletion until the lane runs it**: the operator process cannot know whether
  the deployment has a live coordinator, so what it can state is the delivery —
  `corpora_deletion_runs`, one Run id per covered Workspace, each Run naming its Workspace as its
  access scope. Until the Run executes, the Workspace row still carries `created_by`; when it
  executes, its own `unregister_workspace` step removes the row and the residue with it. An
  end-to-end check of a DSR therefore reads the delivered Runs' terminal states before
  `erase_due_at`, not the erase's exit status.
- **What an erase cannot reach, and says so**: ClickHouse rows carry the owner's `user.id` on
  spans only (`dlightrag_observability.otlp`); log records carry no such attribute (the
  eraser reads the log table so that a record that gains it is covered the day it does), and
  metrics and session replay carry none at all, so those age out under the telemetry TTL. A
  Run tree whose Run row is already gone cannot be attributed to one owner — a shard is a hash
  prefix owners share and a tree carries no owner — so the erase neither removes nor counts it, and
  the orphan sweep removes it on its own clock. The receipt counts only the erased owner's own Run
  trees that could not be removed (`workspace_roots_left`, and a `left_in_place` line), so a
  neighbour's trees in the same shard are not read as the erased owner's leftovers.
- **A Session's head trees are the owner's files, and the erase finds them by the owner's id.** They
  live at `<shard>/<owner_tag>/_session-heads/<session id>`, where `owner_tag` (a hash of the owner
  id) is the owner's alone and the shard is shared. The erase removes that one directory, checked to
  lie under the workspace root with no symlink on the way, whether or not any row still names a
  Session, so a repeated erase finishes what a failed one left at once, and the orphan sweep would
  finish it after seven days (it removes the head trees of a Session that has no row, for any
  owner, when nothing has touched them for that long, and never when the database holds no Session
  at all, which it takes for a database that does not belong to the volume; the sweeps of the Run
  roots and the Corpus Mutation stages stop the same way when it holds no Run). The receipt counts them
  (`session_head_trees`) and, when a removal fails, names them in `left_in_place` instead of
  counting them. The Web's delete of a conversation (one or all), a retention prune, the hourly
  sweep of empty conversations and the erase are the four ways a Session's row goes, and every one
  of them reaches it through the run store's one statement that deletes a Session row and returns
  the Sessions it removed, so each names the Session it removed and its trees follow; the orphan
  sweep is the fifth way, for a Session that has no row. The Web's Reset Agentspace empties the
  trees while the Session stays. None removes the owner's other Sessions' trees by pattern.
- **Files already written elsewhere are not recalled.** The contribution row is an owner row like
  any other and is deleted, so the owner is absent from every dataset made afterwards
  ([ADR 0044](0044-the-training-dataset-is-a-full-re-export-of-whole-consented-sessions.md) re-reads
  the database each time); a dataset or raw export file an operator already wrote is a copy outside
  every store here, and neither the erase nor the switch recalls it
  ([ADR 0041](0041-a-conversation-improves-the-product-only-when-its-owner-asked.md)).
- **Profile Memory goes with the owner.** Its records and operation journal
  (`dlightrag_memory_records`, `dlightrag_memory_operations`, including each record's `quote`),
  the owner's memory switch and every Session's pass progress (`dlightrag_session_memory_progress`)
  are owner tables, so the erase deletes them and the export carries the records
  ([ADR 0045](0045-profile-memory-is-maintained-per-session-and-owned-across-them.md)).
- **Blobs are owner rows.** `dlightrag_blobs` and `dlightrag_blob_chunks` carry `owner_id`, so
  an erase removes every blob the owner holds along with the rows that referenced them.
- **A live Run is the existing residual risk**: the erase refuses while a Run is queued or running,
  but a Run admitted after that check can still write back what the erase removed, and deleting a
  conversation while a worker is mid-flight already tolerates filesystem errors for one heartbeat
  ([ADR 0019](0019-turn-accurate-forking-and-the-carry-point.md)); an owner erase inherits that and
  should stop accepting new Runs for the owner first. A head tree such a Run stages for a Session
  that was deleted a moment before is the one the orphan sweep removes after seven days; a Run that
  starts staging after the deletion finds no Session row and writes none.
- **Two lines, three regions, no cross-region request**: a request is served by the deployment that
  holds the data; there is nothing to coordinate.
- **The subprocessor set bounds the promise**: an erase reaches our stores and our processors'
  copies only as far as those contracts allow; the DPA has to say which of them delete on request
  and which age out (`docs/trust/subprocessors.md`).
- Unit tests (`tests/unit/test_owner_data.py`, `tests/unit/test_owner_data_sweep.py`) hold the
  discovery, the withholding, the refusals, the receipts and the corpus delivery;
  `tests/integration/test_owner_data_pg.py` holds the zero-residue erase against a real database.

## Open questions

1. Whether credentials should ever be exported (a rotation flow instead?).
2. Whether the B2B line self-serves DSRs from a customer admin console or routes them through
   support with the receipt attached.
3. Whether any legal-hold case would suspend an erase; today nothing does.
