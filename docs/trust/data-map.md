# Data Map

Engineering facts about the data a DlightRAG deployment holds, for counsel to draft a
privacy policy, a DPA and a records-of-processing entry from. It is not a policy, and it
states today's behaviour.

**Two service lines, two deployments.** B2C is a deployment we operate for consumers, where
we are the controller. B2B is a deployment we operate for one customer, who controls its
people's data, and we are its processor. They have separate databases and subprocessor sets,
and a commitment made for one is not inherited by the other. Regions are EU, APAC and China:
the deployment holding the data decides which law applies, and no data moves between them.

## Where the data lives

| Plane | Store | What it holds |
|---|---|---|
| Operational state | PostgreSQL (`dlightrag-postgres:pg19`) | Runs, conversations and the messages between them, agent transcripts, goals, memory, Schedules, Notices and Web Push subscriptions, Connections, corpus metadata |
| Products | PostgreSQL blobs (`dlightrag_blobs`, `dlightrag_blob_chunks`) | Content-addressed Artifact and attachment bytes, released when the last reference goes (ADR 0010) |
| Corpus and knowledge base | PostgreSQL + pgvector (`lightrag_*`, `dlightrag_doc_metadata`) | Uploaded documents, chunks, vectors, graph, document status |
| Agentspace trees | `answer.agent.workspace_root` volume | One directory per Run: the model-visible Agentspace, its `notes/`, `artifacts/`, `tmp/` |
| Session heads | `answer.agent.workspace_root` volume, under `<owner shard>/<owner tag>/_session-heads/<session id>/` | The files a Session carries from one Run to the next: the committed trees of what an Agent made or fetched, minus `tmp/`, `notes/` and the copy of the Skills |
| Operator files | `deployment.working_dir` volume | Corpus source files, inputs, and the key ring that seals credentials |
| Skills | `skills_root`, `owner_skills_root` volumes | Operator-global Skills and each owner's own published Skills |
| Telemetry | ClickHouse (ClickStack) | Spans, log records, metrics, and session replay |

## PostgreSQL tables by data class

The public schema of one deployment:

| Class | Tables | Notes |
|---|---|---|
| Conversation and Run content | `dlightrag_runs`, `dlightrag_run_events`, `dlightrag_answer_run_routing`, `dlightrag_answer_child_sessions`, `dlightrag_answer_child_operations`, `dlightrag_answer_child_guidance`, `web_conversations`, `web_conversation_turns`, `web_conversation_commands`, `web_conversation_messages`, `web_conversation_queue`, `web_conversation_goal_rounds`, `dlightrag_answer_feedback` | The question, the answer, per-step events, child-agent lineage, the reader's feedback, server-owned command events, and the messages between one owner's conversations (two rows to a message, one in each record; the words are another conversation's Agent's), the words a reader queued behind a Run still working (in order, at most 20,000 characters each, until their turn starts or the reader removes them; with what the reader's Runtime Policies were when they queued them), and the one continuation a goal's next round waits on (its prompt, at most 20,000 characters, removed when that round's Run is created; a round a person's command made also keeps their policies and browser zone). A conversation also keeps when its oldest unanswered wake began to wait, and which rules refused what waits there (the rules' fingerprint and the Run it was told at), so the owner is told once. A Run's result also keeps, for each public web source of its evidence, how far the Run reached it (`source_access`: address, Resource handle, read, copied or excerpt): one entry for each public web page the Session reached, cited or not; the readers' views state it only for the sources the answer cites |
| Agent transcript | `dlightrag_agent_sessions`, `dlightrag_agent_session_entries`, `dlightrag_agent_session_registers`, `dlightrag_answer_session_notes`, `dlightrag_agent_controls`, `dlightrag_answer_goals` | Every model message, tool call and tool result the Run's agent saw — including Skill documents it loaded, and the Session's own notes; and the Session's goal: its objective (at most 2,000 characters), phase, round cap, rounds started, and the reason when it is blocked |
| Agentspace accounting | `dlightrag_answer_workspace_inventory`, `dlightrag_answer_committed_spills`, `dlightrag_answer_resources`, `dlightrag_answer_evidence`, `dlightrag_session_workspace_heads`, `dlightrag_session_workspace_snapshots`, `dlightrag_session_work_heads` | What the Agentspace held, spilled tool output a `read` resolves, admitted resources, evidence, and which committed tree each branch of a Session is at and what each snapshot carried (path, digest, size), and which Run is working a Session now |
| Products | `dlightrag_answer_run_artifacts`, `dlightrag_answer_artifact_attachments`, `dlightrag_blobs`, `dlightrag_blob_chunks` | Published Artifacts and the bytes behind them |
| Memory | `dlightrag_memory_records`, `dlightrag_memory_operations`, `dlightrag_answer_memory_settings`, `dlightrag_session_memory_progress` | The owner's preferences, facts and experiences, their operation journal, the owner's Memory switch, and the pass's watermark and failure count |
| Corpus and knowledge base | `dlightrag_workspace_meta`, `dlightrag_doc_metadata`, `dlightrag_metadata_field_stats`, `lightrag_doc_full`, `lightrag_doc_chunks`, `lightrag_doc_status`, `lightrag_entity_chunks`, `lightrag_relation_chunks`, `lightrag_full_entities`, `lightrag_full_relations`, `lightrag_graph_nodes`, `lightrag_graph_edges`, `lightrag_llm_cache`, `lightrag_vdb_*`, `dlightrag_promotion_jobs`, `dlightrag_corpus_mutation_windows` | Documents uploaded for retrieval, their parsed text, vectors and graph; `p_*_w_default` are LightRAG's per-workspace tables |
| Connections and credentials | `dlightrag_connection_heads`, `dlightrag_connection_grants`, `dlightrag_connection_generations`, `dlightrag_connection_oauth_flows`, `dlightrag_answer_connection_pins` | An owner's personal MCP/OAuth connections; credentials are sealed with the key ring, never stored in clear |
| Agent accounts and browser | `dlightrag_agent_accounts`, `dlightrag_agent_account_settings`, `dlightrag_agent_browser_leases` | Accounts the Agent registered on the owner's behalf, their sealed credentials, and browser lease rows |
| Schedules | `dlightrag_schedules`, `dlightrag_schedule_fires`, `dlightrag_owner_principals` | What an owner asked to run on the clock: the prompt, the cadence, whether the owner or the Agent last wrote it, and the identity (user id, auth mode and token claims) the Schedule acts as, plus what each slot did. A Schedule that carries a check command also holds the command, the record of its latest check (when, how it went, a note or the end of the command's standard error, the day's count, the failure streak) and any output waiting for a Run to be allowed to start (at most 16,000 characters); a Fire a check started holds the text the check printed (at most 16,000 characters), a Fire an external call to the Schedule's trigger started holds the text the call carried (at most 8,000 characters), one that failed holds the reason, and one whose Run told its owner something holds the one line the Run wrote (at most 200 characters). What a check command left in the conversation's workspace is on the Agent Workspace volume, not in the database (the Session heads entry below). `dlightrag_owner_principals` is one row per owner holding the identity of the owner's latest human turn, which the Agent's Schedules act under; each such turn replaces it, it is read only while under a day old, and every write deletes the other owners' records older than a day, so it holds the day's latest turns and no more |
| Notices and Web Push | `dlightrag_notices`, `dlightrag_notice_reads`, `dlightrag_push_vapid_key`, `dlightrag_push_subscriptions` | What needs an owner, or the deployment's administrators, as a typed pointer at state kept elsewhere: its type, dedupe key, severity, the place to act, when it opened and was last raised, how often, and who resolved it (the reader's id where they marked it Done). Its parameters are identifiers, enumerations, counts and names cut to 80 characters; three types carry text: `schedule.check_set` the check command a Run set, in full (at most 2,000 characters), `schedule.flagged` the one line a Run wrote to tell its owner something (at most 200 characters), and `operator.note` an operator's own title and body. Each reader's receipt names the reader and the time they read it. A subscription is one browser device: its push endpoint and the two keys its push service encrypts to, sealed under the key ring (only a SHA-256 of the endpoint is plain), the identity it was registered under (user id, auth mode and token claims), the browser's locale and registration origin, and delivery counters. The deployment's one VAPID key pair has its private key sealed and its public key plain |
| Privacy and policy state | `dlightrag_privacy_settings`, `dlightrag_runtime_policies`, `dlightrag_runtime_policy_changes`, `dlightrag_model_catalogue` | The contribution switch (ADR 0010), deployment policy and the history of each change to it (who changed what and when, and the document before and after; the deployment's record, with no `owner_id`, kept to a policy's newest 100 changes and a year), the model catalogue |
| Model Connections | `dlightrag_model_connections`, `dlightrag_model_bindings_revisions`, `dlightrag_model_bindings_head`, `dlightrag_model_config_audit` | Where models and Web providers are called and the keys that call them, sealed under the deployment key ring (a revoked Connection holds none); which Connection and model serves each role, as immutable revisions (with no automatic TTL; unused non-head revisions not pinned by in-flight Runs may be actively deleted or pruned); and the append-only audit of every change, which names who made it by their plain user id (`seed` for the first seeding) and holds no secret (ADR 0127). These are the deployment's, not an owner's: none has an `owner_id`, so an owner erase does not reach them |
| Operational | `dlightrag_schema_migrations` | Migration bookkeeping; no personal data |
| Requests | `dlightrag_owner_data_requests` | The ledger of exports and erasures: requester, line, region, per-class counts, what stayed in place, outcome and the promise deadline. It names the owner and is the one table an erase does not delete — it is the evidence that the request was served, and it holds no content |

A Run's accepted input (`dlightrag_runs.accepted_input_json`, which outlives its
execution) also keeps, and is exported and erased with the Run and its owner:

- the Runtime Policy values it was accepted under (highest effort, limit of Answers working,
  sandbox network reach), so a Run nobody submits continues under them (ADR 0042);
- `policies.standing`: only the claims the access rules name of the person, with when they
  last confirmed it (`confirmed_at`), so a Run nobody submits asks the rules again and is not
  started once older than `standing.max_age_days`; empty where there are no rules;
- `timezone`, the IANA zone the person asked from if the request named one. A Run nobody
  submits after it is asked from the same. No table holds a zone per owner, and Profile
  Memory records none.

## Filesystem planes

- **Agentspace** (`answer.agent.workspace_root`, default
  `~/.dlightrag/agent_workspaces`): one root per Run with its tree and spilled tool
  results. Its `notes/` carries the Session's memory across Runs.
- **Session heads** (`<workspace_root>/<owner shard>/<owner tag>/_session-heads/<session id>/`):
  the Agentspace a successful Run leaves, one tree per snapshot with bytes stored once by
  digest; the next Run or a fork starts from a copy. They are the owner's files and can hold
  anything the Agent made or fetched. A Run of the same owner's other conversations can list
  them, copy from a branch head and read that conversation's record as the Web shows it
  (published files, cited sources, Session notes, goal, turn steps) through
  `read_conversation` and `copy_from_conversation`; no one else's Run can, and nothing is
  written to what it reads. The owner tag is a hash of the owner id; the shard is shared.
  - Kept: the newest snapshots (32 by default, the Runtime Policy `agentspace_retention`) and each branch head (older trees are collected at the
    Session's next Run). They go when the Session's row does: the owner deletes the
    conversation (a conversation shares its Session with its forks) or all of them, the
    retention pass prunes the Session's last Run, the hourly empty-conversation sweep, or an
    owner erase.
  - Removal follows the database commit, so a crash or failure can leave trees behind (a Run
    still working when its Session is deleted writes none). The hourly orphan sweep removes a
    directory with no Session row that is untouched for that policy's days (7 by default), only while the database
    holds some Session (with none beside trees, it removes nothing and logs that the database
    may not match the volume).
  - "Reset Agentspace" empties them for the whole Session, forks and the conversation forked
    from included, and keeps conversations and answers. The access/portability package does
    not carry them (ADR 0010).
  - A Schedule's check command keeps its changes under `_checks/<lane>/` (at most 1,000 files
    and 64 MiB over one head, replaced by each check that changes something, dropped when
    another head is committed), with a scratch copy while a check runs (a killed one is
    removed after two hours). The state is part of the Session's files for reading, deletion,
    reset and erasure, is not in the package and is not readable by another conversation
    (ADR 0019).
- **Working directory** (`deployment.working_dir`): corpus source files, operator inputs and
  the key ring (`personal-mcp-connections.md`). Not mounted into an Agent's sandbox
  (ADR 0122).
- **Skills**: built-ins in the image, the operator's global root and each owner's shard. A
  Skill's files reach a Run only as the copy `load_skill` or `materialize_skill` lays in its
  workspace, and a protected one is masked on the surfaces a user reads.

## Telemetry

`otel_traces`, `otel_logs`, `otel_metrics_*` and `hyperdx_sessions` in the deployment's own
ClickStack. A span carries a pseudonymous `user.id` (the hashed owner id) and bounded review
content ([Observability](../observability.md#redaction)): the Run's question (≤2000
characters) and answer, each Tool call's arguments as the model chose them (≤2000, so they
hold the owner's words as the agent wrote them: a memory body, text sent to another
conversation, a shell command, a search query) and a result summary, and the message list of
a model call that is not the agent's own (query planner, ingestion extraction); every
string is bounded at 4000 characters. Credential-named values, inline image bytes and home
paths are masked before leaving the process, and session replay masks all DOM text and input
values and captures no bodies or console output. This plane **is** personal data: it is read
by the deployment's administrators, kept for the stack's TTL (seven days as shipped,
[retention](retention.md)), and `dlightrag-owner-data erase` deletes the owner's `user.id`
rows through `observability.telemetry_erasure`
([ADR 0010](../adr/0010-separate-run-blob-plane-from-operational-state.md)).

## Special categories

The product does not ask for them, and memory kinds are `preference`, `fact` and
`experience`, but people write what they write: a memory body may name a health condition or
a political view, and a corpus document may be anything. Do not claim special-category data
is never processed, and treat memory bodies and corpus documents as content that can hold it.

## Egress

Every outbound call, and whether it is on by default, is in
[subprocessors.md](subprocessors.md). Agents reach the network only through the paths listed
there: the application's own reads of public pages, the sandbox's network under its egress
profile and the browser pool's egress proxy. The working directory is not readable from an
Agent process.

## Rights, and which product path serves them today

| Right | Today | Gap |
|---|---|---|
| Access / portability | `dlightrag-owner-data export`: one package per owner — every table that names the owner (the same discovery as erasure), as JSON lines (conversations and turns, the messages a reader queued and a goal's pending round, Runs and events, the agent transcript, memory and its journal, Schedules, Notices and their receipts, Connection, Agent-account and push-subscription metadata), blobs reassembled by digest, and the owner's own Skills; a column whose name marks it a credential (`secret`, `token`, `password`, `credential`, `envelope`, `cipher`, `encrypted`, `authorization`, `endpoint_headers`) is withheld and named in the manifest ([ADR 0010](../adr/0010-separate-run-blob-plane-from-operational-state.md)) | The package states its own deadline (7 days) and an operator's timer sweeps it; a signed, time-limited download is the next step. The files an Agent left in its Agentspace (Run trees, Session heads) are not in the package: what the owner published from them is an Artifact, and the snapshot manifests list the rest by path, digest and size |
| Erasure | `dlightrag-owner-data erase`: every table that names the owner (discovered from the catalogue by an `owner_id` or `principal_id` column, plus the read receipts that name the reader `reader_owner_id`; the rows that hang from a conversation go with it), the owner's name cleared from a deployment Notice they marked Done (the Notice stays, resolved), unreferenced blobs, the owner's Agentspace trees, Session head trees and Skills shard, telemetry rows carrying the owner's `user.id`, and the Corpus Workspaces the requester created (each delivered as one `delete_workspace` Corpus Mutation Run) | Refuses while a Run is queued or running; the rows are deleted in one transaction, so an erase that cannot delete them all deletes none and records `failed`; a covered Workspace is deleted asynchronously by that Run, so until it executes the Workspace row still names its creator and the receipt's `corpora_deletion_runs` is where the promise is checked; `--keep-corpora` keeps one instead and names it, and `--line b2b` requires `--customer-approval`; Workspaces the requester did not create stay, since membership is not enumerable from this table; a Run tree whose Run row is already gone cannot be attributed to one owner, so the erase neither deletes nor counts it and the orphan sweep removes it; the receipt names only the erased owner's own trees that it could not remove |
| Rectification | The owner can edit or forget a memory record; conversations are not editable | No correction path for a stored transcript |
| Restriction / objection | Memory off, contribution off, execution off per deployment; Web Push off per deployment (the Runtime Policy `notices`) and per device (the owner unsubscribes it) | No per-purpose restriction switch for telemetry |
| Consent withdrawal | Contribution switch ends the permission at once (ADR 0010) | None |

## What this document is not

It is not a retention schedule ([retention.md](retention.md)), a subprocessor list
([subprocessors.md](subprocessors.md)) or a policy. The owner-erasure and owner-export
design is [ADR 0010](../adr/0010-separate-run-blob-plane-from-operational-state.md).
