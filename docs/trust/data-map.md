# Data Map

Engineering facts about the data a DlightRAG deployment holds, written so that
counsel can draft a privacy policy, a DPA and a records-of-processing entry from
it. It is not itself a policy, and it states today's behaviour, not an intention.

**Two service lines, two deployments.** The B2C line is a deployment we operate
for consumers, where we are the controller. The B2B line is a deployment we
operate for one customer, where that customer is the controller of its people's
data and we are its processor — the two are separate deployments, separate
databases and separate subprocessor sets, and a commitment made for one is not
inherited by the other. Regions are EU, APAC and China; the deployment holding
the data decides which law applies, and no data moves between them.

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

The tables below are the public schema of one deployment.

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
| Privacy and policy state | `dlightrag_privacy_settings`, `dlightrag_runtime_policies`, `dlightrag_runtime_policy_changes`, `dlightrag_model_catalogue` | The contribution switch (ADR 0041), deployment policy and the history of each change to it (who changed what and when, and the document before and after; the deployment's record, with no `owner_id`, kept to a policy's newest 100 changes and a year), the model catalogue |
| Model Connections | `dlightrag_model_connections`, `dlightrag_model_bindings_revisions`, `dlightrag_model_bindings_head`, `dlightrag_model_config_audit` | Where models and Web providers are called and the keys that call them, sealed under the deployment key ring (a revoked Connection holds none); which Connection and model serves each role, as immutable revisions (with no automatic TTL; unused non-head revisions not pinned by in-flight Runs may be actively deleted or pruned); and the append-only audit of every change, which names who made it by their plain user id (`seed` for the first seeding) and holds no secret (ADR 0127). These are the deployment's, not an owner's: none has an `owner_id`, so an owner erase does not reach them |
| Operational | `dlightrag_schema_migrations` | Migration bookkeeping; no personal data |
| Requests | `dlightrag_owner_data_requests` | The ledger of exports and erasures: requester, line, region, per-class counts, what stayed in place, outcome and the promise deadline. It names the owner and is the one table an erase does not delete — it is the evidence that the request was served, and it holds no content |

A Run's accepted input (`dlightrag_runs.accepted_input_json`, which outlives the Run's execution) also keeps the
Runtime Policy values the Run was accepted under: the highest agent effort, the limit of Answers the owner may have
working, and how far the sandbox's network reaches (`policies`, three values), so that a Run nobody submits continues
under them (ADR 0042). `policies.standing` also keeps the claims the deployment's access rules name of the person the Run
was accepted for (and no other claim of the identity), and when they last confirmed it (`confirmed_at`), so that
such a Run asks the rules again with no one present and is not started once that is older than
`standing.max_age_days`; where there are no rules it is empty. It is erased and exported with the Run and
with its owner's data like the rest of its accepted input.

The accepted input also keeps the time zone the person asked from, when the request named one (`timezone`, an IANA name
such as `Asia/Shanghai`, which a browser reports and an API caller may send): the Run states its start in it beside UTC,
and a Run nobody submits after it (a goal round, a queued message's turn) is asked from the same. It is a fact of that
request and no setting of its owner: no table holds one per owner, Profile Memory records none, and it is erased and
exported with the Run like the rest of its accepted input.

## Filesystem planes

- **Agentspace** (`answer.agent.workspace_root`, default
  `~/.dlightrag/agent_workspaces`): one root per Run, holding the Run's
  Agentspace tree and the spilled tool results beside it. The tree is the Run's
  whole mutable world; its `notes/` carries the Session's memory across Runs.
- **Session heads** (`<workspace_root>/<owner shard>/<owner tag>/_session-heads/<session id>/`):
  the Agentspace a Run leaves is copied out when the Run succeeds, as one tree per snapshot with
  its bytes stored once by digest, and the next Run of the Session, or a fork of it, starts from
  a copy of it. They are the owner's own files and can hold anything the Agent made or fetched.
  A Run of the same owner's other conversations can list them and copy a file or a directory from a
  branch's head into its own workspace, and read that conversation's record as the Web shows it, with
  the files its turns published, the sources its answers cite, its Session notes, its goal and the steps of its turns as the activity view shows them
  (`read_conversation`, `copy_from_conversation`); no one else's Run can, and nothing is written to
  the conversation read.
  The owner tag is a hash of the owner id, the owner's alone; the shard is shared. Kept for the
  Session: the newest 32 snapshots and each branch's head, older trees collected at the
  Session's next Run. A fork's branch has a head from the claim of its first Run: the snapshot its
  fork point settled at, which the Inspector lists beside the others. They go when the Session's
  row does: the owner deletes the conversation (a conversation shares its Session with the forks
  taken from it, and the Session goes with the last of them) or all of them, the Run clock prunes
  the Session's last Run, the hourly sweep of empty conversations deletes it, or an operator erases
  the owner. Each of those commits the database change first and then removes the files, so a
  crash between the two, or a removal that fails, leaves the trees behind; a Run still working
  when its Session is deleted writes none (its settling asks for the Session first). The runtime's
  hourly orphan sweep collects what is left, and what an older version left: a directory whose
  Session has no row, whichever owner, and which has been untouched for seven days, and only while
  the database holds some Session: with none, beside trees on the volume, the sweep removes nothing
  and logs that the database may not match the volume (a restore needs those trees most). "Reset
  Agentspace" empties them and leaves the conversations and their answers. It is the Session's
  reset, not one branch's: the forks taken from a conversation, and the conversation it was forked
  from, share its Session and lose their files with it, which the confirmation says. The
  access/portability package does not carry them (ADR 0049).
  A Schedule's check command (ADR 0103 Decision 17) keeps what it changed of the carried files in
  the same directory, under `_checks/<lane>/`: the **check state** (the files it created or changed
  over one head, and the files it removed; at most 1,000 files and 64 MiB, replaced whole at each
  check that changed something and dropped when another head is committed), and, while a check runs,
  a scratch copy of the carried files that the check removes when it ends (one a killed process left
  is removed by the next check once two hours old). The state is part of the Session's files for
  every purpose above: it is read by the next Run, goes with the Session, the reset and the erasure,
  and is not in the package.
  It is not in another conversation's `files/` either: `read_conversation` and `copy_from_conversation` read
  only what the lane's head carries (the manifest of its snapshot), so neither the check state nor its scratch
  copy is listed, read or copied by a Run of another conversation of the owner (ADR 0019).
- **Working directory** (`deployment.working_dir`): corpus source files, operator
  inputs, and the key ring `personal-mcp-connections.md` describes. It is not
  mounted into an Agent's sandbox (ADR 0024, ADR 0122).
- **Skills**: the packaged built-ins inside the image, the operator's global root,
  and each owner's own shard. A Skill's files reach a Run only as the copy
  `load_skill` and `materialize_skill` lay in its workspace, and a protected one is masked on the surfaces a user reads.

## Telemetry

`otel_traces`, `otel_logs`, `otel_metrics_*` and `hyperdx_sessions` in the
deployment's own ClickStack. A span carries a pseudonymous `user.id` (the
owner id, hashed) and the bounded review content the observability document
allows: the Run's question (≤2000 characters), its answer, the arguments of each
Tool call as the model chose them (≤2000 characters; they hold the owner's own words
as the agent wrote them into the call: a memory's body, the text sent to another
conversation, a shell command, a search query) and a summary of its result,
and the message list of a model call that is not the agent's own, such as the
query planner's or an ingestion extraction's; every exported string is bounded at
4000 characters. A value under a credential-named key, inline image bytes and
home-directory paths are masked at the seam before they leave the process. The
browser channel masks all DOM text and input values in a session replay and captures
no request or response bodies and no console output. This plane **is** personal
data, and an erasure has to reach it: it is the deployment's own stack, which its
administrators read, it is kept for the stack's TTL (seven days as shipped,
[retention](retention.md)), and `dlightrag-owner-data erase` deletes the rows
carrying the owner's `user.id` from it through `observability.telemetry_erasure`
([ADR 0049](../adr/0049-owner-export-and-erasure.md)).

## Special categories

The product does not ask for them, and memory kinds are `preference`, `fact` and
`experience` — but people write what they write: a memory body may name a health
condition or a political view, and a corpus document may be anything. Two
consequences for the policy text: do not claim special-category data is never
processed, and treat memory bodies and corpus documents as content that can hold
it.

## Egress

Every outbound call, and whether it is on by default, is in
[subprocessors.md](subprocessors.md). Agents cannot reach the network except
through the paths that document lists: the application's own reads of public
pages, the sandbox's network under its egress profile, and the browser pool's
egress proxy, which is the only way out of a browser member. The working
directory is not readable from an Agent process.

## Rights, and which product path serves them today

| Right | Today | Gap |
|---|---|---|
| Access / portability | `dlightrag-owner-data export`: one package per owner — every table that names the owner, as JSON lines (conversations and turns, Runs and events, the agent transcript, memory and its journal, Schedules, Notices and their receipts, Connection, Agent-account and push-subscription metadata), blobs reassembled by digest, and the owner's own Skills; a column whose name marks it a credential (`secret`, `token`, `password`, `credential`, `envelope`, `cipher`, `encrypted`, `authorization`, `endpoint_headers`) is withheld and named in the manifest ([ADR 0049](../adr/0049-owner-export-and-erasure.md)) | The package states its own deadline (7 days) and an operator's timer sweeps it; a signed, time-limited download is the next step. The files an Agent left in its Agentspace (Run trees, Session heads) are not in the package: what the owner published from them is an Artifact, and the snapshot manifests list the rest by path, digest and size |
| Erasure | `dlightrag-owner-data erase`: every table that names the owner (discovered by its `owner_id` column, plus the conversation tables that name the owner `principal_id` and the read receipts that name the reader `reader_owner_id`; the rows that hang from a conversation go with it), the owner's name cleared from a deployment Notice they marked Done (the Notice stays, resolved), unreferenced blobs, the owner's Agentspace trees, Session head trees and Skills shard, telemetry rows carrying the owner's `user.id`, and the Corpus Workspaces the requester created (each delivered as one `delete_workspace` Corpus Mutation Run) | Refuses while a Run is queued or running; a covered Workspace is deleted asynchronously by that Run, so until it executes the Workspace row still names its creator and the receipt's `corpora_deletion_runs` is where the promise is checked; `--keep-corpora` keeps one instead and names it, and `--line b2b` requires `--customer-approval`; Workspaces the requester did not create stay, since membership is not enumerable from this table; a Run tree whose Run row is already gone cannot be attributed to one owner, so the erase neither deletes nor counts it and the orphan sweep removes it; the receipt names only the erased owner's own trees that it could not remove |
| Rectification | The owner can edit or forget a memory record; conversations are not editable | No correction path for a stored transcript |
| Restriction / objection | Memory off, contribution off, execution off per deployment; Web Push off per deployment (the Runtime Policy `notices`) and per device (the owner unsubscribes it) | No per-purpose restriction switch for telemetry |
| Consent withdrawal | Contribution switch ends the permission at once (ADR 0041) | None |

## What this document is not

It is not a retention schedule ([retention.md](retention.md)), not a
subprocessor list ([subprocessors.md](subprocessors.md)), and not a policy.
The owner-erasure and owner-export design is
[ADR 0049](../adr/0049-owner-export-and-erasure.md).
