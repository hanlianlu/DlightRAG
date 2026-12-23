# Conversation Contribution is on by default and each owner can turn it off or back on

Conversation Contribution — whether an owner's conversations may be used to
evaluate and train models — is **on by default for every owner** with no
configuration option to disable the default. Each owner can turn it off or back
on at any time in Settings: turning it off stops future exports at once, and
turning it back on begins a fresh window that covers only conversations started
at or after that moment.

## Status

Accepted and implemented. The setting is stored in `dlightrag_privacy_settings`,
served at `/web/api/privacy/settings`, shown on the Privacy page of Settings, and
honoured by the operator's trace export, `scripts/export_traces.py`: it reads
every owner who has not turned the switch off, respects any post-re-enable
`contribute_since` cutoff at Agent Session granularity, and has no option that
includes opted-out owners or earlier Sessions. Its de-identification and its
packaging into a dataset are
[ADR 0044](0044-the-training-dataset-is-a-full-re-export-of-whole-consented-sessions.md).
An archive that keeps a contributed conversation after its owner deletes it does not
exist; it would be a separate decision.

It is separate from
[ADR 0039](0039-observability-is-always-on-and-the-seam-masks-private-data.md),
which stands as written, and this switch does not touch monitoring.

## Context

A deployment can serve several people, each their own owner
([ADR 0031](0031-a-workspace-creator-holds-it.md)). What the product keeps of an
owner's conversations is what evaluation and training want: the agent's
reasoning and tool calls, the Evidence it read, and the judgements the owner
gave an answer with their reasons. By default, conversations contribute to
improving DlightRAG without requiring each user to discover and flip a
Settings toggle first, while preserving every owner's direct, immediate control
to opt out or later opt back in.

A Run does not stand alone. It carries the earlier text of its Agent Session as
its context, so what one Run holds can be older than the Run. A conversation is
one Session, and everything forked or followed up from it stays in that Session,
on the Web or over REST or MCP: a follow-up continues the Session of the Run it
follows, and a fork opens a new Lane in the same one. A Run submitted without a
parent starts a new Session. The Session, not the Run and not the Web
conversation row, is what carries the earlier text.

Two neighbours look like this and are not:

- **Monitoring** is what keeps the service running, and it has no off state. Its
  traces keep bounded conversation content: the Run's question, its answer,
  each message's text and the Tools' summaries, with only secrets, bytes and
  images masked
  ([ADR 0039](0039-observability-is-always-on-and-the-seam-masks-private-data.md)).
  This switch changes none of that. "Off" is a promise about what DlightRAG's
  own export does, not about the terms of the model providers a deployment
  calls.
- **The `answer_feedback` Runtime Policy** decides whether an owner is *offered*
  the thumbs, and an administrator edits it. This decides whether what the owner
  gave, and the conversation it was given on, may be *used*, and only the owner
  decides.

## Decision

- **On by default for all owners, with no configuration option.** An owner with
  no stored row in `dlightrag_privacy_settings` is contributing by default
  (`contribute = true`, `since = null`), covering all of their Agent Sessions.
  There is no deployment setting or environment variable to change this default;
  control belongs to each owner's own switch in Settings.
- **Turning off stops immediately; turning back on starts a fresh timestamp
  window.** `contribute_since` is null both when an owner is contributing by
  default (no opt-out has happened) and when the switch is off, and holds a
  timestamp when an owner turns the switch back on after having turned it off.
  The table's check (`dlightrag_privacy_settings_since_check`,
  `CHECK (contribute OR contribute_since IS NULL)`) refuses any row that is off
  yet still carries a timestamp. One atomic statement (`_UPSERT_PRIVACY`) keeps
  the transition exact:
  - turning off clears `contribute_since` to null and sets `contribute = false`;
  - turning on when already on (including when no row exists yet) is idempotent
    and keeps the stored `contribute_since` (null if never turned off, or the
    existing re-enable timestamp);
  - turning on when currently off sets `contribute = true` and stamps
    `contribute_since` from the database's `clock_timestamp()` as the statement
    writes (not transaction start `NOW()`), so a turn-on that waited behind a
    turn-off is dated after that turn-off committed.
  A write is made once and never replayed: a replay arriving after a later
  turn-off would give back a permission the owner had withdrawn.
- **The unit is the Agent Session.** A Run may be used only if its owner
  contributes now (`COALESCE(consent.contribute, TRUE)`) **and**, when
  `contribute_since` is set, the Run's Agent Session began at or after
  `contribute_since`. A Session begins at the earlier of two times: its own
  row's creation, `dlightrag_agent_sessions.created_at`, and the acceptance of
  its first remaining Run, `min(dlightrag_runs.created_at)` over the Runs
  whose `dlightrag_answer_run_routing.agent_session_id` is that Session. The
  row's time lasts as long as any Run of the Session does, so retention pruning
  a long Session's oldest Runs cannot move the start later; the Run's time
  covers the wait before the row is written, while a Run is queued to be
  claimed; and taking the earlier lets neither move it. All of them are on the
  database's clock. `contribute_since` is read as its statement writes, so it
  can come later than `NOW()` would have dated it and never earlier, and later
  covers less. The Run's Session is the one its routing row names, never a
  Child's. The owner's word for a Session stays "conversation", because a
  conversation and everything forked or followed up from it share one. The first
  half of the rule makes turning the switch off stop everything at once. The
  second ensures that turning the switch off and later back on covers neither
  the conversations begun while it was off nor those begun before the opt-out,
  even if one is continued or forked afterwards. What a covered conversation
  itself brings in goes with it, as the Consequences say.
- **The owner's own state.** It is kept under the owner id and no access action
  guards it, like Memory and answer feedback: the actions guard the corpus and
  the deployment's own settings, not a person's own state. Settings is its only
  surface, so there is no REST or MCP route. `PUT` states the value the owner
  wants rather than a toggle, so a page that is out of date cannot flip it. In
  `none` and `simple` authentication every caller is the same owner, so one
  switch covers the whole deployment, REST and MCP clients included.
- **What it covers.** The only export is the operator's host tool, which reads
  what the rule above allows and nothing else, and which can de-identify its
  records and pack them into a dataset
  ([ADR 0044](0044-the-training-dataset-is-a-full-re-export-of-whole-consented-sessions.md)).
  There is no archive of deleted conversations. Deleting a conversation deletes
  its Runs, and this setting does not change that; the export reads nothing of a
  Run that is gone, though the entries it wrote stay in a Session shared with its
  forks until that Session is deleted, and a surviving fork's record carries them
  as the context it ran on. An archive that would keep a contributed
  conversation after its owner deletes it is a separate decision, and the text
  shown to the owner would say so when it arrives; until then the page says only
  what is true.

## Considered options

- **Off by default (opt-in).** Rejected. Almost no owner visits Settings →
  Privacy before using the product, leaving evaluation and training pipelines
  empty unless operators manually flip switches; default-on with immediate
  per-owner opt-out gives owners full control without requiring upfront setup.
- **Configurable deployment default.** Rejected. Making the default a
  deployment knob splits the product contract across environments and adds a
  configuration surface with no clear owner benefit; the invariant is simply on
  by default with each owner free to turn it off or back on.
- **The unit is the Run.** Rejected, because a Run carries its Session's earlier
  text. A Run created after re-enabling, in a Session begun while the switch was
  off, would put text the owner excluded into a training record.
- **The unit is the Web conversation.** Rejected. A fork on the Web opens a new
  conversation row, and a follow-up or fork over REST or MCP opens none, while
  all of them carry the parent Session's earlier text; dated by the row, or by
  their own creation, they would be covered although what they carry predates
  re-enabling.
- **Date a Session by its own row alone.** Rejected.
  `dlightrag_agent_sessions.created_at` is written when the Session's first
  Run first commits to it, after that Run has waited to be claimed, so a
  question submitted before re-enabling and started after it would count as
  after.
- **Date a Session by its first remaining Run alone.** Rejected. Retention
  deletes a long Session's oldest Runs one by one while the Session lives on in
  its newer ones, so the oldest Run left drifts later and a Session begun before
  re-enabling could read as begun after it.
- **Stamp each Session, or each Run, when it starts.** Rejected. It writes the
  owner's choice a second time, on the path every Session takes, and it freezes
  the choice at the start. Turning the switch off would then reach the stamped
  ones only if the export also read the current setting, which is the timestamp
  rule with a copy of the choice beside it. And turning it on again would revive
  every Session stamped before the opt-out, which the timestamp rule leaves
  behind.
- **An epoch**, a counter bumped when the switch goes off, as Memory's
  capability keeps (`dlightrag_answer_memory_settings.epoch`). Rejected. It
  needs the same stamp, and a counter cannot say *when*, so "began at or after"
  would need a second record to translate it.
- **A switch for each surface.** Rejected. The owner answers one question;
  separate switches would each need their own wording, could disagree, and would
  leave the export to take their intersection.
- **A history of every grant and withdrawal.** Rejected. Turning the switch off
  withdraws every earlier window, so nothing needs the past ones, and a log of
  when someone toggled the setting is itself a record to protect.
- **Fold it into the feedback policy.** Rejected. That policy is an
  administrator's, about what is offered, and this is the owner's, about what is
  used.
- **Strip Profile Memory bodies from the export.** Rejected, because the answer
  text would carry the same content anyway and the trace would lose the
  reasoning that used it.

## Consequences

- Every owner's conversations are eligible for export by default until the owner
  turns Conversation Contribution off in Settings.
- Turning the switch off stops every later export of that owner's conversations
  at once (it does not recall a file an earlier export wrote).
- Turning the switch back on after turning it off sets `contribute_since` to
  that instant: conversations begun before that moment (whether while off or
  before opting out) are never covered again, however long they go on and
  however they are forked or followed up. A Session is covered or not as a
  whole, and its Runs with it.
- A covered conversation is covered with what it brings in: an attachment, and
  the history a REST caller sends, in the `history` field, with a covered
  conversation.
- A Profile Memory the agent recalls in a covered conversation is part of that
  conversation too: `memory_lookup` returns its body as a Tool result, and the
  receipts of `memory_remember`, `memory_forget` and `memory_undo` carry it, so
  the export writes it and no filter removes it. That includes a memory the
  Session Memory Pass wrote from another conversation
  ([ADR 0045](0045-profile-memory-is-maintained-per-session-and-owned-across-them.md)):
  the switch that governs contribution is the only gate on it.
- `scripts/export_traces.py`, the operator's host tool, honours the setting with
  opt-out semantics. Its selection query left-joins each Run to its owner's
  setting and to the start of its Session, so a Run of an owner who turned the
  switch off, or of a Session that began before an owner's post-re-enable
  `contribute_since`, is never read, and no option includes it. A Run with no
  Session, a Retrieval or a Corpus Mutation, is not a conversation and is not
  exported. A Run's record holds what that Run wrote: every Session entry states
  the Run that committed it, and the export takes a Run's steps by that, never
  by time or by the Runs beside it. A fork shares its parent's Session, and
  deleting a conversation removes its Runs and leaves the entries they wrote in
  a Session another Run still routes to, so a Run's steps read off the clock
  would carry the words of a conversation its owner deleted.
- One case still reads late, a Session whose first Run was pruned and whose row
  was written after re-enabling, and it is practically unreachable: it needs the
  switch turned back on while that Run waited to be claimed and the Session to
  outlive that Run's retention.
- The setting is one table, `dlightrag_privacy_settings`, in the Run store's
  schema.
- Tests hold the rule (`tests/unit/test_privacy_settings.py`,
  `tests/integration/test_privacy_settings_pg.py`,
  `tests/integration/test_privacy_web_pg.py`, `tests/unit/test_export_traces.py`,
  `tests/integration/test_export_traces_pg.py`): an owner with no row reads as
  on by default (`contribute = True, since = None`); turning it on while on is
  idempotent; turning it off clears the moment and stops export immediately;
  turning it back on after turning it off stamps the database's clock, a second
  turn-on keeps it, and a turn-on that waited behind a turn-off is dated after
  it; writers at once, and a writer that waits on another, decide against what
  the other left; the table refuses an off row that still carries a moment; a
  write is not tried again after a lost connection; a malformed body or a write
  the page did not make changes nothing; and the trace export reads one snapshot
  and only the Sessions of owners who contribute, respecting any re-enable
  `contribute_since` cutoff (one whose oldest Runs retention pruned included),
  whatever options it is given, with each Run holding exactly the entries that
  Run wrote in sequence order.
