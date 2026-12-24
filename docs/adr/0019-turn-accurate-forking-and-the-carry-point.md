# ADR 0019 — Turn-Accurate Forking, Session Memory, and Child Sessions

**Domain**: Agent Harness, Context & Tools

## Status

Accepted and implemented. Turn-accurate forking, Session-owned memory (`notes/`), cross-conversation
read/copy/messaging tools, and hub-and-spoke Child Sessions are live across Web, REST, and MCP.

## Context

An Agent Session holds parent-linked Entries, bounded Compaction Projections, an Agentspace working copy and
Child Sessions. Four forces shape how state flows:

- **Branching vs. appending**: a Follow-Up extends a Lane's tip; a Fork opens a sibling branch at one
  terminal Run's settled transcript, projection and files, without later turns or re-folded history.
- **File lifetimes**: Published Artifacts and scratch belong to one Run's provenance, quota and retention;
  working notes must survive Runs and forks.
- **Isolation vs. continuity**: conversations are isolated, yet an owner's later or scheduled Runs need to
  read, copy from and hand messages to the owner's other conversations without shared mutable trees or
  leaked protected Skill text.
- **Delegation without authority sprawl**: subagents need full computational capability in the shared
  working copy but must not spend the parent's publication, memory or orchestration authority.

## Decision

### 1. Turn-Accurate Forking and Follow-Ups

- **Tree vs. line**: a Follow-Up appends to a Lane's tip; a Fork opens a new Lane (and Web Conversation) at a
  terminal Run's recorded Fork Point. The Web offers Fork on every settled turn; REST and MCP offer both.
- **Durable Fork Point**: recorded just before the terminal write, fenced by the Run's lease and epoch,
  best-effort, and cleared by deferrals and requeues so abandoned attempts leave no branch point.
- **As-of projection, fail closed**: a Fork rebuilds the projection recorded at the Fork Point rather than
  re-folding ancestry. A missing, foreign, unsettled or off-ancestry Fork Point is refused
  (`fork_point_missing`, `fork_point_stale`) rather than falling back to the Lane tip.

### 2. Mutable File Plane Carry Point and Reclamation

- **Snapshots and Lane heads**: a succeeded Run that changed carried files (all but `tmp/`, `notes/`,
  `skills/`) commits a snapshot and moves its Lane head; the Session keeps each head plus its newest
  snapshots (32 by default, the Runtime Policy `agentspace_retention`). A Fork seeds its workspace from the snapshot the Fork Point Run settled at (nearest retained
  one on its parent chain, digest-verified) and the Fork Lane takes it as its head, so deleting the parent
  conversation no longer matters.
- **Reclamation and Reset**: Run roots are reclaimed with their Run row, Session trees after the Session row
  is deleted (each with an orphan sweep, after that policy's days, 7 by default, that does nothing on an empty database). Web Reset Agentspace
  empties the Session's shared heads and snapshots across forks, keeps Session Notes, and refuses while a
  Lane is held.

### 3. Session-Owned Memory (`notes/`) vs. Run-Owned Products

Reserved `notes/` paths are durable Session-owned memory in PostgreSQL, cascading with the Session; artifacts,
spills and quotas stay Run-owned. A fresh epoch materializes the notes; each tool settlement promotes diffs
back (last settled wins; a deletion applies only if the stored bytes still match what the Run saw), and Forks
share live notes rather than a snapshot. The plane is bounded per Session (`answer.agent.session_notes`,
64 notes and 256 KiB by default), refuses over-budget writes without eviction, is non-citable, and never
fails a Run ([Session Notes](../retrieval-answer.md#session-notes)).

### 4. Cross-Conversation Read, Copy, and Messaging

- **Pinned at acceptance**: `read_conversation`, `copy_from_conversation` and `send_to_conversation` (not the
  last one in Children) are pinned; `independent=true` pins all three off and rejects incoming messages.
- **Owner-scoped read-only tree**: scoped strictly to the owner, with uniform refusal words for nonexistent,
  deleted, own or foreign ids, and passed through the unprivileged protected-Skill view
  ([ADR 0046](0046-a-skills-documents-are-its-authors-to-publish.md)). It holds the transcript, the Lane-head
  files, published artifacts, cited sources, Session Notes, goal and Schedule, and on-demand step text of
  each turn and its Children; reading changes no state or retention clock.
- **Copy**: files land as ordinary workspace files (not Resources or Evidence,
  [ADR 0016](0016-one-run-resource-read-surface.md)), within quota, never over a directory or under
  `skills/`, atomically.
- **Messaging**: a bounded (20,000 characters), protected-text-checked pair of rows; the next Run reads
  the unread ones among its reference text, before its transcript, as quoted, non-authoritative data; they count
  as read once a Run that read them succeeds. An optional wake starts an unattended
  turn after queued messages and goal rounds, under the accepted policies narrowed to current access and
  limited by the `conversation_messages` Runtime Policy
  ([ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)).

### 5. Child Sessions: Capability vs. Authority, Orchestration, and Traces Dock

- **Hub and spoke**: the parent orchestrates with six tools (`spawn_agent`, `wait_subagent`,
  `message_subagent`, `read_subagent`, `cancel_subagent`, `reply_subagent`) and is woken at end of turn.
  Peer-to-peer swarms and polling-only status tools are excluded.
- **Capability inherited, authority withheld**: a Child's tool set is the parent's composed set minus what a
  Module declares forbidden, pinned in its plan. Forbidden: the roster tools; owner-memory writes; publication
  and Skill management; goals and Schedules; `send_to_conversation` and the Fire-only tools. The rest
  (workspace, retrieval, browser, Connections, `memory_lookup`, `load_skill`, `ask_parent`) is granted by
  default, and `tools` on `spawn_agent` can only narrow it.
- **Shared working copy, evidence by handle**: Children work in the parent's sandboxed copy
  ([ADR 0122](0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)) with
  scratch under `tmp/children/<id>/`; a claimed child's passages join the parent's evidence, its markers are
  renumbered to the parent's, and it returns its report with one handle line per source, not source text.
- **Turn budget**: no default limit, with a safety fuse of 200 turns. At a ceiling the Child settles one
  tool-free synthesis turn, and a cut-short report says so.
- **Read-only trace dock** for the main agent and Children, live and after settlement; control and reply
  routes exist only for non-terminal Runs (409 otherwise).

Behaviour details are in [Child Sessions](../retrieval-answer.md#child-sessions).

## Consequences & Boundaries

- **Operational guarantees**: Forks never silently branch from a moved Lane head or newer file state;
  Session Notes survive Run retention and never fail settlement; cross-conversation reads cannot leak
  protected Skill text or other owners' existence; Children cannot spend parent publication or durable
  owner-memory authority.
- **Trade-offs and limits**: Parallel children writing the same path and sequential Runs updating the
  same note path are last-writer-wins; Session Notes intentionally stay outside the Session history fence
  so a refused note never poisons settlement; a Fork whose Fork Point snapshot aged past the 32-snapshot
  bound seeds from the nearest older retained snapshot on its chain (or empty carried files) while
  keeping Session Notes.
- **Non-goals**: Mid-Run rewind, branch merge/diff/linearize, git-like working-tree history, peer-to-peer
  sibling chat, and write/control composers inside the Inspector dock.
