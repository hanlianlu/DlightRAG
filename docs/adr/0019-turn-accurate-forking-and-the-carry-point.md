# Turn-accurate forking, and the carry point for the mutable plane

A Follow-Up appends to a line; a Fork opens a branch at one Run's exact settled
state. Both continue a conversation through one machinery, and what separates them
is the point they start from: a Follow-Up starts at the Lane's tip, a Fork at the
Fork Point its parent Run recorded, with the Context Projection that was active
there and the files that Run left in the Agentspace. The Web offers Fork on every
settled turn and no per-turn Follow-Up; the composer is how a conversation
continues.

## Status

Accepted and implemented. What a Fork carries of the mutable plane is the files of
the snapshot its Fork Point Run settled at; memory is not carried at all, because it belongs to
the Session ([ADR 0022](0022-session-owned-memory-and-run-owned-products.md)), and
the Session's committed Agentspace head is where continuing Runs find their files
([ADR 0077](0077-goal-mode-continues-automatically-and-pause-stops-the-running-round.md), decision 11).

## Context

Three surfaces say what a Fork is, and the implementation has to match all of them.
The MCP tool says "Start a sibling branch from the state one terminal run settled
at"; the browser dialog says "Start a new conversation from the state this answer
settled at, including its answer"; and the continuation builder says a Fork "start[s]
a sibling branch from the state the selected run settled at". A Fork that branched
from the source Lane's *current* head would carry whatever the conversation did after
the turn the reader chose, and a Follow-Up that injected history on top of a Lane
fold would say the same turns twice. So the two operations are different in kind, not
in degree.

Under the mapping the product uses (Lane as branch, Entry tree as history,
Agentspace as working tree) a Fork is a shared history plus a working tree seeded
from the same state, and nothing in a branch model gives it less.

The durable model already holds almost everything this needs. Entries are immutable
and parent-linked, so branching is pointing a new Lane head at an existing Entry.
`CompactionEntry` records a complete projection (`projection_id`, `summary`, coverage
sequences, both boundary Entry identities, source digest), so the projection active at
a given head is reconstructible from the tree (`projection_from_compaction_at`). One
durable fact has to be recorded, because nothing else states it: the Lane head a Run
settled at. Deriving it from timestamps or Entry ordering would reason from clocks,
which this system refuses elsewhere.

## Decision

**Fork is a tree operation; Follow-Up is a line operation.** A Follow-Up appends to the
selected Lane's tip, and nothing can be inserted into the middle of a Lane. A Fork opens
a new Lane (and, on the Web, a new Conversation) at its Fork Point. The Web therefore
offers Fork on every settled turn, because choosing the divergence point is Fork's main
scenario, and offers no per-turn Follow-Up: the composer already appends to the Lane's
tip, so a per-turn control would duplicate it behind a dialog, and on an earlier turn it
would name a turn it does not continue from. The browser client's only continuation
call is `forkAnswerRun`, and the browser has no follow-up route. The REST endpoints and
the MCP tools (`follow_up_answer_run`, `fork_answer_run`) keep both operations: their
callers name a Run explicitly, and each description states what the call appends to or
branches from.

**A turn submitted through the composer names the conversation's newest Run as its
`parent_run_id`**, with continuation kind `follow_up`, so lineage is stated once instead
of being implied by turn order. Memory does not travel on that field (ADR 0022).

**The Fork Point is recorded under the claim that ends the Run.** Immediately before the
coordinator's terminal write, on success, failure and cancellation alike,
`record_fork_point` writes the Lane head Entry the Run's state ended at and the
projection active there to the Run's routing row (`fork_point_entry_id` and
`fork_point_projection_id` of `dlightrag_answer_run_routing`). The write is conditioned
on the Run's lease, its fencing epoch and a running status, and it is best effort: a lost
lease or a store error leaves the Run without a Fork Point and never turns a settled Run
into a failed one. The driver passes the view it just settled, so the point costs no extra
read; a path that never held one reads the Session once. An attempt that defers
or waits for repair records nothing, and a deferral and the requeue after a graceful
shutdown clear both columns, so a later attempt whose own write fails inherits a refusal
rather than a head an abandoned attempt passed through. A Run whose worker died before it
could record one is not forkable, and a Fork from it refuses with the remedy instead of
branching from wherever the Lane has since moved.

**A Fork inherits the as-of projection, not the raw ancestry.** The new Lane opens with the
Fork Point as its head and the projection reconstructed from the newest `CompactionEntry`
at or before that head, instead of re-folding the whole transcript and forcing an
immediate recompaction. That is what "from the same context" means, and it keeps the first
request bounded by whatever the parent was already carrying. The reconstructed projection
must match the recorded projection id, which is also what makes a Fork's projection valid
against an ancestry shorter than the parent's.

**The carry point for the mutable plane is the snapshot the Fork Point Run settled at.** A
succeeded Run that changed the files it carries (everything except `tmp/`, `notes/` and
`skills/`) records a snapshot of them in its terminal transaction and moves its Lane's head pointer
to it. A Run that committed none (it failed, was cancelled, or left the files as it found them) moved no head and settled at the
workspace it started with, so the snapshot it settled at is the nearest one on its chain of
parents (`load_settled_agentspace_snapshot`), the one a Follow-Up of it would have started from. A
Fork's fresh Agentspace Epoch is seeded from that snapshot, copied and digest-verified
(`seed_epoch_from_head`), and never from a Lane head that may be newer than the point being
branched from. **The Fork's Lane takes that snapshot as its head in the claim of its first Run**,
before the Run does anything (`adopt_fork_point_snapshot`: one statement that
reads the snapshot and, when the Lane has no head, writes it; a head the Lane already has is not
moved). A Fork Run that fails, is cancelled or changes nothing therefore leaves its Lane's head at
the snapshot it was seeded from, and the Lane's later Runs start from their own Lane's head and
never from a walk over their parents, which the deletion of the conversation the Fork came from
would cut (it deletes that conversation's Run rows and keeps the shared Session and its snapshots).
The head also keeps the snapshot in the Session's bounded history. A continuation that
names a parent Run is seeded from its own Lane's head; a Lane that has none yet (a Lane whose
Runs so far committed nothing) takes what its parent settled at: the nearest snapshot on the chain
of parents that the Session still keeps, so a nearer one the bound has dropped is skipped and the
answer can be an older Run's. A Fork whose chain holds no snapshot the Session still keeps starts
with no carried files and writes no head.
A Schedule's check command runs in the carried files with no Run to commit under, so what it changed
is kept beside the heads as that Lane's check state, over the one head it ran on, and is laid over
the head a continuation is seeded from; it is not a snapshot and never moves a head
([ADR 0103](0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md) Decision 17).
Seeding copies: the new Run edits its own epoch under its own fence, and
nothing is shared with the parent's tree. The three planes the carried tree leaves out
arrive another way: the Session's notes materialize from the memory plane at the same bind,
and `skills/` is laid down by each activation. There is no working-tree history and no
branch of files beyond these snapshots.

**History is derived from the branch point.** A continuation injects no history: every
accepted Run records an Agent Session, REST and MCP calls included, and the fold at the
branch point is the context. A parent with no Agent Session is refused. Where the branch
point holds a question that never got an answer, the fold keeps it, because it is the one
turn the continuation is continuing (`superseded_questions`). `include_answer` names only
the kind: a Follow-Up on the parent's Lane, or a Fork on a fresh Lane with the parent's Lane
as its source.

**Degradation is explicit.** A missing parent, a parent in another Session, a Run with no
recorded Fork Point, and a head no longer on the Session fail the Fork with a typed
refusal (`fork_point_missing`, `fork_point_stale`) and a remedy; so does a head that is not
a settled turn, which a terminally failed Run can leave in the middle of a Tool batch, and
one that is not on the source Lane's ancestry. Silently falling back to the Lane tip is
exactly the divergence between contract and behaviour that this decision removes. A seeded
tree whose digest does not match fails the Run as `workspace_integrity_error` rather than
starting from something smaller.

**A Run's tree is reclaimed with its Run, and a Fork never reads it.** Committed head and
snapshot trees live under the Session's own directory, apart from the Run roots, and go with the
Session's row, whichever deletion removes it (a deleted conversation that no fork shares, a retention
prune of its last Run, the sweep of empty conversations, an owner erase), so reclaiming a Run's root
takes nothing a Fork reads. A pruned Run's root goes with its row, and the orphan sweep removes the
roots whose Run row is gone and those of Runs that have been over for seven days. The guard is the
row, not directory age: retention selects only terminal Runs and a lease is renewed through its own
row, so a Run with no row can hold nothing, and a root is made only by the claim of a Run that
already has its row, so no age condition separates a root from a row about to appear. A Session's
head trees are removed after the transaction that deleted its row commits, and the same sweep
removes the head trees of a Session that has no row once they have been untouched for seven days,
which finishes a removal that failed or was interrupted. The sweeps of the run roots, of the head
trees and of the Corpus Mutation stages each remove nothing while the database holds none of what
they judge by (no Run, no Agent Session): that is a database the volume does not belong to, not a
deployment that deleted everything, and every tree would read as an orphan. A Run still working
when its Session is deleted stages no head for it.

**Resetting the agent's files is the Session's, and says so.** The Web's Reset Agentspace empties
the heads and snapshots of the Session, which a Fork shares with its parent, so the conversations
of the tree (the one reset, the Forks taken from it and the one it was Forked from) lose their
saved files together. That is the decision, not an accident of the schema: the reset means "clear
the files of this line of work", and clearing one Lane would leave in a Fork a copy the reader
believes is gone. The confirmation names the forks, in both locales, and the refusal while a Run
holds the Session covers every Lane at once.

**A conversation's files and record are readable from the owner's other conversations, and from no one
else's.** A conversation carries its workspace and keeps its record to itself by default: a Run
starts from its own Lane's head and the Session's notes, and finds nothing of another conversation.
What the owner left in one conversation is still the owner's, and a conversation they open later
(a new one, or the one a Schedule's Fire opens each time) can use it, so two tools are declared to a
Run that holds a workspace, a Child included, pinned at acceptance as
`conversation_tools_offered` (a Run accepted without the pin is refused as incompatible, never read
as one that was not offered the tools). `read_conversation` lists the owner's other conversations
(those that hold a turn or a saved workspace, newest first, the Run's own left out, narrowed by a
literal in the title) and shows one as a read-only tree: `transcript.md` is its turns and commands
and messages as the Web shows them, one text read by `offset`/`limit` or a literal `find` under `read_resource`'s
rules. Its line numbers are not stable: a turn whose Run was running when it was read gains lines when it
finishes, and a turn the retention removed takes its lines away, so a place in it is found by its heading
(`## Turn <n>`), never by a number remembered from an earlier call, and a continuation printed with
`offset` is only good for the call after it, and `files/`
is what its Lane's head carries, listed by directory and readable by line or literal `find` when a file is text (binary or oversized files direct the caller to `copy_from_conversation`). The rest of what the owner sees or the conversation
holds is in the tree too, each part a file or a directory that exists only when the conversation has it:
`published/turn-<n>/<name>` are the Artifacts its turns published that are still available to download (`n`
is the turn the transcript names, the name is the one the download carries, and a name two files of a turn
share gets a number), `sources.md` is the sources each answer cites (title, address, kind, how many passages
of it are cited and its reach, a block for each turn, under a line that says what the last column means; no page's cached text). The reach of a public web page is how far the Run went into it (`read in full`, `copied`, `excerpt only`) or `not recorded` where its Run kept no record; a workspace document says it is cited by its retrieved passages and a read level does not apply to it, so the two are never the same words, `notes/<path>` are the Session's notes
([ADR 0022](0022-session-owned-memory-and-run-owned-products.md)) and `goal.md` is its goal and the Schedule
whose Fire opened it, in words, and `steps/turn-<n>.md` is what a turn did, as the owner's activity view of
that turn states it (the agent's messages, a Tool call as its name and bounded subject, a result as the text
the reader is shown, the thinking gated and bounded as that view bounds it), with `steps/turn-<n>/child-<k>.md`
for each Child the turn started, numbered in the order they started, and a pointer from the step that
returned a Child's id to its file. There is no projection of its own: the steps are the activity page's
messages (`AnswerService.activity_page`, through the reader's view) laid out as text, so a step says no
more than the page the owner opens, including what ADR 0061 states that page does not cover (a call's
subject is the command cut at 64 characters). A turn that is still running gives the steps committed so far
and says so in its first lines; a turn whose Run has not begun has none. They are laid out when asked for,
the one file a path names (a turn's own file is its own agent's steps; a Child's file is its Child's), and the
listings of `steps/` name what exists (the turns that have begun, and how many Children each started) and give
no size, because a size is known only by laying the file out. A call reads a conversation's history once
however many turns it lists. Every text of the other parts passes the same reader's view as the record; a note that is
not text is named and neither read nor copied. A literal `find` with no conversation names
the lines of the records of the owner's conversations that hold it; one call reads the record of at
most 30 conversations and prints the cursor that continues, and no relevance is judged.
`copy_from_conversation` puts any file or directory of that tree into the Run's workspace, at a path
the Run names. A copy is ordinary workspace files: it is not a Resource (a published file is copied as bytes
and adopts nothing of [ADR 0023](0023-a-published-product-is-a-resource.md)), is no Evidence, counts against
the workspace's quota, and goes on with the Run's own conversation like a file the Agent wrote. An existing file is never replaced unless `overwrite=true`, a
directory in the way is never overwritten, and what is in the way is judged while the workspace is held, as
the write is, so a call that held it first has finished and what it made is what is found. A path that ends
in `/`, or names an existing directory when copying a single file, puts the file inside that directory under its own name. No file lands under the
Agent Skills' copy (`skills/`): every file's own path is judged, so a directory copied to `.` cannot bring
one in. A copy of an Artifact is read from the owner's download within a time, and one that is not read
in time fails the whole copy. A copy lands whole or not at all: the files are
staged beside their targets, and a source that is gone, a quota that is exceeded or a byte that is
not what the manifest names removes every temporary file and every directory the call made.

The boundary is one sentence: **what the Agent reads of another conversation is what its owner is
shown when they open it, read-only; nothing of another owner is readable.** It rests on these:

- *The owner is the Run's.* Both tools are built from `RunFacts.owner_id`, and no argument names an
  owner or a Session. A conversation is named by its Web `conversation_id`, in its canonical form;
  another owner's conversation, one that does not exist, one that is deleted, one that holds
  nothing and the Run's own conversation (its Session and its Lane, which the tools take from
  `RunFacts`) are one refusal: the same words, so the refusal says nothing of which it was. A malformed
  identifier does not name a conversation at all and is refused by the tool's argument check, and a path that
  is not one (a `..`, a leading `/`, a NUL) is refused as a path, by words that do not depend on the
  conversation, so neither tells whether a conversation exists. A conversation is its Session and its Lane,
  so a fork is a conversation of its own with its own head; a Run submitted over REST or MCP with
  no Web conversation has none to name.
- *The manifest is the list, the disk holds bytes.* What a head carries is the manifest of its
  snapshot, less the top-level names a head leaves out (`tmp/`, `notes/`, `skills/`): a head staged
  while `skills/` was still carried names it, so the tools never list or read those names, whatever
  a head holds, and the Skill's copy is no part of any conversation's files. A file is read only if
  the manifest names it, by a path built from the owner, the Session and the head's Run, walked a
  component at a time without following a link, and its bytes must be the size and digest the
  manifest gives; nothing the tree holds beyond the manifest, the content store or a staging
  directory can be named.
- *Every reader's view.* The record is shown through the view of a reader who is not allowed a
  protected Skill's text ([ADR 0061](0061-a-protected-skills-text-is-masked-at-the-readers-edge.md)),
  whoever the owner is: the owner who may read it in the Web is not the reader of the conversation
  the text is brought into, and what a Run reads becomes part of that conversation's record. The
  answers are masked as the history page masks them, and so are the questions, the commands and the
  title; so are the titles, the goal and the Schedule's words of `sources.md` and `goal.md` and the text
  of each note, and a copy of one of them is the text as shown. A copy of `files/` is the bytes the Run
  wrote, and a published file is the bytes the owner's download serves, which publication already held to
  the same rule ([ADR 0046](0046-a-skills-documents-are-its-authors-to-publish.md)).
- *What access was withdrawn from is not taken back.* A conversation's record is what its owner was already
  given: the answers, the steps and sources shown, the files kept and published. The tools read it as the Web
  history page shows it, under the owner and not under the workspaces the turns searched, so a workspace the
  owner can no longer query does not unread what an earlier turn found there: what they have is theirs, and
  the agent reads no more than they can. What is withdrawn is what is new: a new retrieval of that
  workspace, and the original documents (a source download and a visual asset are checked against the
  rules when they are asked for). A Run that nobody submits is held to the same line (it takes the
  workspaces the owner still reads), as is a message's wake.
- *Only a read.* The tools write nothing of the other conversation, its Session or its Lane
  head: the server keeps no read state, a read does not move a head, a snapshot, an `updated_at`
  or a retention clock, and no memory pass is started.
- *What is gone is not found.* The tools read the rows the Web reads, so a conversation the owner
  deleted, a workspace they reset, a turn whose Run the retention pruned and an Artifact no longer
  available are not there from the next call (a reset takes the files only: the notes are the Session's
  memory and stay, as they do for the Run that continues it). A copy that began before the database change that removed them committed can still
  finish from the trees, which are removed after it; one that meets a tree already gone leaves
  nothing.

**Between the owner's conversations there are three actions: read, copy over and send a message.** Read and
copy over are above. The third, `send_to_conversation`, puts a piece of text into another conversation of the same
owner: a conclusion, a request or a handoff, which the Agent of one conversation writes and the harness delivers,
marks, bounds and charges. It takes no file (the sender names a path and the other conversation copies it), and
no other owner's conversation can be written to by any of the three.

- *What a message is.* A row in `web_conversation_messages` for each end: one `received` in the target's record, one
  `sent` in the sender's, each ordered by the conversation's own counter that turns and commands share, so the Web
  shows it where it came and the sender's record says to whom it went, what, and whether it asked for a turn. The
  row names the other conversation and the title it had when the message was sent, and neither is a foreign key to the
  other: deleting a conversation takes its own rows only. Each is in `transcript.md` of the conversation it is in, as
  every reader is shown it. The Web draws one as a card of its own, neither the reader's words nor an answer.
- *How a Run reads it, and exactly one Run does.* A Run takes in the messages that came to its conversation after
  the last Run of it that read some and finished, and before its own turn (the number of its turn comes from the
  same counter, so the set is fixed and the same whenever it is asked). What a Run took is recorded on its own
  turn (`web_conversation_turns.messages_read_through`, the furthest message of the block it was given), and only a
  Run that finished well counts: a Run that failed or was cancelled read nothing in this sense, so the next Run is
  shown the messages again, and no message is read by two Runs that finished. The block follows the transcript, says
  it is data (no authority, no override of the owner's request, to be acted on only where it serves what the
  conversation was asked to do), and quotes each line of the words, so no line of theirs can pass for a marker of the
  block. The block holds the oldest unread messages up to 20 and up to a character bound (`MAX_BLOCK_CHARS`, 40,000
  characters, a sixth of the room kept for context that is not history, and the first message is always taken); what
  does not fit is not read, is counted at the foot of the block, and is read by the next Run. The Web history pages
  count messages in their page size, so a long run of them cannot make a page without bound, and the record
  (`transcript.md`) cuts one message at 4,000 characters and says how much more the Web holds. Every title and
  every body in the block and in a record passes the reader's view of a reader who holds no protected Skill's text
  ([ADR 0061](0061-a-protected-skills-text-is-masked-at-the-readers-edge.md)). This is the reason a message is data
  and not an instruction: the Agent that wrote it may have read an untrusted page, so its words are no more the
  owner's than a server's description of itself is. Messages are not folded into a Session's transcript and a later
  Run does not read them again.
- *Waking is the sender's choice, and the default is none.* A message only waits unless the sender asks for a turn.
  A turn that was asked for is started through the path that starts every turn nobody typed (a Schedule's Fire
  starts one this way): the next turn of the conversation, `continuation_kind = message_wake`, with the harness's own
  fixed words as its question (the sender's title and the message are in the data block, never in the words a Run takes
  as the reader's). It is not steered into a live Run, whose steering takes the words as the
  reader's. A conversation whose Session is working waits, and the settlement of the Run that holds the Session
  starts it: busy is a Session's, so a wake waiting in a fork is found from any conversation of the Session, the one
  that has waited longest first. A settlement offers the Session in this order: the reader's queued messages, then a
  goal's next round, then the wake. Two senders who wake one idle conversation name one turn when they see the same
  wakes (the key and the fingerprint of the request come from one set), and a sender who meets a turn another
  started is told it was woken by someone else. Nothing that fails once the message is kept fails the send: the
  receipt says the message was delivered and why it did not wake (`the turn could not be started just now`). The tool
  says which of delivered, woken or waiting for the Run to end it was, and a record says a message *asked* for a turn,
  because it was granted the asking and a turn may not have followed. The turn is nobody's submission, so the
  Runtime Policies' per-caller rules (the effort ceiling, the limit of Answers working, the sandbox's egress) are not
  read for it: it is accepted under the values the target conversation's own newest Run was accepted under, kept in that
  Run's accepted input (ADR 0042), never the sender's and never the defaults. The same holds for a wake the send starts
  at once and one a settlement starts, and for the reader's queued message and a goal's next round that the same
  settlement delivers. A conversation whose newest Run kept no record of them (one accepted before they were kept) is
  delivered the message and not woken. A wake the target's limit of Answers working refuses is not lost: the message is
  delivered, the receipt says it was not woken, and the turn starts when a place is free (when any Run of the owner ends,
  and in the recovery sweep), the wake that has waited longest first. A wake is also asked of the access
  rules, as the Run it follows was: it takes the workspaces the owner still may query, and starts nothing
  where there are none (the message stays delivered and the owner is told once, `conversation.turn_refused`).
- *Three limits, in the Runtime Policy `conversation_messages`, pinned into the Run when it is accepted.* A message
  that asks for a wake carries the step of its chain: a turn a person or a Schedule started sends at step 1, a turn a
  message woke sends at the step of the wake that started it plus one, so two conversations can ask one another for work
  and report back as long as they like within the limit (default 20), and stop when nobody is watching; the next turn a
  person starts begins a chain again. Two hourly counts bound the wakes a loop could cause: the owner's (default 60) and any one
  conversation's (`wake_per_conversation_per_hour`, default 12, whoever sends them), counted by the statement that
  grants a wake under one lock per owner, so senders who wake at once cannot each take the room that only one has. Past
  any of the three a message is delivered and wakes nothing, and the tool says so and why. A message
  that only waits is never limited. No depth rule stops a turn a message woke from answering, because
  that is what asking another conversation to do something and to say when it is done needs.
- *The words are checked as a published file is.* A message that reproduces a protected Skill's text is refused whole.
  Its length is bounded to a paragraph or a few (20,000 characters).
- *Provided to* a Run, a Schedule's included, pinned at acceptance with the other two tools; never to a Child.
- *A Run may be asked for none of the three.* The request's `independent` (REST and MCP) is pinned at acceptance
  into the Run: none of the three tools is declared to it, and the messages sent to its conversation are not read
  (they stay in the record). A follow-up, a fork or a goal round of such a Run was accepted the same way. It is the one
  switch for a caller who wants a Run that cannot be influenced by what came before; Profile Memory, which is the
  owner's across conversations, has its own switch and is not touched. The Web offers it to the first turn of a new
  conversation, where the reader's choice (a toggle in the top bar, which is a property of the conversation and not of
  one turn's options) is the same request field, carried by the first message or by a `/goal` that starts the
  conversation's first round; a later turn of that conversation is accepted as the conversation began, and its history
  says so. A Run that is not independent is not held back by the switch of any other: a REST or MCP Run reaches the
  owner's Web conversations through the Agent, since the owner's token is the owner, and `independent` is the
  countermeasure for a caller who does not want that.
- *An independent conversation is not written to, and is read as any other.* A message to a conversation begun
  independent is refused, and the refusal is decided by the statement that keeps the message, so a message and an
  independence that began between the two checks cannot both stand; no wake is ever granted for one, and the
  settlement's sweep leaves it out. Other conversations may still read and copy from it: the switch protects a Run
  from what comes in, and what it wrote is the owner's like the rest of the record. A Schedule may be
  independent, fixed when it is made, and then every Run it starts is accepted independent (ADR 0103 Decision 19); a
  Schedule made by a Run that is itself independent is independent.

**A continuation's admission fingerprint describes the caller's submission.** A
continuation's Session is its parent's and a Fork mints its own Lane per attempt; neither is
the caller's input, so `_continuation_fingerprint` leaves both out of the hash. Leaving the
Lane in made every retry of an identical submission look like changed input.

## Considered options

- **Treat a Fork as a fresh start with an empty Agentspace.** Rejected: it discards the
  state the branch is supposed to branch from, and it is what makes the product's own copy
  false.
- **Define Fork as redoing the answer, seeding the Lane before the terminal assistant
  Entry.** Rejected as a product action, not as a mechanism: it is a retry, turn-accurate
  forking already expresses it by forking at the preceding turn, and one operation with two
  meanings is what produced the divergence.
- **Share one mutable Agentspace directory across every Run of the Session.** Rejected: it
  introduces a second fencing domain (the Epoch handoff is anchored to the Run row), two
  Lanes would write one directory with no lock, and a failed Run would leave half-written
  files the next Run trusts. A committed head with private per-Run copies and one commit
  point keeps the fencing.
- **Extend lineage adoption to filesystem-backed kinds instead of carrying.** Rejected:
  adoption is lazy, handle-triggered, blob-plane and read-only, against bytes another Run
  holds; a branch seeds a mutable plane the new Run will edit under its own fence. Adoption
  stays available for what it is for ([ADR 0013](0013-lineage-adoption-of-earlier-run-resources.md)).
- **Share one workspace across the owner's conversations.** Rejected: it is the shared tree above
  with a wider blast radius. A conversation stays its own, and another's files are taken by copy.
- **Adopt another conversation's files as Resources, or hand the model a handle.** Rejected: a file
  here is a mutable workspace file the next Run edits, not immutable bytes
  ([ADR 0023](0023-a-published-product-is-a-resource.md)), and a handle would be a second address
  space for what a path in a tree already names.
- **Offer Fork only on the newest turn.** Rejected: choosing the divergence point *is*
  Fork's main scenario, so restricting it to the tip reduces the operation to "duplicate the
  conversation as it stands".
- **Gate the per-turn Follow-Up to the Lane tip.** Rejected: the composer is the tip's
  Follow-Up, so the control would duplicate it, and that duplication is part of what let the
  divergence survive review.
- **Keep a per-turn Follow-Up that continues at the tip.** Rejected: the control names a
  turn it does not continue from.
- **Make an earlier turn's Follow-Up branch from that turn.** Rejected: that is Fork, and
  nothing can be inserted into the middle of a Lane.
- **Let the caller name the branch Entry.** Rejected: identifiers embedded in message text
  are not references, clients would have to know Entry identities, and a Run's terminal
  state is a server-side fact.
- **Derive the Fork's Lane and Session from the submission.** Rejected: a Lane outlives the
  idempotency row that named it, so reusing a key after retention would have reopened the
  branch a previous Run left behind.

## Consequences

Out of scope, deliberately, and not to be imported later by analogy: any mid-Run rewind (a
Run's internal turns are not product checkpoints), merge, diff, compare or linearize
operations, working-tree history, and any branch/commit/ref vocabulary in the product
surface. Lane and Web Conversation remain the names.

The three places that describe a Fork (the Web dialog copy, the two MCP descriptions and
the continuation builder's docstring) move in the same change as the behaviour, since three
surfaces stating three things is how the divergence arose.

Residual risks, to revisit rather than extend silently. The chain of parents is the Runs'
`parent_run_id` links, which stands for what a Run started with: a Follow-Up that names an earlier
Run than its Lane's tip (a REST or MCP caller can) started from the tip, so for it the chain is an
approximation, and so is a chain that crosses a Run whose row retention or a deleted conversation
removed, where the walk stops: a Fork whose first Run is claimed after that holds what the chain
still holds, and once it has claimed, its Lane no longer depends on the chain. The Session keeps
its newest 32 snapshots and each Lane's head: a Fork whose fork point's own snapshot has gone is
seeded from the nearest older snapshot on its chain that the Session still keeps (the files an
earlier phase left, not the fork point's), and from none when no Run on the chain has one, saying
so in the log; either way it still receives the Session's notes. A seeded epoch needs room for the snapshot's bytes on
top of the epoch-copy headroom every Run needs, and a Fork from a Lane with many large files pays
that once per Fork.
