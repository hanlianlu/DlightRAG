# A Run's children are watched in the Inspector

The Web shows a Run's agents, its own and its Child Sessions, in a non-modal dock in the Inspector, beside
Sources and Files, and a turn offers that dock whether its Run is still running or settled. Watching live
work does not take over the page that shows it, and a settled Run's children stay reachable. The dock
reads and never operates: what it holds and how it is laid out is
[ADR 0085](0085-the-run-panel-is-an-overview-and-steps-belong-to-the-agent-page.md); this ADR holds why it
is a dock, and what the roster reads and the API commands that remain.

## Status

Accepted and implemented.

## Context

A roster of children can be built several ways, and four things decide the shape it takes, all of them
visible to a person using it:

- **A monitor must not block what it watches.** A dialog that follows a Run still streaming hides the
  answer being written by the very work it shows.
- **It must be reachable after the Run is over.** The roster is durable, so a settled or reloaded turn has
  to offer a way back to its children, their Results and their Evidence; if it came only from live events,
  a reload would lose it.
- **It must not read as a log.** One line per child followed by a stacked transcript of raw tool output is
  a log, not a record a reader can look something up in.
- **A question to the parent is not the owner's to answer.** A child's `ask_parent` goes to the parent
  agent and lapses after `child_guidance_timeout_seconds` (default 300); the owner may answer it through
  the API, and usually does not need to.

## Decision

- **One Inspector kind.** `traces` is one of the Inspector's kinds (`InspectorKind`: `files`, `sources`,
  `traces`, `live`, `agentspace`): the same panel in a split on a wide shell and a modal drawer in the
  compact shell, closed with the conversation like Sources (`closeConversationContent`). It is not closed
  by a click on the chat, because it is a monitor rather than a lookup; in the compact shell the drawer's
  scrim takes that click and closes it, as it closes Files and Sources.
- **The panel's own width chooses the layout.** Wide (from 46 rem, `NarrowController` in
  `inspector-traces.ts`), the Run overview sits beside the selected agent's page; narrow, the overview
  folds to one line above the agent switcher and the page. The measure is the panel's, not the viewport's,
  since the user resizes the dock.
- **A turn offers its traces whatever state its Run is in.** Every turn that has a Run shows a quiet
  "Agent traces" button, with a live dot while the Run runs and no counts: a count would need a roster
  fetched for every turn to save one click, so the turn's wire carries none.
- **The roster says when and how many.** A child's status carries `started_at`, `finished_at` (null while
  it runs) and `pending_questions`, from its latest Operation and the guidance table, and the roster page
  states the Run's own row the same way (`run_status`, `run_started_at`, `run_finished_at`), so the main
  agent is drawn from the facts a child's row is drawn from instead of an invented clock.
- **A question is the parent's.** The agent page reads "Asking the parent · expires in N min" with the
  question, and offers no box to answer it: the parent agent answers, and an owner who wants to act
  returns to the conversation.
- **The Inspector reads; it does not operate.** The dock offers no steer, continue, cancel, or reply
  ([ADR 0085](0085-the-run-panel-is-an-overview-and-steps-belong-to-the-agent-page.md)). The API's child
  control routes keep their contract for clients that call them directly:
  `POST /web/api/answer/{run_id}/children/{child_session_id}/control` (`steer`, `continue`, `cancel`, with
  an `Idempotency-Key`, and `reauthorize_user_cancelled` for work the user cancelled),
  `POST /web/api/answer/{run_id}/child-guidance/{request_id}/reply`, and their REST twins. The server
  refuses every command to a child whose Run is over (`terminal_child`, `run_terminal`, answered `409`).
- **Activity is what the public projection holds.** The transcript projection omits tool arguments, so a
  step is the tool's verb, its bounded subject, and an excerpt of its result
  (`public_transcript_message`). A child's status line states its elapsed time and, when
  `usage.total_tokens` is present, its tokens; usage keys are provider dialects and are attributed when an
  Operation settles.

## Considered options

- **A modal dialog over the chat:** rejected. It is cheaper, and it still hides the answer the children are
  working for.
- **Child cards inside the chat transcript:** rejected. The transcript is the answer; worker detail would
  grow it without bound and re-render with every tick.
- **Counts in the turn's entry through a shared roster store:** rejected. It costs a store and a fetch per
  turn to save one click.
- **Exposing tool arguments in the transcript projection:** rejected. The projection is public status
  only, and nothing here needs more.
- **Keep the child controls in the dock:** rejected. Steering is a conversation act, and a review surface
  that also writes has a second command surface to keep correct (ids, idempotency keys, outcomes,
  authorization); ADR 0085 holds the decision.

## Consequences

- A surface for live work is an Inspector kind rather than a dialog: the Run's traces, the live browser
  preview, Sources, Files and the Agentspace share one panel, one focus-return rule and one close rule.
- A reader who wants to act on a child returns to the conversation, where the parent agent is steered, or
  calls the API routes above.
- The child status carries three fields (`started_at`, `finished_at`, `pending_questions`), all
  optional for a client that does not read them.
