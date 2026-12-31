# ADR 0137 — Seldom-Used Tools Are Listed by Name and Loaded When Wanted

**Domain**: Agent Harness, Context & Tools

## Status

Accepted and implemented, for the models that were run through `scripts/run_tool_choice_eval.py`.

## Context

Every request carried the definition of every tool its Run holds. On the reference deployment a question that
needs no tool at all cost about 41,000 input tokens: 19,000 for the 52 tools of two personal Connections, 5,000 for
the Schedule tools and the browser, 12,000 for the other built-in tools. In a week of 28 conversations that used
tools, three of those 57 seldom-used tools were ever called. A cached prefix makes the definitions cheap; they
still take the context a Run works in and the time to a first word, and each Connection an owner adds takes more.

Skills already work the other way: a line each, and the document when it is wanted. Some providers now let a
client do the same with tools, on the wire: the model asks, the client answers with the definitions, and they are
appended after the history, so nothing before them changes and the cached prefix stays.

## Decision

### 1. What is loaded when wanted

A Module says of each tool, where it declares it (`DeclaredTool`, `engine/agent/run/contract.py`), which it is. There is no
default, so a new tool does not compile until somebody has decided:

- a `ToolGroup`, the line it is listed under: a tool most Runs never call. These are every tool of a Connection, the four
  Schedule tools of a turn a person started, `browser`, and the three personal-Skill publishing tools (`publish_skill`,
  `delete_skill`, `set_skill_enabled`).
- `EVERY_REQUEST`: most Runs call it, or a Run that had to ask for it first would do worse than its definition costs. These are
  the others (including `load_skill` and `materialize_skill`), and the `update_schedule` of a Run a clock started, which is how
  that Run paces or ends itself.

### 2. The loader

`load_tools(names)` is the kernel's own tool (`engine/agent/run/tool_loading.py`), composed when the
Run's model can load tools (`can_load_tools`, `engine/ai/tool_loading.py`) and the Run holds a tool with a group: there is no
setting. It takes exact names from the list, and a Connection tool's own short name where one tool alone has it.
A name that is exactly a declared tool's is that tool, before any short name. It does not search or rank: the model chooses,
the code looks up.

The list stands in the reference message ahead of the transcript ([ADR 0015](0015-prompt-prefix-stability-and-cache-anchored-accounting.md)),
the same for the whole Run: a line for each built-in group, and for each Connection a block marked as external data with
a line for each tool, its name and the first sentence its server says of it, cut at 150 characters.

### 3. The Plan is unchanged

The accepted Plan holds every tool, loaded or not, and `load_tools` beside them. Execution, permissions, the dispatch gate,
effects, the loop guard, traces and labels go by a tool's own name and do not know of loading. That the Plan holds
`load_tools` is what tells a later attempt, whichever process runs it, that this Run loads its tools; nothing else records it,
and a Run goes on as it was accepted when its deployment's model is changed.

### 4. What is stored and what is sent

A load is stored as an ordinary call with a sentence for its result. When a request is composed, `place_loaded` puts the
definitions beside the result of the load that asked for them: a name once in the whole request, never one that is
declared, and none the Session no longer holds. The Responses adapter writes such a pair as the provider's own
`tool_search_call` and `tool_search_output`, and any other load as the ordinary call it is. A Session that loaded tools
therefore stays readable to a release or a model that does not.

The definitions are in the persisted request, so an exact retry sends them again and the estimator counts them.

### 5. No call without its definition

A call to a tool whose definition was not in the request the model answered is not made. It settles as invalid arguments and
says to load the tool first: arguments guessed from a name can be valid and still wrong.

### 6. Compaction and Children

A load that a summary covers is made again by the harness, right after the summary, with every tool it had brought, called
or not: a loaded tool stays loaded. A Child is declared the tools its parent named, whole; the others it holds follow the
same rule where its own model can load. A parent that names `load_tools` among them gives the Child the other tools it may
hold that are loaded when wanted.

## Consequences & Boundaries

- Measured on `deepseek-flash` on 2026-12-27 ([tool choice eval](../tool-choice-eval.md), three runs of each case): a request of a
  question that needs no listed tool went from 33,500 tokens to 20,600 with four Connections, and was answered rightly every
  time both ways; the cases that need one were right 109 times in 114 with every tool declared and 106 times loaded, and the
  eight cases that had failed, ten times each, 72 and 71 times in 80. Loading costs one more model turn and about two seconds.
  With alphaXiv's own tools a request went from 42,000 tokens to 19,800. It saves room in the context, hardly any money:
  most of what it leaves out is read from the provider's cache. Note: those 2026-12-27 counts preceded moving the three
  personal-Skill publishing tools into `ToolGroup` (follow-up eval pending).
- Before going back to a release without this decision, let the Runs accepted with a loader end.
- Chat Completions, Anthropic and Gemini declare every tool. OpenAI's Responses API takes the same items by its documents; its models are
  added to `can_load_tools` when they have been run through the comparison.
- Rejected: one generic `call_tool(name, arguments)` (everything that goes by a tool's name goes blind, and the dispatch gate refuses it);
  adding a wanted tool to the request's tool array (it opens the request, so the cached prefix is lost each time); listing also the
  goal, Child, memory and research tools (nearly every long Run would load them first).
