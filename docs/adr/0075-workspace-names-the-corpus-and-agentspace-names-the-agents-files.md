# ADR 0075 — Workspace names the corpus, and Agentspace names the agent's files

**Summary / 摘要**

Two different things were called "Workspace": the corpus scope a reader administers (工作区; internal
**Corpus Workspace**) and the model-visible files the agent works in. **Workspace** names the corpus scope
and nothing else. **Agentspace** — one word, capital A — names the agent's durable file space for one
conversation: the model-visible files its Runs work in, carried from one Run to the next, with each
settled Run leaving a restorable snapshot of it. The word is used on the reader surface (the topbar
button, the Inspector panel, the agent-side "Reset Agentspace") and in the language layer of the code:
the classes, type aliases, functions and module file names of agentspace-owned code say Agentspace, and
corpus code keeps bare Workspace. What a client, a deployment or the model can see keeps `workspace`:
PostgreSQL tables and columns, HTTP routes, wire JSON keys, configuration keys, error and health
identifiers, the operator CLI, and the model-facing prompt text, which is cache-anchored (ADR 0015). A
structural test on each side keeps the two vocabularies apart.  
两个都叫 "Workspace" 的东西是分开的：读者管理的语料范围（工作区；内部称 **Corpus Workspace**），和 agent 工作的
模型可见文件。**Workspace** 只指语料范围；**Agentspace**（一个词，大写 A）指 agent 在一个会话中的持久文件空间
——它的 Run 所工作的模型可见文件，跨 Run 延续，每个已结算 Run 留下可恢复的快照。这个词用在读者界面（顶栏按钮、
Inspector 面板、agent 侧的 "Reset Agentspace"）和代码的语言层：agentspace 一侧的类、类型别名、函数与模块文件名
说 Agentspace，语料代码保留裸 Workspace。客户端、部署与模型能看到的仍用 `workspace`：PostgreSQL 表与列、HTTP
路由、wire JSON 键、配置键、错误与健康标识、运维 CLI，以及因前缀受缓存锚定（ADR 0015）而不动的面向模型的提示词。
两侧各有一条结构测试把两套词汇隔开。

## Status

Accepted and implemented. The reader surface says Agentspace in both locales; the living documents
(Domain Language, CONTEXT.md, the trust and operations pages) use it for the agent's files and leave
Workspace to the corpus; the code's language layer follows Decision 4, and the protocol keeps its
spelling under Decision 5.

## Context

The product had one word for two things, and both were reader-facing.

**The corpus scope.** "Workspace" (工作区) is the named, authorized unit of documents a deployment
administers: the Files inspector resets and deletes workspaces, Workspace administration creates them,
Access Rules map JWT claims to workspace patterns, and an accepted Retrieval or Answer Run pins the
authorized Workspace set it ran on. Domain Language names it **Corpus Workspace** and defines it as one
corpus runtime's named, authorized scope.

**The agent's files.** The model-visible files one conversation's agents write with rooted tools were
"Agent Workspace" — and in the Chinese locale also 工作区, because there was no second word either. The
Web surfaced them under the corpus's label: the topbar button said Workspace and opened an Inspector
panel titled Workspace, and that panel's "Reset workspace" sat one step from the Files panel's "Delete
workspace". A reader had to infer from the panel which thing a control acted on, and the two actions have
different blast radii: resetting the agent's files keeps the conversation and its answers (and clears
the files of the whole Session, so of the forks taken from the conversation and the one it was forked
from too, which the confirmation says); deleting a workspace also deletes its corpus data.

**The agent's files are not a scratch tree.** Each settled Run commits a snapshot of the space, the
Inspector lists those snapshots and their branches, and a later Run, Follow-Up or Fork continues from
them. "Workspace" described a temporary working area; this is the conversation's carried file space.

**The word reached the data-protection documents.** The retention schedule and the data map must name
the corpus and the agent's files differently, or a DPA drafted from those pages would use one word for
both.

**The cost grows with every surface and every module.** The agent's snapshots belong to the conversation
Inspector; the corpus belongs to Administration and Access Rules; both keep growing. Every new label or
class that says "workspace" has to be read in context and can be read wrong. In the code the residue was
concrete: two `WorkspaceChange` types lived side by side under `frontend/api/` with different meanings
(the corpus mutation kinds, and the added, changed or unchanged state of a file in a saved copy), the
agent's store and the corpus registry differed by one word in the same adapter layer, and a log search
for `workspace` found both spaces' failures. None of this confused the machine, since modules, tables and
routes are distinct namespaces; it confused people, who are the only reader of a vocabulary.

A name has a price that depends on where it lives. A table or column rename is a migration, a route or
wire-field rename is a client-visible change, and a prompt line is prefix-cached (ADR 0015); keeping
`workspace` there is a decision with a price and a benefit. A class or module name costs nothing to change.

## Decision

**1. Workspace names the corpus scope, always.** On every reader-facing surface and in every living
document, "Workspace" (工作区) means the authorized corpus scope — Domain Language's **Corpus Workspace**
— and nothing else. Corpus-side copy keeps its word: Workspace actions, Delete workspace, Corpus Reset,
Workspace Delete, Workspace Creator, and the authorized Workspace set.

**2. Agentspace names the agent's durable file space.** **Agentspace** is the model-visible files one
conversation's agent works in, carried from one Run to the next; each settled Run leaves a restorable
snapshot of it. It is one word, capital A, in every position of a sentence, including Chinese copy, where
the English word is kept as Run already is; only a code identifier such as `app.agentspace` is lowercased
by code convention. It is never written "Agent Workspace", "Agent workspace", "agent workspace", "Agent
Space" or "agent-space".

**3. The reader surface says Agentspace.** The topbar button, the Inspector panel's title, tab and copy
("its Agentspace"), and the agent-side reset action ("Reset Agentspace") use the word in both locales; the
component and module that own the surface are `inspector-agentspace.ts` and `DlInspectorAgentspace`, and
its store key is `app.agentspace`. The corpus side (the Files inspector, Workspace administration) keeps
Workspace / 工作区. The Web copies both locales from this map, and the Chinese locale keeps the English
word, so the product names the space the same way in both.

**4. The language layer of agentspace-owned code says Agentspace.** A declared class, dataclass, type
alias, function, method or module file name that means the agent's files uses the product noun:
`Agentspace*`, `*agentspace*`. Examples: `ConversationAgentspace`, `AgentspaceHead`, `AgentspaceSnapshot`,
`AgentspaceFile`, `AgentspaceFileVersion`, `AgentspaceChange` (the saved copy's added, changed or
unchanged), `PGAgentspaceStore`, `RunAgentspace`, `AgentspaceSeed`, `StagedAgentspaceHead`,
`AgentspaceUnavailable`, `AgentspaceIntegrityError`, the Execution Environment's `AgentspaceAccess` and
`AgentspaceQuotaExceeded`, `encode_agentspace_text` and `replace_agentspace_file`, the conversation
service's `agentspace()`, `agentspace_snapshot()` and `reset_agentspace()`, the Web's
`readConversationAgentspace()` and `resetConversationAgentspace()`, and the modules
`engine/agent/run/agentspace.py`, `engine/runtime/agentspace.py` and
`adapters/postgres/answer/agentspace.py`. The renames are declarations only: tool results, prompt text,
Skill documents, configuration keys, log prose that quotes a protocol id and constants named after a
configuration key (`WORKSPACE_MAX_BYTES`) are text and protocol and keep the spelling Decision 5 lists.

**Corpus and RAG code keeps bare Workspace.** It is the corpus's own word: `application/corpus_admin/`,
`adapters/postgres/corpus/`, the corpus's REST and MCP surfaces, `application/access/`, `engine/rag/`,
`adapters/http/browser/workspace_models.py`, `adapters/http/browser/routes/workspaces.py`, and the Web's
`api/workspaces.ts`, `stores/workspace-store.ts`, `ui/workspace-scope.ts` and `ui/workspace-create.ts`.
Its `WorkspaceChange` (mutation kinds), `PGWorkspaceRegistry` and the like are correct names and do not
move.

**5. The protocol keeps `workspace`.** With the corpus it is the corpus scope; with a Run, a conversation,
an epoch or a snapshot it is the Agentspace.

- **PostgreSQL tables and columns**: `dlightrag_session_workspace_heads`,
  `dlightrag_session_workspace_snapshots`, `dlightrag_answer_workspace_inventory`,
  `agent_workspace_epoch`.
- **HTTP routes and wire fields**: `/web/api/conversations/{conversation_id}/workspace`,
  `/workspace/snapshots/{run_id}`, `/workspace/files` and `/workspace/reset`, with the wire JSON keys the
  Inspector reads (`heads`, `snapshots`, `files`, `change`, `changes`).
- **Configuration keys**: `answer.agent.workspace_root` and the workspace bounds.
- **Error, health and operator identifiers**: `agent_workspace` (the dependency and health id),
  `workspace_integrity_error`, and the operator CLI `dlightrag-workspace-audit`. A reader-facing or
  operator-facing message may say Agentspace while the identifier that carries it keeps the code word.
  `workspace_not_found` is the corpus mutation outcome and is not an Agentspace identifier.
- **Model-facing prompt text**: the prompts, Tool descriptions and Skill text the model reads say
  workspace (and "working directory") for these files. Prompt prefixes are cache-anchored, so a rename
  changes the cached prefix of every Run and belongs to a prompt-version change (ADR 0015), not a naming
  one.

**6. Code that is neither declaration nor protocol may keep either word, but must not blur them.** Local
variables, dataclass fields that mirror a wire or column name, SQL string literals, JSON keys and log
messages that quote a protocol id stay as written. A file that names both concepts gives the corpus one
its qualifier, or lives in a corpus module.

**7. One structural test per side keeps the vocabularies apart.** `tests/unit/test_agentspace_vocabulary.py`
parses the Python sources, classifies modules by path and fails when an agentspace-owned module declares a
`Workspace*` name, when a corpus-owned module declares an `Agentspace*` name, or when a renamed module file
reappears under its old path. `frontend/agentspace.structure.test.ts` scans the Web sources and fails when
the agentspace modules (`api/conversations.ts`, `ui/inspector-agentspace.ts`) declare a `Workspace*` name,
when the corpus modules declare an `Agentspace*` name, or when two modules under `frontend/api/` export the
same name, the collision class that started this.

**8. The avoid list.** For the agent's files, avoid **Agent Workspace**, **agent workspace**, **working
directory**, **working dir**, and bare **workspace** on any reader-facing surface. For the corpus, never
write **Agentspace** or **agentspace**. "Agentspace" is one word with a capital A; "Agent Space" and
"agent-space" are always wrong.

## Alternatives considered

- **Keep "Agent Workspace", qualified with a capital.** It still contains the overloaded noun, so every
  shortened sentence ("its workspace", "the workspace quota") keeps the old ambiguity, and two words with
  a space read as a description rather than a product name.
- **"Run files".** Wrong grain: the files are carried from Run to Run and a settled Run leaves a snapshot
  of the conversation's space, so "Run files" says the opposite of where they live and suggests they are
  products of one Run rather than the space it worked in.
- **"Sandbox".** The product uses that word for the container a Run's processes run in (the Run Sandbox,
  ADR 0122). It names isolation, not a durable, restorable place where the agent's work lives, and reusing
  it would claim a guarantee the space does not make.
- **"Agent folder".** Understates a filesystem with branches, snapshots and file history, and collides
  with the Files inspector's folder vocabulary, where "folder" already means a corpus directory.
- **Rename the corpus instead, and give the agent "Workspace".** Rejected: corpus Workspace is embedded in
  Access Rules, the public REST surface, the Files inspector and every translated reader string, and it
  is the accurate word for a named scope of indexed data. Renaming that side would be a client-visible
  migration to fix a collision the agent side can leave by taking a new name. The same argument keeps the
  corpus's code on bare Workspace: it is the older and larger surface, and the newer, smaller concept
  takes the new noun.
- **Rename the protocol too, so code and wire share one word.** A schema migration, a client-visible
  route and wire change and a prompt-cache change for a naming benefit no reader sees. If the product ever
  wants it, it is its own ADR and its own release.
- **Suffix instead of prefix (`*Agentspace`).** A suffix reads as a description and scatters related names
  alphabetically; the noun-first form matches the product and sorts the space's own names together.
- **Only add the naming tests, without the rename.** A test cannot separate two vocabularies that are both
  spelled the same; it would only lock whatever each file already says.
- **Rename local variables, comments and mirrored field names too.** Large, unreviewable, and it would hide
  the protocol mapping the code actually follows; the declaration layer is where a reader picks the word
  and where the ambiguity was.
- **Do nothing; let readers read the panel title.** Rejected: the two labels occurred in adjacent panels
  with different destructive actions, and the ambiguity already reached the trust documents.

## Consequences

- A reader can tell the two apart by the word alone: the topbar and the conversation Inspector say
  Agentspace; the Files inspector and every corpus control keep Workspace/工作区; and from any declaration
  `Agentspace*` is the agent's files and bare `Workspace*` is the corpus. The agent-side reset and the
  corpus-side delete do not read as variants of one action.
- The living documents say **Agentspace**, **Agentspace Epoch** and **Agentspace Inventory**, never Agent
  Workspace, Workspace Epoch or Workspace Inventory, and `docs/domain-language.md` is the naming authority.
- No migration, no wire change, no client change and no prompt-cache change follow from the word. The
  model still reads `workspace` in its instructions, so the model's vocabulary and the reader's differ; the
  mapping in Decision 5 makes that difference deliberate and not a second meaning.
- The Execution Environment's classes say Agentspace while its configuration constants keep `WORKSPACE_*`;
  a reader who wants the space reads the class, and a reader who wants the setting reads the key.
- Two structural tests own the rule, so the next module cannot quietly reintroduce the collision; a
  contributor who needs the corpus word in an agentspace module moves the code to a corpus module instead.
  Test file names that say workspace (`test_answer_workspace.py`) name a file, not a declaration.

## Deferred

- **Model-facing prompt and Skill text.** Still says workspace and "working directory"; renaming changes
  every Run's cached prompt prefix and belongs to a prompt-version change (ADR 0015).
- **Database, routes, wire fields, configuration keys, error and health ids, operator CLI.** Client- and
  deployment-visible; any rename needs a migration plan and its own ADR.
- **The snapshot's own product name.** This ADR names the space and states that each settled Run leaves a
  restorable snapshot, but does not name the snapshot or its change vocabulary beyond `AgentspaceChange`.
