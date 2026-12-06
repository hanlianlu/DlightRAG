# ADR 0127 — Model Connections live in PostgreSQL, sealed under the key ring, and a Run pins the bindings revision it was accepted with

## Status

Accepted, 2026-12-04; implemented, in the slices under [Landing order](#landing-order). It amends
[ADR 0006](0006-configuration-ownership-and-deployment-bindings.md) (model and Web provider secrets no longer live
in `.env`, and the endpoints that use them no longer live in `config.yaml`) and
[ADR 0102](0102-a-web-providers-keys-rotate-inside-its-chain-position.md) (a provider's key pool and the chain order
move into the same records; the rotation rule stands). It reuses, and does not change, the key ring of
[ADR 0012](0012-personal-connections-and-hot-plug.md), the pin-at-the-door rule of
[ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md) and the step record of
[ADR 0043](0043-a-step-records-the-model-parameters-and-prompt-digests-it-ran-on.md). It rejects adopting the
Strands Agents SDK's model configuration.

**摘要**：今天一个部署用哪些模型、拿什么 key 调，写在 `config.yaml` 的 `models.*` 和 `.env` 的 7 个模型 key 变量里（另有 3 个
Web 搜索 key），改了要重启；同一个 DeepSeek key 要为 extract/keyword/query/vlm 四个 role 各写一遍，Voyage 的 key 要为
embedding 和 rerank 各写一遍；而 Run 只钉了模型指纹，恢复时拿“当前配置”去比，配置一变，进行中的 Run 就以“模型已变”失败，
部署前得先排空。本决定把这些搬进 PostgreSQL：**Model Connection** 是一个账号在一个端点上的凭据（端点不可改、key 可轮换），
用部署已有的 key ring 封存（AES-256-GCM，与 Personal Connections 的 Grant 同一套，换 label）；**Model Bindings** 是
“每个 role 用哪个 Connection 的哪个模型、什么参数”的一份类型化文档，每次发布产生一个不可变的内容哈希 revision，按 CAS
切换 head，经 NOTIFY 加周期重同步传到 API、MCP 和 worker 每个进程，与模型目录 overlay 同一套机制。Run 在受理时钉住 head
revision，执行和恢复都按钉住的 revision 解析端点，所以热切换只影响之后受理的 Run，恢复永远不会悄悄换模型；key 按 Connection
实时取，轮换会到达进行中的 Run，吊销会让它在下一次调用时明确失败。发布前对每个新的“Connection × 模型”做一次真实测试调用，
不过不发布。管理员在 Settings 的新“模型”页编辑（`auth_mode: none`/`simple` 下就是那位唯一的运维者），也可以用
`dlightrag-models apply` 命令或 REST。安装向导把答案写成一次性的种子文件，服务第一次启动、库里还没有配置时导入并删掉它，
所以装完第一次起服务就已配置好；之后启动只认数据库，不再读任何文件。`.env` 只留引导所需：
数据库密码、访问认证、沙盒服务 key 等；key ring 本来就是工作目录里的文件，不进数据库。删除 `models.chat/embedding/rerank/
catalogue`、`answer.web_sources`、10 个环境变量、“role 没 key 就整体回落到 default”这条隐式规则，以及“模型配置变了先排空 Run”
的启动检查，不留兼容层。Strands 的模型配置是进程内对象上的 TypedDict 加 `update_config()`，凭据来自 SDK 的环境变量，没有持久化、
加密、多进程传播和按 Run 钉住，**不采用**；只借鉴它“模型配置与客户端凭据分开”的思路。SaaS 留了余地（作用域、BYOK、按
Connection 计费），本次不建。

## Context

The product serves two shapes with one code path: a single operator on Docker Compose (`auth_mode: none`, one
person, often one Mac) and a multi-tenant SaaS (`jwt`, horizontal API, MCP and worker processes). On
2026-12-04 the operator reported that model and API configuration living in `.env` is hard to manage and cannot be
switched without a restart. The code confirms it and shows three further problems.

### What is static today

| Where | What | Read |
|---|---|---|
| `config.yaml` `models.chat.default` | provider, `api_family`, model, `base_url`, temperature, reasoning | once, at process start |
| `config.yaml` `models.chat.roles.{extract,keyword,query,vlm}` | the same, per role; the shipped file points all four at DeepSeek | once |
| `config.yaml` `models.embedding` | provider, model, `base_url`, `dim`, modality, concurrency, batch | once; bound into each `WorkspaceRag` and the Memory embedder when built |
| `config.yaml` `models.rerank` | strategy, provider, model, `base_url`, sampling | once; bound into each workspace's reranker and the federation reranker |
| `config.yaml` `models.catalogue` | startup capability profiles (the runtime overlay sits above them) | once |
| `config.yaml` `answer.web_sources` | Search and Extract chain order | once |
| `.env` | `DLIGHTRAG_MODELS__CHAT__DEFAULT__API_KEY`, `…__ROLES__{EXTRACT,KEYWORD,QUERY,VLM}__API_KEY`, `…__EMBEDDING__API_KEY`, `…__RERANK__API_KEY` | once |
| `.env` | `DLIGHTRAG_ANSWER__WEB_SOURCES__{EXA,TAVILY,DEEPSEEK}__API_KEYS` (comma-separated pools, ADR 0102) | once |
| `.env` | sandbox API key, PostgreSQL password, access mode and tokens, OTLP headers, Mailbox S3 keys, MinerU token, vertical data tokens | once |

`DlightragConfig` is a frozen `BaseSettings`; `_compose.py` closes over it, and `application/settings/projections.py`
projects it (`model_settings_for_role`, `rerank_scoring_model_settings`, `answer_model_runtime_settings`,
`rag_settings`) into the engine's input types (`ModelSettings`, `EmbeddingSettings`, `RerankSettings` in
`engine/ai/settings.py`). Every provider adapter receives its key inside those objects. Nothing re-reads them.

### The problems beyond "needs a restart"

1. **One key, written once per role.** The shipped deployment has three accounts (OpenRouter, DeepSeek, Voyage) and
   seven model key variables: the DeepSeek key four times, the Voyage key twice. Rotating DeepSeek is four edits that
   must agree; the setup wizard (`prerequisite_setup.py`) has a table of these names to keep them in step.
2. **Hidden fallback.** A role block whose `api_key` is omitted or blank is not an error: `ModelRoleSettings.overrides`
   drops it, and the role silently runs on the complete default model (`has_explicit_auth`,
   `_merge_partial_default`). `RerankSettings.scoring_model` does the same for the chat reranker. A typo in a variable
   name changes which model answers.
3. **A Run pins a fingerprint, not a configuration.** Acceptance writes `model_fingerprints` (provider, model, endpoint
   hash, API family) per role. Execution and recovery compare that pin with the fingerprint of the *current*
   configuration (`retrieval/execution.py`, `answer_runs/service.py`); on a mismatch a retrieval Run fails
   "model changed", and `validate_active_runs` at startup refuses a process whose active retrieval Runs target
   another model ("drain or owner-cancel them before deployment"). So today a model change is a drain-and-restart
   operation, and the pin protects recovery only by refusing it. Corpus Mutation Runs pin nothing: an ingestion
   recovered after a restart extracts with whatever model the new configuration names.

### What the repository already has

- **A key ring and envelopes** (`engine/credential_cipher.py`). AES-256-GCM, `{"active", "keys"}`, a file
  (`connection-keyring.json`) in the working directory that the first writer creates, deliberately not in the database
  whose backups hold the envelopes. Each consumer seals under its own label and a binding tuple, so an envelope never
  opens as another consumer's or for another row. Rotation is "add a key, point `active` at it, restart"; writer
  maintenance re-seals live envelopes under the active key (`ConnectionsService.maintain`). Connection Grants
  (ADR 0012) and Agent Accounts (ADR 0034) use it today.
- **Immutable generations bound per Run** (ADR 0012). Personal Connections publish immutable Connection Generations;
  acceptance writes a Run Connection Binding to the generation; credentials are Grants with a `secret_version`
  re-sealed by CAS; revocation is checked before network I/O.
- **A revisioned, propagated document** (`application/model_catalogue/service.py`,
  `adapters/postgres/model_catalogue.py`). The runtime catalogue overlay is one row whose revision is the SHA-256 of
  its canonical content, replaced by CAS on the expected revision, announced by `pg_notify`, and reloaded by every
  process through `PGNotificationHub`/`ChannelWatcher`, which also resynchronizes periodically, so a lost
  notification heals. A reader replica consumes but cannot publish. Publication validates the configured roles'
  reasoning levels against the candidate catalogue.
- **Pin at the door** (ADR 0042). A Runtime Policy is read when a Run is accepted and its answer is written into the
  Run; later changes reach the next submission of every process and no accepted Run.
- **Step records** (ADR 0043). Every model step stores `call.model` (role, provider, model, endpoint fingerprint,
  API family, served model) beside its content.
- **A rotating key pool** (ADR 0102) for Web providers: interchangeable keys, rotation inside the chain position,
  the chain moves on only when every key is out.
- **Deployment-wide administrator actions**: `model_catalogue.write` and `runtime_policy.manage`, held by the `admin`
  preset (`*`). Under `none` and `simple` the one deployment owner holds every action.

## Decision

### 1. Two records: a Model Connection holds where and with what key; Model Bindings say who uses it for what

A **Model Connection** is one account at one endpoint:

| Field | Mutable | Notes |
|---|---|---|
| `connection_id` | no | UUID; part of every envelope's binding |
| `name` | yes | the administrator's label ("DeepSeek", "OpenRouter team") |
| `base_url` | **no** | `null` for an SDK's own default endpoint; validated with `reject_url_credentials` and the deployment's endpoint policy (Decision 8). Changing it is a new Connection, because the endpoint is part of the model fingerprint |
| secret | rotates | a sealed document `{"keys": [...], "headers": {...}}`: one or more interchangeable keys (ADR 0102's pool) and any credential-bearing request headers a gateway needs. Sealed under label `model-connection`, binding `(connection_id, str(secret_version))` |
| `secret_version`, `key_id` | by rotation | `key_id` names the ring key; maintenance re-seals by CAS on `secret_version` as Grants do |
| `key_tag` | by rotation | the first 6 hex digits of SHA-256 over the first key, shown in Settings to tell keys apart; never the key or its suffix |
| `state` | yes | `active`, `retired` (no head references it; secret erased once no non-terminal Run's pin references it), `revoked` (secret erased now) |
| `last_check` | by checks | time, outcome, latency, error class of the last test call; never a response body |

A Connection says nothing about *how* it is called. The **use** names the wire, so one Connection serves many uses:
the shipped deployment becomes three Connections (OpenRouter, DeepSeek, Voyage), with DeepSeek used by four chat roles
and by the `deepseek` Web adapter, and Voyage by embedding and rerank. A use whose adapter calls a fixed host (Exa,
Tavily, the DeepSeek Web adapter) requires its Connection's `base_url` to be `null` or that host.

**Model Bindings** is one typed document (a Pydantic model in `application/model_connections/`, frozen, `extra="forbid"`):

```yaml
chat:
  default: {connection: <id>, provider: openai, api_family: response, model: z-ai/glm-5.3-flash,
            temperature: 1.0, reasoning: max}
  roles:
    extract: {connection: <id>, provider: openai, model: deepseek-flash, temperature: 0.0,
              reasoning: off, structured_output: json_object}
    keyword: inherit          # explicitly the default assignment of this same revision
    query:   {connection: <id>, provider: openai, api_family: response, model: deepseek-flash, ...}
    vlm:     {connection: <id>, provider: openai, model: deepseek-flash, ...}
embedding: {connection: <id>, provider: voyage, model: voyage-multimodal-3.5, dim: 1024,
            input_modality: auto, max_concurrency: 16, batch_size: 64}
rerank:    {enabled: true, strategy: voyage_reranker, connection: <id>, model: rerank-3-lite}
web:
  search:  [{adapter: exa, connection: <id>}, {adapter: tavily, connection: <id>},
            {adapter: deepseek, connection: <id>}]
  extract: [{adapter: exa, connection: <id>}, {adapter: browser}]
```

- Every chat role is either a complete assignment or the literal `inherit`. There is no "missing key means default":
  that rule, `has_explicit_auth` and `_merge_partial_default` are deleted. A chat reranker names its model or
  `inherit` the same way. The scorer's sampling comes from its own assignment alone, and nothing defaults it
  (`temperature` is sent only where the assignment sets one, since some model APIs refuse the parameter), so
  determinism is the administrator's choice on the models that support it.
- A chat assignment carries every non-secret field `ModelSettings` has today, with today's validators reused as they
  are (API family against provider, Gemini's Interactions wire and temperature refusal, Anthropic and `json_object`,
  reasoning against raw kwargs). `model_kwargs` and `agentic_model_kwargs` refuse any key `is_secret_key` flags:
  credential-bearing headers belong in the Connection's sealed secret.
- Embedding and rerank assignments carry today's `EmbeddingSettings` and `RerankSettings` fields minus `api_key`.
- A chat, embedding or rerank use takes a Connection with exactly one key until model wires learn ADR 0102's
  rotation; a Web use takes a pool and rotates inside its chain position as ADR 0102 says.

The engine's input types (`ModelSettings`, `EmbeddingSettings`, `RerankSettings`) stay what every provider adapter
receives. Only their source changes: a resolver builds them from a revision plus the Connection's opened secret,
instead of from `DlightragConfig`. The engine does not learn about Connections.

### 2. Revisions are immutable; publishing moves a head by CAS

- A revision is `sha256:` over the document's canonical JSON. Revisions are rows in
  `dlightrag_model_bindings_revisions (revision PK, document JSONB, parent_revision, published_at, published_by)`,
  never updated and kept indefinitely (each is a few kilobytes; they are the history Settings shows).
- `dlightrag_model_bindings_head` is a singleton row holding the active revision. Publishing inserts the revision if
  new and moves the head with `UPDATE … WHERE revision = $expected`, then `pg_notify` on the bindings channel, in
  one transaction. A stale writer gets a conflict carrying the current revision. "Restore" in Settings publishes an
  old document again; it gets its old revision back, and the head moves to it.
- Connections live in `dlightrag_model_connections`; secret changes `pg_notify('dlightrag_model_connections_changed', id)`.
- Bindings and catalogue publication take the same transaction-scoped advisory lock and each validates against the
  other's committed head, so a catalogue edit cannot remove a reasoning level a binding being published relies on.
- The singleton-row CAS store the catalogue overlay hand-wrote is extracted into one `RevisionedHeadStore` in
  `adapters/postgres/` and used by both. That is the second real consumer ADR 0012 waited for before extracting a
  seam; the catalogue's existing tests are the refactor's safety net.

### 3. Every process holds the head and resolves any revision

`ModelBindingsRegistry` (application layer, one per process) starts by loading the head, subscribes to both channels
through `ChannelWatcher` (which resynchronizes periodically, so a lost notification heals within one period), and
exposes:

- `head() -> ResolvedBindings`, the revision submissions pin;
- `at(revision) -> ResolvedBindings`, loaded once per process and cached forever, since revisions never change, with
  the keys of the Connections it names;
- on a `ResolvedBindings`, `chat(selector)`, `embedding()`, `rerank()` and the Web chains: the engine input object for
  one use, built without waiting from the keys the process holds. The keys of every Connection a loaded revision names
  are opened once and read again at every change to a Connection, so a rotation reaches the next call and a revoked
  Connection raises `ModelConnectionRevoked`. One statement reads what a call needs of all of them (endpoint, state,
  secret version and envelope of one row, never a display field), a Connection that cannot be read keeps the keys it
  held without holding back the others, and keys the ring could not open are tried again whenever a revision is asked
  for;
- `on_head_change(subscriber)`, called after the head this process holds moves, which `/health` follows.

API, MCP and worker processes run the same registry; a reader replica runs it read-only. Caches that today key on
the startup configuration key on revision instead: `AnswerCapabilityCoordinator`'s per-role image capability and
profile caches, the rerank breaker (one per rerank endpoint fingerprint, not one per process), and the Web provider
pool's per-key cooling state. That state is keyed by the adapter, the Connection, the tag of its first key and a
keyed digest of the whole pool: the tag names the first key only, so a key added behind it would keep the tag and
inherit a cooling it never earned, while the digest (keyed per process, so it can be compared and never read or
guessed) makes it a new pool; a rotation, or an added key, starts fresh. A Connection that is revoked, or whose
account a rotation replaced, has its source retired, and closed once the last call using it ends.

A fresh deployment that the setup wizard prepared starts already configured, from its first-start seed (Decision 9).
Only a deployment with neither a head nor a seed, or whose seed failed its check, has no head. The API still starts
then so Settings is reachable; submissions answer 503 with "no model is configured; an administrator sets one in
Settings", and workspace builds that need an embedding wait as for any dependency outage. There are no shipped default
bindings: without a key no default could answer, so a built-in default would only turn "unconfigured" into a failure
on the first call.

`/health` reports `models` as one of these states, as built: `ready` (with the head's revision), `unconfigured` (no
head), `seed_failed` (no head, and the seed failed its check), `unreadable` (a head this release cannot parse, which a
publication replaces) and `embedding_mismatch` (a head, and a workspace its embedding cannot serve). It is open to
anyone who reaches the port, so it carries no reason: a `seed_failed` lists at most ten `{where, step}` in fixed words
and their count, because a reason can name a workspace or a Connection; why is in the writer's log. `sealed_unreadable`
(Decision 4, landed in 3b) is a head this release reads, one of whose Connections the key ring cannot open. The registry
sets it from what it holds, with no I/O in `/health`, and says so to its subscribers whenever the Connections are read
again or a resynchronization finds the keys healed.

### 4. A Run pins the revision at the door and runs on it to the end

- Acceptance reads `registry.head()` once and writes `model_bindings_revision` into the prepared input, beside today's
  `model_fingerprints` (still derived and written, because step records and replay use them). Answer, Retrieval and
  Corpus Mutation Runs all pin. A Child Session runs on its parent's pin; a Fork, a continuation, a retry the owner
  asks for and a scheduled Run are new acceptances and pin the head at their own door.
- Execution and recovery resolve every model, embedding, rerank and Web use through `registry.at(pinned)`. The
  comparison of pinned fingerprints with the *current* configuration (`_require_compatible_models`,
  `validate_active_prepared_input`'s fingerprint check, and `validate_active_runs`' model refusal) is deleted: a
  model change no longer needs draining, and a recovered attempt continues on exactly the endpoint, model and
  parameters it was accepted with.
- The comparisons that are not about fingerprints go too, for the same reason. The input already pins each role's
  catalogue profile and reasoning settings, so `validate_active_answer_input`'s reasoning-settings and
  `model_catalog_revision` checks, `validate_pinned_model_profiles`, `resolve_child_model`'s check and
  `RetrievalExecutor`'s three `retrieval_*_changed` failures are deleted; a catalogue publication no longer fails
  in-flight Runs. The agent plan's Web tool declarations are read from the pinned revision, not the head. Only the
  structural check (five selectors present) stays.
- A Run accepted before the upgrade has no `model_bindings_revision`. Recovery resolves such a Run at the head and
  records that it did; the Corpus Mutation input schema gains the field as optional so those Runs still load. Slices 3
  and 4 ship together, so Runs accepted before the upgrade still lack the field when the release starts, and slice 4
  does not make it required. The field becomes required in a later release, once one release has drained them, and no
  shim outlives that.
- **Which Runs carry the pin.** A Corpus Mutation that calls no model (`reset`, `delete_workspace`) carries the pin
  when one exists, and may carry `null`: the owner-data erase CLI, for one, runs without a registry. The later release
  that makes the field required makes it required only for the kinds that call a model.
- **How the pin crosses LightRAG.** LightRAG 1.5.8's worker queue copies the caller's `contextvars` at enqueue and runs
  the call under that context, but its role call sites pass a fixed set of arguments, so the revision cannot travel
  as an argument. It travels as a ContextVar instead: DlightRAG sets it in the task that calls LightRAG, and the
  role and embedding functions it hands LightRAG are thin dispatchers that read it and resolve through the registry
  on each call. Rerank is not among them: a Retrieval resolves its reranker from its pinned revision when it starts
  and passes it explicitly, and LightRAG itself runs with rerank off. A dispatcher that finds no pin raises; LightRAG
  turns that into a failed document, and tests cover every entry point (query, insert, retry, delete's rebuild, the
  startup sweep).
  - Retrieval and inline retrieval set the Run's pin.
  - Ingestion is drained by whichever caller finds LightRAG's per-workspace pipeline idle, possibly a Run in another
    process, and that drain also processes documents other Runs enqueued. So the unit that pins for extraction is the
    **drain**: the task that starts it sets its own pin (its Run's, or the head for the Run-less startup sweep), and
    a Run that only waits for its documents to settle extracts nothing. Documents do not record a revision: nothing
    reads one, and the one that matters is the drain's, which only the process that ran it could say. Mixing revisions
    inside one corpus is already normal (documents ingested before and after a publication); the embedding is the
    same in all of them (below). Before a drain starts, the Run checks that its extraction model and its embedding can
    be used, since LightRAG turns a refusal inside the drain into one failed document per document, and a revoked
    Connection must end the Run as `model_connection_revoked`.
  - LightRAG builds one instance per workspace, with its queues, timeouts and concurrency fixed at construction. Those
    are process settings (`models.max_concurrency` and `models.lightrag.*` in `config.yaml`); a revision's per-model
    timeout applies inside the client, not to LightRAG's queue. The embedding model and dimension are fixed at
    construction too, and the publication guard lets them change while no baseline holds vectors of the old ones, so
    a workspace built for others than the new head's is closed when the head moves and built again by the next
    acquire, where LightRAG's own baseline check decides. A workspace is built, reset and deleted from the embedding's
    options alone, so a revoked embedding Connection does not keep it from being reset or deleted.
  - LightRAG's LLM cache identity (role, binding, model, host) is also fixed at construction. Every role is registered
    as an explicit override, and when the head moves each built workspace sets its roles' metadata through
    `set_role_llm_metadata`, so new cache entries carry the head's identity and the old model's entries stop matching.
    `update_llm_role_config` is not used: it retires the role's queue, and a retired queue refuses the calls of an
    operation that took it into its configuration before the head moved, which would fail the documents in flight.
    The reach of this is wider than the moments after a publication: LightRAG reads the identity when an operation
    starts, so any Run pinned to an older revision (queued, deferred or recovered) reads and writes the LLM cache under
    the head's identity for the whole of its run, and may hit entries of the head's model. That is accepted.
  Slice 3 proves the whole path with a test that publishes a new head mid-ingestion.
- Credentials are deliberately **not** pinned. A Run resolves the Connection's current secret at each call:
  - rotation (new `secret_version`) reaches in-flight Runs on their next call, which is what an operator rotating a
    leaked or exhausted key wants;
  - a revoked or erased Connection fails the next call with `model_connection_revoked`, a terminal failure of that
    Run with that message, not a silent switch to another model;
  - an unreadable envelope or a missing ring is a dependency outage: the Run defers with the existing backoff and
    budget, and `/health` reports `models: sealed_unreadable`.
  Revocation reaches every process within one notification, or one resynchronization period if a notification is
  lost; a request already sent completes. That is weaker than ADR 0012's linearized gate on purpose: a model call
  is not an effect on an owner's external account, and a database read before every model call would cost more than
  the window it closes.
- **A Web chain is the one use where a revoked Connection does not end the Run.** The chain is an ordered fallback
  list by design, so a position whose Connection was revoked (or whose keys the ring cannot open) is unavailable as a
  cooling one is: the walk goes on to the next position, and the step's degradation note names it
  (`exa (revoked)`). A position opens its Connection when the walk reaches it, so one revoked account fails its own
  position and no other. A chain with no position left fails that one Web call, as when every provider is exhausted
  today; the Run goes on. The Agent Browser is a position only where the Extract chain names it, and one whose
  deployment has since turned the browser off is unavailable the same way (`browser (unavailable)`). Fast has no
  browser by design, so it skips the position without a note.
- ADR 0043's `call.model` gains `connection_id` (no secret, no key tag), so usage and cost can be grouped by account.

**The embedding is the exception that cannot hot-switch its model.** A corpus and the Memory dense leg hold vectors of
one model and dimension, and a query must embed with the same: a query vector from another model of the same
dimension raises no error anywhere, it just retrieves the wrong chunks. So the embedding is not pinned per Run like
the chat roles; it is pinned by the data, and changing its model or `dim` is a migration, not a publication.

- **LightRAG 1.5.8 already records what each workspace holds**, and that record is the source this check reads. Per
  workspace and per vector target (`entities`, `relationships`, `chunks`) it keeps an embedding baseline (model name
  and dimension) in its configuration storage, written when the target is first filled, and
  `initialize_storages()` refuses a workspace whose configured `EmbeddingFunc` names another model or dimension
  (`EmbeddingBaselineMismatchError`); a container from before the baseline existed is adopted only after a probe
  re-embeds a sample and compares. DlightRAG passes `model_name` and `embedding_dim` on its `EmbeddingFunc`
  (`engine/rag/lightrag/models.py`), so the guard is live today. It fires at **workspace start**, though: after a
  hot switch it would refuse every workspace as the pool rebuilt it, while a workspace already built would keep
  serving. Checking only there is too late.
- **Publication therefore asks first.** Step 3 of Decision 5 reads every workspace's baselines through LightRAG's
  own `read_embedding_baselines` and compares them with the candidate assignment the way `precheck_embedding_baselines`
  does (model name exact, dimension when both sides state one). A difference refuses the publication and names the
  workspaces and targets. `dlightrag_workspace_meta.embedding_model` is display metadata and is not consulted.
- **Memory** keeps a fingerprint per row and a `halfvec(dim)` column fixed at schema setup. The fingerprint was
  `provider:model@endpoint`, so a new Connection to the same model would have dropped every old row from the dense
  leg. It is now the vector-space identity LightRAG's baselines use, model name and dimension, in the package's own
  format. The package knows nothing of the old shapes: it offers a generic `restate_fingerprints(rule)`, and
  DlightRAG's rule names the space of each row its own earlier release wrote. A writer applies it at its start, once
  its Memory store has a schema, in primary-key batches that each settle alone, and a failure turns off the dense leg
  alone while the start goes on. A model change of the same dimension then degrades gracefully (old rows leave the
  dense leg until restated; exact and sparse still find them), and a dimension change, which would fail every Memory
  write, is refused by the same step. The dense leg is used only while the head's
  embedding has the dimension of the column, and it turns on when a head is published, with no restart. Recall
  degrades to its exact and BM25 legs when the embedding Connection is revoked or its keys cannot be opened; `remember`
  does not, and keeps the error. Memory follows the head, not a Run's pin, because the embedding space is the data's,
  and it leases its client from the cache LightRAG's workspaces lease from (keyed by the embedding's settings and the key its
  Connection holds), so a recall builds no client of its own, a rotation reaches the next call, and a revoked
  Connection lets go of its clients.
- **What may change freely**: the Connection (a second account, a key, a gateway serving the same model under the same
  name), concurrency and batch size. Settings shows the model and dimension fields as locked once any baseline exists,
  with the reason.
- **The backstop stays upstream's.** `EmbeddingBaselineMismatchError` at workspace start is mapped to a named health
  state and a message telling the operator to rebuild, instead of the generic workspace build failure it reaches today.
  A default workspace's mismatch keeps the process up, degraded, with `/health` naming the rebuild; it does not exit.
- Changing the model is a re-embedding operation, run before the publication, with the writers stopped:
  `dlightrag-rebuild-vdb --embedding-model NAME [--embedding-dim N] --target all`, over the head's Connection, for
  every workspace (it rebuilds the one its configuration names), and only then is the Model Bindings revision whose
  embedding is that model published. A rebuild that finishes records the embedding as each target's baseline, the
  chunks' only after the fused visual vectors are restored, and it refuses a dimension that differs from Memory's
  column before it touches anything. The flags swap the model and dimension and nothing else of the head's embedding:
  a change of provider is not covered by them. Memory's rows stay across a change of model at the same dimension, and a
  change of dimension needs its column recreated and is refused.

### 5. Validation on save: a real call, or no publication

Publishing runs, in order, and refuses on the first failure, with per-item results the UI shows:

1. the document's schema and today's model validators (Decision 1), and, where an Extract chain names the Agent
   Browser, that the deployment has one;
2. the catalogue cross-check that `ModelCatalogueAdmin._validate_configured_models` does today, now over the
   candidate's assignments;
3. the embedding guard: LightRAG's recorded baselines and Memory's column dimension (Decision 4);
4. a **live check** of every `(connection, wire, model[, api_family])` pair not present in the current head, run in
   parallel with a 30-second overall bound, through the production adapters and the shared `ModelScheduler`:
   - chat: one request with a 16-token output cap, in the role's `structured_output` mode when it is not `auto`, and
     the image probe `ModelImageCapabilities` already runs for roles that need vision (so the capability cache for the
     new revision is warm before the first Run);
   - embedding: embed one string and require exactly `dim` values;
   - rerank: score two short documents;
   - Web: the adapter's cheapest authenticated request.

There is no override. If a provider is down, the current head keeps serving; nothing needs an untested revision
urgently. Saving a **rotated secret** is different: the old key may already be dead, so rotation saves, runs the check,
records the result on `last_check`, and warns on failure instead of refusing.

### 6. Audit

`dlightrag_model_config_audit (at, actor, action, subject, from_revision, to_revision, secret_version, check)`
records every create, rename, rotate, retire, revoke, publish and restore, plus every catalogue publication (which
today keeps only `updated_by` on its row). It never holds a secret, a key tag or a response body. The revisions table
is the full history of what was bound; the audit says who moved it and when. Each write also logs one structured line
with the same fields.

### 7. Rotation of keys and of the ring

- **A provider key**: Settings → Connection → Rotate. New sealed secret, `secret_version + 1`, NOTIFY; every process
  opens the new secret on its next call. Nothing else is republished.
- **A ring key**: unchanged from ADR 0012 — add a key to the ring file, point `active` at it, restart; writer
  maintenance re-seals Connection secrets as it re-seals Grants. The maintenance loop is generalized to iterate every
  sealed consumer (Grants, Agent Accounts, Model Connections) rather than one service's own rows.
- **Losing the ring** now loses the deployment's model access, not just personal Connections: every Connection reads
  `sealed_unreadable`, and an administrator re-enters the keys. Operations documents backing up the ring file
  separately from the database, as the reason it is kept apart from the database already implies.

### 8. What stays in `.env` and `config.yaml`

`.env` keeps bootstrap and process-to-process secrets only: everything a process needs before it can read PostgreSQL,
or that another container must also read.

| Stays in `.env` | Why |
|---|---|
| PostgreSQL password (and host overrides) | needed to read anything else |
| `access.*` (mode, API token, JWT issuer, audience, rules) | decides who is an administrator, so it cannot be edited by one |
| Sandbox service API key (ADR 0122) | Compose passes the same value to the OpenSandbox server |
| OTLP headers | telemetry starts before the database is reachable |
| Mailbox S3 keys, MinerU token, blob connection string, `AWS_*`, vertical data tokens | other services' credentials, some read by processes that never open the database; candidates for a later record, not this one |

The **key ring is not an environment variable**: it remains the working-directory file it is today, created by the
first writer and mounted, in SaaS, from the same secret store that mounts the database password.

`config.yaml` keeps the deployment's shape. Under `models:` only two keys remain: `max_concurrency` (this process's
model-call capacity) and a new `endpoint_policy` (`require_https`, `allow_private_hosts`), the same `ConnectionPolicy`
shape Personal Connections use, so a single operator can allow `host.docker.internal:8000` for a local vLLM while a SaaS
refuses private hosts. An administrator can choose endpoints; only the deployment decides which hosts are reachable.
The policy lives in `engine/endpoint_policy.py` (`EndpointPolicy`, which `ConnectionPolicy` now extends) and admits a
URL after resolving its host: a name that resolves to a non-public address, and a numeric host shorthand such as
`2130706433` or `127.1`, are refused unless allow-listed. No model client, check or Run, follows a redirect, so a
cross-origin redirect cannot carry credential headers to another host. Defence against DNS rebinding and other egress
control belong to the deployment's network (network policy, the cloud metadata service's own protection, an egress
proxy), not the product, which admits an endpoint when it is published or checked; model clients use the vendor SDKs'
own HTTP clients.

Credential-bearing request headers travel in `ModelSettings.request_headers`, a typed field the OpenAI (both API
families) and Anthropic providers send as HTTP headers; Gemini refuses them, and so do embedding, rerank and Web uses
until their adapters have a header channel. Credentials never go in `base_url`'s path or query.

### 9. Settings: an administrator's Models page

The Settings dialog gains its first deployment-wide section, **Models**, shown only to a caller holding `models.manage`
(Decision 10). In `auth_mode: none` and `simple` that is the one operator; under `jwt`, the `admin` preset or a rule
granting it on every workspace. It has three panes:

- **Connections**: name, host, key tag, last check, the uses that reference it. Add (name, URL, key, optional
  headers), Test, Rotate, Retire, Revoke (with a confirmation saying in-flight Runs on it will fail). Secrets are
  write-only: no response ever carries one.
- **Roles**: default chat, extract, keyword, query, vlm, embedding, rerank, Web search and extract chains. Each row picks
  a Connection and a model (the catalogue's known models for that endpoint offered first, free text allowed) and the
  options the role has. Edits are a draft; **Publish** shows the diff against the head, runs Decision 5, and moves the
  head. Runs already accepted are listed as "continuing on revision …".
- **History**: revisions with actor, time and diff; Restore publishes one again.

The same operations are REST endpoints and browser routes through one application service, as the catalogue's are; like the catalogue, they are not MCP tools. Headless
and SaaS provisioning use `dlightrag-models apply <file>` (a document in the shape above, with Connection keys read
from standard input), a one-shot command inside the container that goes through the same service, validation, check
and audit.

**The first-start seed.** No file is read on every boot: a file applied at each start would undo an administrator's
change or fight it. One file is read once. The setup wizard writes its answers (the recommended models it
pre-fills, the Connections and their keys) as `model-seed.yaml`, mode `0600`, in the working directory beside the
ring. A writer that starts and finds **no head** applies the seed through the same service, validation, live check
and audit (actor `seed`), under the publication lock so that of writers starting together exactly one applies it,
and deletes the file once the publication commits. The service therefore comes up configured on its first start, with
no second step. If the head already exists, the seed is not read: it is deleted and one warning says so, because the
database is the configuration from then on. If the seed fails its check (a mistyped key), nothing is published, the
file stays for the operator to fix and restart, and `/health` and Settings show the failure. The keys are in plaintext
on disk only between the wizard and the first successful start, where today they stay in `.env` for good.

### 10. Access

One deployment-wide action, `models.manage`, replaces `model_catalogue.write` and covers Connections, Bindings, the
catalogue overlay and the audit. A deployment whose access rules still name `model_catalogue.write` fails at startup:
`unknown_action_patterns` already refuses a pattern that matches no Action. Ordinary callers keep seeing what they see
today (the model and effort their Run used); they never see Connections.

### 11. SaaS: what this leaves room for, and does not build

- **Tenant and owner scopes.** Today every Connection and the one head are deployment-wide. A later scope adds a scope
  column and resolution order (owner → tenant → deployment) decided at the door. Runs need no change: they already pin
  a revision, and an envelope's binding already contains the globally unique `connection_id`, so an envelope never
  opens for another row, hence another tenant.
- **Bring your own key.** A Runtime Policy (ADR 0042, targeted by JWT claims) would decide who may add an owner-scope
  Connection; the endpoint policy and live check apply unchanged; `call.model.connection_id` already separates usage
  by account for billing.
- **A KMS-held ring.** `CredentialCipher` is the only thing that touches ring keys; a KMS-backed implementation
  replaces the file without touching Connections.
None of these is built now; no column or setting is added for them.

### 12. Deleted, with no compatibility path

- `config.yaml`: `models.chat`, `models.embedding`, `models.rerank`, `models.catalogue`, `answer.web_sources`
  (provider keys and both chain orders). The startup catalogue layer goes with `models.catalogue`: the catalogue
  becomes built-in plus the runtime overlay, and the `config` source in its view is removed.
- `.env` and `.env.example`: the seven `DLIGHTRAG_MODELS__…__API_KEY` variables and the three
  `DLIGHTRAG_ANSWER__WEB_SOURCES__…__API_KEYS` variables. A deployment that still sets them fails at startup through
  the existing `extra="forbid"` and unknown-variable gates, with the variable named.
- Code: `ModelRoleSettings`, `ModelRoleOverrides`, `_merge_partial_default`, both `has_explicit_auth`,
  `RerankSettings.scoring_model`'s implicit fallback, `ModelsSettings.chat/embedding/rerank/catalogue`,
  `ModelCatalogueEntrySettings` and its profile settings classes, `WebSourcesConfig`, `WebSourceProviderConfig`,
  `AnswerSectionSettings.extract_chain`, the model and Web parts of `answer_model_runtime_settings`,
  `model_settings_for_role`, `model_profile_for_role` and `rerank_scoring_model_settings` taking a configuration,
  `MODEL_CATALOGUE.replace_startup`, the pinned-versus-current model refusals (Decision 4), the setup wizard's model
  and Web key variable table, and the variable names in `scripts/run_memory_pass_eval.py` (it resolves through the
  registry against the database it is pointed at).
- The `model_catalogue.write` Action.

An existing deployment moves by writing one `models apply` document (three Connections and today's roles) and removing
the variables; the release note carries the mapping. There is no importer of the old shape.

## Considered options

### Adopt the Strands Agents SDK's model configuration — rejected

As researched on 2026-12-04 against Strands 1.69: each provider is configured in code with a `TypedDict` config, and
`update_config()` changes it on a live, in-process model object; credentials come from the provider SDKs' environment
variables or client arguments; a `ModelRouter` chooses among models inside the process. It has no persistence,
encryption, multi-process propagation or per-Run pinning. For this product:

- **Hot switching by mutating a live object is the opposite of pinning.** A Run mid-loop or recovered on another worker
  would see whatever the object holds now, which is the silent switch Decision 4 exists to prevent. ADR 0122 already
  records the hazard of shared mutable model instances in a multi-tenant process (Strands issue #6343).
- **It does not reach the other processes.** API, MCP and workers would each need their own trigger and their own
  source of truth; a restart restores whatever the code says.
- **Credentials from the environment is the problem being solved.** It keeps keys in `.env`, unencrypted, unrotatable
  without a restart, unaudited.
- **It covers chat only.** Embedding, rerank, Web providers, the catalogue's capability profiles and reasoning maps,
  and the capacity scheduler would stay ours.
- **The kernel is not Strands** (ADR 0122), so its model classes would be a dependency for a configuration dict.

What is worth taking is the separation it makes between a model's configuration and the client that holds
credentials. Model Connections and Model Bindings are that split, made durable.

### Keep `.env` and `config.yaml`, add a file watcher or SIGHUP reload — rejected

Each process reloads on its own schedule, so API, MCP and workers disagree for a while; secrets stay in plaintext on
disk; there is no per-Run pin, audit or check; SaaS processes have no shared file to watch; and the one-key-per-role
duplication stays.

### Move only the secrets to PostgreSQL, keep bindings in `config.yaml` — rejected

Switching a model would still need a restart, and the configuration would have two sources that must agree on which
Connection a role uses.

### Mutable "current" bindings resolved at execution, no pin — rejected

Recovery could silently change the model a Run's transcript, prompt cache (ADR 0015) and step records assume, as ADR
0012 rejected for tool definitions.

### Pin the full resolved settings, keys included, into the Run — rejected

Keys would land in Run rows, their backups and the trace export, and a rotation could never reach an in-flight Run.

### Plaintext keys in PostgreSQL, relying on disk or column encryption — rejected

Database backups and replicas would carry usable keys. The key ring is kept out of the database for exactly this
reason and already exists.

### An external secret manager (Vault, a cloud secret service) as the source — rejected now

It adds a service the single operator would have to run, and the bindings, pin and propagation would still be ours.
Decision 11 leaves a KMS-held ring as the extension point.

### A model gateway (a LiteLLM-style proxy) owning endpoints and keys — rejected

It is one more service, and it would sit on the wires this product depends on staying native: the Responses API
family selected per endpoint (ADR 0027), Gemini's Interactions API (ADR 0030), Anthropic's native structured output
and prompt-cache placement (ADR 0015), and the catalogue's reasoning maps. Per-Run pinning would still have to be ours. A deployment
that wants a gateway adds it as a Connection's `base_url`.

### One document for the catalogue overlay and the bindings — rejected

They change for different reasons and at different rates (capability facts about an endpoint versus which endpoint a
role uses) and validate in opposite directions. They share the store and the lock instead (Decision 2).

## Consequences

### Landing order

Each slice is one bounded package with its own review; the next starts after the previous merges. Sizes are rough,
tests included.

0. **Extract `RevisionedHeadStore`** from the catalogue overlay store; the catalogue uses it with no behaviour change.
   Landed 2026-12-04. Safety net: the catalogue's existing unit and PostgreSQL tests, unchanged.
1. **Connections.** Table, store, `model-connection` seal label, the generalized re-seal maintenance, the audit table,
   the application service (create, rename, test, rotate, retire, revoke, list) and its REST endpoints and browser
   routes, `models.manage`. Landed 2026-12-04 (about 3,960 lines with tests, then a fix round after Opus and Sonnet
   review: headers on the wire, resolved endpoint admission, one request per check, bounded re-seal).
2. **Bindings.** The typed document, revisions and head, the registry with its channel watchers, publication with the
   four validation steps and the live check, `models apply`. About 1,500 lines. Landed in two parts. 2a (2026-12-04):
   the document, revisions and head, the registry, the publication service with steps 1, 2 and 4 and its audit, the
   catalogue publication audited and checked against the bindings head, REST and browser routes; no consumer follows
   the registry yet, and the image probe waits for the capability coordinator to read it (slice 3). 2b (landed
   2026-12-04, about 1,700 lines with tests, then a fix round after review): the embedding guard (step 3),
   `models apply`, and the first-start seed's one-time application on a writer's start.
3. **Cut-over**, in four parts of about 1,000 lines each, landed in order, each reviewed by Opus and Sonnet:
   - 3a, **door and seam**: acceptance writes `model_bindings_revision` for Answer, Retrieval and Corpus Mutation
     (optional on old Runs; `null` where there is no head); the registry starts before anything that needs a model; a
     head-change hook, which `/health` follows; one resolved snapshot per revision with synchronous accessors that read
     the Connections' current keys; `call.model` gains `connection_id`. Nothing reads the pin yet.
   - 3b, **chat roles on the pin**: chat clients cached by a keyed digest of every setting they are built from (the
     model, its options and its Connection, never the revision) and a keyed digest of the resolved key and headers
     (the sealed `secret_version` is not read twice, so it cannot disagree with the key it names), so revisions that
     name the same model on the same Connection share one client, and a stream holds its client's lease until it is
     closed or dropped, read or not; the
     capability coordinator, retrieval planners, session pass, catalogue checks and head-reading surfaces follow the
     registry; the pinned-versus-current refusals are deleted, and with them the `model_catalog_revision` field no
     input writes any more; the `unconfigured` 503 at the three doors, once consumers read the registry and not
     `.env`. A Run holds a tool model that leases its client for each call or stream, so a rotation reaches its next
     turn, a Connection revoked since the last one ends it as `model_connection_revoked`, and a client the cache lets go
     of (age, or a rotation) is closed only after its last lease is released. What a model is configured to (its
     fingerprint, profile and reasoning options) is read without opening a key, so a revoked Connection of a role the
     Run does not call does not refuse it. The capability probe of a head published after startup is lazy: startup
     probes the head it finds, and a later head is probed the first time something asks for its capability, a model
     whose Connection has no keys to give staying `unknown` until it has.
   - 3c, **Web and rerank on the pin**: a Run walks the Web chains of its pinned revision, position by position, each
     opened when the walk reaches it, with cooling held by the process per account (Decision 3); rerank resolves
     through the pin for each Retrieval, with one breaker per endpoint and the reranker (workspace and federation
     alike) built per revision. The Agent Browser is a step of the Extract chain only where the chain names it. Model
     clients never follow a redirect, and egress control is the deployment's (Decision 8). Landed 2026-12-04 (about
     2,250 changed lines with tests, 1,310 added and 940 removed, then a fix round after Opus and Sonnet review).
   - 3d, **corpus runtime**: LightRAG's dispatchers and the ContextVar pin, the drain's pin, the cache identity, the
     embedding's late-bound credentials, the Memory embedder and its fingerprint migration, `dlightrag-rebuild-vdb`,
     and the integration test that publishes a new head while an Answer, a Retrieval and an ingestion are in flight
     and recovers each on its pin. Landed 2026-12-04 in two merges (59 files, about 4,800 lines added and 960
     removed with tests): LightRAG on the pin (about 2,600 added and 650 removed), then Memory and
     `dlightrag-rebuild-vdb` (about 2,200 added and 320 removed), each with a fix round after Opus and Sonnet review.
     An integration step then gave Memory and the workspaces one embedding-client cache, so a recall leases its client
     and builds none, and moved the knowledge of the old fingerprints out of the Memory package into DlightRAG's
     application layer, leaving the package a generic `restate_fingerprints(rule)` that a writer runs once at its
     start.
4. **Deletions and docs.** Decision 12's list, the setup wizard rewritten to write the first-start seed,
   `.env.example`,
   [Configuration](../configuration.md), [Operations](../operations.md) (ring backup, the move),
   [Security](../security.md), [Architecture](../architecture.md), the domain language's new terms (Model Connection,
   Model Bindings, Bindings Revision), and status lines on ADR 0006, ADR 0032 (the Agent Browser is no longer an
   automatic Extract step: a chain has it only where it names it) and ADR 0102. The first-start seed and the setup
   wizard must write `{adapter: browser}` at the end of `web.extract` for a deployment with the browser enabled, since
   nothing appends it any more. About 800 lines, net negative in code. Landed 2026-12-04 (net negative in code and
   tests): the five config sections, the ten variables, the startup catalogue layer and the role fallback are
   deleted, and a deployment that sets a retired variable fails at startup naming it; `dlightrag-rebuild-vdb`, the
   data layer's commands and the memory pass evaluation read the head and the Connections through one
   standalone registry; the setup wizard writes the seed (owner-only, into the working directory's volume) and asks
   `dlightrag-models status` whether models are already in the database, in which case it writes none and says where
   they change. The move for an existing deployment is in Operations; there is no importer. The Run's pin stays
   optional (Decision 4).
5. **Settings UI.** The Models section's three panes, its access gate, i18n, browser and layout tests. About 1,500 lines
   of TypeScript. Landed 2026-12-04 in two merges: the Models page with its Connections and Roles panes over the Model
   Bindings routes (28 files, 2,449 lines added and 28 removed with tests), then a fix round (27 files, 1,123 added and
   200 removed) that added the History pane, says what is missing, keeps a draft past a conflict and asks before it is
   lost, and on the server refuses an empty model name in the document and gives a bindings conflict its own
   `error_kind`.

Slices 1 and 2 can run in parallel (separate files); 3 needs both; 4 and 5 need 3.

### What this costs

- Model access now depends on PostgreSQL being readable at process start, which it already is for everything else,
  and on the ring file, which it already is for Personal Connections and Agent Accounts.
- Revisions are kept forever; at a few kilobytes each this is negligible next to Runs.
- A revoked key's window is one notification, or one resynchronization period if a notification is lost (Decision 4).
- The embedding model cannot be hot-switched; that is a property of stored vectors, not of this design.
- **Rolling back past slice 3a needs the Corpus Mutation Runs drained first.** A release before 3a has a closed
  Corpus Mutation input schema, which refuses the `model_bindings_revision` field the Runs accepted since then carry.
- **Rolling back past slice 3b needs the Retrieval Runs drained first.** A release before 3b requires the
  `model_catalog_revision` a Retrieval's input carried, which the Runs accepted since then no longer write.

This is harness work: it is not specific to any vertical and goes to DlightRAG with the next export.
