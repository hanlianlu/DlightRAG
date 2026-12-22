# ADR 0127 — Model Connections live in PostgreSQL, sealed under the key ring, and a Run pins the bindings revision it was accepted with

**Summary / 摘要**

A deployment's models, endpoints and keys are data in PostgreSQL, not settings read at process start. A **Model
Connection** is one account at one endpoint: a name, an endpoint that never changes, and one to sixteen
interchangeable keys with any credential-bearing request headers, sealed under the deployment key ring (the
AES-256-GCM ring that Connection Grants and Agent Accounts also use). **Model Bindings** are one typed document
saying which Connection's model each use calls: the default chat model and the `extract`, `keyword`, `query` and
`vlm` roles (each a complete assignment or `inherit`), the embedding, the reranker, and the Web Search and Extract
chains. Every publication is an immutable revision named by the SHA-256 of its canonical content; one head row
moves by compare-and-set and reaches every API, MCP and worker process by `pg_notify` and a periodic
resynchronization. A Run pins the head's revision when it is accepted and resolves every model through it to the
end, recovery included, so a publication changes later Runs only; keys are not pinned, so a rotation reaches a Run
under way and a revoked Connection fails its next call. A publication makes one real call for each Connection and
use the head does not already make, and publishes nothing if one fails. The embedding is the data's: changing its
model or dimension is a rebuild, not a publication. An administrator holding `models.manage` edits all of it in
Settings → Models, with `dlightrag-models apply`, or over REST; the setup wizard writes a first-start seed that a
writer applies once and deletes. `.env` keeps only what a process needs before it can read PostgreSQL. A Web
provider's keys rotate inside its chain position: the chain sees one entry per provider and falls through to the
next provider only when none of its keys answers.

一个部署用哪些模型、端点和 key 是 PostgreSQL 里的数据，不是进程启动时读一次的设置。**Model Connection** 是一个账号在一个端点上的凭据：
名字、不可更改的端点、一到十六个可互换的 key，以及网关需要的带凭据的请求头，用部署的 key ring 封存（AES-256-GCM，Connection Grant 和
Agent Account 用的是同一把环）。**Model Bindings** 是一份类型化文档，写明每个用途调用哪个 Connection 的哪个模型：默认 chat 模型和
`extract`、`keyword`、`query`、`vlm` 四个 role（各自是完整的 assignment 或 `inherit`）、embedding、reranker，以及 Web Search 和 Extract
两条链。每次发布产生一个不可变的 revision，名字是规范化内容的 SHA-256；一行 head 按 compare-and-set 移动，经 `pg_notify` 加周期重同步传到
API、MCP 和 worker 的每个进程。Run 在受理时钉住 head 的 revision，执行和恢复都按它解析每个模型，所以一次发布只改变之后的 Run；key 不钉，轮换会
到达进行中的 Run，被吊销的 Connection 让它在下一次调用时失败。发布时，对 head 还没有调用过的每个"Connection × 用途"做一次真实调用，有一个失败
就不发布。embedding 属于数据：改它的模型或维度是重建，不是发布。持有 `models.manage` 的管理员在 Settings → Models、用
`dlightrag-models apply` 或 REST 编辑这一切；安装向导写一份首次启动种子，由 writer 应用一次后删除。`.env` 只留进程在能读 PostgreSQL 之前就需要的
东西。Web 供应商的 key 在自己的链位内轮换：链上每家供应商只有一个位置，只有它的 key 一个都没答复，才落到下一家。

## Status

Accepted and implemented. A retired Connection keeps its secret: only revoking a Connection erases it. Connections
and the head are deployment-wide; no tenant or owner scope exists (Decision 11).

## Context

The product serves one code path in two shapes: a single operator on Docker Compose (`auth_mode: none`, one
person, often one machine) and a multi-tenant deployment (`jwt`, with horizontally scaled API, MCP and worker
processes). That asks four things of how models are configured.

- Which endpoint, key and model every use calls has to change while the deployment runs and has to reach every
  process, so it cannot be read once at process start from `config.yaml` and `.env`.
- One account serves several uses: one DeepSeek key can serve four chat roles and a Web adapter, one Voyage key the
  embedding and the reranker. A key is entered once and rotated once.
- A Run has to continue on the model it was accepted with, including after recovery on another worker, while a key
  that leaked or ran out has to be replaceable under a Run in flight.
- A key is never plaintext in the database, in a Run row, in a trace, or in a backup of either, and a role never
  falls back to another model because a setting is missing.

The decision builds on what the deployment already has. The key ring and its envelopes
(`engine/credential_cipher.py`) are shared with Connection Grants ([ADR 0012](0012-personal-connections-and-hot-plug.md))
and Agent Accounts ([ADR 0034](0034-agent-accounts-and-the-agent-mailbox.md)). A Runtime Policy is read when a Run is
accepted and pinned into it ([ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)), and
every model step stores `call.model` ([ADR 0043](0043-a-step-records-the-model-parameters-and-prompt-digests-it-ran-on.md)).

## Decision

### 1. Two records: a Model Connection holds where and with what key; Model Bindings say who uses it for what

A **Model Connection** is one account at one endpoint:

| Field | Mutable | Notes |
|---|---|---|
| `connection_id` | no | UUID; part of every envelope's binding |
| `name` | yes | the administrator's label ("DeepSeek", "OpenRouter team"); 1 to 120 printable characters |
| `base_url` | **no** | `null` for an SDK's own default endpoint; validated with `reject_url_credentials` and the deployment's endpoint policy (Decision 8). A new endpoint is a new Connection, because the endpoint is part of the model fingerprint |
| secret | rotates | a sealed document `{"keys": [...], "headers": {...}}`: one to sixteen interchangeable keys (a key listed twice is refused) and any credential-bearing request headers a gateway needs. Sealed under label `model-connection`, binding `(connection_id, str(secret_version))` |
| `secret_version`, `key_id` | by rotation, revocation | `key_id` names the ring key; a re-seal under the active ring key is a compare-and-set on the envelope and keeps the version |
| `key_tag` | by rotation | the first 6 hex digits of SHA-256 over the first key; a view lists the tag of every key in pool order, to tell keys apart in Settings; never a key or any of its characters |
| `state` | yes | `active`; `retired` (no head references it; its secret stays, so a Run pinned to a revision that names it keeps calling); `revoked` (secret erased now, final) |
| `last_check` | by checks | time, outcome, latency and error class of the last test call; never a response body; cleared by a rotation |

A Connection says nothing about *how* it is called. The **use** names the wire, so one Connection serves many uses.
A use whose adapter calls a fixed host (Exa, Tavily, the DeepSeek Web adapter) requires its Connection's `base_url`
to be `null` or that host.

**Model Bindings** is one typed document (a Pydantic model in `application/model_connections/bindings.py`, frozen,
`extra="forbid"`):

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

- Every chat role is either a complete assignment or the literal `inherit`. A missing key is an error and never the
  default model. An assignment states its provider and model; every other option it leaves out is filled from the
  engine's default and stored in the revision, so a revision states every option and its meaning never moves when a
  default does. `temperature` is sent only where an assignment sets one, since some model APIs refuse the parameter.
- A chat reranker names its model in `scorer`, a complete assignment or `inherit`, the same way; its sampling comes
  from its own assignment alone. A hosted reranker names a `connection` and a `model`. A reranker that is turned off
  calls nothing.
- Each assignment is built into the engine settings it describes (`ModelSettings`, `EmbeddingSettings`,
  `RerankSettings`), so the engine's own validators judge it: API family against provider, Gemini's Interactions
  wire and its refusal of `temperature` and request headers, Anthropic with `json_object`, reasoning against raw
  kwargs. `model_kwargs` and `agentic_model_kwargs` refuse request headers, any key `is_secret_key` flags, and a
  number that is not finite: credential-bearing headers belong in the Connection's sealed secret, because a revision
  is stored for good.
- A chain names an adapter once. A chat, embedding or rerank use takes a Connection with exactly one key; a Web use
  takes the whole pool and rotates inside its chain position (Decision 12).

The engine's input types (`ModelSettings`, `EmbeddingSettings`, `RerankSettings` in `engine/ai/settings.py`) are
what every provider adapter receives. A resolver builds them from a revision plus the Connection's opened secret.
The engine does not learn about Connections.

### 2. Revisions are immutable; publishing moves a head by CAS

- A revision is `sha256:` over the document's canonical JSON (an integral number is one number whichever client
  wrote it). Revisions are rows in `dlightrag_model_bindings_revisions (revision PK, document JSONB,
  parent_revision, published_at, published_by)` and are never updated: each is a few kilobytes, there is no automatic
  TTL sweep, and Settings lists the newest 100. An administrator holding `models.manage` may actively delete a single
  unused revision or prune all unused non-head revisions; the active head and any revision pinned by a non-terminal
  (`queued` or `running`) Run are protected atomically under the model-configuration advisory lock (single deletion
  refuses them with 409 `bindings_revision_in_use`, bulk prune skips them and reports `kept_in_use`), and each removal
  writes a `delete` or `prune` audit row in the same transaction while the audit table itself stays append-only.
- `dlightrag_model_bindings_head` is a singleton row holding the active revision. A publication inserts the
  revision if it is new, moves the head with `UPDATE … WHERE revision = $expected`, writes its audit row and sends
  `pg_notify` on the bindings channel, in one transaction. A stale writer gets a conflict carrying the current
  revision. A document identical to the head changes nothing: no revision, no audit row. "Restore" publishes an old
  document again; it gets its old revision back, and the head moves to it.
- Connections live in `dlightrag_model_connections`; a change to one (create, rename, rotate, retire, revoke)
  sends `pg_notify` on `dlightrag_model_connections_changed` with its id, in the transaction of the change.
- Bindings and catalogue publication take the same transaction-scoped advisory lock and each validates against the
  other's committed head, so a catalogue edit cannot remove a reasoning level a binding being published relies on.
  The singleton-row CAS store is one `RevisionedHeadStore` (`adapters/postgres/revisioned_head.py`), used by both.

### 3. Every process holds the head and resolves any revision

`ModelBindingsRegistry` (`application/model_connections/registry.py`, one per process) loads the head at start and
listens on the bindings and Connections channels; the notification hub resynchronizes periodically, so a lost
notification heals within one period. It exposes:

- `head()`, the revision new work pins, or `None` where the deployment is unconfigured or its head cannot be read;
- `at(revision)`, any revision ever published, loaded once per process and kept, since revisions never change, with
  the keys of the Connections it names;
- on a `ResolvedBindings`, `chat(selector)`, `embedding()`, `rerank()`, `rerank_scorer()` and the Web chains: the
  engine input object for one use, built without waiting from the keys the process holds; and `options(selector)` and
  `embedding_options()`, which say what a use is configured to without opening a key, so a workspace can be reset or
  deleted while its embedding Connection is revoked. The keys of every Connection a loaded revision names are read
  again at every change to a Connection, by one statement that reads no more of a Connection than a call needs
  (endpoint, state, secret version and envelope of one row, never a display field). A Connection that cannot be read
  keeps the keys it held without holding back the others, and keys the ring could not open are tried again whenever a
  revision is asked for. A rotation therefore reaches the next call, and a revoked Connection raises
  `ModelConnectionRevoked`;
- `on_head_change(subscriber)`, called after the head this process holds moves, or after the keys it needs become
  unreadable or readable; `/health` follows it.

API, MCP and worker processes run the same registry; a reader replica runs it read-only. A command line that calls a
model (`dlightrag-rebuild-vdb`, the evaluation scripts) reads the head through a standalone registry started
read-only (`adapters/postgres/standalone_registry.py`).

What a revision change must not reset is keyed by what it is about, and never by the revision. The capability
coordinator keeps image capability and role profiles per revision, and a catalogue publication drops what it derived
from the catalogue. The rerank breaker is one per rerank endpoint. Chat and embedding clients are keyed by every
setting they were built from and a keyed digest of the credentials, so revisions that name the same model on the
same Connection share one client, a rotated key is a new client for the next call, and a stream holds its client's
lease until it ends. A Web provider's cooling is kept per account (Decision 12). A client or source the cache lets go
of, by age, rotation or revocation, is closed only after its last lease is released.

A fresh deployment that the setup wizard prepared starts already configured, from its first-start seed (Decision 9).
A deployment with neither a head nor a seed, or whose seed failed its check, has no head. The API still starts then so
Settings is reachable; submissions answer 503 with "no model is configured; an administrator sets one in Settings",
and workspace builds that need an embedding wait as for any dependency outage. There are no shipped default
bindings: without a key no default could answer, so a built-in default would only turn "unconfigured" into a failure
on the first call.

`/health` reports `models` as one of these states: `ready` (with the head's revision), `unconfigured` (no head),
`seed_failed` (no head, and the seed failed its check), `unreadable` (a head this release cannot parse, which a
publication replaces), `sealed_unreadable` (a head this release reads, one of whose Connections the key ring cannot
open; with its revision) and `embedding_mismatch` (a head, and a workspace its embedding cannot serve). `/health` is
open to anyone who reaches the port, so it carries no reason: `seed_failed` lists at most ten `{where, step}` in
fixed words and their count, because a reason can name a workspace or a Connection; why is in the writer's log. The
registry sets `sealed_unreadable` from what it holds, with no I/O in `/health`, and tells its subscribers whenever
the Connections are read again or a resynchronization finds the keys healed. Administrators are also told as Notices
([ADR 0131](0131-what-needs-the-owner-is-a-typed-notice-kept-in-postgresql-shown-in-the-web-and-pushed-to-their-devices.md)):
`models.unavailable` while the head is `unconfigured`, `unreadable` or `sealed_unreadable`, and
`models.embedding_mismatch` for a workspace refused for its embedding.

### 4. A Run pins the revision at the door and runs on it to the end

- Acceptance reads the head once (`require_head`) and writes `model_bindings_revision` into the prepared input, beside
  the per-role fingerprints and capability profiles it pins (`pinned_models`). Answer, Retrieval and Corpus Mutation
  Runs all pin. A Child Session runs on its parent's pin; any other Run, a Fork, a continuation or a scheduled Run
  included, is accepted at its own door and pins the head there.
- Execution and recovery resolve every model, embedding, rerank and Web use through `registry.at(pinned)`. Nothing
  compares a pinned fingerprint with the current configuration: a model change needs no draining, a recovered
  attempt continues on exactly the endpoint, model and parameters it was accepted with, and a catalogue publication
  fails no in-flight Run. The agent plan's Web tool declarations are read from the pinned revision, not the head.
  The only structural check on recovery is that the five selectors are pinned.
- Every Answer and Retrieval Run carries `model_bindings_revision`, and there is no head to fall back to for one
  without it: an Answer or Retrieval input that names none, and a Corpus Mutation that calls a model and names none,
  is an incompatible active Run ("start a new Run").
- **Which Runs carry the pin.** A Corpus Mutation that calls no model (`reset`, `delete_workspace`) carries the pin
  when one exists, and may carry `null`: the owner-data erase command composes no registry and accepts only such
  actions. The field is required for the kinds that call a model, and one is refused with 503 where the head is
  unconfigured or unreadable.
- **How the pin crosses LightRAG.** LightRAG 1.5.8's worker queue copies the caller's `contextvars` at enqueue and
  runs the call under that context, but its role call sites pass a fixed set of arguments, so the revision cannot
  travel as an argument. It travels as a ContextVar (`pinned_to`, `engine/ai/bindings.py`): DlightRAG sets it in the
  task that calls LightRAG, and the role and embedding functions it hands LightRAG
  (`engine/rag/lightrag/models.py`) are thin dispatchers that read it and resolve through the registry on each call.
  Rerank is not among them: a Retrieval resolves its reranker from its pinned revision when it starts and passes it
  explicitly, and LightRAG itself runs with rerank off. A dispatcher that finds no pin raises (`UnpinnedModelCallError`);
  LightRAG turns that into a failed document.
  - Retrieval sets the Run's pin, whether it runs as a Retrieval Run or inside an Answer.
  - Ingestion is drained by whichever caller finds LightRAG's per-workspace pipeline idle, possibly a Run in another
    process, and that drain also processes documents other Runs enqueued. So the unit that pins for extraction is the
    **drain**: the task that starts it sets its own pin (its Run's, or the head for the Run-less startup sweep), and a
    Run that only waits for its documents to settle extracts nothing. Documents do not record a revision, since
    nothing reads one. Mixing revisions inside one corpus is normal (documents ingested before and after a
    publication); the embedding is the same in all of them (below). Before a drain starts, the Run checks that its
    extraction model and its embedding can be used, since LightRAG turns a refusal inside the drain into one failed
    document per document, and a revoked Connection must end the Run as `model_connection_revoked`.
  - LightRAG builds one instance per workspace, with its queues, timeouts and concurrency fixed at construction. Those
    are process settings (`models.max_concurrency` and `models.lightrag.*` in `config.yaml`); a revision's per-model
    timeout applies inside the client, not to LightRAG's queue. The embedding model and dimension are fixed at
    construction too, and the publication guard lets them change while no baseline holds vectors of the old ones, so a
    workspace built for others than the head's is closed when the head moves and built again by the next acquire,
    where LightRAG's own baseline check decides. A workspace is built, reset and deleted from the embedding's options
    alone, so a revoked embedding Connection does not keep it from being reset or deleted.
  - LightRAG's LLM cache identity (role, binding, model, host) is fixed at construction too. Every role is registered
    as an explicit override, and when the head moves each built workspace sets its roles' metadata through
    `set_role_llm_metadata`, so new cache entries carry the head's identity and the old model's entries stop
    matching. `update_llm_role_config` is not used: it retires the role's queue, and a retired queue refuses the
    calls of an operation that took it into its configuration before the head moved, which would fail the documents
    in flight. LightRAG reads the identity when an operation starts, so any Run pinned to an older revision (queued,
    deferred or recovered) reads and writes the LLM cache under the head's identity for the whole of its run, and may
    hit entries of the head's model. That is accepted.
- Credentials are deliberately **not** pinned. A Run resolves the Connection's current secret at each call:
  - a rotation (new `secret_version`) reaches in-flight Runs on their next call, which is what an operator rotating a
    leaked or exhausted key wants;
  - a revoked Connection fails the next call with `model_connection_revoked`, a terminal failure of that Run with
    that message, never a silent switch to another model;
  - an unreadable envelope or a missing ring is a dependency outage: the Run defers with the existing backoff and
    budget, and `/health` reports `models: sealed_unreadable`.

  Revocation reaches every process within one notification, or one resynchronization period if a notification is
  lost; a request already sent completes. That is weaker than the linearized gate of
  [ADR 0012](0012-personal-connections-and-hot-plug.md) on purpose: a model call is not an effect on an owner's
  external account, and a database read before every model call would cost more than the window it closes.
- **A Web chain is the one use where a revoked Connection does not end the Run.** The chain is an ordered fallback
  list by design, so a position whose Connection was revoked (or whose keys the ring cannot open) is unavailable as a
  cooling one is: the walk goes on to the next position, and the step's degradation note names it (`exa (revoked)`).
  A position opens its Connection when the walk reaches it, so one revoked account fails its own position and no
  other. A chain with no position left fails that one Web call; the Run goes on. The Agent Browser is a position only
  where the Extract chain names it, and one whose deployment has turned the browser off is unavailable the same way
  (`browser (unavailable)`).
- `call.model` of a step ([ADR 0043](0043-a-step-records-the-model-parameters-and-prompt-digests-it-ran-on.md))
  carries `connection_id` (no secret, no key tag), so usage and cost can be grouped by account.

**The embedding is the exception that cannot hot-switch its model.** A corpus and the Memory dense leg hold vectors of
one model and dimension, and a query must embed with the same: a query vector from another model of the same
dimension raises no error anywhere, it just retrieves the wrong chunks. So the embedding is not pinned per Run like
the chat roles; it is pinned by the data, and changing its model or `dim` is a migration, not a publication.

- **LightRAG records what each workspace holds**, and that record is the source the check reads. Per workspace and per
  vector target (`entities`, `relationships`, `chunks`) it keeps an embedding baseline (model name and dimension) in
  its configuration storage, written when the target is first filled, and `initialize_storages()` refuses a workspace
  whose configured `EmbeddingFunc` names another model or dimension (`EmbeddingBaselineMismatchError`). DlightRAG
  passes `model_name` and `embedding_dim` on its `EmbeddingFunc` (`build_lightrag_embedding`). That guard fires at
  **workspace start**; after a hot switch it would refuse every workspace as the pool rebuilt it, while a workspace
  already built would keep serving, so checking only there is too late.
- **Publication therefore asks first.** The `embedding` step of Decision 5 reads every workspace's baselines through
  LightRAG's own `read_embedding_baselines` and compares them with the candidate assignment the way LightRAG does (model
  name exact, dimension when the record states one). A difference refuses the publication and names the workspaces and
  targets. Baselines that cannot be read refuse nothing on a guess: the publication answers 503 and is tried again.
  `dlightrag_workspace_meta.embedding_model` is display metadata and is not consulted.
- **Memory** keeps a fingerprint per row, the vector space its embedding was made in (model name and dimension, whichever
  Connection serves it), and a `halfvec(dim)` column fixed at schema setup. A model change at the same dimension leaves
  the old rows out of the dense leg (exact and sparse still find them); a dimension change, which would fail every
  Memory write, is refused by the `embedding` step. The dense leg is used only while the head's embedding has the
  dimension of the column, and it turns on when a head is published, with no restart. Recall degrades to its exact and
  sparse legs when the embedding Connection is revoked or its keys cannot be opened; `remember` does not, and keeps the
  error. Memory follows the head, not a Run's pin, because the embedding space is the data's, and it leases its
  client from the cache LightRAG's workspaces lease from, so a recall builds no client of its own, a rotation reaches
  the next call, and a revoked Connection lets go of its clients.
- **What may change freely**: the Connection (a second account, a key, a gateway serving the same model under the same
  name), concurrency and batch size.
- **The backstop stays upstream's.** `EmbeddingBaselineMismatchError` at workspace start is mapped to `models:
  embedding_mismatch` and a message telling the operator to rebuild. A default workspace's mismatch keeps the process
  up, degraded, with `/health` naming the rebuild; it does not exit.
- Changing the model is a re-embedding operation, run before the publication, with the writers stopped:
  `dlightrag-rebuild-vdb --embedding-model NAME [--embedding-dim N] --target all --yes`, over the head's Connection.
  Each run rebuilds the one workspace `deployment.workspace` names, so it is run for every workspace, and only then is
  the Model Bindings revision whose embedding is that model published. A rebuild
  that finishes records the embedding as each target's baseline, the chunks' only after the fused visual vectors are
  restored, and it refuses a dimension that differs from Memory's column before it touches anything. The flags swap
  the model and dimension and nothing else of the head's embedding: a change of provider is not covered by them.

### 5. Validation on save: a real call, or no publication

Publishing runs these steps in order, and refuses at the first that fails, with a `{where, step, reason}` for each
place the UI shows (`validation`, `catalogue`, `embedding`, `live_check`):

1. `validation`: the document's schema and the engine validators of Decision 1; every Connection the document names
   exists, is `active` and can serve each use it is named for; and, where an Extract chain names the Agent Browser,
   that the deployment has one;
2. `catalogue`: the reasoning level every chat assignment asks for resolves in the catalogue (the check
   `ModelCatalogueAdmin` makes for a catalogue publication, over the bindings' assignments). `validation` and
   `catalogue` are made again inside the publication's transaction against what is committed, under the lock a
   catalogue publication also takes;
3. `embedding`: the guard of Decision 4 over LightRAG's recorded baselines and Memory's column dimension;
4. `live_check`: one real call for every `(Connection, use)` pair the head in force does not already make, in
   parallel, each bound by 30 seconds, through the production adapters and the shared `ModelScheduler`, with no wire
   retries (the DeepSeek Web adapter's one wait-and-retry of a 429 aside):
   - chat: one request with a 16-token output cap, in the role's `structured_output` mode when it is not `auto`;
   - embedding: embed one string and require exactly `dim` values;
   - rerank: score two short documents;
   - Web: the adapter's cheapest authenticated request, once with every key of the pool, so every key has to answer.

There is no override. If a provider is down, the current head keeps serving; nothing needs an untested revision
urgently. The image capability of a model is probed lazily: startup probes the head it finds, and a head published
later is probed the first time something asks for its capability, a model whose Connection has no keys to give
staying `unknown` until it has. Saving a **rotated secret** is different: the old key may already be dead, so a
rotation saves, runs the check for each use the head makes of the Connection, records the result on `last_check`, and
warns on failure instead of refusing. A rotation that pairs the Connection with a use it cannot serve (a pool for a
wire that takes one key, headers the wire cannot send, a fixed-host Web adapter on another endpoint) is refused and
saves nothing.

### 6. Audit

`dlightrag_model_config_audit (audit_id, at, actor, action, subject, from_revision, to_revision, secret_version,
check_result)` records every create, rename, rotate, retire, revoke and check of a Connection, every publish and
restore of the bindings (with how many live calls it made and how many it reused), and every catalogue publication. It
never holds a secret, a key tag or a response body. The revisions table is the full history of what was bound; the
audit says who moved it and when. Each row is written in the transaction of the change it records, and each write also
logs one structured line with the same fields.

### 7. Rotation of keys and of the ring

- **A provider key**: Settings → Connection → Rotate replaces the whole secret or keeps keys by their tag and replaces
  or adds others. It writes a new sealed secret, `secret_version + 1`, and notifies; every process opens the new secret
  on its next call. Nothing else is republished.
- **A ring key**: add a key to the ring file, point `active` at it, restart. `KeyRingMaintenance`
  (`application/key_ring_maintenance.py`), a writer's loop, re-seals the envelopes of every consumer of the ring
  (Connection Grants, Agent Accounts, Model Connections and the other sealed stores) under the active key, a bounded
  page of each at start and then once a minute, until none is left under an old key.
- **Losing the ring** loses the deployment's model access, not just personal Connections: every Connection's keys are
  unreadable (`sealed_unreadable`), and an administrator enters the keys again. [Operations](../operations.md) documents
  backing up the ring file separately from the database, as the reason it is kept apart from the database implies.

### 8. What stays in `.env` and `config.yaml`

A model or Web provider key is not read from the environment or from `config.yaml`: the configuration refuses a
setting it does not define, so a deployment that sets one fails at startup. `.env` keeps bootstrap and
process-to-process secrets only: everything a process needs before it can read PostgreSQL, or that another container
must also read.

| Stays in `.env` | Why |
|---|---|
| PostgreSQL password (and host overrides) | needed to read anything else |
| `access.*` (mode, API token, JWT issuer, audience, rules) | decides who is an administrator, so it cannot be edited by one |
| Sandbox service API key ([ADR 0122](0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)) | Compose passes the same value to the OpenSandbox server |
| OTLP headers | telemetry starts before the database is reachable |
| Mailbox S3 keys, the MinerU token, the blob connection string, `AWS_*` | credentials of other services, some read by processes that never open the database |

The **key ring is not an environment variable**: it is the working-directory file `connection-keyring.json`, created
by the first writer (a reader never creates one) and mounted, in SaaS, from the same secret store that mounts the
database password.

`config.yaml` keeps the deployment's shape. Under `models:` three keys exist: `max_concurrency` (this process's
model-call capacity), `lightrag` (the queue timeouts and concurrency LightRAG sizes when a workspace is built) and
`endpoint_policy` (`require_https`, `allow_private_hosts`), the same `EndpointPolicy` shape Personal Connections use
(`ConnectionPolicy` extends it), so a single operator can allow `host.docker.internal` for a local server while a SaaS
refuses private hosts. An administrator can choose endpoints; only the deployment decides which hosts are reachable.
The policy lives in `engine/endpoint_policy.py` and admits a URL after resolving its host: a name that resolves to a
non-public address, and a numeric host shorthand such as `2130706433` or `127.1`, are refused unless allow-listed (the
allow-list matches a host name, never a port). No model client, check or Run follows a redirect, so a cross-origin
redirect cannot carry credential headers to another host. Defence against DNS rebinding and other egress control
belong to the deployment's network (network policy, the cloud metadata service's own protection, an egress proxy), not
the product, which admits an endpoint when it is created or checked; model clients use the vendor SDKs' own HTTP
clients.

Credential-bearing request headers travel in `ModelSettings.request_headers`, a typed field the OpenAI (both API
families) and Anthropic providers send as HTTP headers; Gemini refuses them, and so do embedding, rerank and Web uses.
Credentials never go in `base_url`'s path or query.

### 9. Settings: an administrator's Models page

The Settings dialog has a deployment-wide section, **Models**, shown only to a caller holding `models.manage`
(Decision 10). In `auth_mode: none` and `simple` that is the one operator; under `jwt`, the `admin` preset or a rule
granting it on every workspace. It has three panes:

- **Connections**: name, state, host, the tag of each key, how the last check went, and the uses that reference it.
  Add (name, URL, keys, optional headers), Test (one real call over a chosen use), Rotate, Rename, Retire, Revoke (with
  a confirmation saying the keys are erased now and Runs that use it fail on their next call). Secrets are write-only:
  no response ever carries one. A Connection the published bindings call cannot be retired.
- **Roles**: default chat, extract, keyword, query, vlm, embedding, rerank, Web search and extract chains. Each row picks
  a Connection and a model (the catalogue's known models for that endpoint suggested, free text allowed) and the
  options the role has. Edits are a draft; the pane lists what publishing would change against the head, and a head
  that moved since the draft was read refuses the publication and keeps the draft.
- **History**: the newest revisions with actor and time, each viewed as its changes against the head; Restore
  publishes one again, and unused historical revisions can be deleted individually or pruned in one step after
  confirmation (the published revision and revisions pinned by in-flight Runs are protected).

The same operations are REST endpoints (`/models/connections`, `/models/bindings`, `/models/catalogue`) and browser
routes under `/web/api`, through one application service each (`ModelConnections`, `ModelBindingsAdmin`,
`ModelCatalogueAdmin`); like the catalogue's, they are not MCP tools.

**`dlightrag-models`** is a one-shot command for the container that goes through the same services, validation, live
check and audit. `apply FILE` takes one document of `connections` (a name, an optional `base_url`, the names of any
credential headers) and `bindings` (the document above, each `connection` naming a Connection of the file), with the
keys read from standard input as a mapping of Connection name to a key, a list of keys or `{keys, headers}`; applying
the same document again changes nothing. `status` prints as JSON where the models are (`head`, `seed`, `none`, or
`unknown` where the database does not answer), with a summary of each role and no key; it never opens the key ring.

**The first-start seed.** No file is read on every boot: a file applied at each start would undo an administrator's
change or fight it. One file is read once. The setup wizard writes its answers (the recommended models it pre-fills,
the Connections and their keys) as `model-seed.yaml`, mode `0600`, in the working directory beside the ring: the same
document with the keys under `secrets`. A writer that starts and finds **no head** applies the seed through the same
service, validation, live check and audit (actor `seed`), under an advisory lock of its own so that of writers
starting together exactly one applies it, and deletes the file once the publication commits; the publication is an
insert that loses to any head published meanwhile and never replaces one. The service therefore comes up configured on
its first start, with no second step. If the head already exists, the seed is not read: it is deleted and one warning
says so, because the database is the configuration from then on. If the seed fails its check (a mistyped key), nothing
is published, the file stays for the operator to fix and restart, and `/health` reports `seed_failed`. The setup
wizard asks for each Web provider's keys as one comma-separated run and writes them as that Connection's pool, and
asks `dlightrag-models status` whether models already exist, writing none where they do. The keys are in
plaintext on disk only between the wizard and the first successful start. For a deployment with the Agent Browser the
wizard ends the Extract chain with `{adapter: browser}`: no chain gets the browser by itself.

### 10. Access

One deployment-wide action, `models.manage`, covers every Model Connections and Model Bindings route and the writes to
the catalogue overlay (reading the catalogue needs no action). It is held by the `admin` preset (`*`), or by a rule that
names it over every workspace; under `none` and `simple` the one deployment owner holds every action. A caller
without it is shown no Connection by any route. The audit is a table and a log line, read in the database and the log.

### 11. Connections and the head are deployment-wide

Every Connection and the one head belong to the deployment. No tenant or owner scope, no bring-your-own-key and no
KMS-held ring is built, and no column or setting is reserved for them. A Run pins a revision, an envelope's binding
contains the globally unique `connection_id` so that an envelope never opens for another row, and `CredentialCipher`
is the only code that touches ring keys.

### 12. A Web provider's keys rotate inside its chain position

- **A provider owns a pool of interchangeable keys.** The keys of the Connection a Web position names are the
  provider's pool, in the order the Connection holds them; a single key is a pool of one. Another key in the pool (a
  second account's key included) multiplies the provider's quota and spreads a per-key rate limit instead of sitting
  idle. Which providers exist is
  `WEB_PROVIDERS` in `engine/web_sources/providers.py` (`exa`, `tavily`, `deepseek`), each with the one host it calls.
- **The pool is provider-neutral and operation-scoped.** `CredentialPool` (`engine/credential_rotation.py`) holds only
  availability policy. It leases credentials least recently leased first; parks one that reported a credential-level
  failure for a minute and clears it on an answer or a call-level failure; and yields exactly one recovery probe, the
  key whose cooldown ends first, when every key is cooling. It knows no HTTP status, no provider, and no secret beyond
  the one it holds. Search and Extract each own a pool, because one leg's credit says nothing about the other's. A
  credential-level failure is a refusal on credentials (`unauthorized`, 401), credit (`payment_required`, 402) or rate
  (`rate_limited`, 429); a timeout, an unreachable host, one malformed body, and DeepSeek's per-second limit
  (`throttled`, after its one retry) are about the call and leave the key eligible. The pool carries no Web
  vocabulary, so another provider whose credentials are interchangeable can use it.
- **A wrapper keeps the chain's shape.** `RotatingWebSource` (`engine/web_sources/rotation.py`) implements the Search
  and Extract contracts for one provider name and builds one adapter per key through the adapter's own constructor.
  The chain therefore sees Exa, Tavily and DeepSeek as single entries, and rotation changes neither acquisition
  metadata, provider identity nor the model-facing tool. A provider whose whole pool refuses on credentials, credit
  or rate raises the one reason `exhausted`; a pool that also saw a call-level failure keeps its mixed reasons
  (`payment_required+timeout`) and is not read as exhausted, because another key may answer next time. A single key's
  credential-level refusal reads as `exhausted` too.
- **The chain leaves a provider whose keys are all cooling alone.** `WebSourceService` (`engine/web_sources/service.py`)
  walks a chain's positions in order and the first provider that answers supplies the whole result. A position whose
  keys are all cooling is passed over as `cooling`; when every position that could be opened is cooling, the one
  that recovers first is asked anyway, so a top-up or a lifted rate limit is noticed without a timer nobody reads. The
  cooling is the process's, kept per account: the adapter, the Connection, the tag of its first key and a keyed digest
  of the whole pool (a key added behind the first would keep the tag, so the digest makes it a new pool; the digest is
  keyed per process, so it can be compared there and never read or guessed). A rotation or
  an added key therefore starts fresh, and every revision that names the account shares what its keys refused.
- **An operator can tell the keys apart, and the model cannot.** Every failed attempt is one log record naming the
  provider, operation, reason and the key's position (`exa#2`), and the status where the provider answered with one,
  never the secret. A rotation that another key
  answers is transparent to the model; a fallback to the next provider is stated in the result's degradation note
  with the provider and the normalized reason (`Provider fallback: exa (exhausted); used tavily.`). The `search_web`
  tool (`agent_modules/web_search/`) calls the Run's Search chain.

## Considered options

- The Strands Agents SDK's model configuration is not adopted because it configures each provider in code with a
  `TypedDict` and `update_config()` on a live in-process model object (Strands 1.69), with credentials from the provider
  SDKs' environment variables and a `ModelRouter` choosing inside the process: mutating a live object is the opposite
  of pinning, nothing persists, encrypts, reaches the other processes or pins per Run, it covers chat only, and the
  kernel is not Strands ([ADR 0122](0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)).
  Its shared mutable model instances are a hazard in a multi-tenant process: a `drop_block` retry latches on the shared
  instance and affects every conversation on it (Strands issue 6343). What is worth taking is the
  separation between a model's configuration and the client that holds credentials, which Model Connections and Model
  Bindings make durable.
- A file watcher or a SIGHUP reload over `.env` and `config.yaml` is not adopted because each process would reload on its
  own schedule and disagree for a while, secrets would stay in plaintext on disk, there would be no per-Run pin, audit
  or check, and SaaS processes have no shared file to watch.
- Secrets in PostgreSQL with the bindings kept in `config.yaml` is not adopted because switching a model would still
  need a restart, and the configuration would have two sources that must agree on which Connection a role uses.
- Mutable "current" bindings resolved at execution, with no pin, are not adopted because recovery could silently change
  the model a Run's transcript, prompt cache ([ADR 0015](0015-prompt-prefix-stability-and-cache-anchored-accounting.md))
  and step records assume, as [ADR 0012](0012-personal-connections-and-hot-plug.md) rejects for tool definitions.
- Pinning the full resolved settings, keys included, into the Run is not adopted because keys would land in Run rows,
  their backups and the trace export, and a rotation could never reach an in-flight Run.
- Plaintext keys in PostgreSQL, relying on disk or column encryption, are not adopted because database backups and
  replicas would carry usable keys; the key ring is kept out of the database for exactly this reason.
- An external secret manager (Vault, a cloud secret service) as the source is not adopted because it adds a service the
  single operator would have to run, and the bindings, pin and propagation would still be ours; a KMS-backed
  `CredentialCipher` would replace the ring file without touching Connections.
- A model gateway (a LiteLLM-style proxy) owning endpoints and keys is not adopted because it is one more service, it
  would sit on the wires this product depends on staying native (the Responses API family selected per endpoint,
  [ADR 0027](0027-api-family-selects-the-provider-wire.md); Gemini's Interactions API,
  [ADR 0030](0030-gemini-uses-the-stateless-interactions-api.md); Anthropic's native structured output and prompt-cache
  placement; the catalogue's reasoning maps), and per-Run pinning would still be ours. A deployment that wants a
  gateway adds it as a Connection's `base_url`.
- One document for the catalogue overlay and the bindings is not adopted because they change for different reasons
  and at different rates (capability facts about an endpoint versus which endpoint a role uses) and validate in
  opposite directions; they share the store and the lock instead (Decision 2).

## Consequences

- Model access depends on PostgreSQL being readable at process start, as everything else does, and on the ring file, as
  Personal Connections and Agent Accounts do.
- Revisions are kept forever; at a few kilobytes each this is negligible next to Runs.
- A revoked key's window is one notification, or one resynchronization period if a notification is lost (Decision 4).
- The embedding model cannot be hot-switched; that is a property of stored vectors, not of this design.
- A deployment with no head and no seed serves nothing that needs a model until an administrator sets one, and Settings
  stays reachable to do it (Decision 3).
