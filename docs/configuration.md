# Configuration

This document owns configuration precedence and the settings reference: fields,
defaults, and examples. Runtime design belongs in [Architecture](architecture.md),
public payloads in [Interfaces](interfaces.md), security policy in
[Security](security.md), and procedures in [Operations](operations.md).

Root [`config.yaml`](../config.yaml) holds the checked-in non-secret settings.
Advanced fields are available through explicit YAML additions; nested
`DLIGHTRAG_*` variables are an override mechanism, not a second catalogue of
application settings.

```text
constructor args > environment variables > .env > config.yaml > code defaults
```

The process reads `config.yaml` and `.env` from its current working directory.
`config.yaml` is YAML 1.2: only `true` and `false` (also `True`, `TRUE`,
`False`, and `FALSE`) are implicit booleans, so plain `on`, `off`, `yes`, and
`no` stay strings. Duplicate keys and a `%YAML` directive naming another version
are rejected.

Precedence determines the effective value; it does not assign ownership. Within
one deployment, configure a setting in one place rather than relying on a
higher-precedence source to mask a duplicate lower-precedence value. Nested
environment variables follow the settings path with `__` separators:

```bash
DLIGHTRAG_STORAGE__POSTGRES__PASSWORD=...
DLIGHTRAG_STORAGE__POSTGRES__HOST=postgres
```

DlightRAG has eleven top-level sections: `deployment`, `storage`, `models`,
`corpus`, `answer`, `runtime`, `schedules`, `notices`, `access`, `interfaces`, and `observability`.
Unknown keys are rejected, whether they come from YAML or from `DLIGHTRAG_*`
variables; the only `DLIGHTRAG_*` names that are not settings are the client
variables `DLIGHTRAG_API_URL`, `DLIGHTRAG_API_TOKEN`, and
`DLIGHTRAG_CLIENT_TIMEOUT`, and `DLIGHTRAG_EXPORT_KEY`, the key the operator's
`make export-traces ARGS="--dataset DIR"` pseudonymises a training dataset under
([ADR 0010](adr/0010-separate-run-blob-plane-from-operational-state.md)).
The ownership decision is recorded in
[ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md).

## Configuration Ownership

Use the first matching rule:

| Concern | Canonical owner | Examples |
|---|---|---|
| Credentials | `.env` locally; an orchestrator Secret in production | PostgreSQL password, JWT verification key, sandbox service key |
| Model endpoints, keys and roles | PostgreSQL: Model Connections and Model Bindings | provider API keys, which model each role calls, Web search chains ([below](#model-connections-and-bindings)) |
| Deployment access | `.env` beside the checked-in `config.yaml` | auth mode, issuer, audience, access rules |
| Non-secret product behavior and integration choices | `config.yaml` | parser provider and endpoint, workspace identity, retrieval breadth, Answer policy, observability behavior |
| Facts created by deployment topology | Compose or another deployment manifest | Service DNS, container listener/transport binding, volumes, probes, resource limits, PostgreSQL server tuning |
| Stable low-level mechanics | Code defaults until measurement requires an explicit override | retry/backoff, cache bounds, parser polling, vector thresholds |

The checked-in `config.yaml` holds the development default
`access.auth_mode: none`. A deployment that runs that file sets its own access in
`.env` (see `.env.example`), so its issuer, audience, and people stay out of the
repository; a deployment that mounts its own `config.yaml` may keep access there.

The bundled Compose file has no default for `DLIGHTRAG_STORAGE__POSTGRES__PASSWORD`, as it has none for
the sandbox service key: both belong in `.env`, and `docker compose` refuses to start until they are set.
The bundled `postgres` service and the three application services read the same value. A deployment that
already has a database volume sets it to the password the database was initialised with, `dlightrag`
unless it was changed; the setup wizard writes a random one for a fresh checkout and `dlightrag` where
the volume already exists.

Environment overrides suit Secrets, deployment access, topology bindings, and
short-lived operational exceptions. Do not copy ordinary model, retrieval, or
Answer policy from `config.yaml` into Compose or Kubernetes manifests.

For filesystem settings, prefer mounting storage at the configured or default
application path, and override the application path only when the deployment
cannot align its mount. For infrastructure endpoints such as PostgreSQL Service
DNS, the deployment manifest may own the typed setting; do not also place that
value in its mounted `config.yaml`.

Leave these at code defaults unless measurement proves otherwise:

- storage backend literals
- retry/backoff, HNSW, image-compression, and parser polling internals
- per-stage ingestion workers and queue sizes
- BM25 index signatures, RRF constants, and exact-vector thresholds
- thumbnail, highlight-cache, and URL-signing internals

A few settings are not configuration at all: an administrator changes them while the
deployment runs, and they are kept in PostgreSQL, as Model Connections and Model Bindings and the
model catalogue's runtime overlay are.
Unlike the overlay, which each process caches and refreshes when it is told of a change, a policy
is read afresh by every request that needs it. Whether a reader is offered answer feedback, how
high an Answer's agents may reason, and how many Answers one owner may have in progress at once,
and for which people each is set, are three of the Runtime Policies there are; `notices`
`conversation_messages` and `standing` are plain documents for the whole deployment, told next. None has a
`config.yaml` key or a `DLIGHTRAG_*` variable, so a change needs neither a restart nor a
rebuild, and every API process sharing the database meets it on its next request
([Interfaces](interfaces.md#runtime-policies)). An administrator edits them in Settings, on the
Runtime policies page, which only a caller who holds `runtime_policy.manage` is offered: it lists every policy the
application registers with its words, what it holds, its default, and a form drawn from its document, and each
change is kept with who made it ([Security](security.md#runtime-policies)). A deployment with no access rules offers the page to
every signed-in user, and the page says so. The limits that bound the machine, not a
person, stay configuration: the lane admission limits, worker and model concurrency, and how many
children one Run runs at once
([RunRuntime](run-runtime.md#admission-limits)).

**The Notices' settings are a Runtime Policy too**
([ADR 0042](adr/0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)).
The policy `notices` is one document for the whole deployment, with no rules that tell callers
apart, and it is written by an administrator holding `runtime_policy.manage`. A code default
stands where nobody has written it, and every field is read where it is used, so a change holds
on the next look and a rejected document leaves the kept one in place:

| Field | Default | Meaning |
|---|---|---|
| `push` | `true` | Whether the page offers Web Push and the delivery look sends anything: the kill switch. Notices are kept and shown in the Web either way |
| `push_coalesce_seconds` | `120` (0 to 3600) | How long `action` openings wait to go as one message |
| `push_hourly_cap` | `6` (1 to 60) | Messages one device receives in an hour; what the cap holds goes as one summary when the hour turns |
| `retention_days` | `90` (7 to 3650) | How long a resolved Notice is kept before the sweep deletes it |

`config.yaml` adds `notices.push.endpoint_hosts` (a deployment security boundary, not a hot setting):
by default `["fcm.googleapis.com", "updates.push.services.mozilla.com", "web.push.apple.com", "notify.windows.com"]`.
A browser push subscription endpoint is accepted only on `https` default port whose host equals or is a
subdomain of one of these; disallowed hosts are refused at registration and never contacted. In the environment
(`DLIGHTRAG_NOTICES__PUSH__ENDPOINT_HOSTS`) it is a comma-separated list or a JSON array.

**The limits on messages between conversations are a Runtime Policy as well**
([ADR 0019](adr/0019-turn-accurate-forking-and-the-carry-point.md)). The policy `conversation_messages` is one document
for the whole deployment, written by an administrator holding `runtime_policy.manage`, with a code default where nobody has
written it. An Answer Run is accepted with what it said, so a change holds for the Runs accepted after it. It bounds only
the messages that ask to wake a conversation; one that only waits is never limited:

| Field | Default | Meaning |
|---|---|---|
| `wake_chain_limit` | `20` (1 to 1000) | How many messages of one chain wake one another. A turn a person or a Schedule starts sends at step 1, a turn a message woke sends at the step after the one that woke it, and past the limit a message is delivered and wakes nothing, until a person speaks in any conversation |
| `wake_per_hour` | `60` (1 to 10000) | How many messages an hour may wake a conversation, counted across the owner's conversations; past it a message is delivered and wakes nothing |
| `wake_per_conversation_per_hour` | `12` (1 to 10000) | How many messages an hour may wake any one conversation, whoever sends them; past it a message is delivered and wakes nothing, so a loop cannot use up the owner's whole hour on one conversation while ordinary progress notes elsewhere still wake theirs |

**How long an identity kept with no one present is trusted is a Runtime Policy too**
([ADR 0042](adr/0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)). The policy `standing` is one
document for the whole deployment, written by an administrator holding `runtime_policy.manage` (`PUT
/web/api/runtime-policies/standing`), with a code default where nobody has written it. It takes no rules that tell callers
apart, and a document that has `rules` is refused with the reason: what it judges is an identity kept while its person is
away, so there is no caller to tell apart. Nothing about it is in `config.yaml` or the environment: the key a Schedule's
age had (`schedules.principal_max_age_days`) and the one this setting had in the access section
(`access.standing_max_age_days`) are not keys, and a deployment that writes either is refused at start as it is for any
unknown key.

| Field | Default | Meaning |
|---|---|---|
| `max_age_days` | `30` (1 to 3650) | How many days a signed-in identity the product goes on trusting while its person is away is trusted, counted from when the person last confirmed it. One rule for the three places it is kept: the identity a Schedule acts as (confirmed when its owner creates, edits or resumes the Schedule; for one the Agent or the deployment made, when the owner's turn it took the identity from presented it), what the access rules looked at of the person who last spoke in a conversation (`policies.standing` of its Runs; confirmed by their turn there), and the principal a Web Push subscription stored (confirmed each time the browser renews the subscription). Past it, a Schedule's Fire is skipped (`skipped_standing`, with its reason; not a failure, and the Schedule is not paused) and its owner is told once (`schedule.unconfirmed`), and a Run nobody submits (queued words, a goal's round, a message's wake) is not started: a goal is blocked, and the owner is told (`conversation.turn_refused`) to send a message in the conversation. What waits starts again by itself when the age is raised, or when the person confirms (edit or resume the Schedule, write in the conversation); only a blocked goal waits for its owner to resume it. A deployment with no `access.control.rules` has no cap on the age of what a conversation records, and every signed-in user holds `runtime_policy.manage` there, which the Runtime policies page says. A chain of such Runs keeps the time of the person's turn and does not renew it. Past it a subscription no longer receives the deployment's Notices (its owner's own Notices are not affected). An identity that is not signed in (`none` or `simple` authentication) never ages as a Schedule's or a conversation's, and neither does a deployment with no `access.control.rules`, which keeps nothing of anyone in a conversation; a subscription's principal ages in every authentication mode, as it did |

It is read where an identity is judged and held nowhere, so a change holds for the next judgement of every process: lowering
it makes an identity already past the new age untrusted from then on, and raising it trusts again what was recorded. A
stored document that no longer fits is never read as the default: the Fire stays pending, the Run is not started and the
subscription receives no deployment Notices until an administrator writes a valid one.

### Service URLs carry no credentials

A configured service URL must not embed userinfo (`https://user:password@host`).
URLs are logged, and some are returned or published: the model catalogue lists
every entry's `base_url` to any authenticated caller, and OAuth metadata
carries the callback URL. Startup therefore refuses userinfo in each of these
settings, with an error that names the field and never repeats the value:

- `corpus.sidecars.mineru.official_endpoint`, `.local_endpoint`, and
  `corpus.sidecars.docling.endpoint`
- `access.jwt_issuer`, `access.jwt_jwks_url`, `access.web_identity.issuer`, and
  `access.web_identity.jwks_url`
- `interfaces.mcp.resource_server_url` and `observability.otlp_endpoint`
- `observability.browser_otlp_url`, which the page is sent, and `observability.telemetry_erasure.url`
- `answer.agent.connections.oauth_callback_url`
- `answer.agent.sandbox.url` and `answer.agent.mailbox.endpoint`
- `answer.agent.browser.endpoints[]`, `.headed_endpoints[]`, and `.egress_proxy`

Put the credential in the service's own secret setting instead (`api_key`,
`api_token`, and so on). A model catalogue entry published at
runtime, and a Model Connection's `base_url`, is refused the same way.

## Container And Kubernetes Contract

The bundled image runs from `/app`, so Compose grants the canonical file through
its top-level `configs` resource at `/app/config.yaml`; this keeps configuration
distinct from data volumes. A Kubernetes ConfigMap should mount the same file at
the same path. Compose and Kubernetes mount the file but do not interpret its
fields or derive volume topology from them. Inject only credentials, deployment
access, and the minimal topology bindings each workload needs:

- mount corpus storage at `/app/dlightrag_storage`, matching the checked-in
  `deployment.working_dir: ./dlightrag_storage`;
- mount the shared Agentspace root, when enabled, at
  `/home/app/.dlightrag/agent_workspaces`, matching the application default;
- inject the PostgreSQL Service DNS through
  `DLIGHTRAG_STORAGE__POSTGRES__HOST` unless the mounted YAML owns it;
- bind container listeners and select the MCP network transport in the workload
  manifest because these choices vary by process role;
- keep the development-only insecure-listener waiver
  (`DLIGHTRAG_ACCESS__ALLOW_INSECURE_NO_AUTH`) beside the manifest's
  loopback-only port publication; a deployment that publishes beyond loopback
  sets its access instead and drops the waiver;
- keep ports, Services, volumes, probes, resource requests/limits, and database
  server tuning entirely outside DlightRAG application configuration.

A deployment for many owners runs the Agent's sandboxes on Kubernetes with Kata, its
Agentspaces on a `ReadWriteMany` claim, default-deny egress, `auth_mode: jwt` and
several worker replicas: [SaaS Deployment](operations.md#saas-deployment).

## Parser Sidecars

Configure one `mineru` or `docling` block; configuring both fails. With neither,
the code default is local MinerU at `http://127.0.0.1:8210`. DlightRAG derives
LightRAG's parser rule from the configured block. A parser change affects new
parses, not existing indexed data.

### MinerU (default)

The checked-in Docker configuration reaches a host service through
`host.docker.internal`:

```yaml
corpus:
  sidecars:
    mineru:
      api_mode: local
      local_endpoint: http://host.docker.internal:8210
      language: ch
      backend: hybrid-engine
```

| Field | Default | Notes |
|---|---|---|
| `api_mode` | `local` | `local` or `official` |
| `local_endpoint` | `http://127.0.0.1:8210` | Use the Docker host alias from containers |
| `official_endpoint` | `https://mineru.net` | Used only in official mode |
| `api_token` | unset | Prefer the nested environment variable |
| `language` | `ch` | OCR hint, separate from extraction output language |
| `backend` | `hybrid-engine` | `pipeline`, `vlm-engine`, or `hybrid-engine` |
| `poll_interval_seconds` | `5` | Parser polling interval |
| `max_polls` | `1440` | Two-hour default polling window |

DlightRAG leaves MinerU image analysis off; its own VLM sidecar describes
extracted figures instead. `make mineru-install` installs the range the pinned
LightRAG client can drive — today MinerU 3.4.5 up to (not including) 4.0, because
that client calls the 3.x local task API, and it follows the client to 4.x when
LightRAG does. `MINERU_MAX_VERSION` overrides the derived ceiling;
[Parser Services](operations.md#parser-services) covers running it.

### Docling

```yaml
corpus:
  sidecars:
    docling:
      endpoint: http://host.docker.internal:5001
      do_formula_enrichment: true
      force_ocr: true
      code_formula_preset: granite_docling
```

| Field | Default | Notes |
|---|---|---|
| `endpoint` | `http://127.0.0.1:5001` | External docling-serve endpoint |
| `do_formula_enrichment` | `true` | Transcribe detected formulas |
| `force_ocr` | `true` | Set `false` for reliable born-digital PDF text layers |
| `code_formula_preset` | `granite_docling` | Formula model; YAML `null` selects docling-serve's built-in model, which cannot run on Apple Silicon (MPS) |
| `poll_interval_seconds` | `5` | Parser polling interval |
| `max_polls` | `1440` | Two-hour default polling window |

DlightRAG always requests PDF heading hierarchy, which docling-serve honors. The
Docling service owns its OCR engine and languages. The optional Compose CPU profile uses
`http://docling:5001` with `code_formula_preset: null`.

Both parser services need an HTTP keep-alive longer than the five-second poll
interval; DlightRAG's MinerU launcher sets 60 seconds.

### Figure VLM

```yaml
corpus:
  sidecars:
    vlm:
      enabled: true
      max_image_bytes: 5242880
      min_image_pixel: 80
      surrounding_leading_max_tokens: 256
      surrounding_trailing_max_tokens: 256
```

| Field | Default | Meaning |
|---|---|---|
| `corpus.sidecars.vlm.enabled` | `true` | Analyze parser-extracted figures |
| `corpus.sidecars.vlm.max_image_bytes` | `5242880` | Maximum source image bytes |
| `corpus.sidecars.vlm.min_image_pixel` | `80` | Minimum image side accepted |
| `corpus.sidecars.vlm.surrounding_leading_max_tokens` | `256` | Leading text supplied to figure analysis; `null` defers to LightRAG's own limit |
| `corpus.sidecars.vlm.surrounding_trailing_max_tokens` | `256` | Trailing text limit; `null` defers to LightRAG's own limit |

### Chunking And Extraction

| Field | Default | Meaning |
|---|---|---|
| `corpus.parser.chunk_options` | `{}` | Advanced LightRAG parser/chunk keyword arguments |
| `corpus.extraction.use_json` | `true` | Request structured extraction |
| `corpus.extraction.language` | `English` | Generated entity/relation and keyword language |
| `corpus.extraction.entity_type_prompt_file` | unset | `.yml`/`.yaml` filename under `prompts/entity_type/` |

Extraction language does not configure OCR or translate existing graph data.

## Model Connections And Bindings

Which endpoint, key and model every use calls is kept in PostgreSQL, not in `config.yaml` or `.env`
([ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)):

- A **Model Connection** is one account at one endpoint: a name, a `base_url` that never changes
  (`null` is the SDK's own endpoint), one or more interchangeable keys, and any credential-bearing
  request headers a gateway needs. Keys and headers are sealed under the deployment key ring
  ([Security](security.md#model-connections)) and never returned.
- **Model Bindings** are one typed document saying which Connection's model each use calls: the
  default chat model and the `extract`, `keyword`, `query` and `vlm` roles (each a complete
  assignment or `inherit`), the embedding, the reranker, and the Web Search and Extract chains. Every
  publication is an immutable revision; a Run pins the revision it was accepted with and resolves its
  models through it to the end, so a publication moves later Runs and none under way
  ([Interfaces](interfaces.md#model-connections)).

One account used by several roles is one Connection: the DeepSeek key of the default model, the chat roles
and the `deepseek` Web adapter is entered once, and Voyage's embedding and reranker share one.

```yaml
chat:
  default: {connection: DeepSeek, provider: openai, model: deepseek-flash, reasoning: low}
  roles:
    extract: {connection: DeepSeek, provider: openai, model: deepseek-flash, reasoning: "off"}
    keyword: {connection: DeepSeek, provider: openai, model: deepseek-flash, reasoning: "off"}
    query: {connection: DeepSeek, provider: openai, model: deepseek-flash, reasoning: "off", agentic_reasoning: high}
    vlm: {connection: DeepSeek, provider: openai, model: deepseek-flash, reasoning: "off"}
embedding: {connection: Voyage, provider: voyage, model: voyage-multimodal-3.5, dim: 1024}
rerank: {enabled: true, strategy: voyage_reranker, connection: Voyage, model: rerank-3-lite}
web:
  search: [{adapter: exa, connection: Exa}, {adapter: deepseek, connection: DeepSeek}]
  extract: [{adapter: exa, connection: Exa}, {adapter: browser}]
```

Here `default` is the background work that has to reason, at `low`; `query` is the agent, which reasons at `high`
in its own turns (`agentic_reasoning`) and not in a single call; `extract`, `keyword` and `vlm` read and rewrite
without thinking. A background question on the agent's loop
([ADR 0135](adr/0135-a-question-asked-outside-a-run-goes-through-an-inquiry-on-the-kernels-own-loop.md)) takes its role's
`agentic_reasoning` too, so a role that sets one sets it for both. No role sets `structured_output`, so each asks for a
strict schema ([Structured Output](#structured-output)).

There is no default and no fallback: a role is a complete assignment or the word `inherit`, and a
missing key is an error, never the default model. Sampling parameters such as `temperature` are sent only
where an assignment sets one (some model APIs refuse the parameter, and an `anthropic` or `gemini` assignment
that sets one fails validation); the setup wizard never writes one, so a provider's own default applies. A
deployment with no published Model Bindings is unconfigured: its `/health` says `models: unconfigured`, and a
submission is refused with 503 until an administrator sets them.

**Ways to set them.** An administrator with `models.manage` edits them in Settings, in the Models page
(under `auth_mode: none` or `simple`, the one operator). `dlightrag-models apply FILE`
([Operations](operations.md#model-configuration)) applies a document headlessly, and the setup wizard
writes a first-start seed. Every way goes through the same validation, a real call for each new
Connection and wire, and the audit.

**What stays in `config.yaml`.** Only what the process decides, under `models:`:

| Setting | Default | Meaning |
|---|---|---|
| `max_concurrency` | `16` | Process-wide model request capacity ([Concurrency](#concurrency-and-ingestion-limits)) |
| `lightrag.llm_timeout` | `240` | Seconds a queued LightRAG model call may take; LightRAG gives up at twice this |
| `lightrag.embedding_timeout` | `120` | The same for an embedding call |
| `lightrag.embedding_concurrency` | `16` | Concurrent embedding calls per workspace runtime |
| `lightrag.embedding_batch_size` | `64` | Texts per embedding call in a workspace runtime |
| `endpoint_policy` | below | Which hosts an administrator may point a Connection at |

LightRAG sizes these queues when a workspace is built, so they are the process's, whichever revision a
call runs on. The setting that is the deployment's alone is which hosts are reachable. It has the shape
Personal MCP Connections use (`answer.agent.connections.require_https` and `.allow_private_hosts`), so a
single operator can allow `host.docker.internal` for a local server while a multi-tenant deployment
refuses private hosts:

```yaml
models:
  endpoint_policy:
    require_https: true       # reject a plain HTTP endpoint; true
    allow_private_hosts: []   # host patterns exempt from the private-address denial
```

A Connection's `base_url` is checked against it when the Connection is created and again before each
check sends its key: a host that leads to a private address (a `nip.io` name, `host.docker.internal`, a
cloud metadata name), or is written as a number shorthand (`2130706433`, `127.1`, `0x7f000001`), is
refused unless it is allow-listed, and the URL never carries credentials, in its authority, path or
query ([above](#service-urls-carry-no-credentials)). How the check resolves a host, and why no model
client follows a redirect or reads a proxy from the environment, is in
[Security](security.md#model-connections); egress control beyond the policy is the deployment's network.
The allow-list matches a host name, never a port. For a local or `http` endpoint the setup wizard names
what the policy needs (`host.docker.internal` for `localhost`, since the service runs in a container, and
`require_https: false` only for `http`) and offers to write exactly that.

### The models document

`dlightrag-models apply FILE` takes the Connections and the Bindings in one document, which calls a
Connection by its `name`. The file never holds a key.

```yaml
connections:
  - name: DeepSeek
    base_url: https://api.deepseek.com   # left out: the SDK's own endpoint; it never changes
    headers: [X-Gateway-Token]           # names only, for a gateway's credential headers
  - name: Voyage
bindings:
  chat:
    default: {connection: DeepSeek, provider: openai, model: deepseek-flash}
    roles: {extract: inherit, keyword: inherit, query: inherit, vlm: inherit}
  embedding: {connection: Voyage, provider: voyage, model: voyage-multimodal-3.5, dim: 1024}
  rerank: {enabled: false}
  web: {search: [], extract: []}
```

The keys are one JSON or YAML mapping of Connection name to a key, a list of keys, or `{keys, headers}`
(the values of the header names the file lists), read from standard input.

### The first-start seed

No file is read on every boot, since one applied at each start would undo an administrator's change. One
file is read once: the **seed**, the same document with the keys under `secrets:`, as `model-seed.yaml`
in `deployment.working_dir`. The setup wizard writes it, owner-only (mode `0600`), into the application's
working directory, which in the bundled stack is the Compose volume, by piping it through a one-off
container; it never lands in an argument or in the repository. A writer that starts with no Model
Bindings applies it as `dlightrag-models apply` would (actor `seed`) and deletes it once the publication
commits, so the stack comes up configured. Where Model Bindings already exist it is deleted unread, with
one warning, because the database is the configuration from then on. A seed that fails its check (a
mistyped key) publishes nothing and stays for the operator to fix; `/health` reports `models: seed_failed`
with where in the document and at which step (fixed words, at most ten), and why is in the writer's log,
never a key. The keys are in plaintext on disk only between the wizard and the first successful start.
Choosing "Start over" in the wizard wipes the data but keeps the key ring and a seed that is still
waiting, and after staging a seed the wizard recreates the API and MCP services so a writer reads it.
When a deployment has the Agent Browser, the wizard ends the Extract chain with `{adapter: browser}`: no
chain gets one by itself.

## Embeddings

One embedding space is shared by ingestion and every retrieval leg. Never mix
models, dimensions, or vector spaces in one workspace; use a new workspace or a
complete offline rebuild.

### Providers

| `provider` | Typical model | Visual support | Dimension wire field |
|---|---|---|---|
| `openai` | `text-embedding-3-large` | Text only | `dimensions` for supported models |
| `openai_compatible` | Deployment-defined | Text only | Never sent; response is validated |
| `voyage` | `voyage-multimodal-3.5` | Native text+image fusion | `output_dimension` |
| `gemini` | `gemini-embedding-2` | Native content aggregation | `outputDimensionality` |
| `jina` | `jina-embeddings-v4` | Native text+image fusion | `dimensions` |
| `cohere` | `embed-v4.0` | Native mixed-input fusion | `output_dimension` |
| `azure_cohere` | `Cohere-embed-v4` | Native mixed-input fusion | `output_dimension` |

Unknown model names resolve conservatively to text-only operation.
`openai_compatible` does not invent vendor-specific image, dimension, or task
fields. Azure OpenAI v1 roots and Azure Cohere deployment scoring roots are
supported by their corresponding adapters.

### Fields

These are the fields of the Bindings' `embedding` assignment. Its endpoint (a protocol root or an accepted
complete endpoint, required for `openai_compatible` and `azure_cohere`) and keys are its Connection's.

| Field | Default | Meaning |
|---|---|---|
| `provider` | `voyage` | Protocol adapter |
| `model` | `voyage-multimodal-3.5` | Exact model or deployment identifier |
| `dim` | `1024` | Vector/schema dimension; every response is validated |
| `max_token_size` | `8192` | LightRAG's embedding token limit; a longer chunk is split before embedding |
| `input_modality` | `auto` | `auto`, `text`, or `multimodal` |
| `startup_probe` | `true` | Verify configured visual paths |
| `timeout` | `120` | Request timeout in seconds |
| `max_concurrency` | `16` | Not read by a workspace; its queue is `models.lightrag.embedding_concurrency` |
| `batch_size` | `64` | Read by `dlightrag-rebuild-vdb`; a workspace's queue is `models.lightrag.embedding_batch_size` |

The model and `dim` are the data's: Settings shows them locked once any workspace holds vectors, and a
publication that changes either is refused ([Offline Vector Storage Rebuild](operations.md#offline-vector-storage-rebuild)).

`auto` enables native fused document vectors and image-query retrieval for
known multimodal models. `text` disables both image paths. `multimodal` requires
them and makes probe failure fatal. Fused output replaces the canonical chunk
vector; it never creates a second visual document vector.

Only a definitive probe outcome settles a workspace runtime's mode. A failure
the shared dependency classification treats as transient (a connection error, a
timeout, or a retryable status such as 429 or 503) settles nothing: the
workspace stays unavailable rather than embedding documents text-only beside the
corpus's fused vectors. While it is unavailable, requests that need it are
refused with HTTP 503 (`The model provider is temporarily unavailable`), Runs
that need it defer as a model provider outage, and for the default workspace
`GET /health` reports `providers` degraded. The first failure opens a 15-second
backoff that doubles with each consecutive failure up to 5 minutes; the first
request after it rebuilds the runtime and probes again. Corpus storage that is
briefly out while a workspace is built is reported the same way, as corpus
storage. Every other failure is definitive, including 5xx statuses outside the
retryable set (for example 501, 505, or 507): it leaves both image paths off
under `auto` and fails the runtime under `multimodal`.

Embedding batches split automatically at the provider's input-count and
inline-image byte limits while preserving order. Each embedding request is
retried at most twice, and only for a failure the durable Run classification
also treats as transient: a refused, reset, dropped, or timed-out connection, or
HTTP 408, 425, 429, 500, 502, 503, 504, 520-524 (an edge proxy reporting its
origin failed), or 529 (overloaded). HTTP 409 reports a conflict that resending
cannot resolve and is not retried; neither is a TLS certificate that fails
verification or a TLS protocol mismatch, such as an https URL for a plain-HTTP
service. A host name that does not resolve is retried, since a restarting
service stops resolving until it is back. `Retry-After` wins over exponential
backoff with jitter.

```yaml
embedding: {connection: Voyage, provider: voyage, model: voyage-multimodal-3.5, dim: 1024, input_modality: auto}
```

For a host-side local endpoint used from Compose, replace `127.0.0.1` with
`host.docker.internal` (and allow it in `models.endpoint_policy`). See
[Offline Vector Storage Rebuild](operations.md#offline-vector-storage-rebuild)
before changing an existing workspace's vector space.

## Chat Models

`provider` identifies the SDK/protocol, not the vendor:

| `provider` | Transport | Typical endpoints |
|---|---|---|
| `openai` | Chat Completions or Responses, selected per model | OpenAI, DeepSeek, OpenRouter, Azure OpenAI, vLLM, Ollama, other compatible APIs |
| `anthropic` | Anthropic native SDK | Claude |
| `gemini` | Google GenAI SDK, Interactions API ([Gemini](#gemini)) | Gemini |

Select OpenAI-compatible vendors with `base_url`; unknown provider names are
rejected. Model IDs are endpoint-specific: DeepSeek's flash model is
`deepseek-flash` on `api.deepseek.com` and `deepseek/deepseek-v4.1-flash` on
OpenRouter.

**Prompt caching** has no setting. A prefix cache belongs to the provider, and what a request must say
to reach it differs by provider: DeepSeek caches every request automatically and nothing is sent to ask
for it, while the Anthropic adapter marks the last Tool definition, the system block, and the
transcript (where the Run's previous request ended and its own end) on every request. On Anthropic's
own API, Claude Platform on AWS, Amazon Bedrock's `bedrock-mantle` endpoint and Microsoft Foundry it
asks each of them for a one-hour lifetime, which no setting changes; at any other base URL it asks
nothing and the entry lives the default five minutes. What a deployment controls is the stability of
the prefix, and the hit is billed back into the Run's trace so a deployment can read its own hit ratio
([ADR 0015](adr/0015-prompt-prefix-stability-and-cache-anchored-accounting.md);
[Observability](observability.md)).

### Role Configuration

```yaml
chat:
  default: {connection: OpenRouter, provider: openai, model: openai/gpt-6.2-sol}
  roles:
    extract: {connection: DeepSeek, provider: openai, model: deepseek-flash}
    keyword: inherit
```

A role is a complete assignment or `inherit`, which is the default assignment of the same revision, said
out loud: a role with a key left out is an error, not the default model. The same fields apply to the
default and to each `extract`, `keyword`, `query` or `vlm` assignment (the endpoint, keys and request
headers are its Connection's; a gateway's credential headers are not options):

| Field | Default | Meaning |
|---|---|---|
| `connection` | required | The Model Connection called |
| `provider` | required | `openai`, `anthropic`, or `gemini` protocol |
| `model` | required | Exact model/deployment ID |
| `api_family` | `chat_completion`; `interactions` for `gemini` | `chat_completion` or `response`; `response` requires `provider: openai`, and a `gemini` model accepts only `interactions` |
| `structured_output` | `auto` | `auto`, `json_schema`, or `json_object` |
| `temperature` | unset | Nonnegative provider temperature, sent only when set; an `anthropic` or `gemini` model refuses one |
| `timeout` | `240` | Request timeout seconds |
| `max_retries` | `3` | Provider SDK retries of a transient request failure; the retrieval planner adds none |
| `reasoning` | unset | Typed reasoning level |
| `agentic_reasoning` | inherits `reasoning` | The level of the agent and of background questions on its loop; explicit `null` disables |
| `model_kwargs` | `{}` | Provider-specific ordinary options; never a credential or a header container |
| `agentic_model_kwargs` | `{}` | Shallow overlay for the agent's calls |

### API Family

For `openai` and `anthropic`, omitting `api_family` selects **`chat_completion`**;
a `gemini` model's family is always `interactions` ([Gemini](#gemini)). Response is
chosen per assignment, and its endpoint is called at its Connection's `base_url` plus `/responses`:

```yaml
chat:
  default: {connection: DeepSeek, provider: openai, api_family: response, model: deepseek-flash}
  roles:
    extract: {connection: DeepSeek, provider: openai, api_family: chat_completion, model: deepseek-flash}
```

The SDK appends `/responses` to `base_url`, so direct DeepSeek is called at
`https://api.deepseek.com/responses` and OpenRouter at `https://openrouter.ai/api/v1/responses`; a
custom compatible root works the same way. A request for a strict schema to DeepSeek is the one that
goes elsewhere ([Structured Output](#structured-output)). An unsupported capability fails explicitly rather than
dropping a Tool, an image, or a requested reasoning level, and typed `reasoning`
owns the family-specific translation.

API Family selects the wire, not a provider or capacity profile; nothing probes
an endpoint or falls back to the other family. Response supports the same five
entrypoints, structured output, streaming, local function Tools, and user and
Tool-result images. `tool_choice=auto` lets the model answer without a call;
requested Tools are authorized and executed locally.

Every Response request sends the full local context with `store=false`,
`background=false`, and `truncation=disabled`, so no remote conversation,
background job, hosted tool, or provider-side compaction takes part
([Agent Session Recovery](run-runtime.md#agent-session-recovery) covers replay).
A request whose raw `model_kwargs` set a field the product owns fails: the input
or messages, model, instructions, tools or tool choice, streaming, storage,
truncation, output format or token limit, reasoning, temperature, metadata,
`include`, prompt templates or caching, or remote state.

`store=false` minimizes remote response state; **it does not establish Zero Data
Retention**. Provider logs, context caches, agreements, and OpenRouter routing
policies are deployment facts.

Live verification of Response covers only direct DeepSeek `deepseek-flash` and
OpenRouter `z-ai/glm-5.3-flash`. Official OpenAI
(`base_url: https://api.openai.com/v1`) is **experimental**: offline contract
tests cover it, but it is not live-qualified. Closing a stream does not prove the
provider stopped computing or billing.
[ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md) records the
decision.

### Gemini

`provider: gemini` calls Gemini through Google's Interactions API, statelessly.
Its API Family is always `interactions`, and no other value is accepted:

```yaml
chat:
  roles:
    query: {connection: Gemini, provider: gemini, model: gemini-4-neon, reasoning: high}
```

Every request carries the full local context with `store=false`, so the API
stores no interaction to resume or retrieve; DlightRAG never sends
`previous_interaction_id`, a background run, a webhook, an environment, or an
agent. As with Response, `store=false` is not Zero Data Retention.

The Interactions API's `GenerationConfig` has no `temperature` or `top_p`, and the
Messages API takes no sampling parameter either, so a `temperature` on a `gemini`
or `anthropic` model or chat reranker fails validation, and when it is left unset
none is sent.

Typed `reasoning` maps through the catalogue's `gemini` format to
`generation_config.thinking_level`, one of `minimal`, `low`, `medium`, `high`, or
`xhigh` (`gemini-4-neon` takes `low`, `medium`, `high`, and `xhigh`; a Gemini
model the catalogue does not list is asked for `minimal` to `high` only, since an
older model answers `xhigh` with a 400). An unsupported level
clamps to the nearest supported one, and `off` cannot be honored because Gemini
cannot turn thinking off. A configured level also asks for
`thinking_summaries: auto`, whose text becomes the turn's reasoning. Thoughts and
their signatures are stored with the Assistant Entry and sent back verbatim, in
place, to the same model; another model sees only the canonical text and calls.

`model_kwargs` accept `safety_settings`, in the Interactions shape
(`{type: dangerous_content, threshold: block_only_high}`), and `service_tier`.
Raw `thinking_level` and `thinking_summaries` are accepted only where no typed
level owns them, and any other key fails the request before it is sent.
Structured output is a JSON `response_format` (`type: text`,
`mime_type: application/json`, and the schema), and a Tool result's images ride
inside its own `function_result`. Reported output tokens include thinking, and
an overload Gemini reports inside a response or its stream is retried and
deferred like an HTTP 503.
[ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md) records the
decision.

### Model Catalogue And Reasoning

Model profiles are keyed by normalized `provider`, exact `model`, and normalized
`base_url`. An entry with a null `base_url` describes the provider's default
endpoint, so it also matches a model that writes that endpoint out
(`https://api.openai.com/v1`, `https://api.anthropic.com`, or
`https://generativelanguage.googleapis.com`). Resolution order is:

```text
PostgreSQL runtime overlay > built-in catalogue > fallback
```

A profile defines context/input/output limits, image support, and optionally a
reasoning format with all seven typed levels: `off`, `minimal`, `low`, `medium`,
`high`, `xhigh`, and `max`. Unsupported levels map to `null`; non-off requests
clamp to the nearest supported level. Uncatalogued endpoints use best-effort
protocol mapping and surface provider rejection.

A runtime overlay entry is one complete profile, as `profile` below, published through Settings or
the catalogue API ([Interfaces](interfaces.md#model-catalogue-and-profile-memory)):

```yaml
provider: openai
model: vendor/new-model
base_url: https://api.vendor.example/v1
profile:
  context_window_tokens: 262144
  max_input_tokens: null
  max_output_tokens: 32768
  supports_images: true
  reasoning:
    format: openai
    levels: {off: none, minimal: null, low: low, medium: medium, high: high, xhigh: null, max: null}
```

Catalogue revisions are derived from canonical catalogue content and are never
configured manually; an overlay change reaches every process without a restart
and fails no Run under way, since a Run pins its models' profiles when accepted. Overlay
operations and revision rules are in
[Interfaces](interfaces.md#model-catalogue-and-profile-memory).

`agentic_reasoning` inherits `reasoning`, and `agentic_model_kwargs` is a
shallow overlay for the agent's calls. When typed reasoning is configured, raw
provider reasoning keys in `model_kwargs` are rejected, so translation has one
owner. A role that sets reasoning through raw keys in `model_kwargs` or
`agentic_model_kwargs` instead ignores a caller-chosen agent effort and an
administrator's ceiling alike, since it has no typed level to replace or lower.
`agentic_reasoning` on the answering role is the deployment's default, not a
ceiling: one Answer request may choose its own
[`effort`](interfaces.md#request-fields), and the `agent_effort_ceiling`
[Runtime Policy](interfaces.md#runtime-policies) is the ceiling, which also
lowers the configured level of any role that is above it for a Run's child agents.

### Structured Output

`structured_output` defaults to `auto`, which asks for a strict JSON schema. All
three chat protocols (`openai`, `anthropic`, `gemini`) serve one, so `auto` and
`json_schema` resolve identically. The schema sent states the reply's shape in the
strict subset: every property is required and no other is admitted. A bound (a
length, a range, a pattern, a format) is written into the description of its field
and not sent as a constraint, because some providers refuse the keyword and
DeepSeek bends a value until it fits. Every reply is validated against the whole
schema whatever the transport.

DeepSeek enforces a schema only at `https://api.deepseek.com/beta`; at its other
addresses it accepts the `json_schema` format and does not hold the reply to it. A
request with that format on a Connection to DeepSeek's own host is therefore sent
to `/beta`, in either API Family. Every other request, and the Connection's
identity, catalogue entry and telemetry, keep the Connection's address. DeepSeek
does not document this behaviour of its `response_format`.

`json_object` asks only for valid JSON, so such a request states the schema's JSON
text in its system message. It is the setting for an endpoint that rejects the
`json_schema` `response_format` type, or accepts it without enforcing it.
Anthropic native rejects `json_object` outright.

A tool-capable turn may carry the schema of its final answer beside its tools. A
provider may then show the model the schema without holding the reply to it while a
tool can be called, so the answer is validated all the same. In the `json_object`
form such a turn states the schema in its system message every time and asks for a
JSON object only when it can call no tool.

A compatible endpoint that rejects the `json_schema` transport type is learned
once per process: the request retries with `json_object`, and later requests to
the same provider, model, endpoint, and API Family skip the rejected attempt
instead of paying the same 400 again, for complete calls, streams and tool turns
alike. Only
an explicit "type unavailable" rejection is remembered; a schema-validation
complaint retries once without becoming a permanent verdict. Restarting the
process probes the endpoint again. Chat writes the contract under
`response_format`; Response writes it under `text.format`; Gemini writes it as a
JSON text `response_format`. Changing API Family does not inherit the other
family's rejection verdict.

```yaml
chat:
  roles:
    extract: {connection: Gateway, provider: openai, model: deepseek-flash, structured_output: json_object}
```

## Reranking

Accepted strategy literals are:

| Strategy | Transport | Image policy |
|---|---|---|
| `chat_llm_reranker` | Configured chat endpoint | `auto` uses its vision probe |
| `jina_reranker` | Jina `/v1/rerank` | Explicit multimodal supported by suitable models |
| `aliyun_reranker` | Alibaba Model Studio | Explicit multimodal supported by Qwen VL rerank |
| `local_reranker` | Standard `{model,query,documents,top_n}` `/rerank` | Endpoint-defined |
| `voyage_reranker` | Voyage `/v1/rerank` | Text only |
| `cohere_reranker` | Cohere `/v2/rerank` | Text only |
| `azure_cohere` | Azure Cohere rerank | Text only |

The Bindings' `rerank` block names the strategy. A hosted strategy names the `connection` and `model`
it calls; `chat_llm_reranker` names its model in `scorer`, a complete assignment or `inherit` (the
default chat model of the same revision), and has no connection of its own. `scorer` takes the chat
fields above; its sampling is its own assignment's alone, and nothing defaults it.

| Field | Default | Meaning |
|---|---|---|
| `enabled` | `true` | Enable final fused-candidate reranking |
| `strategy` | `chat_llm_reranker` | One literal above |
| `connection`, `model` | required for a hosted strategy | The rerank endpoint's Connection and model |
| `scorer` | required for `chat_llm_reranker` | Chat assignment or `inherit` |
| `input_modality` | `auto` | `auto`, `text`, or `multimodal` |
| `score_threshold` | unset | Hard nonnegative post-rerank cutoff |
| `max_concurrency` | `8` | Concurrent `chat_llm_reranker` scoring requests |
| `batch_size` | `8` | Candidates per `chat_llm_reranker` request |

An HTTP strategy sends one request per rerank, bounded only by
`models.max_concurrency`. A strategy that cannot be called (a missing model, an
endpoint it needs) is refused when the Bindings are published, and the live check
scores two short documents; the published strategy never changes silently.
Text-only strategies reject explicit multimodal mode.

## Remote Sources

`source_uri` is stable provenance. `download_uri` is the durable S3, Azure, or
queryless public HTTPS locator used when no local copy is retained.

```yaml
corpus:
  ingestion:
    retain_remote_source_files: false
    url_max_bytes: 104857600
    url_private_host_allowlist: []
  sources:
    blob_connection_string: null
    azure_sas_expiry: 3600
    s3_presign_expiry: 3600
    s3_region: null
```

Signed URLs with query or fragment tokens are not durable locators. Retain the
file or provide a separate queryless `download_uri`. Non-retained custom
`AsyncDataSource` connectors must provide the locator directly or through
`download_uri_for_key`; invalid contracts fail before parsing.

URL ingest rejects private hosts unless allowlisted, HTTPS-to-HTTP redirects,
and downloads over `url_max_bytes`. `blob_connection_string` is the Azure
credential; `azure_sas_expiry` and `s3_presign_expiry` bound projected URLs;
`s3_region` overrides SDK discovery. Prefer
`DLIGHTRAG_CORPUS__SOURCES__BLOB_CONNECTION_STRING` for the secret. S3 uses the
standard AWS credential chain. Deleting DlightRAG data never deletes provider
objects. See [Sources](interfaces.md#sources).

Built-in S3 ingestion stores the accepted region (request override, then this
configuration, then explicit SDK discovery) with each non-retained document, as
internal metadata separate from user fields and never a credential snapshot.
Failed-document retry and source-download signing reuse that region even if the
deployment default changes; a custom SDK source that declares no routing uses
the current default. A metadata-only update for the same locator keeps the
stored region unless a new routing choice is supplied. Credentials, signed-URL
expiry, URL size limits, and private-host policy always come from the current
deployment. Retained sources are replayed from their workspace-contained local
bytes, and an explicitly supplied mirror `download_uri` has its own routing.

## PostgreSQL And Process Role

DlightRAG requires PostgreSQL 19 for KV, vectors, graph, document status, BM25,
metadata, and Operational State. LightRAG runs on `PGKVStorage`, `PGVectorStorage`
(pgvector), `PGTableGraphStorage`, and `PGDocStatusStorage`. They are fixed in code, not
settings: `storage.lightrag` takes only the [vector index fields](#vector-index-fields),
and any other key under it is refused at startup. Connection budgets and pool sizing are
in [PostgreSQL](postgresql.md#tuning-boundaries).

```yaml
storage:
  postgres:
    pool_min_size: 2
    pool_max_size: 16
    lightrag_pool_max_size: 16
```

| Field | Default | Meaning |
|---|---|---|
| `deployment.service_role` | `writer` | `writer` or `reader`; see [Service roles](postgresql.md#service-roles-and-shared-artifacts) |
| `deployment.workspace` | `default` | Default workspace's display name. Its canonical id strips surrounding whitespace, replaces each character that is not an ASCII letter, digit, or `_` with `_`, lowercases the result, and prefixes a leading digit with `_`; the id must be 1-64 characters and not the reserved `_lightrag_config`, or startup fails |
| `deployment.working_dir` | `./dlightrag_storage` | Corpus/input/artifact root; resolved absolute. Operators place local sources in `inputs/<workspace>`, which DlightRAG only reads; `corpus/` is DlightRAG's own |
| `deployment.goal_recovery` | `true` | Whether this process runs Goal recovery — the startup scan and a scan about once a minute. Each pass continues every active Goal whose Session is idle, delivers a continuation a previous process left pending, and takes up a Goal with no answer Run to continue from through its Web conversation. It also starts the turns an owner's `active_answer_runs` limit held back (queued messages, a goal's round, a message's wake) once the owner has a place free. The Web/API process keeps it on; a second process such as the MCP service sets `DLIGHTRAG_DEPLOYMENT__GOAL_RECOVERY=false` so only one process scans. Rounds stay fenced by the durable goal's compare-and-set revision and the pending-round row either way ([ADR 0007](adr/0007-unified-durable-runs-and-execution-lanes.md)) |
| `deployment.schedules` | `true` | Whether this process looks for due Schedules about every `schedules.look_interval_seconds` and starts their Runs. It does not decide whether the Agent holds the Schedule tools: a Run is accepted with them or without them, whichever process accepts it, and any process executes it as accepted. A fire becomes a Web conversation turn, so only a process that hosts Web conversations looks even when this is on; the MCP-only service sets `DLIGHTRAG_DEPLOYMENT__SCHEDULES=false`, as it does for goal recovery. Any number of processes may look: the database gives each slot to one of them ([ADR 0007](adr/0007-unified-durable-runs-and-execution-lanes.md)) |
| `deployment.claim_answer_runs` | `true` | Whether this process's Query Lane claims queued Answer Runs. The Web/API process keeps it on; dedicated non-Web services such as `dlightrag-mcp` set `DLIGHTRAG_DEPLOYMENT__CLAIM_ANSWER_RUNS=false` so they do not claim browser users' Answer Runs away from the API process that hosts Live Browser and in-process SSE delivery |
| `storage.postgres.host` | `localhost` | PostgreSQL host |
| `storage.postgres.port` | `5432` | PostgreSQL port |
| `storage.postgres.user` | `dlightrag` | Login role |
| `storage.postgres.password` | `dlightrag` | Password; set it in `.env`. The bundled Compose file has no default ([ownership](#configuration-ownership)) |
| `storage.postgres.database` | `dlightrag` | Database |
| `storage.postgres.ssl_mode` | unset | `disable`, `allow`, `prefer`, `require`, `verify-ca`, or `verify-full` |
| `ssl_cert`, `ssl_key`, `ssl_root_cert`, `ssl_crl` | unset | TLS file paths |
| `pool_min_size`, `pool_max_size` | `2`, `16` | Domain pool bounds |
| `lightrag_pool_max_size` | `16` | Separate LightRAG pool maximum |
| `command_timeout`, `acquire_timeout` | `60`, `30` | SQL command/acquire seconds |
| `session_settings` | `{}` | asyncpg session parameters |
| `statement_cache_size` | driver default | Prepared-statement cache size |
| `connection_retries` | `10` | Attempts for each replay-safe domain-pool operation; also LightRAG's `POSTGRES_CONNECTION_RETRIES` |
| `connection_retry_backoff` / `connection_retry_backoff_max` | `3` / `30` | Retry delay/cap seconds, for both pools |
| `pool_close_timeout` | `5` | Seconds LightRAG waits to close its pool before reconnecting after a transient error |


## Concurrency And Ingestion Limits

| Field | Default | Scope |
|---|---|---|
| `models.max_concurrency` | `16` | All provider requests in one process |
| `models.lightrag.llm_timeout` | `240` | Seconds a queued LightRAG model call may take, for every role; LightRAG gives up on it at twice this. A Model Bindings revision's own `timeout` applies inside its client, not here |
| `models.lightrag.embedding_timeout` | `120` | The same for a queued embedding call |
| `models.lightrag.embedding_concurrency` | `16` | Embedding calls one workspace's LightRAG queue makes at once |
| `models.lightrag.embedding_batch_size` | `64` | LightRAG's embedding batch size |
| `corpus.ingestion.pipeline.max_concurrency` | `16` | LLM requests one workspace's LightRAG pipeline makes at once, per role |
| `corpus.ingestion.chunk_token_size` | `2000` | LightRAG chunk size |
| `corpus.ingestion.image_margin` | `0.03` | White margin per side, as a fraction of each dimension (at most `0.5`), composited around an image source's parser copy so a full-bleed image keeps page context; the document keeps the bytes it was given, and `0` disables it |
| `corpus.ingestion.replace_default` | `false` | Default replacement policy |
| `corpus.ingestion.max_upload_bytes` | `104857600` | One ingest file |

Advanced stage defaults:

```yaml
corpus:
  ingestion:
    pipeline:
      max_parallel_insert: 3
      max_parallel_parse_native: 5
      max_parallel_parse_mineru: 2
      max_parallel_parse_docling: 2
      max_parallel_analyze: 5
      queue_size_parse: 20
      queue_size_analyze: 100
      queue_size_insert: 4
```

## Retrieval

```yaml
corpus:
  retrieval:
    top_k: 40
    chunk_top_k: 20
    direct_visual_top_k: 20
    timeout: 300
    bm25_enabled: true
```

`top_k` controls graph/entity breadth; `chunk_top_k` controls text/visual chunk
candidates. BM25 candidate breadth follows the chunk budget. In an Answer Run,
a `search_knowledge_base` result shows its passages up to the query model's remaining
input capacity and returns the rest as handles to read again
([Evidence](retrieval-answer.md#evidence-and-images-in-context)).

Advanced fields:

| Field | Default | Meaning |
|---|---|---|
| `timeout` | `300` | Claimed top-level Retrieval planning/search seconds; excludes queue residence and does not wrap Answer Runs; must exceed the 270-second rerank deadline |
| `bm25_k1` | `1.2` | BM25 term-frequency saturation |
| `bm25_b` | `0.75` | BM25 length normalization |
| `bm25_profiles` | built-in language set | pg_textsearch index signatures and language labels |
| `rrf_k` | `60` | Reciprocal-rank fusion constant |
| `metadata_filter_exact_vector_threshold` | `8192` | Exact vector scoring cutoff for a filtered candidate set |
| `vector_cosine_threshold` | `0.2` | `[0, 1)`; a chunk, entity or relationship vector is returned only when its cosine similarity to the query is above it. Read when LightRAG is built, so a change takes a restart |
| `max_entity_tokens` | `6000` | KG entity context ceiling |
| `max_relation_tokens` | `8000` | KG relation context ceiling |
| `max_total_tokens` | `40000` | Total LightRAG context ceiling |
| `kg_chunk_pick_method` | `VECTOR` | `VECTOR` or `WEIGHT` |
| `kg_entity_types` | `[]` | Empty uses LightRAG's general taxonomy; for stronger domain control set `corpus.extraction.entity_type_prompt_file` |
| `federation_min_chunks_per_workspace` | `7` | Fairness floor for multi-workspace Retrieval: the merged result keeps at least this many chunks of each contributing workspace, even when `chunk_top_k` is smaller; `0` disables the floor ([Multi-Workspace Retrieval](retrieval-answer.md#multi-workspace-retrieval)) |

Enabling BM25 for existing data or changing profiles requires
[Workspace BM25 Rebuild](operations.md#workspace-bm25-rebuild). Algorithm and
budget semantics live in [Retrieval and Answer](retrieval-answer.md).

Workspace partition promotion is off unless `corpus.promotion.doc_threshold` or
`chunk_threshold` is set. Advanced worker defaults are `lease_seconds: 1800`,
`retry_backoff_seconds: 600`, and `claim_poll_seconds: 5.0`. Visual routes use
`corpus.visual_assets.thumb_max_px: 300` and `thumb_cache_size: 256`.

## RunRuntime Lanes And Retention

| Field | Default | Meaning |
|---|---|---|
| `runtime.query.worker_concurrency` | `16` | Query Lane Runs one process executes at once |
| `runtime.query.max_nonterminal_runs` | `30000` | Query Lane admission limit across the deployment |
| `runtime.corpus_mutation.worker_concurrency` | `2` | Corpus Mutation Runs one writer process executes at once |
| `runtime.corpus_mutation.max_nonterminal_runs` | `1000` | Corpus Mutation Lane admission limit across the deployment |
| `runtime.run_retention_days` | `365` | Days a terminal Answer Run is kept; superseded Profile Memory history is kept as long. Its Agentspace tree is removed sooner, after the days of the Runtime Policy `agentspace_retention` (7 by default); its published Artifacts are Blobs and stay with the row ([Retention](run-runtime.md#retention)) |

Every value is at least 1. What each lane carries and how its limit admits Runs
are in [RunRuntime](run-runtime.md#lanes); what retention removes, and
the fixed retention of other Runs, is in [RunRuntime](run-runtime.md#retention).
These bound the deployment. How many Answers one owner may have in progress is the
`active_answer_runs` [Runtime Policy](interfaces.md#runtime-policies), edited while the
deployment runs and not set here.

## Schedules

A Schedule starts a Run on the clock, as its owner, at times the owner names
([ADR 0007](adr/0007-unified-durable-runs-and-execution-lanes.md)).
These settings bound what an unattended, recurring Run may cost, and how a Schedule stops
itself. They are deployment settings, not Runtime Policies: the `deployment.schedules` switch
that decides whether a process looks is in [PostgreSQL And Process Role](#postgresql-and-process-role).

| Field | Default | Meaning |
|---|---|---|
| `schedules.min_interval_minutes` | `60` | The closest two slots of a recurrence may be. A recurrence with two consecutive slots closer than this in the next 400 days is refused when a Schedule is created or edited. It is a spend guard, not a technical limit. It also spaces the Runs a check command starts (below): a Run starts no sooner than this after the Schedule's last one, whatever started it |
| `schedules.min_check_interval_minutes` | `5` | The closest two slots of a Schedule that carries a check command may be, in place of `schedules.min_interval_minutes` (a check spends no model tokens, so it may come oftener than a Run may start; the Runs it starts stay under the Run interval, the daily token ceiling and the cap on active Schedules). A command taken off a Schedule puts the Run interval back. Each check holds a sandbox for as long as it runs, so this is also the bound on how often one does |
| `schedules.check_timeout_seconds` | `120` (1 to 3600) | How long one check command may run before it is ended and counted as a failed check. The look holds the Schedule for this and a margin of 90 seconds, so two checks of one Schedule do not run together |
| `schedules.max_check_minutes_per_day` | `60` (1 to 1440) | The sandbox time one Schedule's check commands may use in a day, counted on the Schedule's own clock. Once they have, its other checks that day are skipped (a skip, not a failure), its owner is told once that day, and the Schedules dialog shows the minutes used; the next day starts again. The time counted is the time the command ran, so a check that runs a minute every five minutes uses twelve minutes an hour |
| `schedules.max_active_per_owner` | `20` | Active Schedules one owner may hold. A paused Schedule is not counted until it is resumed |
| `schedules.default_max_tokens_per_day` | `2000000` (at most 2^63-1) | The ceiling a new Schedule starts with, including every Schedule the Agent creates: the tokens its Runs, their Children and the goal rounds they led to may use in a rolling 24 hours. It is read before a Run starts, so one Run can overshoot it by its own cost; a Schedule at its ceiling is paused with the reason |
| `schedules.failure_streak` | `3` | Consecutive Fires that end `failed` or `refused`, counted from the last resume, that pause a Schedule with the last reason. A Fire missed after an error that kept it from starting counts as failed; a skipped Fire, or a missed gap with no error behind it, is neither; a success or a cancellation ends the streak. The same number of consecutive failed check commands (a timeout, a non-zero exit with nothing printed, unsafe entries left in the workspace) pauses a Schedule that carries one, and its owner is told in words of their own that it was the checks; a check that ran to the end (quiet, started a Run or held output) ends that streak, and one that was skipped leaves it as it was. A command that exits cleanly and prints nothing never counts as failed |
| `schedules.fires_kept` | `200` | Fires one Schedule keeps; older ones are trimmed when a slot is claimed |
| `schedules.external_triggers_per_hour` | `12` (1 to 100) | How many times an authenticated call from outside the product (`POST /schedules/{schedule_id}/run` on the REST interface) may trigger one Schedule in an hour. The next is refused with 429 and a `Retry-After`; the owner's own Run now in the Web and the Runs a check command starts are not counted. The count is the Schedule's own record of its outside triggers in the hour (not a count of its Fires, so `schedules.fires_kept` does not change it), which holds at most 100, which is why it stops there |
| `schedules.look_interval_seconds` | `30` | Seconds between looks; any positive number, fractions included. A slot fires up to about this late, plus admission time |

Every value is at least 1 (the interval may be fractional).

## Answer Generation And Attachments

```yaml
answer:
  generation:
    max_images: 12
    max_attachments: 6
    max_attachment_bytes: 104857600
    max_total_attachment_bytes: 134217728
    lineage_adoption: true
    image_max_bytes: 3000000
    image_max_total_bytes: 24000000
    image_max_px: 1536
    image_max_pixels: 40000000
    image_min_px: 1024
    image_quality: 89
    image_min_quality: 79
```

| Field | Meaning |
|---|---|
| `max_images` | Most current and retrieved image blocks sent to the query model, at least 0; `0` sends none |
| `max_attachments` | Attachments one request admits, at least 0 |
| `max_attachment_bytes`, `max_total_attachment_bytes` | Bytes of one attachment, and of all of a request's together (100 MiB and 128 MiB); at least 1 |
| `lineage_adoption` | Below |
| `image_max_bytes`, `image_max_total_bytes` | Compressed bytes of one image, and of all of a request's images; at least 1 |
| `image_max_px`, `image_min_px` | The longest edge sent to the model, and the shortest long edge compression may reduce an image to before an oversized one is skipped; at least 1 |
| `image_max_pixels` | Decoded source pixels accepted for an Answer image or a Web image; at least 1 |
| `image_quality`, `image_min_quality` | The JPEG quality a preview starts at, and the lowest before an oversized image is skipped; 1 to 95 |

Attachments are run-scoped Resources whose full bytes never enter model context;
which uploads a Run admits is decided by type and content, not configuration
([Resource Reading](resource-reading.md#registration-and-acquisition)).
`query_images`, a separate retrieve-only path, takes at most three current
images. The final answer image count is clamped to the query model's discovered
capability. `lineage_adoption` lets a Run adopt a Resource an earlier Run on the
same Agent Session registered ([Earlier Runs](resource-reading.md#earlier-runs)).
The artifact attestation record is not configurable: what a reader is told about whether an Agent
Skill stood behind a published Artifact, and which documents a loaded Skill declared that the Session
did not read, is derived from the Run's own durable records and published beside every Artifact. It is
evidence and never a gate: nothing withholds a file, and a Run is never failed for being unattested
([Interfaces](interfaces.md#common-answer-terms);
[ADR 0057](adr/0057-a-skill-names-what-a-run-must-read.md)).

## Agent

```yaml
answer:
  agent:
    execution_environment: sandbox   # disabled | sandbox
    workspace_root: null           # absolute path; null → ~/.dlightrag/agent_workspaces
    sandbox:                       # the sandbox service the Agent's processes run in
      url: http://localhost:8090   # the OpenSandbox server; Compose binds http://opensandbox:8090
      # api_key: set DLIGHTRAG_ANSWER__AGENT__SANDBOX__API_KEY in .env, never here
      image: dlightrag:local     # the application's own image
      runtime: docker              # docker | kubernetes; what /health reports, as the server is configured
      secure_runtime: null         # kata | null; what /health reports, as the server is configured
      storage:
        backend: host              # volume (Compose, Kubernetes) | host (an application running natively)
        agentspaces_volume: dlightrag-agentspaces        # volume backend: the volume or PVC mounted at workspace_root; lowercase letters, digits and hyphens
      egress_allow: []             # domains the allowlist egress profile reaches; in the environment a comma-separated list
      cpu: "1"                     # one sandbox's CPU limit
      memory: 2Gi                  # one sandbox's memory limit
      ttl_seconds: 3600            # 60-86400; not above the server's max_sandbox_timeout_seconds
    child_guidance_timeout_seconds: 300  # default ask_parent expiry; 1–86400
    child_concurrency: 16          # Child Sessions one Run runs at once; at least 1
    session_notes:                 # durable Agent memory per Agent Session
      max_count: 64                # 1–1024 notes
      max_bytes: 262144            # 1024–16 MiB total
    memory_consolidation:          # Session Memory Pass (ADR 0045)
      enabled: true                # false: this deployment consolidates no Session into Profile Memory
      max_batch_tokens: 40000      # most estimated tokens one model call is fed
      session_record_limit: 5      # most records one model call may add, every kind; 1–50
      reasoning: low               # the pass's own reasoning level on the query role's model
    skills_root: null              # absolute path; null → ~/.dlightrag/skills
    owner_skills_root: null        # absolute path; null → ~/.dlightrag/owner_skills
    disabled_builtin_skills: []    # packaged Skill names only
    publication:
      max_artifacts: 20
      max_file_bytes: 31457280
      max_total_bytes: 104857600
      workspace_max_bytes: 1073741824  # at most 5 GiB
      preview_image_max_pixels: 16000000
      preview_image_max_edge: 4096
      original_image_max_pixels: 64000000
      original_image_max_edge: 8000
      active_html_max_bytes: 20971520
  conversations:
    active_html_preview_enabled: true
```

`child_concurrency` is how many Child Sessions one Run runs at once; a `spawn_agent`
call starts at most 16, so at the default none of its children waits for a slot, and
a lower value makes the rest wait while the roster already reads them `running`.

`memory_consolidation` governs the Session Memory Pass. After a successful
Answer Run it reads the Session's own user and assistant turns past its
watermark — never a tool result, a Child, a note or the injected recall block —
however few there are, and asks the `query` role's model what is worth
remembering across conversations. There is no accumulation threshold: a
one-line conversation is read. `max_batch_tokens` bounds what one model call is
fed; a longer conversation is read in as many calls as it takes, one after
another under one claim, until the pass has caught up with the Session, and
each call is also shown the few turns just before its batch as context only.
`reasoning` (`off` to `max`, default `low`) is the level the pass asks of that
model, whatever levels the `query` role sets for its own work; the model
profile clamps a level it does not support. One model call adds at most
`session_record_limit` records, across every kind, so a pass of several calls
gives each its own allowance; updating or fusing records
the owner already holds — whichever conversation wrote them — never counts, and
nothing is ever evicted from the owner's profile. Each owner's Profile Memory switch still governs that owner; a
conversation held while it was off is never read later, nor shown to a model as
context. Passes run detached,
two at a time per process, and never delay or fail the Run that scheduled them. A pass a
restart or a failed model call lost is found again by a sweep every ten minutes; its timing and
its backoff are fixed, not configuration
([Long-Term Memory](retrieval-answer.md#session-memory-pass)).

`session_notes` bounds the notes one Agent Session keeps, independently of
`publication.workspace_max_bytes`, which bounds one Run's Agentspace; a note that
does not fit is refused, never truncated or evicted
([Session Notes](retrieval-answer.md#session-notes)).

`sandbox` runs every Agent process (`bash`, Skill scripts, the search tools'
`rg` and `fd`) in a sandbox of the Run's own, created by an OpenSandbox server
on the Run's first process and killed when the Run settles
([ADR 0122](adr/0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)).
File tools stay in the application, on the Agentspace the sandbox mounts. There is
no mode that runs an Agent process beside the application: any value but `disabled` and
`sandbox` fails validation, and a Run that cannot reach the sandbox service
defers as a dependency outage. `GET /health` and the Run trace report
`opensandbox:docker` or `opensandbox:kubernetes`, with `+kata` when
`secure_runtime` is set. What the boundary admits is in
[Security](security.md#answer-resources-and-execution). `disabled`
means no Agentspace root: no path tools, no artifacts, and no
Session notes. Reclamation follows a configured root rather than the execution
environment, so a deployment that turns execution off still deletes trees earlier Runs left.

A sandbox is the application's own image (`sandbox.image`), so the interpreter,
the packages the built-in Skills call, `uv`, `curl` and `rg`/`fd` are the application's: `grep` and
`find` run the `rg` and `fd` the image's `PATH` finds, and the Dockerfile pins them and
fails the build below ripgrep 15.2.0 or fd 10.5.0
([Agent Sandbox Service](operations.md#agent-sandbox-service)). There are no
settings for their paths, versions or downloads. The venv is read-only; a process that needs a
library the image lacks installs it with `uv` into its own workspace (`uv run --with <package>`,
or `uv pip install --target`), over the sandbox's egress, so an `allowlist` profile must allow
`pypi.org` and `files.pythonhosted.org`.
It mounts the Run's Agentspace read-write and each declared layer read-only (shared data a
capability declares), every one at the absolute path the application uses. A Run's Skills are not
layers: `load_skill` copies the Skill's files into the Agentspace under `skills/<name>/`, so no
Skill root has a sandbox setting. `storage.backend: volume` takes each tree as a `subPath` of the
named volume the application mounts there (on Kubernetes, of the `ReadWriteMany` claim of that
name in the sandbox namespace); `host` binds the tree at its own path, which suits an application
running natively on the Docker host, and needs the server's `[storage] allowed_host_paths` to allow
it. `api_key` is a secret and stays in `.env`; Compose reads the same variable for the service.


Egress is the `sandbox_egress` [Runtime Policy](interfaces.md#runtime-policies), read
when an Answer is accepted and pinned into its Run: `open` (the default) allows the
public network, `allowlist` only the domains of `egress_allow`. Both always deny the
non-public ranges (RFC 1918, link-local including the metadata address, loopback,
CGNAT, documentation, multicast and IPv6 unique-local), which is a constant in the
code and no setting. `cpu`, `memory` and `ttl_seconds` bound each sandbox; its TTL is
renewed while a process runs or is called (every half TTL, so a command may outlast it) and
is the backstop for a worker that dies ([what else ends a sandbox](operations.md#agent-sandbox-service)).

The same fields serve both deployment shapes. The single-operator stack is the Compose file
([Agent Sandbox Service](operations.md#agent-sandbox-service)); for many owners,
`runtime: kubernetes`, `secure_runtime: kata`, a `ReadWriteMany` claim per volume and the
`allowlist` profile are the [SaaS Deployment](operations.md#saas-deployment).

An explicit Agentspace root must be absolute, must not overlap
`deployment.working_dir`, and must be the same shared RWX path on every worker.
Published artifacts fail whole when over budget; they are not truncated.
A self-contained HTML Artifact over `publication.active_html_max_bytes` is refused as
`active_preview_too_large`. A reader runs one only after explicit consent, in the frame
the Web artifact boundary isolates ([Security](security.md#answer-artifact-browser-boundary)),
and only while `answer.conversations.active_html_preview_enabled` is `true`.

### Personal MCP Connections

```yaml
answer:
  agent:
    connections:                     # non-secret Connection policy; owner credentials are not settings
      oauth_callback_url: null       # null follows the address the browser reached; an override keeps the fixed path
      oauth_timeout: 300             # one authorization flow, seconds; 30–600
      max_connections: 20            # Connections one owner may hold; 1–100
      max_enabled_tools: 256         # tools across one owner's enabled Connections; 1–1024
      max_tools: 128                 # tools in one catalogue; 1–256
      max_pages: 16                  # `tools/list` pages one discovery follows; 1–32
      max_schema_bytes: 131072       # one tool's input schema, bytes; 1–262144
      max_instruction_bytes: 32768   # one server's initialize instructions, bytes; 1024–131072
      max_description_bytes: 8192    # one tool's description, bytes; 1–16384
      max_catalogue_bytes: 524288    # one whole catalogue, bytes; 1–1048576
      discovery_concurrency: 4       # refresh loops, and concurrent discoveries or token refreshes, per worker; 1–16
      refresh_seconds: 300           # refresh interval, and its backoff ceiling, seconds; 1–3600
      discovery_timeout: 30          # one discovery, token refresh, or authorization wait, seconds; 1–120
      call_timeout: 60               # one tool call, gate included, seconds; 1–120
      call_concurrency: 8            # concurrent tool calls per worker; 1–32
      max_result_bytes: 262144       # text of one result, bytes; 1–1048576
      max_call_argument_bytes: 65536  # encoded arguments of one call, bytes; 1–262144
      max_result_parts: 32           # content parts of one result; 1–128
      connect_timeout: 10            # connect and DNS admission of one request, seconds; 1–30
      idle_timeout: 15               # read and write inactivity, seconds; 1–60
      max_response_bytes: 1048576    # one HTTP response body, bytes; 1–4194304
      allow_private_hosts: []        # host patterns exempt from the private-address denial
      require_https: true            # reject plain HTTP endpoints
```

The agent reaches external tools only through its owner's Personal MCP
Connections and the deployment's [Agent Browser](#agent-browser);
`answer.agent.connections` is the non-secret policy every Connection is admitted
under, and exceeding a size or count limit fails the request, call, or discovery
candidate rather than truncating it. `max_instruction_bytes` also bounds the
`initialize` instructions a server publishes; the text is stored with the
Connection's generation and rides in each Answer Run's prompt as attributed
external guidance
([Resources and server instructions](personal-mcp-connections.md#resources-and-server-instructions)).
What each field admits and bounds, and the
owner-facing rules around credentials, are in
[Personal MCP Connections](personal-mcp-connections.md#streamable-http-security-and-limits);
credentials, stated headers, and OAuth grants are owner state in PostgreSQL, not
settings. No owner authorizes the Agent Browser: `read_resource` uses it to render public
pages, and the `browser` tool drives one.

The agent discovers Skills from packaged built-ins, an operator-global root, and
owner roots ([Architecture](architecture.md#where-the-agents-code-runs) gives the
precedence). `disabled_builtin_skills` hides named built-ins, not a same-named
global or owner Skill. The global root, `skills_root`, is operator-provisioned
and read-only for the answer agent. The bundled Compose stack keeps
`skills_root: null` and mounts the operator's
`${COMPOSE_GLOBAL_SKILLS_DIR:-$HOME/.dlightrag/skills}` read-only at that
default container path, refusing to create a missing host source as root; the
setup wizard prepares the directory, and manual operators create it before
`docker compose up`. Owners write their own Skills under `owner_skills_root`
only through the validated `publish_skill` tool, within a 20-skill / 20 MiB quota
per owner, and can turn one off (`set_skill_enabled`) or delete it (`delete_skill`)
there or in Settings; a Skill that is off still counts toward the quota. Every
worker must see the same skill roots.

## Agent Browser

```yaml
answer:
  agent:
    browser:
      endpoints: []                   # DLIGHTRAG_ANSWER__AGENT__BROWSER__ENDPOINTS, a JSON array
      headed_endpoints: []            # DLIGHTRAG_ANSWER__AGENT__BROWSER__HEADED_ENDPOINTS, a JSON array
      egress_proxy: null              # DLIGHTRAG_ANSWER__AGENT__BROWSER__EGRESS_PROXY
      chromium_sandbox: true
      lease_wait_seconds: 10          # 0–120
      connect_timeout_seconds: 15     # above 0, at most 120
      navigation_timeout_seconds: 30  # above 0, at most 300
      settle_timeout_seconds: 5       # 0–60
      action_timeout_seconds: 10      # above 0, at most 120
      snapshot_depth: 12              # 1–64
      idle_release_seconds: 30        # 0–600
      account_registration: true      # DLIGHTRAG_ANSWER__AGENT__BROWSER__ACCOUNT_REGISTRATION
      live:
        budget:                       # what one watcher costs
          frames_per_second: 24       # above 0, at most 60
          max_width: 1280             # 320–3840
          jpeg_quality: 70            # 10–95
        session_seconds: 1800         # above 0, at most 14400
        control_idle_seconds: 90      # above 0, at most 3600
```

The Agent Browser lets the agent read a page as a browser renders it and drive one with
the `browser` tool, in a pool of Playwright containers the deployment runs
([ADR 0032](adr/0032-the-agent-browser.md); the pool's topology and boundary are in
[Security](security.md#agent-browser-boundary)). No endpoint means no Agent
Browser: `read_resource` declares no `rendered` argument, the Extract chain has no browser step,
and the agent has no `browser` tool.

- `endpoints` lists one Playwright run-server WebSocket URL (`ws://` or `wss://`) per
  pool container; each serves one Run at a time. They must be unique, hold no query,
  fragment, or userinfo, and be spelled identically in every process that runs Query
  workers, because the shared lease table is keyed by the URL.
- `egress_proxy` is the HTTP proxy every browser launch uses (`http://host:port`, no
  path). It is the pool's only way out, so `endpoints` require it: startup refuses
  endpoints without it, naming the field.
- `headed_endpoints` lists the members that run a **headed** browser under a display
  server: the same image and the same Playwright run-server, launched with `headless` off,
  so a site that refuses an automated browser may read. Every URL here must also be in
  `endpoints` — startup refuses one that is not, naming it — and they must not be all of
  them, because a headless lease never takes a headed member. A headed lease claims from
  `headed_endpoints` alone and a headless lease from the other members of `endpoints`, so a
  headed member is free for the Run that asks for a display however many headless leases
  wait, and it serves no Run that never asked for one. Every member serves one Run at a
  time. Empty means the deployment leases no headed browser, and a Run may then ask for
  none: the `browser` tool's `navigate` still takes `headed`, and the call is refused as not
  configured. A Run that holds a headed member keeps it until the lease ends
  (`idle_release_seconds` below, or settlement): the lease is the state, and nothing counts
  how often it asked. The bundled stack binds one such member (`agent-browser-headed`,
  port 3001), listed in both settings.
- `endpoints`, `headed_endpoints`, and `egress_proxy` are Compose Service names, so
  `docker-compose.yml` binds them
  ([ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)) and
  `config.yaml` leaves them unset. The bundled stack binds three members — two headless
  and one headed — and the Squid proxy for `dlightrag-api`, `dlightrag-mcp`, and
  `dlightrag-reader`.
- `chromium_sandbox` is whether every browser launches inside Chromium's own process
  sandbox. Whether a pool host can start it is for the operator to state, so DlightRAG
  neither probes for it nor falls back: on a host that cannot, every launch fails and
  renders report the pool unreachable until the host is relaxed
  ([troubleshooting](operations.md#agent-browser-pool)) or this is `false`. `false` launches
  Chromium with `--no-sandbox`, leaving the container and its network as the only
  isolation ([Security](security.md#agent-browser-boundary)).
- `lease_wait_seconds` is how long a render, or the first `navigate` of an Agent Page,
  waits for a free browser before it reports the pool busy.
  `connect_timeout_seconds` bounds connecting to one browser.
- `navigation_timeout_seconds` is how long a page may take to load. It also bounds the
  `browser` tool's `wait` for text, `screenshot`, and `capture`, and the save of one
  downloaded file. `settle_timeout_seconds` is how long a loaded page may take to go quiet
  before it is read as it stands: the call that read it, and the note of a rendered read,
  say the page had not gone quiet, so a partial read is never taken for the whole page.
  Zero reads every page as it stands and claims nothing either way.
- `action_timeout_seconds` is how long one element action, one snapshot, or one `find` may
  take on a page the `browser` tool drives. `snapshot_depth` is how many levels of the
  page its accessibility snapshot shows; deeper elements keep their refs, and `find`
  locates them. A file a page downloads is bounded by `answer.generation.max_attachment_bytes`
  ([Answer Generation And Attachments](#answer-generation-and-attachments)).
- `idle_release_seconds`: a Run leases a browser at its first render or Agent Page and
  gives it back once it has gone this long with no Agent Page open and no render in
  flight, so a Run that rendered once does not hold a pool member for its whole duration.
  An Agent Page that stays open keeps the browser leased
  ([when](architecture.md#agent-browser)). The next render or page leases again, and `0`
  gives it back as soon as nothing is open. Settlement releases whatever is held either
  way.
- `account_registration` is the deployment's allowance for the Agent to register new
  accounts on third-party sites ([ADR 0032](adr/0032-the-agent-browser.md);
  [what the actions do](retrieval-answer.md#agent-accounts-and-the-agent-mailbox)). `false`
  withdraws `register` alone: `login` and `inbox` still serve the accounts an owner has, and
  those stay in PostgreSQL and follow a key ring rotation. Each owner's own switch for new
  sign-ups in Settings can only turn registration off further than this. A deployment with no
  Agent Browser allows none, whatever this says. Without a key ring, register and login fail
  closed whatever this says.
- `live` bounds the live preview of a Run's browser in the Inspector, where a reader
  watches the page the Run is driving and can take the driving seat
  ([operating it](operations.md#agent-browser-pool)). Frames come from the page's
  own screencast and exist only while somebody is watching, so they cost nothing between
  sessions. They are also change-driven rather than paced: an unchanged page produces no
  frame at all, so there is no idle rate here, only a ceiling. `budget` is that ceiling and
  it is one budget for the whole session, whoever drives: `frames_per_second` the most
  frames sent, `max_width` the widest frame the browser encodes, `jpeg_quality` what it
  encodes each with. Who holds the driving seat is authority over the page, not an
  allowance of frames, so taking it changes none of the three. What does change them is
  the session itself: a page whose viewers cannot keep up is stepped down a rung at a time
  — quality first, then the rate — and stepped back up once they can
  ([how](operations.md#agent-browser-pool)). `session_seconds` ends a session
  whatever it is doing; the browser stays the Run's. `control_idle_seconds` hands the
  driving seat back to the agent when a reader who took it stops touching the page, so a
  forgotten handover cannot strand a Run. These are the ceilings every connection is served
  under: a viewer cannot ask for more, and one that reads slowly is sent fewer frames
  rather than older ones.

  What those ceilings actually carry is measured, not assumed. On the bundled pool — a
  headless Chromium in `agent-browser`, 1280 px wide, quality 70, a page repainting every
  50 ms — the real frames socket was read for 15 s at three caps:

  | `budget.frames_per_second` | delivered | on the wire | browser container |
  | --- | --- | --- | --- |
  | 12 | 11.6 fps | 0.49 MB/s (44 kB a frame) | 30 % of one core |
  | 24 | 22.6 fps | 0.96 MB/s (44 kB a frame) | 47 % of one core |
  | 30 | 27.9 fps | 1.18 MB/s (44 kB a frame) | 43 % of one core |

  So each cap is delivered just under what it asks for — 93–97 % over the runs measured,
  the rest being the acknowledge-and-pace round trip — and `budget: 24` is a rate the
  mechanism reaches: the screencast does not saturate at 12, and a budget is not a claim
  the browser cannot honour. What limits a stream at these rates is bytes rather than
  frames. The same page painted as a canvas whose every pixel changes was still delivered
  at 20 fps under a 24 fps budget, but each frame was 430 kB: 8.4 MB/s on the wire and
  more than one core of encoding. A deployment whose readers watch photo- or video-like
  pages should read `budget` as a bandwidth decision, not a frame-rate one; a smoother
  stream for that content is a WebRTC media path, which is a different deployment and not
  a bigger number. What CDP's screencast cannot show at any rate is what is not the page:
  an OS-level dialog, a PDF viewer, or a native picker never appears in it.

The pool's size is the deployment's limit on Runs using a browser at the same moment
([sizing](operations.md#agent-browser-pool)). What `GET /health` says of the Agent
Browser is in [Interfaces](interfaces.md#health-and-errors).

## Agent Mailbox

```yaml
answer:
  agent:
    mailbox:
      endpoint: null        # DLIGHTRAG_ANSWER__AGENT__MAILBOX__ENDPOINT; null is AWS S3's own
      region: null          # DLIGHTRAG_ANSWER__AGENT__MAILBOX__REGION; null is the SDK's own resolution
      bucket: null          # DLIGHTRAG_ANSWER__AGENT__MAILBOX__BUCKET
      prefix: mail          # DLIGHTRAG_ANSWER__AGENT__MAILBOX__PREFIX
      alias_domain: null    # DLIGHTRAG_ANSWER__AGENT__MAILBOX__ALIAS_DOMAIN
```

The Agent Mailbox is optional ([ADR 0032](adr/0032-the-agent-browser.md)). It
gives the Agent addresses of its own to register with and lets it read the mail that arrives
at them with `inbox`; without it the Agent may use a temporary-mail site through the
browser itself, and `register` records the address it typed. No bucket means no Agent
Mailbox, and an Agent Mailbox needs an [Agent Browser](#agent-browser), whose accounts it
serves.

- The two keys, `access_key_id` and `secret_access_key`, are secrets, so they belong in `.env`
  and nowhere in YAML
  ([ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)). Both default to
  unset and are set through `DLIGHTRAG_ANSWER__AGENT__MAILBOX__ACCESS_KEY_ID` and
  `DLIGHTRAG_ANSWER__AGENT__MAILBOX__SECRET_ACCESS_KEY`. They never render, and an Agent's
  own processes get no `DLIGHTRAG_*` variable. A deployment that runs the checked-in
  `config.yaml` keeps its endpoint, bucket, and alias domain in `.env` as well, as it keeps its
  access policy.
- Naming a `bucket` requires `alias_domain` and both keys, and without a bucket none of
  `endpoint`, `region`, `alias_domain`, or the keys may be set; startup refuses either mistake
  and names the setting. A blank variable in `.env` is an unset setting. `bucket` is a valid
  S3 bucket name, `prefix` is slash-separated segments of `A-Za-z0-9._-` or empty, and
  `alias_domain` is a lower-case domain with at least two labels.
- `region` is the bucket's region as its endpoint names it, such as `us-east-1` on AWS S3 or
  `auto` on Cloudflare R2. It has no default: unset, the SDK resolves the region as it does
  for any S3 client, from its usual environment and profile, and an unset `endpoint` is AWS
  S3's own.
- `alias_domain` is the domain the Agent's mailbox aliases are minted on, which the
  deployment's mail routing must deliver. A mailbox alias is the same for one owner and site
  in every Run.
- **The bucket's contract is its layout.** Each message is written whole, as one object, under
  `<prefix>/<envelope recipient, lower case>/`: the envelope recipient, because a `To:` header
  does not reliably name the address a message was delivered to, and lower case because
  DlightRAG mints lower-case mailbox aliases and a site may capitalize one. DlightRAG lists
  one mailbox alias's prefix and never scans the bucket, reads `LastModified` as when mail
  arrived, never an object's name or a header, and needs only list and get access. A listing
  reads at most the first 10,000 stored messages of a mailbox alias and says when it holds
  more, so a deployment keeps its retention short. How mail reaches the bucket, with an
  example, and how long it stays, are the deployment's
  ([Operations](operations.md#agent-mailbox)).

What `GET /health` says of it is in [Interfaces](interfaces.md#health-and-errors).

## Public Web Sources

Web Search and hosted Extract are the `web` block of the Model Bindings: two ordered chains of provider
adapters, each position naming the Connection that holds its keys:

```yaml
web:
  search:  [{adapter: exa, connection: Exa}, {adapter: tavily, connection: Tavily}, {adapter: deepseek, connection: DeepSeek}]
  extract: [{adapter: exa, connection: Exa}, {adapter: browser}]
```

Exa, Tavily and DeepSeek are optional provider adapters, each at most once in a chain. An empty chain turns
that operation off; Search and Extract have independent orders, so they fail over independently. A
chain is walked in order and the first provider that answers supplies the whole result, so the fallback is
availability and never a blend of two rankings. An adapter that calls a fixed host (Exa, Tavily,
DeepSeek) needs a Connection whose `base_url` is `null` or that host. DeepSeek's key is the Web
Search and Fetch key of its own platform; the same Connection serves the chat roles on `api.deepseek.com`
when the account is the same. The setup wizard offers Exa, Tavily, both with one shared order or
independent orders, asks for each provider's keys as one comma-separated run, and then offers DeepSeek
as the last fallback of both chains, offering to reuse the key of a chat model that runs on
`api.deepseek.com`.

A Connection's keys are its interchangeable credentials, in rotation order, so a second account
multiplies a provider's quota and spreads a per-key rate limit instead of sitting idle. The provider
rotates over the pool on every call, asking the key leased longest ago first. Search and
Extract rotate independently, as their chains are independent. A key that answers `401`, `402`, or
`429` is left alone for a minute, and the chain falls through to the next provider only once every
key of this provider has refused (`exhausted`). Cooling is the process's, kept for the Connection and
its keys, so a rotated or added key starts fresh. The rotation, the cooling and the probe, and what
an operator reads in the log, are in
[ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md);
how the agent meets a cooling provider is in [Web Search](retrieval-answer.md#web-search).

A Run walks the chains of the revision it pinned, each position opened when the walk reaches it. A
position whose Connection was revoked, or whose keys the key ring cannot open, is unavailable like a
cooling one: the walk goes on, and the step's note says `exa (revoked)`.

The Extract chain may also name `browser`, the [Agent Browser](#agent-browser), which holds no key. The
browser is a position only where the chain names it: none is added for a configured browser, and
naming it positions it (`[browser, exa]` renders before it asks Exa). Publishing a chain that names
`browser` while `answer.agent.browser` has no endpoints is refused, and a pinned chain whose browser the
deployment has since turned off finds that position unavailable (the step's note says
`browser (unavailable)`) and goes on to the next.

How the agent uses the chains is in [Web Search](retrieval-answer.md#web-search):
`search_web` takes result count, domains, date range, and
`fast`/`balanced` effort, and `read_resource` uses the Extract chain only when a
direct anonymous fetch fails or yields no usable text; a browser step renders the
page ([Rendered reads](resource-reading.md#rendered-reads)).

## Citations And Highlights

Citation validation is always enabled. Semantic highlights default on for Web
Inspector Sources and off for other answer callers unless requested.

```yaml
answer:
  citations:
    highlights:
      enabled: true
      timeout: 10.0
      max_concurrency: 8
      batch_size: 8
      max_input_chars: 4096
      cache_size: 500
```

Set `enabled: false` to disable highlight extraction on every interface. Public
citation shapes are in [Interfaces](interfaces.md#citations).

## Access And Interfaces

Code defaults bind listeners to loopback with no auth; MCP defaults to `stdio`.
The checked-in Compose stack selects `streamable-http` on port 8101.

| Field | Default | Meaning |
|---|---|---|
| `interfaces.api.host`, `.port` | `127.0.0.1`, `8100` | REST/Web bind |
| `interfaces.mcp.transport` | `stdio` | `stdio` or `streamable-http` |
| `interfaces.mcp.host`, `.port` | `127.0.0.1`, `8101` | HTTP MCP bind |
| `interfaces.mcp.allowed_hosts` | local hosts | Host-header allowlist |
| `interfaces.mcp.allowed_origins` | local origins | Origin allowlist |
| `interfaces.mcp.resource_server_url` | unset | Public RFC 9728 resource URL |
| `interfaces.max_upload_size_mb` | `512` | One multi-file corpus upload request |
| `access.auth_mode` | `none` | `none`, `simple`, or `jwt` |
| `access.api_token` | unset | The deployment owner's bearer token for `simple` |
| `access.allow_insecure_no_auth` | `false` | Permit non-loopback no-auth bind |
| `access.jwt_verification_key` | unset | Static key: HMAC secret or public-key PEM |
| `access.jwt_issuer`, `.jwt_audience` | unset | Expected claims; the issuer's discovery names its keys |
| `access.jwt_jwks_url` | from discovery | Key set of an issuer without OpenID discovery |
| `access.jwt_algorithm` | the key's | Pins one algorithm; a static key is `HS256` |
| `access.cors_allow_origins` | `[]` | Cross-origin browser clients; the Web is same-origin |
| `access.web_identity` | disabled | Edge identity for the Web, which needs `jwt`: `edge` (`cloudflare`, `azure`, or `aws`; unset leaves it disabled), and `issuer`, `audience`, and `jwks_url`, each defaulting to the API's. Its keys always come from published keys, never a static key ([Security](security.md#edge-asserted-web-identity)) |
| `access.control.rules` | `[]` | Claim/workspace/action mappings (`claim`, `value`, `workspaces` default `["*"]`, `actions`); they require `jwt`, and any rule puts every action under rules ([Security](security.md#authorization-model)) |

Do not expose listeners without auth and ingress protection. Security semantics
are in [Security](security.md); payload contracts are in
[Interfaces](interfaces.md).

The CLI reads `DLIGHTRAG_API_URL` (default `http://localhost:8100`), optional
`DLIGHTRAG_API_TOKEN`, and `DLIGHTRAG_CLIENT_TIMEOUT` (default 120 seconds).

## Observability

Monitoring has no off state: there is no key that decides whether content exists
([ADR 0039](adr/0039-observability-is-always-on-and-the-seam-masks-private-data.md)),
and the keys below, all under `observability:`, are operational. The non-secret ones belong in
`config.yaml`; the ingestion key belongs in `.env` (`DLIGHTRAG_OBSERVABILITY__OTLP_HEADERS`, a JSON
object).

| Field | Default | Meaning |
|---|---|---|
| `log_level` | `info` | Application logging level |
| `otlp_endpoint` | unset | The OTLP/HTTP destination the process's telemetry is exported to, such as `http://host.docker.internal:4318` for the Dockerized app or `http://127.0.0.1:4318` for a native run. The exporter appends each signal's path (`/v1/traces`, `/v1/logs`) |
| `otlp_headers` | `{}` | Request headers for the export; the ClickStack team's ingestion key rides here as `authorization`. Hidden from a settings dump |
| `service_name` | `dlightrag` | `service.name` on every span, so a service map separates the processes; set `dlightrag-api`, `dlightrag-mcp`, or `dlightrag-reader` per process |
| `environment` | unset | `deployment.environment.name`, a label such as `local`, `staging`, or `production`, so deployments' traces stay apart |
| `release` | running package version | `service.version`, so two releases never share a bucket |
| `sample_rate` | `1.0` | Trace-id ratio exported; `0` exports none |
| `timeout` | exporter default | OTLP/HTTP request timeout in seconds (1–300) |
| `telemetry_erasure.url`, `.user`, `.password` | unset | The deployment's own ClickHouse endpoint and a delete-capable user, used by `dlightrag-owner-data erase` to remove one owner's spans and log records at once instead of leaving them to the seven-day TTL. Unset, the command refuses rather than writing a receipt for a partial erase ([ADR 0010](adr/0010-separate-run-blob-plane-from-operational-state.md); [the user](operations.md#the-telemetry-erasure-user)) |
| `browser_otlp_url` | unset | OTLP/HTTP address the **browser** sends its errors, RUM interactions, and session replay to, such as `http://localhost:4318` (from the host) or `http://otel-collector:4318` (inside the stack's network) |
| `browser_api_key` | unset | ClickStack team's ingestion API key the browser presents; the page receives it, so it is readable by the page's users |
| `browser_replay_sample_rate` | `1.0` | Share of browser sessions whose **replay** is recorded (0–1). The page flips one coin per session and remembers it, so a session is recorded whole or not at all; an unsampled session still reports its errors and its RUM, which are never sampled |

Without `otlp_endpoint` the process exports nothing, logs one info line, and
never retries or fails: a destination that is absent or unreachable costs
telemetry, never a boot or a request. An outage is reported once — one warning
when the export starts failing, one line when it recovers — and the failures in
between are counted rather than logged. Shutdown flushes under a timeout. The
same endpoint carries the process's own log records: stdout does not change, the
export is one additional handler over a bounded queue, and a record carries the
trace and span id of the observation that logged it.

The browser channel exists only when `browser_otlp_url` and `browser_api_key`
are both set: with either alone the bootstrap snapshot omits the object and the
page starts no SDK. It reports as the service `dlightrag-web`, and its replay
is masked where the [observability contract](observability.md#redaction) says a
value is private — DOM text and input values are masked, and request and response
bodies, console output, and canvas recording are not captured. Replay is the one
sampled signal: at `browser_replay_sample_rate` below `1` a session the coin flip
passed over initialises with replay off and reports everything else, and the
decision is remembered for that session rather than re-flipped per page. The SDK
loads after the first render, so a blocked or failing load leaves the page
unchanged.

Memory traces include counts and character totals, never record bodies. Span
names, observation kinds, span kinds, attribution, rendering, and redaction follow
the [observability contract](observability.md).

The stack's own retention is not a product setting but it is a number an operator
changes, and it lives in exactly one place: `HYPERDX_OTEL_EXPORTER_TABLES_TTL` in
`packages/observability/stack/.env` states the TTL in ClickHouse's duration unit
(`168h` is the shipped seven days, `30d` is thirty). `dlightrag-observability
bootstrap` reads that same variable for the tables the collector's variable cannot
reach and defaults to seven days when neither the environment nor `stack/.env`
states one, so the collector and the CLI cannot come to different answers
([Retention](operations.md#retention)).

The seam classifies what leaves instead of switching content off, and the export is one
OTLP seam into ClickStack
([ADR 0039](adr/0039-observability-is-always-on-and-the-seam-masks-private-data.md)). Run the bundled stack with the
[ClickStack runbook](operations.md#local-clickstack-observability).

## Vector Index Fields

These LightRAG storage fields are supported but normally left at code defaults:

```yaml
storage:
  lightrag:
    vector_index_type: HNSW_HALFVEC   # HNSW, HNSW_HALFVEC, IVFFLAT, or VCHORDRQ
    hnsw_m: 32
    hnsw_ef_construction: 256
    hnsw_ef_search: 256
```
