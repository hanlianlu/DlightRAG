# Observability

DlightRAG's traces are how a Run is reviewed, how cost is attributed, and what
evaluators and dashboards target. This document is their contract.
`tests/contracts/test_observability.py` fails when a name leaves the vocabulary, is unused or
carries a dynamic value, or when core code restates an observation kind;
`tests/unit/test_observability_wire.py` reads what the OTLP exporter renders (the trace
tree, attribution, usage buckets and masking) off a recording span exporter.

## One unit of work, one trace

A trace is one self-contained unit of work. Its root observation is opened where the work
is executed, not in the HTTP request that admitted it:

| Unit of work | Root | Opened by |
| --- | --- | --- |
| Answer Run | `run-answer` (`agent`) | the claimed Run's executor, inside the worker that owns the lease; a Child Session is driven inside its parent Run's trace and opens no root of its own |
| Document ingestion | `ingest-documents` (`chain`) | the ingestion engine for the accepted document batch |
| Retrieval Run | `run-retrieval` (`chain`) | the claimed Run's retrieval executor, inside the worker that owns the lease |

Everything the unit orchestrates nests inside its root: agent turns, Tool calls, provider
calls, embeddings, reranks and retrieval, so a Run in a background worker produces one
trace. A Corpus Mutation Run that ingests is traced by its `ingest-documents` batch; one
that only deletes or resets opens no observation of its own.

Capability checks are not a unit of work. The probes a process runs at start (whether the
chat model accepts images, whether the embedding endpoint accepts an image query and a
fused document), the same image probe after a published model catalogue changes, a Model
Connection's live check and the sweep that resumes interrupted ingestion open no
observation.

Traces are grouped by **Agent Session** (`session_id`) and **owner** (`user_id`): a
conversation is a session and each of its Runs is its own trace. Attribution is applied
once, at the Run boundary, through `Telemetry.trace(...)`; no call site threads ids.

### Known boundary: model work outside any root

Model work LightRAG performs outside any root can surface as a trace of its own: the
entity and relation rebuild after a delete that other documents share, and whatever the
startup sweep finds to resume. Those calls are exported rather than dropped, because each
is real spend.

The exporter owns an isolated OpenTelemetry TracerProvider, never the process-global one
([ADR 0039](adr/0039-observability-is-always-on-and-the-seam-masks-private-data.md)), so
spans other libraries open (FastAPI, the MCP SDK, HTTP clients, database drivers) are
neither exported nor ancestors of an observation. On authenticated `/web/api/*` requests,
a strictly validated W3C `traceparent` header from the browser RUM SDK is bound as a
remote context (`incoming_traceparent`): request-scoped logs emitted outside an active
observation join on that browser trace id in ClickStack, and any root observation opened
in-request records an OpenTelemetry Span Link back to it while staying a root of its own
(an external header never parents a backend trace, and malformed or unauthenticated
headers are ignored).

## The span vocabulary

Names are an API: verb-first, stable and closed. A new observation needs a new registry
entry.

| Name | Type | One observation covers | Metadata |
| --- | --- | --- | --- |
| `run-answer` | `agent` | One claimed Answer Run, start to settlement | `run_id`, `parent_run_id` (the Run a follow-up or fork continues), `workspaces` |
| `run-retrieval` | `chain` | One claimed Retrieval Run, start to settlement | `run_id`, `workspaces` |
| `generate-answer` | `chain` | The Run's generation: its agent Operations from the first request to the answer read out, and the finishing of that answer (citations, sources, highlights, Artifacts) and the carrying of the Agentspace on to the Session; the setup before it (resources, the claim of the Agentspace) is outside | `history_messages` (the earlier messages the Run's request begins from, in the Session or as the caller supplied them), `query_image_count`, `semantic_highlights` |
| `generate-agent-turn` | `generation` | One model invocation in the agent loop | `model`, `provider`, `endpoint_fingerprint`, `api_family`, `tool_names`, `tool_choice`, and `reasoning_requested` and `reasoning_effective` where the model takes a reasoning level |
| `compact-session` | `generation` | The compaction summary invocation over a rich tool transcript | `model`, `provider`, `endpoint_fingerprint`, `api_family` |
| `execute-agent-tool` | `tool` | One Tool call, including its arguments | `call_id`, `intent_id` |
| `generate-completion` | `generation` | One non-agent provider completion (for example the query planner, highlights, ingest extraction) | `provider`, `endpoint_fingerprint`, `api_family`, request parameters |
| `embed-text` | `embedding` | One embedding request | `context`, `modality`, `provider`, `endpoint_fingerprint`, `request_count`, `inline_image_bytes` |
| `rerank-passages` | `span` | One rerank stage of a retrieval | `chunk_count`, `top_k` |
| `call-rerank-model` | `span` | One rerank provider call inside that stage | `document_count`, `top_n`, `strategy` |
| `retrieve-context` | `retriever` | One knowledge-base retrieval, over one Workspace or federated over several | `workspaces`, `top_k`, `chunk_top_k`, `has_filters`, `federated_rerank` |
| `plan-retrieval` | `chain` | One query plan, made where a retrieval runs: inside the `execute-agent-tool` of the Agent's knowledge-base search, or inside a Retrieval Run | `workspaces`, `history_messages` |
| `highlight-sources` | `chain` | One semantic-highlight enrichment | `source_count`, `text_chunk_count` |
| `ingest-documents` | `chain` | One accepted document batch | `document_count`, `doc_ids` |

**Rules**

- **Verb first, no dynamic values.** The model, workspace, Run, document or strategy
  belongs in `model` or `metadata`, so a completion is `generate-completion` whatever
  model serves it.
- **A model invocation is a `generation`**, one per model call in an agent loop,
  interleaved with the `tool` calls it requested, so reasoning, tokens and cost stay
  visible per step.
- **A Tool call is a `tool`** under the Run's `generate-answer`, a sibling of the
  `generation` that requested it. Its input is the model's arguments, bounded; its output
  is a summary, because the full result reaches the model as transcript text.
- **Kinds come from the registry** (`SPAN_TYPES` in `engine/ai/telemetry.py`): `agent`,
  `chain`, `embedding`, `generation`, `retriever`, `span` and `tool`.
- **A root's input and output answer a reviewer's question**: the user's question, and the
  answer (or the terminal outcome of a deferred or failed Run). Raw payloads go in
  `metadata`.
- **Model, provider and usage ride on the observation.** `model` is rendered as
  `gen_ai.request.model`; the configured `provider` as `gen_ai.provider.name`, mapped to
  the registry's enum (`gemini` is `gcp.gemini`, `azure_cohere` is `azure.ai.inference`;
  `jina`, `openai_compatible` and `voyage` pass through unchanged).

**Usage buckets.** The provider helpers of `engine/ai/providers/base.py` map each
provider's counters onto buckets that nest rather than partition:

| Bucket | Meaning |
|---|---|
| `input` | the whole prompt |
| `cache_read_input_tokens` | the part of `input` a provider cache served; absent when the provider reports no caching at all, which differs from a reported zero |
| `cache_write_input_tokens` | the part of `input` the call wrote to a cache; absent when none was written |
| `output` | the completion with its reasoning |
| `total` | the provider's total, else `input + output` |

A consumer that sums `input` gets the prompt total; the fresh prompt tokens a price table
prices at the uncached rate are `input - cache_read_input_tokens`. Never add a subset to
the whole it sits in. Anthropic reports cache reads and writes beside `input_tokens`, so
the helpers add both back. A dialect the helpers do not recognise contributes no usage
attribute, so it shows as a gap rather than a free call. An embedding observation reports
the billable `total_tokens` as `input` and `total`. Cost is never computed here.

### Rendering on the wire

One exporter renders every observation
([ADR 0039](adr/0039-observability-is-always-on-and-the-seam-masks-private-data.md)) and
states no span name of its own: the composition root hands it `SPAN_TYPES` and the
provider-dialect mapper.

Every `gen_ai.*`, `code.*`, `session.*` and `error.*` key follows the
[OpenTelemetry GenAI registry](https://github.com/open-telemetry/semantic-conventions-genai)
and the main semantic conventions; check names against those files. Only the
`dlightrag.*` keys and `gen_ai.usage.cost` are the product's or HyperDX's own.

- Every span carries `dlightrag.observation.kind`, the aggregation key for dashboards,
  filters and evaluators. A `generation` and an `embedding` are span kind `CLIENT`; a
  `tool`, `agent`, `chain`, `retriever` and `span` are `INTERNAL`. Span names are the
  product's own.
- `gen_ai.operation.name` is `chat` for a `generation`, `execute_tool` for a `tool`,
  `embeddings` for an `embedding`, and absent otherwise.
- Usage becomes `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`,
  `gen_ai.usage.cache_read.input_tokens`, `gen_ai.usage.cache_write.input_tokens` and
  `dlightrag.usage.total`; a charge a provider reported becomes `gen_ai.usage.cost`.
- The call site states `gen_ai.provider.name` and `gen_ai.tool.name`, and leaves out what
  it does not know. `gen_ai.response.model` is emitted when the wire states the model that
  answered. `error.type` is on a failed span: the application's classified kind, else the
  exception's class name.
- `input`, `output` and `metadata` become JSON string attributes `dlightrag.input`,
  `dlightrag.output` and `dlightrag.metadata`, already masked and each bounded at
  64 KiB; request parameters are `dlightrag.model_parameters`. A Tool may add bounded
  facts about its call to its `dlightrag.output`, beside the Runtime's `is_error` and
  `cached`, which it cannot overrule. The Web search tool adds `web_search_provider`
  (empty when no provider answered), `web_search_hits`, `web_search_degraded` and
  `web_search_cost_dollars`; a provider failure is also a log record with `provider`,
  `operation`, `reason` and `status`.
- A failure the application classified also carries `dlightrag.error.kind`
  (`dependency_unavailable`, `run_abandoned`, `workspace_integrity_error`, …).
- `session.id` and `user.id` are on every span the `trace` scope covers. The resource
  carries `service.name`, `service.version` (the release) and
  `deployment.environment.name`.
- An exception that escapes a body sets the span status to `ERROR` with the message as its
  description. A caller that named its own `level` first keeps it, and a cancellation is
  not relabelled a failure.

### Log records

The same seam exports the process's log records to ClickHouse as one more handler on the
root logger; stdout is unchanged.

- A record is masked by the classifier, bounded and stamped with the trace and span id of
  the span that logged it (zeros outside an observation), which the ClickStack trace view
  joins on.
- Severity is the Python level as OpenTelemetry names it (`WARNING` is `WARN`, `CRITICAL`
  is `FATAL`). The body is the formatted message; the attributes are the caller's `extra`
  (where a secret-named field is masked), `code.file.path`, `code.line.number`,
  `code.function.name` (module and function), and `exception.type`, `message` and
  `stacktrace` when present.
- The handler does no I/O: it hands the record to a bounded queue that drops the oldest
  when full, so logging never waits on the network. A record it cannot shape is dropped,
  never exported unmasked.
- The package's own logger records, the breaker's warning above all, stay on stdout.

### Reading the prompt cache

Whether a provider's prompt cache pays, and how long an entry should live, is read from two
places ([ADR 0015](adr/0015-prompt-prefix-stability-and-cache-anchored-accounting.md)).

- **What each request read and wrote**, on its `generate-agent-turn` span:
  `gen_ai.usage.input_tokens`, `gen_ai.usage.cache_read.input_tokens` and
  `gen_ai.usage.cache_write.input_tokens` (on Anthropic a write costs 1.25 times the input
  price for five minutes and 2 times for an hour). Each is absent where zero or not
  stated. The span has the write in total; Anthropic splits it by lifetime
  (`cache_creation.ephemeral_5m_input_tokens`, `cache_creation.ephemeral_1h_input_tokens`)
  and the Run's stored usage keeps the split, so a request whose endpoint ignored the ask
  for an hour shows only five-minute writes there. The GenAI registry calls the write
  `cache_write`; the installed Python semantic-conventions package still calls it
  `cache_creation`.
- **The time since the previous request**, which no span states, in one log record per
  request, `prompt cache of one model request`, with `turn` (`1` is the Run's first request,
  whose interval measures the wait since the previous Run), `interval_seconds` (start to
  start on the lane, because a cache entry's lifetime runs from the start of the request
  that wrote or read it; absent for a Session's first), `prompt_tokens`, `cache_hit_tokens`
  and `cache_write_tokens`.

A Run's totals are `trace.prompt_cache` in its result
([Interfaces](interfaces.md#run-lifecycle-and-answer-endpoints)). In ClickStack, over
`otel_logs` (this query has not been run against a live stack):

```sql
SELECT multiIf(gap < 300, 'under 5 min', gap < 3600, '5 min to 1 h', 'over 1 h') AS pause,
       count() AS requests,
       sum(cache_read) AS cache_read_tokens,
       sum(cache_written) AS cache_written_tokens
FROM (
  SELECT toFloat64OrZero(LogAttributes['interval_seconds']) AS gap,
         toUInt64OrZero(LogAttributes['cache_hit_tokens']) AS cache_read,
         toUInt64OrZero(LogAttributes['cache_write_tokens']) AS cache_written
  FROM otel_logs
  WHERE Body = 'prompt cache of one model request'
    AND LogAttributes['interval_seconds'] != ''
    AND LogAttributes['turn'] != '1'   -- inside a Run; drop it to count the wait before a follow-up
)
GROUP BY pause
ORDER BY pause
```

## Redaction

One classifier decides what leaves the process, and monitoring is never switched off
([ADR 0039](adr/0039-observability-is-always-on-and-the-seam-masks-private-data.md)).
Every exported value (an observation's `input` or `output`, a log message, a browser replay
field) is **private** or **exportable**, and the classifier applies when an observation
opens and when it updates.

- **Private** values are masked to presence, length and digest
  (`[private: 1,234 chars, sha256:ab12…]`): credentials and tokens, inline image bytes, the
  browser's DOM text and input values, request and response bodies, console output, and a
  path that names a home directory. A **credential** becomes `[redacted]` with no length or
  digest, because a digest of a low-entropy secret is a brute-force oracle.
- A **home path** keeps its basename (`[private path: toolchain.py: 88 chars, sha256:ab12…]`);
  the rule reads key and value, so it fires for any path-shaped name (`cwd`,
  `workspace_directory`), while `/v1/chat/completions`, `/app/.venv/…` and a sentence that
  mentions `/Users/` stay exportable.
- **Exportable** values are structural metadata (identifiers, counts, model and provider
  identity, endpoint fingerprint, duration, status, usage, error kind and text, span and
  workspace names, paths that name nobody) and bounded review content: the Run root's
  question (at most 2000 characters) and answer, the messages a completion, planner,
  extraction or highlight call was sent, a Tool call's arguments (at most 2000 characters)
  and its result summary. Every string is bounded at 4000 characters. A call through the
  agent's tool model (its turns and its transcript summary) states only `message_count`; its
  transcript is read in the Session.
- **Tool arguments are the owner's own words**, exported with no redaction beyond the two
  rules above: the memory body an agent writes (`memory_remember`), the text it sends to
  another conversation (`send_to_conversation`), its command line (`bash`), its search
  query. They go to the deployment's own observing stack, readable by its administrators;
  they leave it only where the operator points the OTLP export elsewhere. They are kept for
  the stack's TTL (seven days as shipped, [retention](trust/retention.md)) and deleted with
  the owner: `dlightrag-owner-data erase` removes every span and log record with the
  owner's `user.id` through `observability.telemetry_erasure`, and refuses to write a
  receipt when that is not configured
  ([ADR 0010](adr/0010-separate-run-blob-plane-from-operational-state.md)).
- `mask` replaces secrets and image bytes in every exported payload. A secret is any
  non-empty value under a name matching the settings-dump fragments (`api_key`, `api-key`,
  `authorization`, `token`, …), except a flag or a count such as `max_tokens`.
- The browser replay stays on with `maskAllText` and `maskAllInputs`, and captures no
  request or response bodies, console output or canvas: it keeps clicks, navigation,
  timing, errors and network status. Replay alone may be sampled
  (`observability.browser_replay_sample_rate`, one draw per session; an unsampled session
  still reports errors and RUM).
- A browser stack names hashed, minified assets. The production build writes hidden source
  maps to `frontend/.sourcemaps/<build>/assets/` (gitignored, never served, not in the
  container image): build the same commit with `make frontend-build` and match the hash in
  the asset name (`<build>` is the application entry's hash).
- Masking fails closed and never raises. A failed initialization installs no-op telemetry,
  an unreachable destination drops from a bounded queue, and the browser SDK loads off the
  render path. An outage logs one warning and, on recovery, one line. Shutdown flushes
  under a timeout.
- `disable_model_telemetry()` (`engine/documents/converters.py`) sets
  `ORT_DISABLE_TELEMETRY=1` and calls the ONNX Runtime binding's own switch before the
  runtime initialises, on document conversion and Artifact media identification, so no
  uploader, event or device identifier is created. Sidecars with their own runtime are not
  covered.

## Cost

DlightRAG reports usage and never computes cost. A price table needs the usage buckets
above and `gen_ai.request.model` (the model alias, such as `deepseek-flash`); it lives in
ClickHouse beside the traces and is the operator's: the repository holds no prices and
ships no table, so until one exists a model's cost is not computed. ClickStack's LLM cost
panel reads a built-in catalogue and is not the deployment's money account.

A provider's own charge is passed through as `gen_ai.usage.cost` and outranks any derived
price. OpenRouter returns it when `usage.include` is set on the Model Bindings assignment
that calls it, on a Connection whose `base_url` is `https://openrouter.ai/api/v1`
([Role Configuration](configuration.md#role-configuration)); do not send the option to a
provider that rejects it.

```yaml
bindings:
  chat:
    default:
      connection: OpenRouter
      provider: openai
      model: <the OpenRouter model id>
      model_kwargs:
        usage:
          include: true
```

## Deployment

The `observability` fields are in [Configuration](configuration.md#observability). Startup
makes no reachability check: a process that names no OTLP endpoint starts with no-op
telemetry and one info line, and a failure to initialize degrades to no tracing rather than
a failed boot. Starting the local stack, the ingestion key and the first administrator are
in [Operations](operations.md#local-clickstack-observability).
