# Observability lands in ClickStack, holds only product work, and counts each token once

## Status

Accepted and implemented. [ADR 0017](0017-observability-span-contract.md) holds what is observed: the
closed span vocabulary, one root per unit of work, the seam. This ADR holds where it goes and what the
export renders: the OTLP exporter, its own tracer provider, the attribute names, how usage is counted and
what a cost is. [ADR 0039](0039-observability-is-always-on-and-the-seam-masks-private-data.md) holds
what may leave the process, and its classifier masks what this exporter sends.

## Context

DlightRAG's traces are read in one self-hosted store, and the review surface ADR 0017 built is the trace
tree and the attributes on it. What that surface needs from a destination is traces, the usage on them,
and a query language; it does not need prompt management, datasets, experiments, LLM-as-judge, scores or
a playground, and cost is the one thing a backend used to infer instead of receive. The destination
speaks OpenTelemetry: the GenAI conventions carry a model, an operation, usage counters, and
`session.id` and `user.id`, which is everything the seam already puts on an observation. The workspace
package `dlightrag-observability` owns the privacy classifier and the ClickStack stack itself (the
compose file, the collector configuration, the alerts and dashboards, the bootstrap CLI), so the export
has a home that states no product vocabulary.

Two defects in an earlier export set the rules below. A trace store that took its parents from the
process-global tracer provider received spans of FastAPI and of the MCP SDK as the recording parents of
every observation opened in a request, and a parent the store never received made a trace with no root and
no name. And usage counted the cache twice, or counted it under a key that exists in no OpenTelemetry
registry, so every consumer had to learn a vocabulary the standard already has. What a trace holds, and
that startup capability probes and sweeps open no observation, is ADR 0017's.

What the destination must not cost is the property ADR 0039 wrote down: monitoring is always on, it never
fails the product, and an outage is reported once rather than per batch.

## Decision

**1. The export is OTLP/HTTP into the self-hosted ClickStack.** `dlightrag_observability.otlp` owns the
TracerProvider, the span rendering, the masking in front of it, the bounded queue and the circuit breaker.
It states no span name and no provider dialect: the composition root hands it the registry (`SPAN_TYPES`)
and the dialect mapper (`provider_usage_buckets`) as constructor data, because the application owns what
it observes. An observation renders as a span carrying `dlightrag.observation.kind`, the GenAI
operation when the kind has one (`chat`, `execute_tool`, `embeddings`), `gen_ai.request.model`,
`gen_ai.provider.name`, the usage, `session.id` and `user.id`; its payloads are one JSON attribute each,
masked where they are shaped and bounded. The span kind follows the convention: a generation and an
embedding are `CLIENT`, a tool and DlightRAG's own orchestration are `INTERNAL`. The same seam carries
the process's log records, so a trace and the lines it logged meet in ClickHouse.

**2. The exporter owns an isolated tracer provider.** `start_telemetry` builds its own `TracerProvider`
and takes its tracer from it; nothing in the product sets the process-global provider, which stays the
no-op default. A request span of FastAPI or the MCP SDK therefore does not record, parents nothing and
appears in no trace: an observation opened in a request is a root, which is what
[ADR 0017](0017-observability-span-contract.md)'s one root per unit of work needs. The provider is built with the
configured `service.name`, environment and release on its resource, and a trace-id ratio sampler only when
`sample_rate` is below 1. One provider exists per process, so tracing is started once and shut down once.

**3. The attribute names are the registries', and they are checked there.** The GenAI conventions have
their own repository, and a self-consistent set of names once survived in the exporter, its tests and the
documents while existing in no revision of either registry (`gen_ai.usage.input_cached_tokens`, and the
deprecated `code.filepath` and `code.lineno`). The key names are therefore checked against the primary
sources, not against each other. The Required attributes the seam cannot infer, `gen_ai.provider.name` and
`gen_ai.tool.name`, are stated by the call site that knows them; `error.type` rides on every failed span;
`gen_ai.response.model` is emitted when the wire states the model that answered. Where the product cannot
know a value, the attribute is absent rather than guessed.

**4. Usage counts each token once, and nests as the registry nests.** `gen_ai.usage.input_tokens` is the
whole prompt, which the registry says SHOULD include all types of input tokens, cached ones too;
`gen_ai.usage.cache_read.input_tokens` is the subset a provider-managed cache served (omitted when the
provider reports no caching at all, which is a different fact from a reported zero);
`gen_ai.usage.output_tokens` is the completion with its reasoning; `dlightrag.usage.total` is the total
the provider states or, when it states none, `input + output`, never the sum of a subset and the whole it
is inside. `provider_usage_buckets` reads every dialect through `provider_input_tokens`,
`provider_cache_hit_tokens`, `provider_output_tokens` and `provider_total_tokens`, the product's one
statement of which counter holds what: OpenAI, DeepSeek, Gemini and the Responses wire count a cache hit
inside the prompt, and Anthropic's `input_tokens` excludes `cache_read_input_tokens` and
`cache_creation_input_tokens`, which the helpers add back. The exporter keeps no key list of a dialect's
own, and a provider payload whose counters no bucket owns contributes none rather than an arbitrary
attribute. An embedding reports its billable tokens, the provider's `total_tokens`; a provider that states
none (Gemini and Cohere embeddings) leaves the usage keys absent. The product's exclusive "fresh" count is
derived (`input - cache_read`) by the dashboard tiles that want it, and never by redefining the standard
key: a consumer that sums `input` across spans must get the prompt total. Cache writes have no key of
their own; nothing reads them yet.

**5. Cost stays the operator's.** DlightRAG computes none and holds no price table. A charge a provider
itself reports (OpenRouter's `usage.include`) is forwarded as `gen_ai.usage.cost`; without one,
`gen_ai.request.model` and the usage are stored and no cost is shown until the operator builds a price
table over `otel_traces`, which outranks nothing a provider reported.

**6. Configuration is operational only.** `otlp_endpoint`, `otlp_headers` (the ingestion key, hidden from a
settings dump and sent as `authorization`, never in the URL), `service_name`, `environment`, `release`,
`sample_rate` and `timeout`, beside the browser channel's keys and the erasure store's
(`ObservabilitySettings`). There is no switch (ADR 0039). A process that names no endpoint starts with
no-op telemetry and one info line, and a construction that raises installs no-op telemetry and boots.
Settings stay `extra="forbid"`, so a key that is not in the section fails validation.

**7. The quality loop is out of scope.** Prompt management, datasets, experiments, LLM-as-judge, scores and
the playground are not reimplemented, and this repository does not gain a product that provides them. If
they are wanted, a product that owns them has to be introduced deliberately.

## Considered options

- **Dual-write to two planes, or keep the earlier client behind a flag as a fallback.** Rejected. Two
  providers keep a second dependency, its containers and its settings alive to answer a question the wire
  test already answers: the export is one seam, and what it renders is asserted directly against a
  recording span exporter. A flag is the switch ADR 0039 deleted under another name, and a fallback
  destination that is never exercised is a fallback that does not work.
- **Keep the exporter in an app-side adapter.** Rejected. The package already owns the classifier and the
  stack, and a thin adapter would restate the vocabulary the composition root can pass as data; the
  import-linter contracts name `dlightrag_observability`.
- **Render each payload field as its own attribute.** Rejected. An OTLP attribute is a flat scalar or
  array, and a message list is a tree; one JSON attribute per payload keeps the classifier's output intact,
  bounded at 64 KiB, and masked where it is shaped.
- **Let the exporter own the span names and their kinds.** Rejected. The application owns what it observes
  (ADR 0017), so the registry stays in `engine/ai/telemetry.py` and reaches the exporter as constructor
  data; the package cannot import the product anyway.
- **Keep the process-global provider and filter its spans.** Rejected. It is the arrangement that produced
  the unnamed traces, and a filter cannot repair a parent it has removed. Under the global provider, a key
  that exported external spans would have put every FastAPI, HTTP-client and database span in the tree.
- **Send the payloads to the collector unmasked and redact there.** Rejected by ADR 0039: a private value
  must not cross the network to be redacted.
- **A usage key of its own for Anthropic's cache writes.** Deferred. Writes are priced differently from
  plain input, but nothing reads them yet, and a price table the operator has not written would not use it.
- **Compute cost from a price table in the repository, or port a backend's model definitions into the
  app.** Rejected. Prices are the operator's and change, and they belong where the traces are, not in
  source.
- **Wait for a managed plane or a Kubernetes deployment.** Rejected. The deployment is a single machine, the
  compose stack is four containers, and the failure mode the decision has to answer, the collector being
  down, is the one the circuit breaker already answers.

## Consequences

- Review, dashboards and evaluators are ClickHouse SQL over `otel_traces`; `dlightrag.observation.kind`
  is what an aggregate groups by when it wants the product's kind.
- Starting the API or the MCP server adds no trace, and no span another library opens in the process can
  parent an observation. `tests/unit/test_observability_wire.py` reads what a real exporter built by
  `start_telemetry` emits: an observation opened under a FastAPI request is a root and the request span is
  never exported, and the usage for each provider dialect holds each token once.
- The exporter's failure modes are the ones ADR 0039 requires and its tests hold them: no endpoint is a
  no-op with one info line, a failed initialization installs no-op telemetry, an unreachable collector is
  one `WARNING` when it starts failing and one `INFO` line when it recovers with nothing in between, and a
  shutdown flushes under a timeout.
- The ClickStack alerts and dashboard tiles are part of the contract, not merely a consumer of it, so a
  query is checked against the same primary sources the exporter is: an alert that reads a key no registry
  defines, or that cannot fire because the signal it names is never emitted, is a defect of this decision's
  surface and is fixed or deleted rather than left reporting `OK`.
- Cost is not shown until the operator's price table exists, except where a provider reported a charge.
- The telemetry store holds a Run's spans by its owner, so an owner's erasure reaches them through the
  deployment's own ClickHouse (`telemetry_erasure`, [ADR 0049](0049-owner-export-and-erasure.md)).
