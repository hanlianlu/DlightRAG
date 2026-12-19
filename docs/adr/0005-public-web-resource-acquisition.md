# Public Web Resource Acquisition and Provider-Neutral Web Sources

The agent admits a known public HTTP(S) URL through `read_resource`, not through a separate browser-opening tool. The Host turns a successful read into a durable Web Resource and Evidence snapshot. Web Search and hosted extraction use provider-neutral seams with separate Exa, Tavily, and DeepSeek adapters; arbitrary Bash network output remains non-citable model context.

## Status

Accepted and implemented. The current-state [Resource Reading](../resource-reading.md), [Retrieval and Answer](../retrieval-answer.md), [Security](../security.md), and [Configuration](../configuration.md) documents describe the landed behavior.

Where the acquisition chain ends in a browser, [ADR 0032](0032-the-agent-browser.md) owns the Agent Browser and the Rendered Read it appends to a Web Resource. [ADR 0100](0100-read-reads-the-workspace-and-read-resource-reads-a-resource.md) owns the split between `read` (a workspace path) and `read_resource` (a Resource). [ADR 0127](0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md) owns where the chains and the keys are stored and how a provider's keys rotate inside its chain position.

## Context

Public Web content reaches a Run three ways: a link the caller attached, a hit Web Search discovered, and a URL the Agent chose. They are acquisition origins of one kind of resource, not three unrelated source kinds. The Agent can also run `curl` through Bash, but Bash records process output and workspace effects rather than a Host-attested binding between a public locator, admitted content, and Evidence identity.

Four boundaries follow:

1. caller links, search hits, and Agent-selected URLs converge on one Resource Registry acquisition path;
2. public-URL transport safety is shared mechanics, so it belongs to no capability owner: Answer and corpus ingestion both depend on it;
3. each provider's unstable external schema stays in its own adapter, behind a provider-neutral service;
4. Search and hosted Extract are different capabilities, so they have independent ordered provider chains.

Browser automation is a different capability. It owns rendered state and interaction, whereas this decision concerns read-only source acquisition and evidence admission.

## Decision

### Web Resource and `read_resource(url)`

A **Web Resource** is a run-scoped public HTTP(S) source represented by a Resource Handle. Its resource kind is Web; its admission origin (`caller`, `search`, or `agent`) and acquisition method (`direct_http`, `exa_extract`, `tavily_extract`, `deepseek_extract`, or `browser_render`) are independent provenance facts. Web Search discovers Web Resources but is not the direct reading of one.

`read_resource` takes exactly one of `resource_id` or a public `url`. One call validates, acquires, admits, and returns the first bounded view plus its Resource Handle; no separate `open_url` or `register_url` step exists. The harness owns only the `read_resource` contract and a `ResourceReader` callback (`dlightrag.engine.agent.tools.files`); it never fetches a URL or imports Answer. The Run layer's `ResourceRegistry` owns URL admission (`register_agent_url`); the Resources Module builds the reader over it (`make_resource_reader`, `agent_modules/resources`), Answer hands that reader to the Run, and the tool is declared wherever the Run has a resource reader. `read` takes a workspace path and nothing else.

The model contract is terse and layered. The tool description says only that it opens a `resource_id` or a public URL, which registers the page as a Resource, reads its text one bounded window at a time, and continues with the `resource_id` and cursor alone. Field descriptions explain individual inputs; validation enforces target-specific combinations; results print the exact target and cursor required to continue. A URL input accepts a start (`offset`/`limit`, or a literal `find`) and optional bounded `http` presentation fields, but not a cursor. The `http` fields are invalid for a `resource_id`, and are refused once the Web Resource already holds a snapshot or a text view; they are never silently ignored.

The Host, not the model, owns the admission transaction:

```text
normalize URL
  -> validate public HTTP(S) target
  -> acquire a bounded representation
  -> persist the admitted bytes or extracted text
  -> bind locator, digest, origin, and acquisition metadata
  -> issue/reuse a Resource Handle
  -> admit Evidence
  -> settle the tool effect
```

The same normalized URL reuses the first successfully admitted snapshot within one Answer Run, including its Child Sessions, which read through the Run's one registry. A failed attempt creates no Evidence and does not pin a failure; a later call may retry. Agent-supplied URLs, caller link handles, and Search-discovered handles converge on one Resource Registry acquisition path; the model tool does not own a second fetch implementation. Direct HTTP uses the Resource Registry's format dispatch for text, HTML, PDF, Office, and visual resources. Hosted extraction is a fallback for suitable textual Web content (`_is_textual_web_resource`) and never substitutes extracted text for original binary bytes.

Web Resources have a durable catalog and admitted-representation record rather than process-local identity. Direct bytes and the exact hosted-extraction text are content-addressed and bound to a replay slot (`FetchedResourceBytes`, through the registry's `fetched_bytes_sink`) before the owning Tool result can settle; recovery hydrates the same Resource Handle and representation (`restore_fetched_resource`) without another network call, so a resumed Run never re-fetches a page that changed underneath it. Continuations are durable or self-contained and remain valid after process recovery. Workspace spills keep their separate Agentspace recovery path.

`view` takes a `url` through this same admission and byte-snapshot path, without requiring text conversion to succeed. Image pixels go directly to the answering model; there is no separate inspect/VLM tool. Textual hosted extraction remains a read fallback, never an original-image or PDF representation. See [Resource Reading](../resource-reading.md).

URL-shaped reads are a capability of the agent independent of the Agent execution environment (`disabled` or `sandbox`). They remain available when local execution is `disabled`, and they sit outside the sandbox's process-egress policy. A caller-provided current-image link is pinned before execution through its existing input-normalization path (`AnswerResourceResolver`). That image path and corpus URL ingestion reuse the shared public-HTTP mechanics but do not acquire Evidence or invoke hosted extraction.

Public HTTP and HTTPS are accepted. Direct acquisition is an anonymous GET and sends no model-supplied body, authorization, cookies, or arbitrary header map. For a Web Resource that has not yet acquired a successful snapshot, the Agent may override only `User-Agent`, `Accept`, and `Accept-Language` through explicit bounded fields (`PublicHttpPresentation`); values reject line breaks, affect Direct HTTP only, and may not replace an already admitted snapshot. A read whose Agent names no `User-Agent` says what it is, this product and its version, never the HTTP library's, which some sites refuse outright. The composition root may also give the Resource Registry, per domain, the headers a read of that domain carries by default (`PublicHttpDefaults.by_domain`; an operator's declared `User-Agent` for a site that refuses a client that names no contact is the case it exists for). Each hop is judged by the host it lands on, so such a header reaches that domain and its subdomains and no other site, whatever the Agent reads or a redirect leads to, and the Agent's own field still wins over both. This lets the Agent retry a rejected representation without turning `read_resource` into a general HTTP client. The reader does not fetch, interpret, or enforce `robots.txt`, add domain policy, or sleep on `Retry-After`; ordinary HTTP failure feeds the declared Extract fallback or returns an error. URLs with embedded credentials and non-public targets are rejected, every redirect is revalidated, and HTTPS cannot downgrade to HTTP. The final normalized URL is the citable source identity; the requested URL and redirect chain remain acquisition trace, and requested and final identities alias the same Resource Handle. Each connection is pinned to the address the validated DNS lookup returned, with the original Host and TLS server name, so the validated address is the one connected to (pre-resolving a hostname and then letting the HTTP client resolve it again would not be a sufficient DNS-rebinding boundary).

Ordinary query parameters remain part of URL identity because they may select the content. Agent-selected URLs reject known credential and signature parameters (`validate_credential_free_query`). Caller-provided signed URL attachments may transport private bytes, but their complete acquisition URL remains private and their citation locator is the Resource Handle rather than the signed URL. Fragments do not participate in HTTP identity.

### Bash and the sandbox

Raw Bash output is model context, not Web Evidence. It receives neither a Web Resource identity nor a Host-attested content-to-URL binding. `curl` therefore remains useful for exploratory work but cannot establish a citable public source by itself, and what a sandbox command fetches carries none of the operator's per-domain request headers. A process that needs a Resource's bytes gets them through `materialize` ([ADR 0033](0033-resource-materialization.md)), which copies what the Run admitted and admits nothing itself.

Egress is not enforced by tool guidance. A sandbox's network is enforced outside its processes by the egress profile the Run was accepted with (the `sandbox_egress` Runtime Policy, [Security](../security.md)). Shell-command string filtering is rejected as a security boundary, because the same network access is available through other executables and language runtimes. There is no general `http_request` tool.

### Shared public-HTTP mechanics

Public-URL validation and bounded byte acquisition live in two private Engine modules, not in RAG corpus or Answer. `dlightrag.engine.network_admission` owns URL normalization and identity, the public-address and credential-free-query policy, DNS and peer validation, and the process-wide concurrency admission. `dlightrag.engine.public_http` owns the bounded anonymous GET on top of it: redirect handling and downgrade refusal, address pinning, timeouts, response-size enforcement, and the per-domain default headers. Answer, RAG, and the Agent Browser's URL checks may depend on them; they import neither owner.

They do not own document conversion, Resource Handles, Evidence, persistence, Web Search, hosted extraction, or provider fallback. They are also not a generic authenticated API client: each provider adapter owns its fixed endpoint, credentials, request schema, and response parsing.

Shared mechanics stay in the Engine rather than in a new top-level `engine.web` or foundation package: public HTTP acquisition is shared mechanics, not another peer product owner.

### Provider-neutral Web sources

Provider adapters and their service live in `dlightrag/engine/web_sources/`:

```text
contracts.py   provider-neutral requests, hits, results, and the closed error taxonomy
service.py     ordered chains, fallback, and per-position cooling
rotation.py    the key pool a position rotates over
providers.py   which adapter builds each provider, and the one host it calls
exa.py  tavily.py  deepseek.py
```

and the model-facing `search_web` tool is a thin adapter over the service in `dlightrag/agent_modules/web_search/tools.py`; it never selects providers. `web_sources` is named for both discovery and hosted extraction; extraction is not search. Adapters normalize provider responses, while Answer records the cost diagnostics a provider reports (Exa reports one; Tavily and DeepSeek report none). The adapters are separate: `exa.py`, `tavily.py`, and `deepseek.py` each own their provider's API, and no provider's fields, costs, or failure conventions appear outside them.

Tavily is integrated through its REST API as a first-class provider, not as an outbound MCP tool, and DeepSeek the same way: its Search endpoint is a Search provider and its Fetch endpoint an Extract provider. Search snippets are admitted immediately as provider-extracted Evidence, with acquisition metadata (`exa_search`, `tavily_search`, `deepseek_search`) that does not claim they are full-page snapshots; the Agent reads a returned Resource Handle only when it needs more content. Provider-generated answer prose is not authoritative Evidence; DlightRAG admits normalized source hits or exact extracted representations and retains the actual source URL as the citation locator. Provider identity remains acquisition metadata and trace data.

Search and Extract have independent ordered chains: the `web` block of the Model Bindings, whose positions each name an adapter and the Model Connection that holds its keys ([ADR 0127](0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md); [Configuration](../configuration.md#public-web-sources)). A Run walks the chains of the revision it pinned. Direct HTTP always precedes the hosted Extract chain and is not itself a provider entry; the Extract chain may also name the Agent Browser as a step that holds no key ([ADR 0032](0032-the-agent-browser.md)). Search stops at the first successful provider response, including a valid empty result; Extract requires a non-empty usable representation. The service does not fan out, merge, or calibrate rankings across providers, and the model does not select a provider.

The model-facing Search contract exposes only provider-neutral research intent: one query, `max_results` (default 10, range 1 to 20), included and excluded domains, optional start and end publication dates, and relative `effort` (`fast` or `balanced`; default `balanced`). Adapters map effort to the nearest provider-native latency and relevance tier without enabling provider-generated answers, and never enable a provider's agentic or research tier: the Agent does its own multi-step search. Provider-specific type, depth, topic, and provider choice remain behind the seam. Repeating an identical Search request performs a new provider call; discovery results are not Run snapshots, while Evidence still deduplicates identical passages and URLs. A partially malformed response admits its complete valid hits and reports the dropped count; a structurally valid response with zero valid hits is a successful empty result and does not trigger quality-based fallback.

DeepSeek has these provider-specific rules:

- **A 128-code-point query budget.** Search accepts at most 128 characters of query, operators included, and takes `site:`, `-site:`, `after:` and `before:` inside the query. The adapter composes `<text> <operators>`: the date operators always, a domain operator group (`site:a OR site:b`, `-site:x -site:y`) only when it leaves the text at least 32 characters (or all of it, when shorter), and the text takes what is left, cut at a word when that keeps half the budget and where the budget ends otherwise (CJK has no spaces to cut at). The model-facing `query` asks for a short run of key terms, under about 100 characters, so the cut is the exception.
- **Domain filters are enforced client-side.** Whether or not the operators made it into the query, the adapter keeps only results whose host is an included domain or a subdomain of one, and none from an excluded one. A filtered-out result is filtered, not malformed, and is not counted as dropped. Every provider therefore has the same filter semantics. Effort has no DeepSeek knob: `fast` and `balanced` send the same request, which asks for the query-relevant `summary` (falling back to `snippet`) and not the page content.
- **Fetch is Extract without a final URL.** Fetch returns a title and Markdown content only, so the result keeps the requested URL. A URL over Fetch's 8192-character limit is `unsupported_url` and goes to the next step; `403` and `404` answer about the page rather than about the call, and read as `refused` and `empty`.
- **One retry for a `429`, and `throttled` does not cool.** DeepSeek's limit is per second, so the adapter waits about a second with a little jitter and asks once more, inside the operation's one timeout. If that is also refused the call fails as `throttled`, which is not a cooling reason: leaving DeepSeek alone for a minute would answer a one-second limit with a sixty-second outage. This is the one retry a provider adapter makes. `401` and `402` cool as for every provider.

Fallback proceeds on timeout, network unavailability, rate limiting, exhausted quota, authentication failure, provider server failure, malformed provider response, or empty or failed extraction. It does not trigger from a provider-specific guess that otherwise valid Search results are semantically weak. Provider adapters neither retry nor back off, apart from the one DeepSeek `429` retry above. What the service remembers is the cooling of a credential that was refused on credentials, credit, or rate (`401`, `402`, `429`), kept for a minute for the Connection and its keys, and the cooling of a position whose keys are all cooling. A cooling position is skipped, and when every position that could be opened is cooling, one probe goes to the one that recovers first, so a top-up is noticed without a restart ([ADR 0127](0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)). Exhaustion returns one bounded attempt summary without exposing secrets or raw provider payloads. A successful fallback tells the Agent which provider succeeded and gives a short normalized reason for each preceding degradation; available cost and degradation diagnostics remain observable without exposing raw payloads.

### Setup journey

The setup wizard (`prerequisite_setup.py`) gives optional Web providers their own step after the required models, and a separate Web research entry under Change settings. Skipping is the default and never makes setup incomplete: public `read_resource(url)` remains available, while Search and hosted extraction are reported as unconfigured. The novice path chooses none, Exa, Tavily, or both, and then whether to add DeepSeek as the last fallback of both chains; a single provider becomes both chains, and when both are selected the user chooses one common order or independent Search and Extract priority. The wizard writes the answers into the first-start seed that becomes the Model Connections and Model Bindings ([Configuration](../configuration.md#the-first-start-seed)). It validates the document and reports keys as set, not verified: a provider's keys are checked by the live check the seed passes when the service starts, so transient network or quota failures do not block onboarding.

### Bounds and usage

There is no cumulative Web-only research quota such as maximum URLs, total Run bytes, or provider calls. Parent and Child Sessions share Resource identity, snapshot deduplication, Evidence, and aggregated usage, not an exhaustible Web allowance.

Mandatory local safety bounds remain: per-response bytes after decoding, redirects, timeouts, model-visible windows, and process-wide concurrency admission (`public_network_admission`). Provider cost and fallback diagnostics stay provider-neutral; incomplete cross-provider accounting is not invented. If deployment cost governance later requires hard Run limits, one cross-capability Run Resource Policy should cover models, Child Sessions, Web providers, media, and storage rather than a Web-only counter.

## Why this shape

`read_resource(url)` is not valuable because its HTTP client is more capable than `curl`; it is valuable because the Host can attest and durably settle the relationship between locator, representation, Resource Handle, and Evidence. Keeping direct transport, provider APIs, resource admission, and the model tool as separate owners preserves that guarantee without making one Web utility a god module.

Provider-specific files contain unstable external schemas. The narrow service facade prevents Exa, Tavily, or DeepSeek fields, costs, and failure conventions from leaking into tools, resources, citations, or configuration consumers. Independent Search and Extract chains preserve capability semantics while allowing either provider to be primary or fallback.

Avoiding an arbitrary URL-count quota preserves open-ended research. Retaining per-operation bounds and shared concurrency protects worker availability without confusing system safety with research quality.

## Rejected alternatives

- **Use Bash `curl` as the Web reader.** It provides bytes but no Host-attested source identity, Evidence admission, deterministic snapshot, or enforceable request policy.
- **Add `open_url`.** It suggests navigation or browser state and duplicates the existing Resource reader.
- **Restrict Agent reads to caller or Search URLs.** Prevents following citations and reading known official sources without improving the public-target security boundary.
- **HTTPS only.** Excludes legitimate legacy public sources; HTTP remains explicit provenance with no HTTPS downgrade.
- **Keep shared HTTP under Corpus.** Makes Answer depend on another capability owner's ingestion implementation.
- **Create an `engine.web` owner.** Adds a peer architecture category for shared mechanics and overloads Web with browser, search, and transport meanings.
- **Put the providers in the model tool's file.** Couples model-tool presentation to external APIs and widens every future provider change.
- **Expose Tavily only through outbound MCP.** Generic MCP results do not carry DlightRAG's Resource, Evidence, settlement, and provider-usage semantics.
- **Use one provider order for Search and Extract.** Treats distinct capabilities as interchangeable.
- **Fallback on subjective result quality.** Produces unstable cost and provider-specific routing behavior.
- **Add a Web-only cumulative Run budget.** Arbitrarily truncates research and leaves more expensive model work governed differently.
- **Turn `read_resource` into a general HTTP client.** Custom methods, request bodies, credentials, and sessions have different side-effect, replay, and secrecy semantics from citable read-only acquisition. A sandbox command already has network access under the egress profile, and what it fetches is non-citable.
- **Block network commands by shell-string inspection.** Easily bypassed and creates a false security claim.

## Consequences

Web Search is unavailable when the Search chain is empty, while direct public URL reads still work and merely lack hosted extraction fallback. Health and traces use provider-neutral capability and usage terms.

Browser automation, rendered-page interaction, authenticated browsing, and general crawling are outside this decision; the Agent Browser is [ADR 0032](0032-the-agent-browser.md).
