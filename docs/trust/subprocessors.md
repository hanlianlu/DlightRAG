# Subprocessors and Egress

Every path by which a deployment's data leaves the process, and every third
party that may process it. This is the annex a DPA attaches: for the B2B line we
are a processor and each row is a subprocessor the customer must be told about;
for the B2C line we are the controller and each row is a recipient in the
privacy policy.

Rows marked **confirm** are not decided in this repository — hosting, billing,
support and email are deployment decisions the business owns. They are listed
because a DPA that omits them is wrong, and the list is only useful once each
has a value.

## Third parties by purpose

| Vendor | Purpose | Data it receives | Region | Default | Config |
|---|---|---|---|---|---|
| DeepSeek | Chat model, every role (`default`, `extract`, `keyword`, `query`, `vlm`) | The Run's prompts and tool results, bounded by the model's context; conversation text for extraction, planning, keyword and image work | **China** (`api.deepseek.com`) | Only when an administrator binds a Connection to it | the chat assignments' Connections |
| OpenRouter | Chat model of a role bound to it instead | What that role's calls carry | US | Only when an administrator binds a Connection to it | that chat assignment's Connection |
| DeepSeek | Web search and fetch | The search query, or the URL to fetch | **China** (`api.deepseek.com`) | Only when an administrator binds a Connection to it | a `deepseek` position in a Web chain |
| Voyage AI | Embeddings and rerank | Document chunks, memory queries, retrieval passages | US | Only when an administrator binds a Connection to it | the embedding and reranker Connections |
| Exa | Web search | The search query | US | Only when an administrator binds a Connection to it | an `exa` position in a Web chain |
| Tavily | Web search | The search query | US | Only when an administrator binds a Connection to it | a `tavily` position in a Web chain |
| MinerU | Document parsing | Uploaded documents | Self-hosted sidecar by default; the vendor's cloud only if configured | Self-hosted | `corpus.sidecars.mineru` |
| Docling | Document parsing (alternative) | Uploaded documents | Self-hosted container | Off | `corpus.sidecars.docling` |
| Browser push services (`fcm.googleapis.com`, Google; `updates.push.services.mozilla.com`, Mozilla; `web.push.apple.com`, Apple; `notify.windows.com`, Microsoft) | Web Push of a Notice to the device where an owner subscribed | One request per message to the endpoint the owner's browser registered. The body is encrypted end to end to the browser (RFC 8291) and is at most 2 KiB: the Notice's id, a localized title and body, its severity, a link inside the application and a tag. The push service relays it and cannot read it; it sees the endpoint, the body's size, the time, a `TTL`, an `Urgency`, a `Topic` that is a hash of the Notice's key, and the deployment's VAPID identity (the origin the subscription was registered from and the push service's own). The title and body can name a Schedule and, for the three types that carry text, a Run's one line, an operator's note or a Schedule's check command; only the owner's browser can read them | The browser vendor's, chosen by the owner's browser | Off until an owner subscribes a device in their browser; nothing is sent while the Runtime Policy `notices` has `push` off or the deployment has no credential key ring | `notices.push.endpoint_hosts`; the Runtime Policy `notices` |
| Object storage (S3-compatible) | Agent Mailbox objects | Mail sent to the Agent's alias addresses, which the deployment's mail routing writes into the bucket; DlightRAG only reads them and never writes or deletes one | Deployment's bucket region | Off unless a bucket is named | `answer.agent.mailbox.bucket` |
| Cloud hosting and managed PostgreSQL | Compute, storage, backups | Everything above, at rest | Deployment region | **confirm** | deployment |
| Billing | Subscription and invoices | Name, contact, payment method — not product content | **confirm** | **confirm** | — |
| Support desk and email delivery | Support tickets, transactional mail | Whatever the customer writes to support | **confirm** | **confirm** | — |
| Error and uptime monitoring | Service health | Must stay free of product content; if added, it becomes a processor | **confirm** | **confirm** | — |

## Ours, not a subprocessor

- **ClickStack (ClickHouse, HyperDX, collector)** — the deployment's own
  telemetry store, operated by the same deployment. It receives data only from
  the deployment's own processes and, where the browser channel is configured,
  from the pages they serve, which report errors and interactions and record a
  session replay with all text and inputs masked
  (`observability.browser_replay_sample_rate`, default 1).
- **The Agent Browser pool and its egress proxy** — our containers, on internal
  networks, with the proxy as the only way out.
- **Pre-baked artefacts**: the tiktoken encoding, the Public Suffix List snapshot
  and the model catalogue ship inside the image and are never fetched at runtime,
  so they are not transfers.

## Egress the owner or customer directs

These paths carry data to third parties **we** do not choose, and the policy must
say so rather than list them as subprocessors:

- **Personal Connections** (`personal-mcp-connections.md`): the owner's own
  MCP/OAuth servers. Their operator is the owner's or customer's counterparty.
- **Agent Browser navigation and Agent Accounts** (ADR 0032): the sites an
  Agent visits or registers on, where it signs up under an alias address on the
  deployment's `answer.agent.mailbox.alias_domain` and the site's verification
  mail comes back through the mailbox above.
- **Public pages an Agent or a caller names**: `read_resource`, `view` and
  `materialize` fetch the address from the application itself, and so does a
  link a caller attaches to an Answer. The request is anonymous HTTP(S) under the
  egress boundary, with no cookies and none of the owner's credentials, and it
  names the product and its version as its User-Agent. The site learns the
  address asked for and the deployment's egress address.
- **The Agent's sandbox**: a command an Agent runs reaches public hosts under
  the egress profile the Runtime Policy `sandbox_egress` pins into each Run:
  `open`, every public address (the default until the policy is written), or
  `allowlist`, only the domains of `answer.agent.sandbox.egress_allow`. Both deny
  every non-public range.
- **A reader's Play on a recognized video link**: the application asks the
  publisher's own oEmbed endpoint, anonymously, for the player of that link (a
  bundled registry of publishers, with YouTube, Vimeo and Bilibili mapped
  explicitly), and the reader's browser then loads the player from the publisher,
  which sees the reader's address and browser. A cover image also contacts its own
  host before Play.

A customer on the B2B line can also point the model, search and parser settings
at providers of its own; those become the customer's subprocessors, and the DPA
should say which side configures what.

## Regions

The three deployments are separate: EU, APAC and China, each with its own
database, telemetry store, keys and provider set. Data does not move between
them.

- **EU**: the DeepSeek rows are transfers to China and need an adequacy decision
  or SCCs plus a transfer impact assessment — or, better, a per-region provider
  set that does not route EU personal data to it. The same question applies to
  any US provider. A DPIA is likely needed for the memory and personalisation
  features.
- **APAC**: per-country rules (Singapore PDPA, Japan APPI, Korea PIPA, Australia
  Privacy Act) differ on consent basis and cross-border transfer; each
  deployment states its own.
- **China**: PIPL wants a separate consent for processing and a lawful
  cross-border mechanism (CAC standard contract or security assessment) before
  any data leaves; a China deployment that must not transfer is a provider-set
  decision, not an afterthought.
- **UK**: none today. If a UK service line opens, the EU SCC set needs the UK
  addendum; nothing else changes.

## Keeping this list true

A new provider becomes a DPA annex change: the B2B line owes customers notice
before it starts processing (30 days is the common commitment), and the B2C line
owes a policy update. The list is written from the configuration the deployment
runs, so the audit is: read this file, read the deployment's configuration, and
compare the two.
