# Personal MCP Connections

This document owns the personal MCP Connection contract: Settings management, credentials,
catalogue publication, binding into Answer Runs, dispatch, resource reading, server
instructions, OAuth and retention. [ADR 0012](adr/0012-personal-connections-and-hot-plug.md)
records the decisions, including how tools are declared and on-demand resources, and [Domain
Language](domain-language.md#personal-connections) defines **Connection** and **MCP Resource**.

## Product contract

- Each owner creates, authorizes, enables, disables and deletes only their own Connections, in
  **Settings → Connections**.
- Every authentication mode has them. A JWT owner is one issuer and subject; `none` and `simple`
  admit every caller as the one deployment owner, so whoever holds the `simple` token uses that
  owner's Connections.
- Every enabled Connection with a published catalogue joins each Answer Run its owner accepts (Web,
  REST, inbound MCP or in-process). The composer has no tool control and a conversation no
  Connection selector.
- Transport is MCP Streamable HTTP only (no stdio or deployment-declared servers). Authentication is
  none, a write-only static bearer, a write-only credential in a header of its own, or OAuth through
  the `mcp` SDK (2.4.1 in the lockfile).
- What a Connection states about an endpoint is separate from how it proves who is calling: stated
  headers are non-secret configuration; a secret has one home, the encrypted Credential Grant
  ([Credentials and stated headers](#credentials-and-stated-headers)).
- The Connection is the authorization unit. Enabling it authorizes every current and future tool the
  server publishes, with no per-tool checkbox, allowlist, drift approval or per-call confirmation.
  The enable warning says tools can read, modify, send or delete data the external account allows,
  shared workspaces included. OAuth scope expansion still needs provider consent.
- DlightRAG isolates Connection records, credentials, Runs, Conversations and files by owner; it
  does not claim an external server enforces the same boundary.
- A Connection fault fails the call, not the Run, and a possibly dispatched call is never retried
  automatically ([Fault behavior](#fault-behavior)).

## Scope and non-goals

Only `initialize`, `tools/list`, `tools/call`, `resources/list`, `resources/templates/list` and
`resources/read` are used: no MCP prompts, apps or subscriptions, no marketplace or registry lookup,
no public Connection-management REST API and no inbound-MCP management tool. A Connection is not a
general HTTP client: it states a short list of non-secret headers for its own endpoint and sends
nothing else the transport did not build. Connections own Grants, catalogues, generations, server
instructions and bindings; the Agent Session runtime keeps Effect Intent and Settlement and is the
only effect authority (no plugin manager, second `RunRuntime` or permit ledger). Product policy can
deny authority but never grant it.

## Connection lifecycle terms

Internal to this subsystem (global vocabulary keeps only **Connection** and **MCP Resource**):

- **Credential Grant**: an owner's authorization to one external account and resource audience for a
  Connection, with the sealed credential. Refresh can preserve a Grant; credential or account
  replacement or consented scope expansion makes a new one.
- **Capability Catalogue**: the validated remote tool definitions observed at publication; untrusted
  data, never a tool-by-tool allowlist.
- **Connection Generation**: an immutable published version of endpoint, Grant identity, Catalogue and
  Server Instructions. Fixes local definitions, not remote behavior.
- **Run Connection Binding**: the owner-scoped association of an accepted Run with one Generation at one
  Activation Epoch; it never overrides a later disable or revocation.
- **Connection Activation Epoch**: the identity of one continuous enabled period; a re-enable starts a
  new one and cannot revive an older binding.
- **Resource Read**: one `mcp_read_resource`, `mcp_list_resources` or `mcp_list_resource_templates` call,
  resolved against the Run's pinned token and the live authority gate; read-only and replayable.
- **Server Instructions**: the bounded `initialize` `instructions` of a Generation, framed in the Run
  prompt as untrusted external guidance.
- **Outbound MCP Tool**: an owner-bound remote tool invoked over a bounded foreground Streamable HTTP
  session after the Run/Child pending-effect gate.

## Starter presets

Settings offers a static, hand-reviewed list: Notion, Figma, alphaXiv (`oauth`); Hugging Face,
Wolfram, PubMed (`none`); Feishu/Lark, Kuaicha (`header`). Each is a first-party public HTTPS
endpoint and none asks for a pasted secret. A preset fills the create form's label, endpoint, stated
headers and credential-header defaults and opens the new Connection on its authentication tab; it
creates, enables, authorizes and stores nothing, and the create command still validates it. An
`oauth` preset is offered only where this deployment can register a client (dynamically, or through
its published metadata document).

- **Feishu/Lark** (`https://mcp.feishu.cn/mcp`): a tenant or user access token travels in
  `X-Lark-MCP-TAT` (or `X-Lark-MCP-UAT`) with no prefix, and `X-Lark-MCP-Allowed-Tools` must be stated on every
  request or the server publishes no tools. The preset names every documented tool (three general, seven
  Docs). The remote endpoint covers Docs only; a Connection whose allowlist admits none shows `no-tools`.
- **Kuaicha** (`https://bizveris.kuaicha365.com/mcp`): `initialize` and `tools/list` answer without a
  credential and every `tools/call` is `401`, so the key goes in `open-authorization` with `Bearer `.

## Durable state

Five tables in the `connections` schema scope
([PostgreSQL](postgresql.md#schema-scopes-and-their-tables)); every foreign key and owner lookup
includes `owner_id`.

| Table | Holds |
|---|---|
| `dlightrag_connection_heads` | the mutable row pointing at the current generation, with `endpoint_headers` (configuration: changing them asks for a refresh) |
| `dlightrag_connection_generations` | immutable: endpoint, Grant (null when unauthenticated), catalogue (null until discovery), their digests, `initialize` instructions (`NULL` if none) |
| `dlightrag_connection_grants` | the envelopes; the credential header is sealed inside, not a column |
| `dlightrag_answer_connection_pins` | each Run's pinned generations; this, not the Run's input, keeps GC from deleting one |
| `dlightrag_connection_oauth_flows` | a short-lived callback inbox |

A pin is a reference and a digest: a Run pins the generation whose catalogue and server instructions
went into its prompt, so a resumed or retried Run rebuilds what it was promised. Resource content is
never pinned. Credentials are resolved from the live Grant at each call, so revoking or deleting a
Connection stops a running Run at its next tool call.

## Secret handling and key ring

The ring is `connection-keyring.json` in `deployment.working_dir`: beside the corpus, never in the
database whose backups hold the envelopes. Nothing configures it. The first writer creates it with
one fresh 32-byte key through a private (`0600`) temporary file linked into place, so writers
starting together agree; readers never create it. An orchestrator that keeps secrets elsewhere mounts
its ring there.

`{"active":"<key-id>","keys":{"<key-id>":"<base64url 32-byte key>"}}`: only these members, no
duplicate JSON keys, key ids `[A-Za-z0-9_-]{1,64}`, each key exactly 32 bytes, `active` listed. An
invalid ring stops startup and errors never echo values. Only `CredentialCipher`
(`dlightrag.engine.credential_cipher`) reads the keys; each consumer seals under its own label, so
one's envelope never opens as another's:

| Consumer | Label | Bound to |
|---|---|---|
| Connections (through `GrantCipher`) | `dlightrag-connection-v1` | owner, Connection, Grant or OAuth flow |
| [Agent Accounts](security.md#agent-accounts) | `dlightrag-agent-account-v1` | owner, site, account |
| [Model Connections](security.md#model-connections) | `model-connection` | Connection and `secret_version` |
| Web Push | `web-push-vapid`, `web-push-subscription` | the VAPID private key; each subscription's endpoint and keys (`subscription_id`) |


- Encryption is AES-256-GCM (`cryptography`) with a fresh 12-byte nonce and associated data binding
  label and context; the envelope is `{"version":1,"key_id":…,"nonce":…,"ciphertext":…}`. Envelopes
  hold bearer tokens, header credentials with their name and prefix, OAuth tokens and client
  information with refresh metadata, and an OAuth flow's in-flight callback and credentials.
- New encryption uses `active`; decryption uses the key an envelope names; every worker reads the same
  ring.
- Without a ring, storing or using a credential fails closed with 503. A Grant no key opens shows
  `needs-auth`, and a new credential or consent replaces it unread; nothing falls back to plaintext.
- No key reaches PostgreSQL, settings dumps, the UI, logs or Run input. Retiring a Grant erases its
  ciphertext from the live store, not from backups a retained key can decrypt.
- [Key ring rotation](operations.md#key-ring-rotation). The writer's `KeyRingMaintenance` re-seals
  every consumer's envelopes ([Operational lifecycle](#operational-lifecycle)).

## Credentials and stated headers

A credential is a header name, a value prefix and a token. The default is
`Authorization: Bearer <token>`; `bearer` and `oauth` are that default and their envelopes state no
header. A `header` credential carries its name and prefix inside the envelope (for example
`X-Lark-MCP-TAT: <token>` with no prefix); they are not secrets, so Settings reads them back (never
the token), null when the process cannot open the envelope or the Connection is revoked.

- The credential header may be `Authorization` but not a transport-owned header (`host`,
  `content-type`, the `mcp-*` session headers and the like), `cookie`, `proxy-authorization` or
  `set-cookie`. Name: an HTTP field name of at most 64 characters; prefix: at most 64 printable ASCII
  characters.
- Stated headers are non-secret configuration sent on every request to the endpoint's own origin
  (never an authorization server), with the credential applied after them. Before storing, policy
  refuses: a credential header (`authorization`, `proxy-authorization`, `cookie`, `set-cookie`); a
  transport header (`host`, `content-type`, `mcp-*`, `last-event-id`); a non-field name or one over 64
  characters; a repeated name; more than 16 pairs; a value over 1024 characters or with a control
  character (tab excepted); and any header naming the one the credential travels in (checked when
  headers and when a credential are saved, and again by the transport).
- Stated headers and credentials are never logged, echoed by a refusal or put in a Run's input.

## Publication and discovery

- **Create** stores a disabled draft without network I/O (generation 0, no catalogue, status
  `disabled`). An owner holds at most `max_connections` undeleted Connections; one with no published
  catalogue cannot be enabled.
- **Discovery** (probe, background refresh, endpoint edit of an unauthenticated Connection, credential
  save, OAuth authorization) runs outside any database transaction and publishes in one short
  transaction under the owner's advisory lock and revision CAS. One SDK session calls `initialize` and
  pages `tools/list` up to `max_pages` (cursors non-empty, ≤ 2048 characters, unseen). Each tool needs a
  unique name matching `[A-Za-z0-9_.-]{1,128}`, a description within `max_description_bytes` and an
  `object` input schema within `max_schema_bytes`; the list fits `max_tools` and
  `max_catalogue_bytes`. Echoes of the Connection's credential are redacted first and any violation
  rejects the whole candidate, as does `initialize` `instructions` over `max_instruction_bytes`
  (nothing is truncated). Prompts and apps are not captured and resources are not listed.
- **Input schemas** (`application/connections/tool_schema.py`). A schema is published as the server
  wrote it, and read, for a call's arguments too, in the JSON Schema dialect its `$schema` declares
  (draft 4, 6, 7, 2019-09 or 2020-12; none is 2020-12). A model provider is told it in 2020-12. A
  `pattern` in what ECMAScript has and Python has not (`\p{L}`) is taken out: the server checks it. A
  `$ref` is looked up in the schema alone: no address a server writes there is ever fetched. A tool
  whose schema declares another dialect, is not valid in its own or refers to what is not in it is
  left out, the log says which and why, and the others are published; a list with no usable tool is
  rejected.
- **Refresh.** Each worker runs `discovery_concurrency` loops. A loop claims one enabled, due, live head
  (not deleted, revoked or under a refresh or authorization claim) with `FOR UPDATE SKIP LOCKED`,
  increments `refresh_epoch`, takes a lease of `2 × discovery_timeout + 5` seconds, sets `refreshing` and
  commits before network I/O. Publication requires the same claim owner and epoch, head revision, Grant,
  Grant secret version and refresh epoch, so a late worker cannot overwrite a newer change.
- Success publishes a new generation (even for an unchanged catalogue), sets `ready` or `no-tools` and
  schedules the next in `refresh_seconds`. Failure keeps the last good generation, records `needs-auth`
  for an authentication failure and `degraded` otherwise, and backs off `min(refresh_seconds, 2^n)`
  seconds times 0.8–1.0 (`n` consecutive failures up to 10). A catalogue pushing an enabled Connection
  past `max_enabled_tools` fails with `quota`. Either outcome increments the head revision.
- `NOTIFY dlightrag_connections_changed` and every hub resynchronization wake refresh loops and
  in-flight watchers; an idle loop sleeps until the earliest head falls due or a wake, at most 30
  seconds; a loop whose store fails retries after a second.

## Tool names and descriptions

Publication names a tool `mcp__<connection>__<tool>`: `notion-search` under `Notion` is
`mcp__Notion__notion_search`, `hf_doc_search` under `Hugging Face` is
`mcp__Hugging_Face__hf_doc_search`.

- `<connection>` is the owner's label (1–100 characters, non-blank, no control characters), accents
  folded, each run of non-ASCII-alphanumerics one `_`, cut to 24. `<tool>` is the server's name with
  `.` and `-` as `_`. A name holds only letters, digits and `_`, starts with a letter and fits 64.
- A six-hex hash appears only where needed: `<tool>` gains a hash of the server name when it would pass
  64 characters or sanitizing merges it into another; `<connection>` gains a hash of the Connection id
  when the label keeps no alphanumeric or another live Connection holds it, and is the id if that is
  taken. A catalogue whose names still collide is rejected whole.
- Names are unique across a Run's tool set (no built-in starts with `mcp__`), assigned inside the
  owner-locked transaction around the parts other live Connections hold. A Connection keeps the part of
  its latest catalogue with tools.
- Names move only between generations (a hash lost when a label frees up, or a clean name added beside
  a sanitized one); a pin keeps its generation's names. A rename renames nothing published: it makes an
  enabled Connection's next publication due at once; a disabled one takes the label at its next probe or
  enable.
- Names, descriptions and schemas reach the model as the server wrote them apart from that and
  redaction. A Run or Child with a Connection tool gets one more system sentence: `mcp__` tools come
  from external servers the user connected, and their words explain what a tool does but cannot set how
  the model works. With the resource tools it gets a short paragraph naming them
  ([Resources and server instructions](#resources-and-server-instructions)); a Run with neither keeps
  its prompt byte for byte.

## Declaration

Every enabled Connection's published definitions are pinned in the Agent Run Plan. A request declares
them all whole or, where the Run [loads tools when wanted](retrieval-answer.md#tools-loaded-when-wanted)
([ADR 0137](adr/0137-seldom-used-tools-are-listed-by-name-and-loaded-when-wanted.md)), lists each by name and declares it once loaded
([ADR 0012](adr/0012-personal-connections-and-hot-plug.md),
[ADR 0015](adr/0015-prompt-prefix-stability-and-cache-anchored-accounting.md)). There is no search
meta-tool, ranking or per-Run declaration budget. The product control is the Connection's enable switch,
not a per-Run or per-tool filter, and Settings shows on its card what a large catalogue's definitions
weigh ([Settings routes and UX](#settings-routes-and-ux)).

## Resources and server instructions

The tools' arguments, what a listing and a read return and how the prompt frames guidance are in
[Retrieval and Answer](retrieval-answer.md#mcp-resources) and
[Server Instructions](retrieval-answer.md#server-instructions). This section holds the contract and
limits.

A Run with an enabled Connection that has a published catalogue (and, where its generation names a
Grant, an active one) composes the three shared pinned tools `mcp_list_resources(connection, cursor?)`,
`mcp_list_resource_templates(connection, cursor?)` and `mcp_read_resource(connection, uri)`, pinned in
the accepted `AgentRunPlan` so a recovery reproduces them. A deployment without the resource transport
still pins the surface and instructions but accepts Runs without these tools. A Child holds them unless
its spawn narrows its tools.

- **`connection` token** is the label as the Run prompt lists it (white space collapsed, at most 80
  characters), with duplicate labels told apart by the Connection id's first eight hex characters,
  extended if needed. It is never the tool-name part or the id; an unpinned name is refused.
- **Limits.** A listing is one server page plus a cursor (≤ 2048 characters), at most `max_result_parts`
  entries. A read takes a `uri` (≤ 4096 characters) and returns text from at most `max_result_parts`
  parts; a binary resource is described (URI, media type, base64 length). The credential is redacted, a
  result over `max_result_bytes` or `max_result_parts` fails the call and nothing is truncated.
- **Live authority.** Each call resolves the token to the pinned Connection and passes the gate (pinned
  generation's endpoint and catalogue digest, head enabled, not deleted, consented at
  `consent_version=1` at the pinned activation epoch, active Grant for that endpoint when named, live Run
  or Child fence) before contacting the server on a fresh SDK session; no discovery runs, an OAuth
  refresh reruns the gate, and a watcher re-checks head, Grant and fence in flight, so a revoke cancels
  the read.
- **Read-only and replayable** (`read_only=True`, `replay_policy="replayable"`): reads run beside other
  reads, recovery may rerun a pending one, and there is no shared session or cache.
- **Content is not pinned**: a later read may differ; it enters as the call's tool result, with no part
  in the pin and no authority.

**Server instructions.** Discovery captures `instructions`, redacts the credential, treats white space
as none, bounds it by `max_instruction_bytes` and stores it with the generation, so a later publication
reaches future Runs only. A Run carries its Connections' pinned instructions as a reference message
before the transcript, framed as data from an external server. A Child with any Connection or resource
tool carries it; one narrowed away from every Connection fact carries none. Acceptance measures the block
as part of the first request.

## Atomic acceptance and retention

Answer acceptance (`Connections.bind_run`, no remote I/O) binds the owner's enabled, undeleted,
consented (`consent_version=1`) Connections with a published catalogue and, where named, an active Grant.
Their declarations join the `AgentRunPlan` with the resource tools when there is a binding; secret-free
bindings enter the prepared input as `run_connection_bindings` (at most 100, exact fields, no
duplicates) and the instructions and tokens as `connection_surface` (at most 100, no duplicates by
Connection or token, nothing beyond identity, token, label and instructions, at most 1 MiB of
instructions).

The accepting transaction (the Web turn's included):

1. returns an idempotent replay unchanged with its original pins;
2. requires the prepared bindings to equal the bindings pinned;
3. locks heads in ascending `(owner_id, connection_id)` order, then each generation and Grant;
4. verifies owner, enabled state, consent version, head generation, activation epoch, catalogue digest
   and active Grant;
5. inserts Run, routing, any Web rows and every pin before commit.

A stale binding creates no Run. Acceptance returns a replay if one appeared, else rebinds once without
network I/O; a second stale result fails with `AnswerConnectionsChangedError`, a conflict asking to
submit again.

Later changes: publication moves the head for future Runs only. Disable, delete and revoke increment
`activation_epoch` (enable keeps it). Every credential save and completed OAuth makes a new Grant and
generation and retires earlier Grants (`retired`, ciphertext erased, versions bumped); a token refresh
stays in its Grant. Changing an authenticated Connection's endpoint needs a new credential or
authorization (409 `requires_reauthorization`), old head and Grant staying live until the candidate's
discovery and CAS succeed. A credential save with the endpoint (what Settings sends) discovers with it
and the stated headers and keeps the enabled state; without one it stores the Grant, disables with a new
epoch, then probes.

Retention: pins live as long as their Run row, so generation metadata follows Run retention, and
acceptance pins only the current head, which GC never deletes. Writer maintenance collects, in bounded
batches, expired OAuth flows; unpinned non-head generations on heads with no refresh claim, Grant lease
or flow row; deleted heads with last generation and Grants once no pin remains; and retired Grants no
generation references.

## Restore, dispatch, revoke, and cancellation

The executor restores pinned tools (`Connections.restore_run`) under a claim from the trusted Run
session (owner, Run, worker, fencing epoch, cancellation check); no request or model argument supplies an
owner. Stored pins must equal the Run's bindings with matching catalogue digests, the current head is
never substituted, and restored tools must reproduce the accepted `AgentRunPlan` before any effect.

Connection tools are `replay_policy="never"`, arguments validate against the pinned schema, and they are
never read-only whatever `readOnlyHint` says, so each runs alone
([ADR 0122](adr/0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)).
`ToolEffectPending` commits before the call, and an uncertain pending effect recovers as
`outcome_unknown` without calling MCP again. The three resource tools are the exception (replayable).

A call:

1. Arguments over `max_call_argument_bytes` are refused.
2. Within `call_timeout` and one of the worker's `call_concurrency` slots it checks cancellation and runs
   the gate: one short transaction never rerun, even with a lost commit acknowledgement.
3. The gate locks head, generation, Grant, parent Run and (for a Child) the child lease row, and verifies:
   the tool belongs to a generation pinned for this owner and Run under the runtime name; head enabled,
   not deleted, consented and at the pinned activation epoch with the pinned digest; any Grant active,
   `bearer` or `oauth`, with an envelope, issued for the generation's endpoint (URL matching its digest);
   the parent Run `running`, uncancelled and held by this worker at the claim's epoch (a Child needs its
   own running, uncancelled child at its `ToolRuntime` epoch; a lapsed lease window alone does not end the
   hold); and exactly one committed `ToolEffectPending` for `(execution_scope, intent_id)` matching tool
   name, call id, `never` policy, sequential contract, contract version, schema and argument digests and
   stored arguments.
4. The endpoint is checked against network policy again. With a Grant the credential is decrypted, an
   expired OAuth token goes through the [refresh preflight](#token-refresh) and the gate runs again.
5. The worker checks cancellation, refuses a second call for the same owner, Run, scope and intent, and
   calls on a fresh SDK session.

Revoke, disable and delete lock the same rows: revoke first means nothing is sent; the gate first means
the call is in flight. No transaction spans network I/O. A watcher checks every 0.25 seconds, or on
NOTIFY, that head, epoch, consent, Grant and fences still hold (a same-Grant refresh or re-encryption is
not a change); losing one, a timeout, cancellation or shutdown cancels the local task with no rollback or
retry. There is no shared connection, session, DNS or credential cache: each discovery and call opens a new
SDK session and transport without keep-alive and admits its target per request.

## OAuth and credential lifecycle

The SDK's `OAuthClientProvider` runs PKCE and state, resource validation, client registration, exchange
and refresh, so authorization works only with providers that interoperate with it.

1. Settings calls `POST .../oauth` for one owned Connection at the current revision. The callback is
   `/web/oauth/connections/mcp/callback` on the origin the request reached; `oauth_callback_url`
   overrides it (same path, HTTPS except loopback, no query or fragment). The request fails before
   contacting a provider unless the callback is valid and the ring can encrypt.
2. A flow row records `flow_owner`, endpoint, head revision and `oauth_timeout` lifetime; the initiator
   renews a 10-second lease every 2 seconds. Starting again supersedes a pending flow.
3. The SDK discovers the protected resource and authorization server and registers or identifies the
   client. One redirect per flow (a step-up needs a new one). The authorization URL is validated (no
   userinfo or fragment, HTTPS when required, exactly one `state`, admitted host), the SHA-256 of `state`
   recorded and the requested `scope` taken as consented; the request waits at most `discovery_timeout`
   for the URL.
4. `GET /web/oauth/connections/mcp/callback` needs the authenticated owner; middleware moves the query
   string off before logging (redact it in upstream proxies and tracing). The handler finds a live flow by
   owner and state hash, deposits encrypted `{state, code, iss, error}` once and redirects to
   `/web/?settings=connections` (plus `&authorization=restart` on failure). A refused callback with exactly
   one usable `state` finishes that flow as `failed`; an unmatched state changes nothing. NOTIFY wakes the
   flow owner, which consumes the deposit exactly once. Refusals and failures log one line with the
   reason, never the query, a remote message or a credential.
5. After the exchange the SDK finishes discovery; DlightRAG publishes the Grant (encrypted tokens,
   client information, expiry, server and resource metadata) with a new generation and marks the flow
   `succeeded`.

PKCE verifier and state live only in the initiating process; if it dies or its lease lapses the flow
fails and Settings asks again. A token whose scope exceeds consent is rejected. Each worker runs at most
four authorizations, and an owner holds at most four live and 128 unexpired flows, else 429. Publication
is a CAS on that Connection's head: a later command on it (edit, enable, disable, delete, revoke, probe,
credential save) wins and the flow ends `changed`; commands on other Connections and background refresh
do not (the flow holds the head's refresh claim until it finishes or `oauth_timeout`).

### Client registration

When the authorization server advertises `client_id_metadata_document_supported`, the SDK uses this
deployment's document URL as `client_id` (no registration call, no secret); otherwise it registers
dynamically, keeping any client secret only inside the Grant envelope.
`GET /web/oauth/connections/mcp/client-metadata` is public by protocol and serves `client_id`,
`client_name`, `redirect_uris`, `grant_types`, `response_types` and
`token_endpoint_auth_method="none"` with `Cache-Control: public, max-age=300`, reading no owner, cookie
or Connection state. Its `client_id` is the callback's HTTPS origin with that fixed path (no userinfo,
query or fragment) and equals the document URL. A non-HTTPS callback publishes none (404) and registers
dynamically. Pre-registered client credentials are not supported.

### Token refresh

An access token is used only while unexpired. When a call or refresh finds it expired:

- One refresher per Grant claims a lease for `discovery_timeout + 5` seconds (needs an undeleted head and an
  active `oauth` Grant with an envelope for the same audience); others wait and reuse its token. A call
  runs the full gate before claiming and again before the token endpoint, requiring the same Grant id and
  secret version.
- DlightRAG sends only POSTs to the stored token endpoint's origin, at most six, and never sends the
  original MCP request. Any token-request failure (missing refresh token or endpoint, rejection, excess
  scope, timeout, admission, network or server error) is `needs-auth`; `discovery_timeout` bounds the
  preflight and refresh never enters discovery, registration or consent.
- Saving the token is a CAS on Grant id, active status, lease, refresh epoch and secret version; losing it
  discards the token. A 401 or 403 after an effect never triggers refresh-and-replay.

A token without `expires_in` is never refreshed automatically; a later rejection marks `needs-auth`.

## Streamable HTTP security and limits

- An endpoint is an absolute HTTP(S) URL with a host and no userinfo, fragment, control or white-space
  characters, credential-like query parameter (`token`, `key`, `secret`, `signature`, `*_token`,
  `*_secret` and similar), or number-shorthand host (`2130706433`, `127.1`, `0x7f000001`) unless an
  `allow_private_hosts` pattern names it. `require_https` rejects plain HTTP.
- Every request (OAuth and redirects included) resolves its host within `connect_timeout` and is rejected
  for `localhost`, `*.localhost`, `*.local` or any non-public-unicast address (loopback, private,
  link-local incl. cloud metadata, multicast, reserved, unspecified); `allow_private_hosts` exempts network
  reach only.
- Requests go to the first admitted address with the original `Host` and TLS SNI; no retries, HTTP/2,
  keep-alive, compression (a compressed response is rejected) or environment proxies; a body over
  `max_response_bytes` fails.
- A non-OAuth session accepts only the endpoint's scheme, host and port; with an HTTPS endpoint or
  `require_https` every hop is HTTPS. An OAuth session may reach other admitted origins, but a credential
  `Authorization` header goes only to the endpoint origin.
- Only MCP headers pass (`accept`, `content-type`, `content-length`, `mcp-protocol-version`, `mcp-method`,
  `mcp-name`, `mcp-session-id`, `last-event-id`) plus `Host`, `connection: close`,
  `accept-encoding: identity`, the stated headers and the credential. Cookies, browser headers and the
  caller's DlightRAG credentials never reach the server.
- Redirects are followed only within the endpoint origin with the same method. In a tool call the
  transport refuses the SDK's GET stream, sends each JSON-RPC id once and at most one `tools/call`.
- A result holds at most `max_result_parts` parts, all text; image, audio and resource parts fail the call
  (the result says it completed and names the kinds). Structured content is appended as JSON, the bearer
  value redacted, text over `max_result_bytes` fails, and a remote error becomes a failed call without its
  remote text. Accepted text follows the preview-or-spill rule of injected tools (with execution
  `disabled`, over-limit output is unavailable). SDK and HTTP logs are suppressed; logs and events carry
  redacted categories.

`answer.agent.connections` holds the policy, tunable within these hard limits. Exceeding one fails the
request, call or candidate; nothing is truncated, and resource reads obey the same bounds.

| Field | Default | Range | Bounds |
|---|---|---|---|
| `oauth_callback_url` | unset | ≤ 2048 characters; HTTPS except on loopback | Override of the callback, otherwise the address the browser reached |
| `oauth_timeout` | 300 s | 30–600 | One authorization flow, its discovery included |
| `max_connections` | 20 | 1–100 | Undeleted Connections per owner |
| `max_enabled_tools` | 256 | 1–1024 | Tools across one owner's enabled Connections |
| `max_tools` | 128 | 1–256 | Tools in one catalogue |
| `max_pages` | 16 | 1–32 | `tools/list` pages per discovery |
| `max_schema_bytes` | 131072 | 1–262144 | One tool's input schema |
| `max_instruction_bytes` | 32768 | 1024–131072 | One server's `initialize` instructions; longer rejects the candidate |
| `max_description_bytes` | 8192 | 1–16384 | One tool's description |
| `max_catalogue_bytes` | 524288 | 1–1048576 | One whole catalogue |
| `discovery_concurrency` | 4 | 1–16 | Refresh loops and concurrent discoveries or token refreshes per worker |
| `refresh_seconds` | 300 | 1–3600 | Refresh interval and backoff ceiling |
| `discovery_timeout` | 30 s | 1–120 | One discovery outside a flow, one token refresh, or the wait for an authorization URL |
| `call_timeout` | 60 s | 1–120 | One tool call, gate included |
| `call_concurrency` | 8 | 1–32 | Concurrent tool calls per worker |
| `max_call_argument_bytes` | 65536 | 1–262144 | Encoded arguments of one call |
| `max_result_bytes` | 262144 | 1–1048576 | Text of one result |
| `max_result_parts` | 32 | 1–128 | Content parts of one result |
| `connect_timeout` | 10 s | 1–30 | Connect and DNS admission of one request |
| `idle_timeout` | 15 s | 1–60 | Read and write inactivity |
| `max_response_bytes` | 1048576 | 1–4194304 | One HTTP response body |
| `allow_private_hosts` | `[]` | host patterns | Hosts exempt from private-address denial |
| `require_https` | `true` | boolean | Plain HTTP rejected |

## Settings routes and UX

Management is a Web projection only:

| Method and path | Meaning |
|---|---|
| `GET /web/api/connections/mcp` | Redacted owner list, revision, observed status and presets; never catalogue content |
| `POST /web/api/connections/mcp` | Create a disabled Connection |
| `PATCH /web/api/connections/mcp/{connection_id}` | Revision-CAS `edit` (label, endpoint, stated headers), `enable` (needs `consent_version: 1`) or `disable` |
| `DELETE /web/api/connections/mcp/{connection_id}` | Revision-CAS delete: tombstone, retire Grants, revoke future dispatch at once |
| `POST /web/api/connections/mcp/{connection_id}/probe` | Discover now without enabling |
| `PUT /web/api/connections/mcp/{connection_id}/bearer` | Save a write-only bearer as a new Grant, optionally with the endpoint |
| `PUT /web/api/connections/mcp/{connection_id}/header` | Save a write-only credential with its header name and prefix, optionally with the endpoint |
| `POST /web/api/connections/mcp/{connection_id}/oauth` | Begin OAuth and return the authorization URL |
| `POST /web/api/connections/mcp/{connection_id}/revoke` | Retire and erase Grants, disable, mark `revoked` |
| `GET /web/oauth/connections/mcp/callback` | State-bound callback deposit |
| `GET /web/oauth/connections/mcp/client-metadata` | Public Client ID Metadata Document |

- Every command carries `expected_revision`, a digest of each head's `(connection_id, revision)`; stale is
  409. Every command that writes a Connection (probe and OAuth completion included) and every published
  refresh changes it; refresh claims and call observations do not. An endpoint edit and a credential save
  with the endpoint keep their starting revision through discovery, so a refresh in between fails them;
  an OAuth authorization completes against its own head. Settings polls every 5 seconds, every second for
  up to 30 seconds while an authorization is in flight, and on a stale revision it reads and retries once.
- Mutations need the Web session plus CSRF double-submit and same-origin checks (in `none` mode too).
  Validation is a generic 422 echoing no input; another owner's `connection_id` is 404. `POST .../oauth`
  and the callback's 303 send `Cache-Control: no-store` and `Referrer-Policy: no-referrer`. The callback
  relies on the owner and SDK state, not CSRF; the metadata document is the only public Web path besides
  login and logout.

Each projected Connection has `connection_id`, `label`, `endpoint`, `enabled`, `endpoint_headers`,
`authentication` (`none`, `bearer`, `header`, `oauth`), `status` (`disabled`, `refreshing`, `ready`,
`degraded`, `needs-auth`, `no-tools`, `revoked`), `credential_header` and `credential_prefix` (null
unless a readable header credential), `authorization_status` (`pending`, `succeeded`, `failed`, `changed`,
or null), `activation_epoch`, `generation`, `tool_count` and `declaration_tokens`. The last two are the
catalogue's size and estimated per-request token cost (the runtime's estimator), null until a catalogue
is published, zero for an empty one, shown for a disabled one too, and excluding the resource tools and
instructions. `enabled` is authoritative and `status` is the last observation. No management result
carries a token, code, secret, envelope, catalogue content, tool name, schema or raw error kind.

In Settings:

- Each card states what the tool definitions weigh (`Tool definitions ≈ N tokens · M tools`; zh
  `工具说明约 N 个 token · M 个工具`),
  a displayed cost, never a budget.
- Turning a Connection on shows the whole-Connection warning once per session (not if one is already
  enabled) and sends `consent_version=1`. A status other than `ready` or `refreshing` is probed first; a
  probe not ending `ready` leaves it off.
- The credential is one choice: **None**, **Static token** (`Authorization: Bearer` by default, or a header
  of the owner's own with prefix) or **OAuth**. The token is write-only and saves with the current
  endpoint; a Connection whose authorization is in flight reads as OAuth whatever credential it still stores. A refused stated header shows the refusal's own words and keeps the typed rows. OAuth
  redirects on the one click that starts it; starting again supersedes the attempt and erases its
  ciphertext. A failed, expired or changed authorization asks to authorize again; a failing static token
  gets a note on its kind (try a header of its own, check name, prefix and token type, or the server wants
  one), naming both refusal and an unopenable Grant since `needs-auth` cannot tell them. Only an
  unauthenticated Connection edits its endpoint in place.
- The create form says the card will then ask for the credential and stated headers, and reports the server's
  answer only once a credential is saved or the Connection is switched on (creation probes nothing).
- Delete asks for confirmation and removes endpoint, label and credential. Settings has no revoke action; the
  `revoke` route serves a surface that keeps configuration and destroys only the credential.
- Stated headers are edited in one table: the credential's header first, marked `credential` with a masked
  value, and a row naming it is flagged as typed. An edit triggers a refresh; a Run keeps the catalogue it
  was promoted with. An empty catalogue is `no-tools` (the typical result of a missing or wrong server-side
  tool allowlist), and the card says to check the headers; the switch probes first, though the enable command
  itself only requires a published catalogue.

Tool Activity is the one place outside Settings naming a remote tool: the browser's event stream adds
`Connection label · remote tool name` (one line, at most 96 characters), display only, never stored, and
surviving a later disable or delete while pins keep the head row.

## Fault behavior

- Before the first gate commits, an oversized argument, gate denial or expired `call_timeout` sends nothing,
  records nothing and returns a failed result saying no call was sent. A repeated call in the same process
  for an intent already run returns that the outcome may be unknown.
- After the first gate, any failure (endpoint recheck, decryption, refresh, second gate, call, timeout,
  watcher or shutdown cancellation) returns that the outcome may be unknown. If the Run's own cancellation or
  lease check fires first, the Run stops without a result.
- Every exit after the first gate tries to record an observation: `ready` on success, `needs-auth` for 401 or
  403, an unopenable credential or a failed token request, `degraded` otherwise (transport, protocol,
  oversized or unsupported result, remote tool error or missing tool, missing ring, refresh timeout or gate
  refusal, cancellation, lease loss, shutdown). Recording is best effort with two seconds (a failure to record only logs a warning); it applies only
  while the generation is still head, enabled at the same epoch with the Grant at the same secret version, so
  revoke, disable, delete or a replaced credential record nothing.
- A failed call leaves pinned definitions and other tools usable. The result names the local tool, says whether
  a call was sent or the outcome is unknown, forbids automatic retry and tells the final Answer to name the
  unfinished part. A remote rejection of an older schema is such a failure; the Run never rediscovers.
- Store failures and pin or digest inconsistencies are internal errors and can fail the Run; an ordinary remote
  fault does not.

## Operational lifecycle

- Readers and writers run refresh loops and owner commands; only writers run maintenance, at startup and then
  every `min(60, refresh_seconds)` seconds at most, deleting up to 100 expired OAuth flows and collecting up
  to 100 generations or deleted heads per pass. `Application.connections.maintain()` runs one pass and returns
  the count.
- Re-encryption is the writer's `KeyRingMaintenance` (once a minute): up to 100 records of each ring consumer
  a round, continuing next round. A Grant under a retired key still in the ring is re-sealed by CAS on secret
  version and envelope, skipping one under a live refresh lease (so a zero count then does not prove no old-key
  ciphertext remains); one no key opens is skipped.
- Shutdown stops refresh, maintenance, notifications and pending authorizations before the Run coordinator
  drains, then cancels outstanding MCP calls.
