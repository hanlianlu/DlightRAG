# The Agent Browser

The agent has a browser. The Agent Browser is a deployment capability that the
Agent reaches through tools, never through its own processes or a Connection: each
Run leases one Chromium in a pool container over the Playwright protocol, and each
Agent Session works in its own context there. `read_resource` renders a page as a step
of the Extract chain where the Model Bindings place one, or when the model asks with
`rendered=true`, and this Rendered Read appends its representation to the same Web
Resource. One `browser` tool drives multi-step interaction and admits what it captures or
downloads as citable Resources. Sessions are anonymous and end with the Run, a
CAPTCHA stops the Agent, the deployment's network confines what the browser
reaches.

## Status

Accepted and implemented. The Agent Browser is a pool of Playwright containers in the
bundled Compose stack (fixed `agent-browser-*` services behind a Squid proxy). It runs
outside the Agent's process sandbox
([ADR 0122](0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)):
a Run's processes have no display and no browser, and reach this one only through the `browser`
tool.

[ADR 0127](0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)
decides where the Agent Browser stands in an Extract chain: a chain has it only where the
Model Bindings name it (`{adapter: browser}`), at the position they give it. Nothing appends
one for a deployment that has a browser, and publishing a chain that names it where the
deployment has none is refused.

The acquisition methods it adds to [ADR 0005](0005-public-web-resource-acquisition.md)'s set
are `browser_render`, `browser_capture` and `browser_download`; the admission origins are
unchanged. Browser automation and rendered-page interaction are this decision's;
authenticated browsing with the Agent's own accounts is
[ADR 0034](0034-agent-accounts-and-the-agent-mailbox.md)'s, and general crawling stays
outside. The Agent has Run-scoped sessions in the Agent Browser, which `read_resource`
does not (it carries no cookies, authorization or arbitrary headers). Extract text for bytes
that hold none is their text view and never a second representation
([ADR 0029](0029-read-only-calls-run-at-once-and-settle-in-source-order.md)); the chain's
browser step is the one that appends a rendered representation instead.

It builds on four decisions: [ADR 0024](0024-the-agent-sees-only-its-workspace.md)'s
provider clause, which it fulfils; [ADR 0025](0025-a-child-inherits-capability-not-authority.md)'s
capability line, which gives every Child the tool; ADR 0029's sequential default, under
which the tool runs alone; and [ADR 0006](0006-configuration-ownership-and-deployment-bindings.md)'s
configuration ownership.

## Context

The agent reads the public Web through `read_resource(url)` (ADR 0005): an anonymous GET,
admitted as a Web Resource and Evidence, with the hosted Extract chain (Exa, Tavily, DeepSeek,
in the order the Model Bindings give) supplying text once when the fetch fails or yields no
text. Three kinds of page stay out of reach.

- **A JavaScript application serves a shell.** The fetch succeeds, often with one
  line asking for JavaScript: neither a failure nor an empty text, so ADR 0005's
  objective triggers do not fire. Where they do fire, a hosted extractor is
  optional, paid, and renders on its own terms.
- **A multi-step task needs a session.** A search form, a filter, pagination behind
  a button, or a file behind a download control cannot be reached with one GET.
  ADR 0005 refused to turn `read_resource` into a general HTTP client, and `curl` in Bash
  runs no JavaScript and yields model context, not Evidence.
- **A gated page needs an account.** That part is ADR 0034's.

ADR 0024 anticipated the shape: a capability whose state cannot live in a file, "a
browser session, a desktop", is a provider that runs in its own environment and is
reached through a tool, so the Agent's process view does not grow.

The deployment is Docker Compose on one host. `dlightrag-api`, `dlightrag-mcp`, and
the optional `dlightrag-reader` all run Query workers
([RunRuntime](../run-runtime.md#workers-and-scaling)), so any of them may execute a
Run, and a reclaimed Run resumes wherever it is claimed. Two measurements
on the development host's Docker Desktop fix the network design: a plain container
reaches the host-published PostgreSQL (5432), API (8100), and MCP (8101) ports
through `host.docker.internal`, and a container on an `internal` network reaches
neither the host nor the internet.

## Decision

**The Agent Browser is a deployment capability reached through tools.** It runs in
its own containers, in the shape ADR 0024 names for a browser session, and the
Agent's processes gain no path, socket, or binary. `BrowserProvider` is the port that
leases a Run's browser endpoint, an ordinary adapter boundary with one implementation,
`PooledBrowserProvider` (`adapters/agent_browser/pool.py`), as `ExecutionEnvironmentAdapter`
has one in `SandboxExecutionAdapter`. It is not a Connection. A Connection is an owner's
authorization of an external account over MCP ([ADR 0012](0012-personal-connections-and-hot-plug.md)):
enabled per owner, and refused at a private endpoint unless an operator exempts it
(`allow_private_hosts`). The Agent Browser belongs to the deployment, its endpoints are
private by design, and what it returns becomes Resources, Evidence, and image attachments
under DlightRAG's own settlement.

**Reading has four tiers, and the browser is the last automatic one.**

1. `read_resource(url)` over direct HTTP, Host-attested, always first.
2. The hosted Extract chain (Exa, Tavily, DeepSeek).
3. A Rendered Read as a step of that chain, where the Model Bindings name the browser.
   It runs only on ADR 0005's objective triggers (the direct fetch failed, or it
   produced no text for textual content), never on subjective quality and never on a
   heuristic. A chain places the browser where its order puts it, so `[browser, exa]`
   renders before it asks Exa; a Run with no browser, or a deployment that has since
   turned its browser off, finds the position unavailable, names it in the step's note,
   and goes on to the next.
4. Interaction through the `browser` tool, for multi-step tasks only.

`read_resource` stays a read. Sessions, form submissions, and their side effects live in a
separate tool that is neither read-only nor replayable, which is the line ADR 0005
drew when it refused to make `read_resource` a general HTTP client.

**A Rendered Read appends to the Web Resource and never replaces its snapshot.** The
model asks for one with `read_resource(url=…, rendered=true)` or
`read_resource(resource_id=…, rendered=true)`; the argument is declared only in a Run that
has an Agent Browser. `rendered` is valid only for a URL or a Web Resource handle, and it is
refused with `http` options; with any other target it is a validation error, never silently
ignored, under ADR 0005's rule for invalid overrides. The read renders the page in a
short-lived context of the Run's browser, serializes the rendered DOM, and converts
that HTML through the same route as direct HTTP HTML, so both text views come from
one converter. The result is appended to the same Web Resource as a representation
with acquisition `browser_render`. The admitted snapshot is never replaced, so
`view` and earlier citations keep reading what they read. The first successful
rendered representation is reused for the rest of the Run, Child Sessions included,
and a failed render pins nothing. When the chain ends in the browser, a plain
`read_resource` returns the rendered representation's text, as it returns Extract text.
A rendered representation settles with the read that produced it, and recovery restores
it without rendering again, so `read_resource` stays read-only and replayable.

**What the browser returns is Evidence, and its assertion is the provenance.**
Rendered and captured content is citable. The Host attests the binding between what
the browser returned, the Resource Handle, and the URL; it does not attest that the
page is what an anonymous GET returns. That is the trust class of hosted
extraction, and the acquisition on every row says which tier produced it.

**One browser per Run, one context per Agent Session.** Each pool container runs
`playwright run-server --port 3000 --host 0.0.0.0 --unsafe`, because the server honors a
client's request for Chromium's own sandbox only with `--unsafe`. DlightRAG connects with
the Python `playwright` package through `chromium.connect("ws://…")`. The server launches
a browser for that connection and closes it when the connection ends, so the browser
lives exactly as long as the Run's connection. The parent Agent Session and each Child
Session get their own browser context in it; Children run in the parent's process and
share the Run's connection. A Rendered Read uses a temporary context that closes when the
read ends, with at most four in flight per Run. A context has one active page: a popup or a
new tab becomes the active page, and the tool says so.

A Run leases a headed browser, one that runs with a display server, only where the
deployment configures headed members (`answer.agent.browser.headed_endpoints`, a subset of
the pool's endpoints, and not all of them: a headless lease claims from the other members and never
takes a headed one, so the member kept for a display is free for the Run that needs it). The model asks for one with `navigate`'s `headed` argument, for a
page that refuses an automated browser; the Run moves to a headed member with the session it
carries, keeps that browser until the Run gives its browser back, and a deployment with none refuses the
request as not configured rather than answering it headless. A headed browser clears one bot
filter, not a reputation: a site that gates on the address rather than on the browser identity
refuses both.

The server limits no clients, and the lease below alone gives a Run its container.
`--max-clients 1` would queue a second client, but on Playwright 1.63.0 a client queued
behind it that timed out on its own side left the server serving the abandoned
connection indefinitely: the endpoint stayed busy for more than 60 one-second attempts,
which wedges a pool member for good. Without the flag a second client connected in 0.07 s
and nothing wedged.

**Chromium's own sandbox is configured, not guessed.** `answer.agent.browser.chromium_sandbox`
(default `true`) states whether every launch asks for Chromium's process sandbox, and the
launch options carry `chromiumSandbox` exactly from it. The server honors the request
because it runs with `--unsafe`; without the request Chromium runs with `--no-sandbox`.
Whether a pool host can start the sandbox is a static property of that host, its kernel's
user namespaces and its container runtime's seccomp profile, so the operator states it and
DlightRAG does not discover it. There is no automatic degrade. A connect that fails is an
ordinary connect failure, whatever the cause: the endpoint is given back and skipped, the
failure is logged at ERROR with its error type, and a pool with no member left reports
`unreachable`. A host that cannot start the sandbox therefore fails closed until the
operator relaxes the host or sets `false`. The Agent Browser is an optional capability
whose failure leaves the agent working from the direct read, so failing closed costs a
rendered read and never a Run. A fallback would have to be guessed from a failed connect,
which cannot tell a host that lacks the sandbox from a member that is down or a launch that
failed for another reason, and the guess would run an untrusted page's renderer without
the sandbox. With `false` the container and its network are the only isolation.

**The protocol is Playwright's, pinned in lockstep.** The Python package, the pool image's
`PLAYWRIGHT_VERSION`, and the npm package it installs are one version, pinned in every place
together (`pyproject.toml`, `uv.lock`, `agent-browser/browser/Dockerfile`, `package.json`
and its lock; `scripts/verify_release_contract.py` holds them together). The pool image
builds from Microsoft's `mcr.microsoft.com/playwright` image and installs the npm package at
build time, because the containers have no route to the internet when they run. The server
refuses, with HTTP 428, a client whose major or minor version differs; the pin also fixes the
patch. `playwright` is a runtime dependency, and the application image gains the Python
package and its bundled driver, not a browser. Observations come from
`page.aria_snapshot(mode="ai", depth=…)`, whose `[ref=eN]` markers name elements, and actions
resolve a ref with `page.get_by_ref("eN")` (`adapters/agent_browser/page.py`).

**A Run's browser is leased in PostgreSQL.** Every process that runs Query workers
may execute a Run, so the lease is shared state in the shape Run claims and
Connection refreshes already use (`dlightrag_agent_browser_leases`): one atomic claim over
the configured endpoints with `FOR UPDATE SKIP LOCKED`, taken at the Run's first browser use.
A lease is live exactly while its holder's Run lease is (the same worker and fencing epoch on a
running Run whose lease has not expired), so the Run's own heartbeat renews it without a write of
its own, and a terminal, deferred, or reclaimed Run, like a dead worker, frees the slot with
nothing left to release. A Run also gives its browser back after `idle_release_seconds` with no
Agent Page open and no render in flight, and its next page or render leases one again. When every
endpoint is leased, the call waits `lease_wait_seconds` and then fails with a model-visible
message that the browser pool is busy. The Run goes on, as it does after any Tool error.

**A recovered Run gets a fresh browser.** The lease and the connection belong to the
worker that held the Run, and a Run recovered after a crash or a lease reclaim
leases a new browser with new contexts. `browser` calls are declared
`replay_policy="never"`, so a call pending at the crash settles with its outcome
unknown, and nothing re-navigates to the last page on the Agent's behalf: the model reads the
unknown outcome and decides. Rendered representations, captures, and downloads that
settled are durable Resources and come back without the browser.

**DlightRAG checks the first URL; the deployment's network confines the rest.**
Before it hands a URL to the browser, DlightRAG checks it with the public-target
rules of `network_admission` and `public_http`: an HTTP(S) scheme, no embedded
credentials, and a host that resolves only to public unicast addresses. The URL a Rendered
Read ends at is checked for the same form, without a lookup, and a page that ends at one the
rules refuse fails as `final_url_refused` with nothing admitted. The rule against credential
and signature query parameters guards what becomes an Agent Resource, so it applies to a
Rendered Read's URL, as it does to `read_resource(url)`, and not to a navigation: a
verification link from the inbox often carries such a parameter. Everything the browser loads
afterwards (redirects, subresources, a script's requests, a page's own navigations) is
confined by the deployment network:

- each pool container sits only on an `internal: true` network of its own, because
  `--unsafe` lets a client that reaches a server choose its browser's launch arguments,
  so a compromised member must not reach another;
- every context uses a proxy, a Squid egress container on every member network and
  on the default network;
- Squid admits public destinations only. It denies loopback, RFC 1918, link-local
  (169.254.0.0/16, where cloud metadata lives), CGNAT, multicast, reserved ranges,
  and their IPv6 equivalents, and admits ports 80 and 443, with `CONNECT` only to
  443 (`agent-browser/egress/squid.conf`).

The launch carries no proxy bypass list, so loopback requests go through Squid too
(Playwright adds `<-loopback>` to a Chromium context's proxy rules unless a bypass names a
loopback host). The connection never uses Playwright's `expose_network`, which would route
browser traffic back out through the application's own network. Every context, a render's and
an Agent Page's alike, is made by one function in the adapter that passes no proxy option of
its own, so each inherits the launch proxy. A missing or wrong proxy setting therefore reaches
nothing beyond the internal network: the boundary fails closed. This is ADR 0024's rule that
egress is the deployment's to enforce, applied to the browser as the sandbox's egress profile
applies it to `bash`. The measured reach of a plain container is why the internal network and
the proxy are required rather than optional.

**One `browser` tool, with actions.** Its `action` is one of:

- navigation and observation: `navigate`, `snapshot`, `find`, `back`, `wait`;
- acting on the page: `click`, `type`, `select`, `press`, `scroll`, and `upload`,
  which puts an Agentspace file into a file input;
- content: `screenshot`, `capture`;
- accounts and mail: `register`, `login`, `inbox` (ADR 0034).

Only actions whose capability is configured are offered: `upload` needs an Agentspace (a Run
with execution `sandbox`), `register` needs account registration, and `inbox` needs an Agent
Mailbox. The tool is not read-only, so each call runs alone (ADR 0029), and its replay policy is
`never`. `ToolResult.subject` names the current page or the action's target.

**What the model sees is bounded, and page text is context.** After a
state-changing action the tool returns a bounded accessibility snapshot,
`aria_snapshot(mode="ai")` at the configured `snapshot_depth`, through the preview-or-spill
rule of 50 KiB or 2,000 lines. With execution `disabled` there is no Agentspace to spill to.
The action has completed, so the result of an oversized snapshot is not an error: it says the
full snapshot is unavailable and shows its head, which carries refs to act on. `find` searches
the page for a targeted element instead of returning the tree. A snapshot is untrusted model
context, never Evidence, like Bash output: a page becomes citable only through a Rendered Read
or `capture`. Screenshots come only from the `screenshot` action, as image attachments
that spend the Run's existing image budget (`answer.generation.max_images` with its
byte and pixel limits), which `view` shares.

**Captures and downloads are Resources.** `capture` serializes the rendered page
and admits it as a Web Resource with admission origin `agent` and acquisition
`browser_capture`. The page's final URL is its citation identity, its text comes from the same
HTML converter, and the call returns the handle and the first bounded window, as
`read_resource` does. Each capture admits its own Resource, because what a page shows after
interaction is not what its URL serves: a capture never rebinds a URL's snapshot. A download
streams back over the Playwright protocol (`download.save_as` on the client side) and is
admitted as a Resource with acquisition `browser_download`, under the admission bounds of a
fetched URL: the per-item `max_attachment_bytes`, and no attachment slot. Neither lands in the
Agentspace by itself; `materialize` ([ADR 0033](0033-resource-materialization.md)) copies one
there. Captures and downloads are rows of the Run's Resources, so
[ADR 0016](0016-one-run-resource-read-surface.md)'s read surface serves them with no new route.

**A Web Resource can hold two representations.** Its direct snapshot and, once a Rendered Read
ran, its rendering. A cursor binds the representation it pages as well as the Resource, and
nothing else: it is a text position that continues a read forward, and a read that starts at a
line (`offset`) or searches (`find`) takes no cursor. A line of a rendering is numbered as a line
of any text is, and `find` and `offset` page the representation a plain read returns, or the
rendering when `rendered=true` asks for it.

**Sessions are anonymous and belong to the Run.** Every context starts empty and is
discarded with its Run; cookies and storage are never persisted across Runs. The
browser never carries the owner's credentials or personal information. An account
the Agent registered (ADR 0034) is entered again in each Run's fresh session, never
restored from a stored one.

**A CAPTCHA stops the Agent.** On a CAPTCHA or any other human verification, the
Agent stops that path and reports it. DlightRAG never solves, bypasses, or
outsources one and holds no solver integration, and the tool's description states
the boundary. It has no exception. A page that refuses the browser as automated is detected by
the markers its refusal page carries and named as `blocked` or `verification_required`
(`engine/agent/run/agent_browser/block.py`); nothing there defeats a check.

**Every Child inherits the browser.** `browser` is capability, not authority
(ADR 0025): it is in no Module's child exclusions, so a Child holds it by default, and works in
its own context of the Run's browser. Whether a Child's registration outlives the Run is an
authority question, and ADR 0034 answers it.

**Bounds are per operation; there is no browsing quota.** Navigation and action
timeouts, the snapshot depth with preview-or-spill, the download size, and the image
budget bound each call. There is no Web-only or browser-only cumulative quota
(ADR 0005). The pool's size bounds how many Runs browse at once across the
deployment: it is capacity, not a research allowance.

**The guidance teaches the tiers.** The `browser` and `read_resource` descriptions say: read
pages with `read_resource`; ask for `rendered=true` only when the text shows a JavaScript
shell; use `browser` only for multi-step interaction.

**Compose is the only deployment.** There is no Kubernetes code, manifest, or
Kubernetes-specific abstraction: `PooledBrowserProvider` leases from the endpoints it
is given and is tied to Compose in nothing else. Configuration follows ADR 0006.
`docker-compose.yml` owns the pool containers, the internal networks, and the Squid
container. `answer.agent.browser` holds the non-secret settings (endpoints, headed
endpoints, the egress proxy, `chromium_sandbox`, timeouts, snapshot depth,
`idle_release_seconds`, and `account_registration`); `config.yaml` owns the behaviour, and
because the endpoints and the proxy address are Compose service names,
`docker-compose.yml` binds those values, as it binds the PostgreSQL host. Secrets belong in
`.env`; the Agent Browser has none, and ADR 0034's mailbox credentials are the first.
`/health` reports whether the Agent Browser is configured, with its endpoint count and its
`chromium_sandbox` (as `sandbox`), and performs no I/O, as it does for every component.

The current-image link path and corpus URL ingestion never invoke the
Extract chain, so they never reach the browser either (ADR 0005).

## Considered options

- **playwright-mcp.** Rejected. It puts an MCP server between DlightRAG and the same
  Playwright and answers with generic tool results, which carry none of DlightRAG's
  Resource, Evidence, and settlement semantics — the reason ADR 0005 rejected Tavily
  over MCP. Its captures and downloads would land in the server's filesystem rather
  than as Run Resources, and its per-action tool catalogue would be a remote surface
  the product does not shape.
- **cua.** Rejected. It drives a whole desktop through screenshots and pointer
  coordinates. A Run needs a page, not a desktop: a screenshot per step
  would spend the image budget that `view` and `screenshot` share, and a coordinate
  gives the model nothing as stable as an accessibility ref.
- **A Personal MCP Connection to a browser service.** Rejected for the reasons in the
  first rule: a Connection authorizes an owner's external account and is refused at
  a private endpoint, while the browser is the deployment's and private by design.
- **Chromium in the answering container.** Rejected. ADR 0024 keeps the Agent's
  process view from growing, and the answering container reaches the host's
  PostgreSQL, API, and MCP ports through `host.docker.internal`; a browser there
  would inherit that reach.
- **Check every request in DlightRAG instead of at the network.** Rejected.
  Interception in the client cannot bind a check to the connection the browser then
  makes, which ADR 0005 requires against DNS rebinding, and requests from service
  workers and the browser's own machinery escape it. A check that fails open is not
  a boundary; the network fails closed.
- **Render on a heuristic, such as detecting a JavaScript shell.** Rejected under
  ADR 0005's rule against subjective fallback, which keeps cost and routing stable.
  The model asks with `rendered=true` when it sees a shell.
- **Replace the snapshot with the rendered page.** Rejected. A snapshot is the Run's
  fixed record of what a URL served; replacing it would change what earlier
  citations and `view` read.
- **Leave JavaScript pages to hosted extraction.** Rejected as the whole answer: it
  is optional and paid, renders on its own terms, and cannot interact. It keeps its
  place before the browser in the chain.
- **A browser per Agent Session, or one shared across Runs.** Rejected. Per session,
  a parent with sixteen Children would hold seventeen containers, while contexts already
  separate sessions. Shared across Runs, one renderer fault or exploit would cross
  Runs and owners, and recovery could not give a Run a fresh browser.
- **A persistent browser profile per owner.** Rejected. A stored profile is a cookie
  jar for every site the Agent visited — a credential with no per-account boundary
  that carries tracking identity across Runs — and it makes each Run depend on
  hidden state. Sessions start empty; ADR 0034 stores credentials per site instead.
- **A tool per action.** Rejected. The actions share one piece of state, the active
  page, so they share one sequential tool with one replay policy and one Tool
  Subject.
- **Kubernetes support now.** Rejected. The deployment is Compose on one host, and a
  second implementation of the port with no consumer would be the speculative
  abstraction ADR 0012 refused.
- **A cumulative browsing quota.** Rejected, as ADR 0005 rejected a Web-only quota:
  it truncates research arbitrarily while more expensive model work is governed
  differently.

## Consequences

The acquisition set is closed in three places that widen together: the registry
(`direct_http`, its `_EXTRACT_ACQUISITIONS`, and the browser acquisitions), the
`WebExtractResult` contract, and the executor's restore, which refuses any other acquisition
on a durable Web row. `WebSourceService` is process-wide and its hosted adapters stay so; the
chain's browser step is bound per Run, because it renders in that Run's browser. The current-state
documents describe the rest: [resource reading](../resource-reading.md) (the `rendered` field,
the acquisitions, and rendered HTML's conversion), [security](../security.md#agent-browser-boundary)
(the browser's egress boundary), [configuration](../configuration.md#agent-browser)
(`answer.agent.browser`), [operations](../operations.md) (running and upgrading the pool), and
[interfaces](../interfaces.md) (the `/health` field).

Residual risks, recorded rather than solved:

- A member's internal network also carries the application's connections to it, so a
  context created without its proxy reaches that network's peers — Squid and the
  application processes that lease the member — though nothing beyond. DlightRAG sets
  the proxy on every context; a page cannot.
- Chromium's own sandbox is requested, not verified. With `chromium_sandbox: true` every
  launch asks for it and a host that cannot start it fails closed, but DlightRAG never
  inspects the renderer: a pool member started without `--unsafe` drops the request and
  launches Chromium with `--no-sandbox`, and `false` runs it so on purpose. The container
  and its network are the isolation boundary either way.
- A pool container serves one Run at a time by lease, not one Run in its lifetime, so a
  renderer compromise that outlives its browser can meet the next Run that leases the
  container. Because the server limits no clients, a connection of a holder whose lease
  expired, a worker that stalled rather than died, may still be open when the next Run
  leases the container, and the two browsers then share it until that connection ends.
- Rendered and captured content is the browser's assertion. A site can serve a
  browser what it does not serve a GET; a capture records state after interaction
  that its URL may not reproduce; and a script navigation during a Rendered Read
  renders where the page went, under the handle of where it started.
- A capture or a download whose URL carries a credential or signature parameter — a
  presigned download link, or a page reached from a verification link — would make
  that URL a citation identity. ADR 0005 keeps a signed URL private and cites its Resource
  Handle instead, and the same rule applies here. A download that a script generates has no
  public URL of its own.
- Page content is untrusted model context. A page can try to steer the Agent, and
  the browser gives it forms as well as URLs to act through; with an Agentspace, `upload`
  can send a file of it to a page. As with `bash`, the boundary is the deployment's egress,
  not a filter.
- The CAPTCHA boundary is a rule the model follows, not a mechanism that solves one: a bot
  filter's answer is detected and named as `blocked` or `verification_required` with the
  marker that named it, but a vision model could still read a check from a screenshot, and
  nothing here defeats a check.
- A headed browser clears one bot filter, not a reputation. A filter that answered the
  headless member with a block page and the headed member with the page still sees a
  datacentre proxy as the egress: a site that gates on the address rather than on the browser
  identity refuses both, and this decision neither rotates addresses nor paces requests.
- The headed member costs more memory than a headless one (measured on the development
  host: ~484 MiB idle against ~88 MiB, and ~661 MiB against ~145 MiB with one browser
  holding a blank page, most of it one 64 MiB Xvfb and a renderer that is not the
  headless shell). It is one member, capped by the same `mem_limit` as every other.
- The network facts were measured on Docker Desktop. A Linux Docker host is expected
  to behave the same and is measured before the deployment moves to one.
- The pool's size is the deployment-wide limit on Runs browsing at once, and a busy
  pool fails calls rather than queueing Runs.
