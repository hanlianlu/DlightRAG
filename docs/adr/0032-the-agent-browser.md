# ADR 0032 — The Agent Browser, Agent Accounts, and Agent Mailbox

**Domain**: Agent Harness, Context & Tools

## Status

Accepted and implemented. The Agent Browser operates as a deployment-owned Playwright container pool behind a Squid egress proxy, extending Web reading with Rendered Reads and interactive browsing, while Agent Accounts and an optional S3-backed Agent Mailbox enable agent-owned authenticated browsing without exposing passwords to model context or touching the owner's credentials.

## Context

Direct HTTP `read_resource(url)` ([ADR 0016](0016-one-run-resource-read-surface.md)) cannot handle JavaScript-rendered application shells, multi-step interactions (forms, pagination, downloads), or free sites gated behind account sign-up and email verification. Running Chromium inside the answering container would violate process confinement ([ADR 0122](0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)) and expose host-published services, while letting the model invent passwords or access the owner's personal email would leak secrets into transcripts, traces, and prompt-injection surfaces.

## Decision

### 1. Deployment-Owned Playwright Pool and Leasing

The Agent Browser is a deployment capability reached through `BrowserProvider` (`PooledBrowserProvider`, `adapters/agent_browser/pool.py`) — never inside the OpenSandbox process sandbox and never as a Personal MCP Connection ([ADR 0012](0012-personal-connections-and-hot-plug.md)):

- **Container pool, protocol pinned**: fixed `agent-browser-*` containers run a Playwright server; the Python
  package, pool image and npm versions are pinned in lockstep (checked by `verify_release_contract.py`), and
  `chromium_sandbox` (default on) fails closed rather than falling back to `--no-sandbox`.
- **PostgreSQL leasing, per-Run**: a Run leases one member on its own fencing lease, so heartbeats renew it and a
  finished or reclaimed Run frees it; idle leases release, and a saturated pool is a tool error, not a failed Run.
- **Per-Session contexts**: parent and Child Sessions get isolated contexts
  ([ADR 0019](0019-turn-accurate-forking-and-the-carry-point.md)); headed pool members are a separate subset used
  only for explicit headed navigation.
- **Fail-closed egress**: URLs are admitted first, and all traffic is then confined by deployment networking:
  each pool container is on its own internal network behind a Squid proxy that denies private and reserved
  ranges and admits only ports 80 and 443.

Sizes and settings are in [Operations](../operations.md#agent-browser-pool).

### 2. Four-Tier Reading, Rendered Reads, and the `browser` Tool

Reading escalates across four tiers: direct HTTP (always first), the hosted Extract chain, a **Rendered
Read** (only where the Model Bindings place the browser, or on explicit `rendered=true`,
[ADR 0127](0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md),
appended beside the direct snapshot and persisted for replay), and interactive `browser` actions.

- **One sequential `browser` tool**, never replayed: a recovered Run leases a fresh browser and settles in-flight
  calls as `outcome_unknown`.
- **Context vs. citable Resources**: page observations are bounded, untrusted non-Evidence context; a capture or
  download becomes a Resource of its own, never rebinding a URL's direct snapshot.
- **A screenshot is shown, not cited**: it is a Held Image ([ADR 0016](0016-one-run-resource-read-surface.md) §2),
  so the owner who asks to see a page is shown it, and a claim still quotes the page's text.
- **Anonymous and ephemeral**: contexts start empty and end with the Run; a CAPTCHA or human check stops the
  Agent, which never solves or outsources it.

The action list is in [Retrieval and Answer](../retrieval-answer.md#agent-browser).

### 3. Agent Accounts: Agent-Owned, Write-Only Sealed Credentials

Authenticated browsing uses accounts belonging strictly to the Agent, never the owner's personal credentials or PII:

- **Dual gate**: registration needs the deployment ceiling (`account_registration`) and the owner's switch,
  pinned at acceptance; turning it off leaves login and inbox working for existing accounts.
- **Passwords never reach the model**: the harness generates and fills them by element ref, and masks filled
  values in every tool output and mail, so they stay out of transcripts, traces, logs and UI.
- **Same registrable domain only**: `login` fills stored credentials into frames of the page's own domain.
- **Persistence and authority**: parent registrations persist per owner sealed under the deployment key ring
  (and fail closed without one); Child registrations live only for the Run, though Children may log in with the
  owner's accounts. Settings lists, toggles and removes accounts and never shows secrets.

### 4. Optional S3-Backed Agent Mailbox

- **Bucket contract**: deployment mail routing writes raw messages under `<prefix>/<recipient>/`, which the
  product only lists and reads per alias; there is no mail-vendor code
  ([Configuration](../configuration.md)).
- **Aliases and `inbox`**: an owner alias is derived per (owner, site), stable across key rotation, while Child
  registrations get random ones. `inbox` lists mail since the last register or login as untrusted context.

## Consequences & Boundaries

- **Operational bounds**: Pool size caps concurrent browsing Runs deployment-wide without introducing a cumulative browsing quota; Compose is the sole bundled pool deployment (`PooledBrowserProvider` accepts configured endpoints cleanly). `/health` reports configured status, endpoint count, and `chromium_sandbox` with zero I/O.
- **Accepted residuals**: Pool containers serve Runs sequentially rather than being destroyed per Run (a stalled expired lease can briefly share a container until its socket closes); headed members clear headless fingerprints (~484–661 MiB RAM) but share egress IP reputation; sign-up records are written on fill before site confirmation (recovered via reset flow); mail bucket retention belongs to the deployment; and passwords traverse the internal pool network inside Playwright WebSocket frames.
