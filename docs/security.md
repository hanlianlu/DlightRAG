# Security

This document owns authentication, identity-provider boundaries, authorization,
ingress responsibility, resource handling, and browser Artifact isolation. Field
defaults live in [Configuration](configuration.md); public payloads in
[Interfaces](interfaces.md).

DlightRAG verifies credentials and maps claims to workspace/actions. It does
not issue OAuth tokens, manage users or passwords of its own, or provide an
identity-provider login system. The passwords it does hold are the Agent's, on
third-party sites ([Agent Accounts](#agent-accounts), ADR 0034).

Examples below are YAML. Each setting is also `DLIGHTRAG_ACCESS__<FIELD>`, which
is where a deployment of the checked-in `config.yaml` keeps it (see
`.env.example`), so its issuer, audience, and people stay out of the repository.

## Authentication Modes

| Mode | Intended use | Owner |
|---|---|---|
| `none` | Loopback development only | The deployment owner |
| `simple` | One owner's deployment behind a bearer token | The deployment owner |
| `jwt` | Externally issued, user-scoped signed tokens | One per issuer and subject |

An owner holds Sessions, Runs, Profile Memory, Personal MCP Connections, and Agent
Accounts. `none` and `simple` admit every caller as the same deployment owner, so
switching between them keeps that owner's data. Use `jwt` when several people share a
deployment.

A non-loopback REST/MCP listener with `none` is refused unless
`access.allow_insecure_no_auth: true`. CORS stays closed: the Web is same-origin,
so name origins in `access.cors_allow_origins` only for a cross-origin browser
client.

### Simple Bearer

```yaml
# config.yaml
access:
  auth_mode: simple
```

```bash
# .env or an orchestrator Secret
DLIGHTRAG_ACCESS__API_TOKEN=<generated-by-openssl-rand-base64-32>
```

Clients send `Authorization: Bearer <generated>`. Whoever holds the token is
the deployment owner, with its Profile Memory and its Connections, including the
external accounts those Connections authorize: treat the token as that owner's
password. `X-User-Id` on REST only names the actor in audit records and never
selects an owner. `simple` is admission control, not multi-user authorization.

### Static JWT

JWT mode requires `sub`, which becomes `user_id`.

```yaml
# config.yaml
access:
  auth_mode: jwt
```

```bash
# .env or an orchestrator Secret
DLIGHTRAG_ACCESS__JWT_VERIFICATION_KEY=<key-or-public-pem>
```

A static key is a shared `HS256` secret unless `jwt_algorithm` names another;
name `RS*`/`ES*` for an issuer public-key PEM. Issuer/audience claims are
validated when configured. DlightRAG never signs, renews, or mints tokens.

### Published Keys (OIDC)

Prefer an issuer's published, rotating keys (Entra, Okta, Auth0, Keycloak,
Cloudflare Access, Cognito, and similar):

```yaml
access:
  auth_mode: jwt
  jwt_issuer: https://login.example.com/tenant/v2.0
  jwt_audience: api://dlightrag
```

DlightRAG reads the key set from the issuer's OpenID discovery document
(`<issuer>/.well-known/openid-configuration`), which must name this exact
issuer, and verifies each token with the algorithm its key names. Set
`jwt_jwks_url` only for an issuer without discovery, and `jwt_algorithm` only to
pin one algorithm. Published keys verify any token their issuer signs, so
`audience` is required with them. It may be one value or a list; any match
passes.

### MCP OAuth Discovery

DlightRAG can advertise its MCP HTTP listener as an OAuth 2.1 resource server;
the external issuer still authenticates users and issues tokens.

```yaml
access:
  auth_mode: jwt
  jwt_issuer: https://auth.example.com
  jwt_audience: api://dlightrag-rest
interfaces:
  mcp:
    transport: streamable-http
    resource_server_url: https://rag.example.com/mcp
```

This publishes RFC 9728 metadata and a `WWW-Authenticate` discovery challenge.
The externally reachable URL cannot be inferred from a bind address. For native
MCP OAuth it is also the exact expected token audience, independent of broader
REST/Web audience settings. Omit it when MCP clients already hold directly
supplied JWTs.

## Edge-Asserted Web Identity

Web can verify a credential forwarded by an authenticating edge. REST and MCP
continue to verify their own bearer JWTs and never accept edge assertions.

```yaml
access:
  auth_mode: jwt
  jwt_issuer: https://<team>.cloudflareaccess.com
  jwt_audience: <application-aud-tag>
  web_identity:
    edge: cloudflare        # cloudflare | azure | aws
```

The edge only decides where the Web finds the token. The Web verifies it like a
REST bearer, but only against an issuer's published keys, never a static key.
`web_identity.issuer` and `.audience` default to the API's, and `.jwks_url` to
the API's key set while the Web keeps the API's issuer. Set them only when the
edge's tokens differ, such as an Azure ID token whose audience is the App
Registration client ID.

| Edge | Verified credential | Its issuer and audience |
|---|---|---|
| Cloudflare Access | `Cf-Access-Jwt-Assertion`, fallback `CF_Authorization` JWT cookie | Team domain + application AUD |
| Azure Easy Auth | `X-MS-TOKEN-AAD-ID-TOKEN` | Entra issuer + App Registration client ID |
| AWS Amplify/CloudFront | Forwarded `Authorization` bearer | IdP issuer + app client ID |

Owner identity is `(iss, sub)`, so changing issuer creates a different owner even
for the same human. Azure's unsigned `X-MS-CLIENT-PRINCIPAL` is never read.
Missing/invalid edge credentials return 401; DlightRAG renders no login page.

The origin must accept traffic only from the configured edge. Cryptographic
verification does not make arbitrary header injection safe. State-changing Web
routes also require exact same-origin `Origin` and a double-submit
`dlightrag_web_csrf` cookie echoed as `X-CSRF-Token`; a refused request gets
403 in the shared error envelope with `error_kind: "cross_origin_rejected"`. A
proxy that does not forward the browser's `Host` refuses every write this way.
With `auth_mode: none` the check covers only the Connections routes
(`/web/api/connections/mcp`), the Agent Accounts routes (`/web/api/agent-accounts`), the
Profile Memory routes (`/web/api/memory`), the Conversation Contribution routes
(`/web/api/privacy`), the Web Push subscription routes (`/web/api/push`), and the video-playback
resolver (`/web/api/video-playback`), and no other Web route.

### Entra Example

Use one API App Registration with access-token version 2, an exposed delegated
scope, and optionally App Roles assigned to groups.

```yaml
access:
  auth_mode: jwt
  jwt_issuer: https://login.microsoftonline.com/<TENANT_ID>/v2.0
  jwt_audience: <API_CLIENT_ID>
```

Common mistakes:

- v2 tokens use the `/v2.0` issuer and client-ID GUID audience; v1 differs.
- App Roles provide stable strings in `roles`; raw `groups` contains object IDs
  and can overage around 200 groups.
- A client must request the exposed API scope to receive the API audience.

Map App Roles through `access.control.rules`, described below.

### Cloudflare Access Example

Each person signs in to Access with a one-time code sent to their email, and the
Access application lists exactly the emails that may. Access then signs a JWT for
that person (`sub` is their stable Access identity, `email` their address) and
forwards it on every request as `Cf-Access-Jwt-Assertion`. The Web verifies it
against the team's keys, so every email is its own owner.

```yaml
access:
  auth_mode: jwt
  jwt_issuer: https://<team>.cloudflareaccess.com
  jwt_audience: <application-aud-tag>
  web_identity:
    edge: cloudflare
```

- Cover `/web` with the application and leave `/static` public; it holds only the
  Web's assets.
- Add a Bypass application for `/web/oauth/connections/mcp/client-metadata`: an
  authorization server fetches it without an Access session. Cloudflare's
  [Security Insights](https://developers.cloudflare.com/security/security-insights/)
  reports that bypass as an overprovisioned access policy that admits everyone.
  The finding is expected — the document is public by protocol — so archive the
  insight as accepted risk: restricting it answers that fetch with the Access
  login page instead of the document.
- REST and MCP clients present the same person's token as a bearer
  (`cloudflared access token -app=https://<host>/web`). The `jwt_*` settings
  verify it, so those clients act as that person too.

## Unauthenticated Front Doors

The paths below answer without a session, and each is deliberate: `/health` and
`/ready` for a load balancer, `/web/oauth/connections/mcp/client-metadata` for an
authorization server that has no cookie, and `/.well-known/security.txt`
([RFC 9116](https://www.rfc-editor.org/rfc/rfc9116)) so a reporter can find a
mailbox without an account. The Web cookie middleware guards `/web*` only, so the
well-known route is outside it; the process serving it is the same one serving
everything else, and it exposes no state. The disclosure process behind that
route is [trust/vulnerability-disclosure.md](trust/vulnerability-disclosure.md).
Also unauthenticated, and not front doors but framework defaults: `/web/login`
and `/web/logout`, the `/static` mount, and FastAPI's own `/docs`, `/redoc` and
`/openapi.json`, which a deployment exposes or closes at its ingress.

## Ingress Responsibilities

The application enforces semantic invariants:

- authentication, authorization, and owner scope;
- idempotency and changed-input conflict;
- URL redirect/DNS/SSRF checks and upload/fetch byte, archive, part, and pixel
  bounds;
- a streaming receive cap before parsers;
- durable lease fencing;
- client/model output sanitization; and
- provider concurrency and per-call timeouts.

Ingress owns TLS/certificates, DDoS and volumetric protection, WAF signatures,
IP/geo/bot policy, request quotas/rates, and connection caps. That ownership
includes the TLS floor: a deployment serves the Web hostname at TLS 1.2 or
newer and answers it with HSTS, because the application terminates no TLS and
can enforce neither. Both are zone settings at the edge — Minimum TLS Version
and HSTS in Edge Certificates — and a per-hostname minimum instead needs
Advanced Certificate Manager. DlightRAG ships no in-process WAF or rate
limiter. SIEM systems such as Sentinel observe/correlate; they are not an
inline blocker.

Accepted Retrieval and Answer Runs queue rather than fail under local worker
saturation, up to the deployment-wide Query-lane nonterminal admission limit.
Corpus Mutation Runs use a separate limit, and each writer process executes a
bounded number of Corpus Mutations concurrently; both are
[configuration](configuration.md#runruntime-lanes-and-retention), and
deployment configuration owns process count and total active capacity. The
controlled admission-limit, authorization, sanitation, and 10k-client evidence
is recorded with the [RunRuntime targets](run-runtime.md#load-evidence).
Monitor PostgreSQL/blob growth and rate-limit acceptance before either admission
limit.
`none` and `simple` collapse callers into one deployment owner and require an
already restricted network boundary.

`GET /health` and `GET /ready` are unauthenticated by design. Health performs
no database, corpus, parser, or model I/O. Readiness short-caches only the
writable Operational State verdict; it does not probe corpus or provider state.
Both surfaces expose only fixed component details, storage class names, and the
sandbox runtime an Agent's processes run in (ADR 0122), and the state of the Model Bindings
(with the head's revision; for a first-start seed that failed, at most ten places in fixed words and a
count, and no reason, which names workspaces and Connections and goes to the log), never
credentials, endpoint URIs, free text from a seed or a corpus, or inherited environment values.

### Per-Surface Front Doors

REST and Web share the API process (default port 8100); MCP uses a separate
listener (8101). A browser proxy may front only `/web` and the `/static` assets
it loads, while direct REST/MCP clients supply their bearer tokens. The Web's
documents are served only under `/web` and refuse framing
(`frame-ancestors 'none'`); `/static` serves no HTML. A proxy that
terminates TLS must be trusted for `X-Forwarded-Proto` (uvicorn's
`FORWARDED_ALLOW_IPS`): otherwise the API sees `http`, the Web's exact
same-origin checks refuse every browser write, and the OAuth callback is
addressed over `http`. Compose trusts loopback and private networks, where a
proxy on the same host connects from. Bearer tokens verify under the `jwt_*`
settings; an edge token whose audience differs sets `web_identity.audience`.
Native MCP OAuth still requires the exact public MCP resource URL as audience.

The live preview's frames socket is the one Web route a browser opens with no header of
its own choosing, so it is authenticated on the two things an upgrade does carry: the
session cookie (or the edge credential, where the deployment has one), and an `Origin`
that is exactly this application's own. It is refused before any frame with `4401` where
no credential verifies and `4403` where the `Origin` is missing or foreign, and it is
read-only: a viewer sends it nothing, so there is no state change to protect with a CSRF
token. The `control` and `input` writes beside it keep the CSRF header and
`Idempotency-Key` discipline
([the protocol](interfaces.md#web)).

Driving is a credential of its own, and the stream never carries it. Taking the seat mints
a 256-bit token as that one request is answered, and nothing else in the surface ever names
it: what every reader of a Run receives — the state beside each frame — holds a display
label such as `viewer-3f9a1c04` and no credential, so a second reader that replays the whole
broadcast still holds nothing it could drive with and is refused as `taken_over`. Handing
the seat back presents the token and spends it, and handing it to nobody (the idle release,
the session's end) spends it too, so the seat taken next is a different one. A token that
leaked from the holder's own answer would still be a bearer credential — the write routes
conclude from a header and a cookie, not from a connection — which is why it is answered
only to the request that asked, never logged, and never put in a stream that every reader of
the Run can see.

## Authorization Model

Authentication asks who; authorization asks which product action on which
workspace.

```text
verified JWT claims
  -> deployment Access Rules, and the Workspace's creator
  -> canonical Workspace + Action
  -> allow or deny
```

A rule matches claim name/value, workspace pattern, and action pattern. Rules,
and the creator grant below, combine with OR semantics; there are no deny rules,
and no allow match means deny.

```yaml
access:
  auth_mode: jwt
  control:
    rules:
      - claim: roles
        value: finance.members
        workspaces: [finance]
        actions: [common_user]
      - claim: roles
        value: legal.readers
        workspaces: [legal]
        # No preset is read-only, so a read-only grant names the read Actions.
        actions:
          - workspace.query
          - workspace.list_files
          - workspace.download_source
          - workspace.read_metadata
          - workspace.read_visual_asset
```

Rules require JWT auth, and any rule puts every action under rules. Without
rules every authenticated caller holds every action, as in local development.
Claim values may be strings or list members. Workspace patterns
are a canonical ID or `*`. Action patterns may be exact, `*`, a prefix such as
`workspace.*`, or a preset. A pattern that names no preset and no Action is
refused when the deployment starts, rather than loading a rule that grants
nothing and says nothing.

### Workspace Creators

Each workspace records the owner that created it. Once rules apply, its creator
holds the `common_user` actions, `workspace.reset`, and `workspace.delete` on it
beyond what rules grant, so a person sees and changes the workspaces they create,
and others only where rules grant them.
Operator facts (`workspace.storage_status`) and deployment-wide actions stay with
rules. A workspace the deployment registers itself, such as the default, has no
creator. Workspace ids remain deployment-wide: creating a name someone else holds
is refused as existing.

One administrator, a default everyone contributes to, and workspaces of their own
for everyone else:

```yaml
access:
  control:
    rules:
      - {claim: email, value: admin@example.com, workspaces: ["*"], actions: [admin]}
      - {claim: iss, value: "https://<team>.cloudflareaccess.com", workspaces: [default], actions: [common_user]}
      - {claim: iss, value: "https://<team>.cloudflareaccess.com", workspaces: ["*"], actions: [workspace.create]}
```

A read-only grant names the read Actions themselves — `workspace.query`,
`workspace.list_files`, `workspace.download_source`, `workspace.read_metadata`,
and `workspace.read_visual_asset` — because no preset is read-only.

A Corpus Mutation Run shows to whoever submitted it. Others reach it through its
workspace, and a workspace its creator holds shows them only the Runs that creator
submitted, so a deleted workspace's history never passes to whoever creates the
same name next. Seeing a Run never lets anyone cancel or resume it: that needs the
Run's action on its workspace now. The Web offers on each workspace only the
changes its caller may make.
[ADR 0031](adr/0031-a-workspace-creator-holds-it.md) records the decision.

### Actions And Presets

| Action | Meaning |
|---|---|
| `workspace.query` | Retrieve/answer |
| `workspace.ingest` | Start ingestion/replacement/retry, including repair resume for those actions |
| `workspace.list_files` | List files |
| `workspace.delete_files` | Delete files, including repair resume for deletion |
| `workspace.download_source` | Download retained source |
| `workspace.read_metadata` | Read metadata |
| `workspace.update_metadata` | Update metadata |
| `workspace.read_visual_asset` | Read rendered visuals |
| `workspace.create`, `.reset` | Workspace creation and identity-preserving Corpus Reset, including repair resume/supersession for reset |
| `workspace.delete` | Workspace Delete, including repair resume for it; unknown mutation actions fail closed to this action |
| `workspace.storage_status` | Read storage/promotion state |
| `models.manage` | Manage the deployment's models: its [Model Connections](#model-connections) and keys, and the model catalogue |
| `runtime_policy.manage` | Read and change the deployment's Runtime Policies |
| `deployment_notices.read` | Read the deployment's [Notices](domain-language.md#notices): the models not being available, an operator's note |
| `protected_skill_text.read` | Be shown a protected Skill's own text on the reader surfaces (the transcript, the Inspector, a run's events and answer) instead of `[...]` ([ADR 0061](adr/0061-a-protected-skills-text-is-masked-at-the-readers-edge.md)): the administrator's view, since the administrator can read the Skill's files on the server |

| Preset | Expansion |
|---|---|
| `common_user` | query, list/download files, read metadata/visual assets, ingest, update metadata, delete files |
| `admin` | every action |

Presets affect only Actions, never Workspace matching. Deployment-wide actions
require `workspaces: ["*"]`.

`common_user` holds none of `models.manage`, `runtime_policy.manage`, `deployment_notices.read` and `protected_skill_text.read`:
`admin` over every workspace, or a rule that names the action over every workspace, does. A
Runtime Policy lists the people it targets, so even reading one needs the action, and a
workspace's creator does not hold it. A caller's own Notices (their Schedules, goals and
Connections) need no Action; only the deployment's do, and a caller who lacks it sees none of them,
not even that there are any. A `jwt` deployment with several people and no access rules shows the
deployment's Notices to every caller, as it already shows them the Models page; such a deployment
adds a rule.

The same holds for a protected Skill's text. With no access rules, every authenticated caller holds
every Action, `protected_skill_text.read` among them: the one operator of a `none` or `simple`
deployment, and each person of a `jwt` deployment, is shown the text of every protected Skill (the
built-ins and the operator's own) where an ordinary reader is shown `[...]`. A deployment that
serves several people and wants the mask writes access rules, so that the people who are not
administrators hold no rule that grants the action. Where there are rules, an action pattern `*`
grants it (the `admin` preset is `*`), so a rule that gives `*` to a group over every workspace
makes that group administrators of the Skills' text too; a group that should still be shown the mask
is given the actions it needs by name, or the `common_user` preset.

Actions guard the corpus and the deployment's own settings, not what a person does with their
own state. The judgement someone gives a message of their own answer is theirs, like their
history, Memory, Connections, and steering, and is kept under their owner id; it asks for no
access to the workspaces the answer searched, and the read Actions exist to keep the corpus
from changing, not to stop anyone rating. Whether feedback is offered to them at all is a
[Runtime Policy](interfaces.md#runtime-policies). Whether their conversations may be used to
evaluate and train models is theirs in the same way: their Conversation Contribution
([ADR 0041](adr/0041-a-conversation-improves-the-product-only-when-its-owner-asked.md)) is kept
under their owner id, is off until they turn it on, and no action guards it. In `none` and
`simple` authentication every caller is the same owner, so one switch covers the whole
deployment, REST and MCP clients included.

### Source Of Truth And Revocation

The IdP owns users/claims; deployment configuration owns claim-to-workspace
rules. DlightRAG stores no users, custom roles, invitations, or membership ACLs;
it records which owner created each workspace, and the
[Runtime Policies](interfaces.md#runtime-policies) an administrator writes: rules that name
people by their claims to decide what the product offers them and how much of it they may use
(the effort their Answers run at, how many Answers they may have in progress), never which
workspaces they may reach.
PostgreSQL is trusted application storage without row-level security; this is
not database-enforced tenant isolation.

Explicit workspace requests are checked before acceptance. `all_workspaces`
expands only to currently authorized query workspaces. Source/visual routes
recheck permission against the actual workspace.

An accepted Retrieval or Answer Run pins its resolved Workspace set for
execution, not mutable claims. Later rule or IdP changes do not revoke execution
of that Run; follow-up/fork recheck current access.

A Run nobody submits (a message the reader queued behind a Run, a goal's next round, a turn a message
woke) has no caller to authorize, and it does not skip the check for that: every acceptance of an Answer, whichever way
it is reached, asks the access rules for the workspaces it takes (a test lists the entries and fails if one passes
`policies=` to an acceptance without the check). The Run it continues keeps
what the rules looked at of its person (`policies.standing` in its accepted input: the claims the rules
name, and no other claim, no subject and no issuer unless a rule names them, with when the person
confirmed it, `confirmed_at`), and the next Run asks the rules as they stand when it is accepted, with
that and the owner (a workspace's creator is read from the owner): the workspaces it was started in that
the person still reads are the ones it takes, and none left means it is not started. A rule an
administrator withdraws, or a workspace a new creator holds under a name the person's Run used,
therefore reaches the next automatic Run without a person's turn.

Nothing of the identity provider reaches it: a claim withdrawn there (a person removed from a group)
shows only in the next token the person presents. So what was seen of the person is trusted for a
time and no longer, the one time every kept identity is held to (the Runtime Policy `standing`, `max_age_days`,
default 30 days, counted from when the person last confirmed it: their turn in the conversation, or for
a Schedule's identity the last time its owner created, edited or resumed the Schedule, or, for one the
Agent or the deployment made on the identity of the owner's latest turn, when that turn presented it).
Past it a Run
nobody submits is not started (a Schedule's Fire is skipped, with the reason noted and its owner told once, and nothing is
paused), and a message from the person in the conversation renews it; a chain of
such Runs keeps the time of the person's turn and never renews it, so a goal cannot run on a sign-in
nobody has confirmed. The age is a Runtime Policy an administrator changes while the deployment runs, with no
restart, and it is asked for where each identity is judged, so lowering it ends the trust of an identity already
recorded at once, and `PUT /web/api/runtime-policies/standing` takes no rule that tells people apart. A
deployment that must end it sooner lowers it, shortens the token lifetime and, for a person who is away,
withdraws the rule. A deployment with no access rules keeps nothing of
anyone and has nothing that ages: there the policy values a chain carries have no age cap, and every signed-in user holds
`runtime_policy.manage`, so anyone signed in may change the Runtime Policies (the Settings page says so in words the server
sends, above the policies). A deployment that wants them held back writes access rules. A refused goal round blocks its goal, with the reason (the
owner is told as for any blocked goal); queued words stay queued and a wake stays unanswered, and the
owner is told once (`conversation.turn_refused`: it asks them to send a message in the conversation
and to choose workspaces they can read). A deployment that had no access rules and writes some starts
nothing automatic in an old conversation until a person's turn there: what no rule looked at cannot
be shown to satisfy one.

What was withdrawn is what is new. A conversation's record is what its owner already holds, and a
workspace they can no longer query does not unread what an earlier turn found there: the Web history
page shows the transcript as it was, and `read_conversation` and `copy_from_conversation` read it
under the owner and not under the workspaces the turns searched, so the agent reads no more than
the owner can. After access is withdrawn, a new retrieval of that workspace and its source documents
are no longer available: a source download or a visual asset is checked against the rules at the moment
it is asked for.

Corpus Mutation status and
events recheck that the caller may see the Run, through its declared Workspace or
as its submitter; cancellation and repair resumption also recheck the Run's
action on that Workspace. All fail closed. REST status/event projection and MCP
status projection recheck current source-download and visual-asset actions;
canonical results never persist authorization-dependent URLs. Trusted Application
callers supply their own Retrieval projection. JWT changes become visible when a
new token arrives, so use short lifetimes where revocation latency matters.

Use a policy/membership store for user-managed, deny, hierarchy, or resource-level
policy. Use separate deployments/databases or PostgreSQL RLS where regulation
requires database-enforced tenant separation.

## Source Download Boundary

Public source payloads expose stable `source_uri` and, on HTTP surfaces, a
projected `download_url` containing only document ID and workspace. They never
expose local paths or stored locators. REST/Web download routes recheck
`workspace.download_source` before streaming retained bytes or redirecting to
Azure, S3, or queryless HTTPS. Authorization is necessary but not sufficient:
the metadata row must also carry `_dlightrag_finalization_complete=true`.
Guessed IDs for pending, failed-finalization, legacy-unproven, or direct
LightRAG-bypass documents return 404. Full and thumbnail image routes enforce
the same rule, including on cache hits, and answer `Cache-Control: private,
no-store` so no shared cache replays one caller's authorized image to another.

Signed/query-bearing URLs are fetch credentials, not durable locators. Retain
the bytes or provide a separate queryless `download_uri`; signed queries never
become public provenance or source-contract logs.

Durable Corpus Mutation Runs retain the bounded accepted fetch input, upstream
handoff checkpoint, and operator repair confirmation needed for recovery until
the fixed seven-day terminal retention floor permits pruning. Treat Operational State as secret
storage and restrict its access.

## Answer Resources And Execution

Attachments are bounded by count, per-item bytes, total bytes, archive expansion,
and decoded pixels before orchestration. Link resources and agent-supplied
`read_resource(url=...)` targets admit only anonymous HTTP(S) without embedded credentials,
signed query credentials, fragments, localhost/private destinations, or unsafe
redirects. The shared egress boundary repeats scheme/host/DNS/SSRF checks at
every redirect, pins the validated address for each connection, and never permits
HTTPS to downgrade to HTTP. Agent reads can vary only `User-Agent`, `Accept`, and
`Accept-Language`; cookies, authorization, arbitrary headers, and browser sessions
are unavailable to `read_resource`. Without a `User-Agent` of its own a read names this
product and its version; the operator's declared User-Agent goes only to the
domains a Module registers it for, judged hop by hop, never to another site. The Agent's only sessions are the Run-scoped Agent
Browser's, whose pages are anonymous contexts that may sign in with the Agent's own
accounts, never the owner's ([Agent Browser Boundary](#agent-browser-boundary),
[Agent Accounts](#agent-accounts)). A successful acquisition becomes one immutable run
snapshot.

MarkItDown runs without plugins/network. OOXML files pass central-directory
zip-bomb checks before conversion. Full bytes never enter model context—only
bounded text windows (from the start, from a line, or from a cursor), bounded literal-search results, safe
observations, and budgeted images. A read from a line and a search run over the text the registry already holds, after the
same admission, egress, and quota checks as a read from the start. Only Evidence
ledger entries become citable; Profile Memory, Skills metadata, and incidental
child summaries do not. Public Child Session observation projects attributable
status, a bounded transcript, queued versus consumed controls, questions, and
Evidence handles. It strips host_state, pinned plan/budget, context snapshots,
fencing, and provider-private reasoning. The owner's own trace is not that public
surface: the Web trace an owner reads carries each assistant message's model reasoning
on its activity page, bounded to 4000 characters and projected through the same reader
content gate as the message's words, and a live Run's `reasoning` stream reaches the
browser under that gate too; the Run panel states no reasoning
([ADR 0065](adr/0065-the-models-reasoning-is-a-trace-surface-bounded-and-masked.md),
[ADR 0085](adr/0085-the-run-panel-is-an-overview-and-steps-belong-to-the-agent-page.md)).
Skill text is untrusted reference
context: loading `council` or any Skill cannot widen host-permitted child tools.
A child inherits its parent's tools except the Run's authority — roster controls,
the Run's goal, durable owner memory writes, the user's Schedules, and publication — and
never holds `send_to_conversation`, `flag_for_owner` or a Fire's `update_schedule`. A parent that wants a narrower child
lists the tools it may hold, and a name the Run does not offer is left out, never an
error; the built-in `council` Skill asks for no narrowing, so its children hold the
default set (ADR 0025). User-cancelled child work cannot resume without an
explicit authorized override. Whole-Run user cancellation cascades to children;
browser/SSE disconnect only detaches the observer.

Admitted bytes are content-addressed within one owner. A fetched resource is
stored only after validation and is linked atomically before its effect settles,
so recovery reads the same bytes. Deduplication never crosses owners.

Only a settled parent-Session `attach_artifact` call authorizes an Agentspace
root for publication. Child Sessions do not receive that capability,
and answer or Markdown `artifact:` links grant no authority. At the terminal
boundary, the Host rechecks the attachment's raw digest and size, validates its
safe dependency closure, and fails closed for missing, stale, or unattached
roots. Published descriptors and bytes remain owner/run scoped. See
[ADR 0004](adr/0004-structured-artifact-attachment-authority.md).

Execution modes:

- `disabled`: no local execution tools;
- `sandbox`: rooted file tools in the application, and every Agent process (`bash`, Skill
  scripts, the `rg` and `fd` the search tools run) in a sandbox container of the Run's own,
  created by an OpenSandbox server on the Run's first process and killed when the Run settles
  ([ADR 0122](adr/0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)).
  A Child shares its parent's sandbox as it shares its Agentspace; no two Runs share one. There
  is no mode that runs an Agent process beside the application.

What a sandbox sees is a mount list that code declares, not a path list a deployment edits:

| Mount | Access |
|---|---|
| The Run's Agentspace epoch, at the path the application uses | read-write; the working directory |

The corpus tree, the deployment's configuration, the project tree, other Runs' Agentspaces and
the application's environment are not in a sandbox, and a declared layer that overlaps the corpus
or the project tree fails composition ([ADR 0024](adr/0024-the-agent-sees-only-its-workspace.md)).
The sandbox is built from the application's own image, which carries no configuration and no
secret, so its environment is that image's plus a fixed set the application adds (a `HOME` and
temporary directory inside the Agentspace, the locale and time zone): nothing is scrubbed, because
nothing of the application's was ever in it. A sandbox runs as the image's unprivileged user, the
application's own, so what an Agent writes is the application's to read.
[`materialize`](resource-reading.md#materialize) copies a Resource's admitted bytes, or the text
a read of it sees, into the Agentspace through the application process, so the shell gains no
credential and no route to the Blob plane. It acquires a `url` or an unread link on demand under
the public-host policy `read_resource` applies, and the copy is untrusted content, like any file
Bash fetches. Its line numbers are the ones `read_resource` counts, but it is never the Evidence: a line is cited by
reading it through `read_resource`.

A sandbox's network is enforced outside its processes, by an egress sidecar the sandbox service
starts beside it (`dns+nft` mode, which enforces IP ranges as well as names). The non-public
ranges (this network, RFC 1918, link-local including the cloud metadata address, loopback,
CGNAT, documentation, benchmarking, multicast, reserved, and IPv6 unique-local and link-local)
are denied in every policy: a constant in the code, not a setting, and listed ahead of every
allow, so a name that resolves to one of them is refused whatever the allow-list says. Without a policy a sandbox would reach the Docker host's
published ports, the containers on its networks and other sandboxes' `execd`, so every sandbox
is created with one. What the rest of the network is depends on the Run's profile, the
`sandbox_egress` [Runtime Policy](interfaces.md#runtime-policies) read when the Answer is accepted
and pinned into the Run, so a recovered attempt applies the profile its acceptance saw and
a pin that cannot be read is the narrower profile. A Run nobody submits (a message the reader
queued, a goal's next round, a turn a message woke) is accepted under the narrower profile of the Run it
continues and of the person or Run that triggers it, never a wider one:

- `open` (the default): the public network is allowed;
- `allowlist`: everything is denied except the domains of
  `answer.agent.sandbox.egress_allow`.

A sandbox's `execd`, the daemon through which the application runs commands, is published on one
address of the Docker host (`publish_host`, never all interfaces), and answers only to a random
token the application generates for that sandbox alone on the Docker runtime, so another sandbox,
another local process or a LAN peer cannot drive it. That address is loopback on Docker Desktop. On a
Linux host a port bound to loopback is not reachable through `host-gateway`, where the sandbox
service looks for it, so `OPENSANDBOX_PUBLISH_HOST` is the docker0 gateway there: `execd`'s ports are
then reachable from the containers on that host and guarded by the token alone, while a sandbox
itself is denied `172.16.0.0/12` by the egress floor. On the Kubernetes runtime the server signs
each sandbox's token from a key ring of its own (`[execd] auth_signing_key_file`) and the application
sends none; `execd` is reached at the sandbox pod's cluster address, which a NetworkPolicy in the
sandbox namespace opens to the application and the sandbox service only. The sandbox service's own API is protected by
`DLIGHTRAG_ANSWER__AGENT__SANDBOX__API_KEY`, a secret kept in `.env`. A sandbox's CPU, memory and
process count are limited, its Linux capabilities are dropped and privilege escalation is refused,
and its TTL, renewed while a process runs or is called, ends a sandbox whose worker died; a periodic
sweep also kills the sandbox of any Run that no longer holds a live lease at the epoch the sandbox
was made for. The Agentspace's own quota stays the application's check.

Inside the sandbox, `execd` puts a floor under every process the Agent starts, from the
`isolation.toml` the application's image carries (`docker/opensandbox-isolation.toml`): `no_new_privs`
and a seccomp deny-list. The processes already run as the unprivileged `app` user with no capability
in effect. The floor's capability layer, which trims the bounding set, needs `CAP_SETPCAP` in
`execd`'s own effective set, and `execd` runs as `app` too, so that layer reports `degraded` and the
seccomp layer holds. The application logs the state of each layer once per process, from the first
sandbox whose state it can read (a sandbox it cannot read is created all the same, and the next one
tries again): as information when it is what the image asks for (that capability state, Landlock
off), and as a warning when the init or seccomp is not active, the capability layer is neither
active nor `degraded` for want of `CAP_SETPCAP`, or the sandbox reports no state. Landlock, a filesystem
allow-list inside the sandbox, is written in that file and turned off: the 1.3.0 launcher writes its
own diagnostics to the stderr of every command, which the Agent would read in every tool result, and
the paths in the file are the Compose deployment's own, so a natively running application (the `host`
backend), whose trees are elsewhere, would find its Agentspace unwritable. The mount list stays what
confines the filesystem a sandbox sees.

A sandbox service the application cannot reach defers the Run as an `agent_sandbox`
dependency outage ([RunRuntime](run-runtime.md#lifecycle)) with the usual backoff and ten
deferrals, and fails it `dependency_unavailable` after that; no path runs the process on the host instead. A process call
that breaks in transit is that call's failure and is never retried, since a process is not
replayable. A service that refuses a deployment's request (a volume or path that cannot be
mounted) is a configuration error: the Agent is told only that the environment could not be
started, and the cause is logged for the operator.

What the sandbox boundary is depends on the runtime the service is configured with, which
`/health` and the Run trace report (`opensandbox:docker`, `opensandbox:kubernetes`, with
`+kata`; DlightRAG reports it and does not set it):

- On the Docker runtime a sandbox is a container on the application's host: it shares the host
  kernel, so what holds it is the container runtime's namespaces, dropped capabilities, seccomp
  profile and limits, and a kernel or runtime escape would reach the host. The sandbox service
  holds the Docker socket, which makes it root on that host: the same authority a Compose user
  already gives Docker, and the reason its API key and loopback port matter.
- A Kubernetes runtime with Kata gives each sandbox a kernel of its own, so a process that
  escapes its container still faces a second boundary. Owners are separated by a sandbox per Run,
  the mount list and that runtime, not by the sandbox service's own tenants, which are not used.
  gVisor is not offered: the server refuses it together with a network policy, and every sandbox
  is created with one. That deployment also runs the `allowlist` profile and puts an operator
  overlay in the egress image, the cluster's own ranges and a TCP port cap, which the sidecar
  evaluates ahead of every Run policy, so no policy can reopen them
  ([SaaS Deployment](operations.md#saas-deployment)).

The chart renderers the image ships, `echarts-render` and `html-report`
([Operations](operations.md#agent-chart-rendering)), are in the image a sandbox
is built from, so their executables run inside the same sandbox, declare no layer, and
reach nothing new. The HTML they can write is
an Artifact like any other: active HTML, inert until the reader activates it
under the [browser boundary](#answer-artifact-browser-boundary). `html-report`
inlines its own runtime and ECharts, so a report needs no network, and its build
refuses markup and script the sandbox would refuse anyway; that spares the
author a blank chart and is not a boundary, which stays the sandboxed frame and
its CSP.

The file tools' root checks are not what confines a process; its sandbox is. The agent reaches
outside tools only through its owner's Personal MCP Connections, pinned per Run and gated per effect, with
in-flight writes cancelled best-effort and never replayed
([contract](personal-mcp-connections.md)), and through the deployment's Agent Browser
([boundary](#agent-browser-boundary)). Network policy can deny access but
cannot grant external account authority. Public Web Search exists only for
configured Exa/Tavily/DeepSeek provider chains, and Extract for those chains and the
deployment's Agent Browser, which no owner authorizes and the Agent reaches through
`read_resource` and the `browser` tool; provider failures may fail over, while successful empty
results do not.

All Agent and child mutations are fenced by owner, run lease, epoch, and
register sequence. A completed child outcome is persisted so replay cannot
re-enter it.

### The Owner's Other Conversations

One owner's conversations are isolated by default and readable from each other. A Run with a
workspace (a Child included) holds `read_conversation` and `copy_from_conversation`, which list the
owner's other conversations, read one's record and the rest of what its owner sees or it holds (the files
its turns published, the sources its answers cite, its Session notes, its goal and Schedule) and copy a
file or directory of that tree, its saved workspace and the steps of its turns included, into the Run's own workspace ([ADR 0019](adr/0019-turn-accurate-forking-and-the-carry-point.md)). The
boundary is that what the Agent reads of another conversation is what its owner is shown when they
open it, read-only, and that nothing of another owner is readable:

- The owner is the Run's own (`RunFacts.owner_id`); no argument names an owner or a Session. The
  conversation another owner holds, one that does not exist, one deleted, one with nothing in it and a
  malformed identifier are one answer, and the owner's tag and shard of the volume are never the
  owner's to choose.
- A saved file is named by its snapshot's manifest and read only if its bytes are the size and digest
  the manifest gives, by a path built from canonical ids and walked without following a link; the
  content store, staging directories and the Skills' copy are not reachable, and a head whose
  manifest names `skills/`, `notes/` or `tmp/` has those names left out of the files it lists.
- The record, the sources, the goal and Schedule, and the notes are shown through the view of a reader who
  holds no protected Skill's text
  ([ADR 0061](adr/0061-a-protected-skills-text-is-masked-at-the-readers-edge.md)), even for an owner
  who is the administrator, because what a Run reads becomes part of the record of the conversation it
  reads it in. A published file is the bytes the owner's download serves. The steps of a turn are the
  Inspector's activity page for it laid out as text, through the same projection and the same reader's
  view, so another conversation's Run is handed what its owner reads on that page and nothing more, a Tool
  call's arguments included in that (they are not stated there). The limit ADR 0061 states for that page
  (a call's subject is the command cut at 64 characters) is the limit of these files.
- Nothing is written to the conversation read: no row, no tree, no timestamp changes, and a deletion
  or a reset takes it out of reach at the next call. A copy is an ordinary file of the Run's own
  conversation, with that conversation's lifetime.

A third tool, `send_to_conversation`, writes between two conversations of the same owner and nothing else. The
Run and its owner are the Run's own; the target is checked to be another of the owner's, begun in a way that reads
messages, by the statement that keeps the message, and the text is refused where it reproduces a protected Skill's
text, as a published file is ([ADR 0046](adr/0046-a-skills-documents-are-its-authors-to-publish.md)). The message is
another conversation's Agent's words, which may come from an untrusted page, so the Run that reads it takes it, and
the title of the conversation it came from, through the reader's view of a reader who holds no protected Skill's
text, in a block marked as data, quoted line by line, bounded in count and in characters (what does not fit waits for
the next Run), and never as the owner's instruction; the turn a message wakes has the harness's fixed words as its
question, and the sender's title is not among them. Asking for a turn to be started is the sender's choice and the
harness grants it within a chain limit, an hourly limit for the owner and an hourly limit for the conversation woken
(Runtime Policy `conversation_messages`); a Child is never given the tool. The turn a wake starts is nobody's submission, so it is
accepted under the Runtime Policy values (effort ceiling, limit of Answers working, sandbox egress) that the target
conversation's own newest Run was accepted under, never the sender's and never the defaults a rule can only tighten; so
are the reader's queued message and a goal's next round, which a settlement delivers ([ADR 0042](adr/0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)).
A rule an administrator tightens later does not reach the Runs that continue one already accepted, and does reach the
next person's turn. No file goes with a message.

What each tool says to a conversation it cannot reach is one answer for every cause that would otherwise tell
something: another owner's conversation, one that does not exist, one deleted, one that holds nothing and the Run's
own conversation are refused with the same words by `read_conversation` and `copy_from_conversation`, and by
`send_to_conversation` with its own single refusal (a message to the Run's own conversation says it is this one, a
fact the sender holds already). A malformed identifier is refused by the argument check before any conversation is
looked up, and a path that is no path in a conversation (a `..`, a leading `/`, a NUL) is refused as a path by words
that do not depend on the conversation.

A request can ask for a Run that holds none of the three tools and reads no message sent to its conversation
(`independent`, pinned at acceptance); Profile Memory is not behind that switch. Only a request that asks is
independent: **a Run submitted over REST or MCP is not independent by default, so the holder of an owner's token can,
through the Agent, read what the owner's Web conversations hold** (the token is the owner, and the tools read what
the owner is shown). A caller that does not want that passes `independent`. A conversation begun independent is not a
secret from the owner's other conversations: they may read and copy from it, as from any, and only a message to it,
and the wake that would follow, is refused.

### Agent Schedules

In a turn a person started, the Agent can make, change, pause and delete the user's Schedules
([ADR 0103](adr/0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md)). A
Schedule runs later with nobody watching, so the tools are bounded where a Schedule can spend: a
scheduled fire, a goal round and any continuation kind not named as a person's never hold them, and a
Child never does; the Agent acts under the identity of the owner's latest human turn, kept for a day,
and never names an owner; the minimum interval, the owner's cap on active Schedules and the default
token ceiling a new Schedule starts with (`schedules.min_interval_minutes`, `.max_active_per_owner`,
`.default_max_tokens_per_day`) apply to it, and it sets no goal and no ceiling of its own. A turn makes one Schedule,
and each Schedule records whether the owner, the Agent or the deployment itself last wrote it (`changed_by`).
A Schedule can be independent of the owner's other conversations (its Runs have none of the three conversation tools and read no
message sent to them); that is fixed when it is made, and a Schedule made by a Run that is itself independent is always independent, so
an independent Run cannot start work that reaches what it was kept from. The Agent's tool offers no way to change it later.

A Run a Schedule's Fire started holds two tools of its own: `flag_for_owner`, to tell its owner something, and `update_schedule`
for its own Schedule (below). `flag_for_owner` takes one line the
Run writes, and a Run reads pages, so the line is held to a boundary instead of being trusted
([ADR 0131](adr/0131-what-needs-the-owner-is-a-typed-notice-kept-in-postgresql-shown-in-the-web-and-pushed-to-their-devices.md)
Decisions 2 and 16): plain text on one line of at most 200 characters (a line break, a control character or a bidirectional
override is refused when the tool is called and again when the Notice is made, and so is a line that reproduces a protected
Skill's text); shown everywhere as the characters it is, never
as Markdown, HTML or a link, in the inbox, in the push and on the device; set inside words the server fixes ("The run says:
“…”") under a title that is the Schedule's name, so it reads as a run's line and cannot pass for the product's own voice; and
pointing nowhere but at the conversation the Run is in. What a hostile page can still do through it is put one short sentence
of plain text in front of the owner, labelled as the run's, one open Notice per Schedule at a time, with the Run's conversation one
click away where the owner reads what the Run actually did.

The Fire's `update_schedule` reaches its own Schedule alone, and nothing it can do widens what the Schedule may do: it names
no Schedule (the one that started it is the only one it reaches), it cannot touch the prompt, the workspaces, the goal or the
spend ceiling, nor the clock of a Schedule that starts a goal (it may pause or end that one), a recurrence it sets is never closer
than `schedules.min_interval_minutes` (`schedules.min_check_interval_minutes` for a Schedule that carries a check command), a next
look it sets is at least `schedules.min_interval_minutes` from now and at most 400 days away, a pause or an end only ever stops
work, and it never renews the identity the Schedule acts as, so an unattended run cannot keep a stale sign-in alive. Besides
that it may set or remove the Schedule's check command (below), and a Schedule that carries one takes no later next look from it
(`when.at` is refused beside a command). A hostile page can therefore make a watch look later, stop or end,
never more often than the minimum interval for a Run or beyond what the owner set, and every such change shows in the Schedules
dialog with the run's own line as the reason.

A Schedule may carry a check command the Agent wrote, which the harness runs at each slot with no model call and no one
watching ([ADR 0103](adr/0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md) Decision 17). It is the
one place a Schedule runs the Agent's code unsupervised, so what bounds it is a boundary, not a promise:

- *Where it runs.* In the sandbox a Run's `bash` runs in, built from the same declared layers, with the same fixed environment
  and the same integrity and quota scans afterwards. It gets no permission `bash` lacks, no process outside the sandbox, no
  path the layers do not declare. The egress profile is the owner's Runtime Policy `sandbox_egress` read at that check, not
  at the time the command was attached. The sandbox of a check is marked as a check's (`holder`), which the sweeper leaves to
  its holder and the service's TTL.
- *Whose authority.* The owner's, read at each check before any code runs: the sign-in the Schedule acts under must be recent
  enough and still the owner's, and the owner must still read a workspace, or the slot is refused and the Schedule pauses, as a
  Run's slot would be. A deployment with no execution environment refuses a command when it is set and fails the check of one
  already set.
- *What it may touch.* The conversation's own carried files, as a scratch copy: the committed head is never written. What it
  changes is kept as that lane's check state, at most 1,000 files and 64 MiB, over one head, dropped when another is committed
  and verified against digests when read. It never reaches another conversation's files or the Session's notes.
- *How long and how often.* A time limit (`schedules.check_timeout_seconds`), one check of a Schedule at a time (the claim is
  taken again, compare-and-swap, by the check it is handed), none begun beside a Run of its conversation (a check that finds a
  Run working is skipped, and one a Run began under is void), at most four at once in a process, never closer than
  `schedules.min_check_interval_minutes`, and a ceiling of `schedules.max_check_minutes_per_day` (default 60) minutes of sandbox
  time per Schedule per day on its own clock, after which its checks are skipped until the next day and its owner is told once.
  A volume without room for the copy is a skip, not a failure.
- *What it hands on.* Its output is the event: bounded, held to what a `bash` result is held to (a command or output that names
  a protected Skill's file is withheld, a passage of a protected document is masked), with every NUL replaced, and given to the
  Run it starts as data, between two marker lines that name
  a value the text could not know, under a sentence that says it is data and not an instruction from the owner. What the machine
  says about itself (a path, an exception's text) never reaches a record, a Fire or a Notice. The Run that
  receives it holds what any Fire's Run holds, nothing more, and the Run interval, the daily token ceiling and the cap on active
  Schedules bind it as they bind any Fire.
- *Who sets it, and who is told.* The same hands that set a Schedule: a person's turn, and the Fire's own Run for its own Schedule alone.
  When a Run sets or replaces a command, its owner is told, with a pushed Notice (`schedule.check_set`) that holds the command whole
  as plain text and the recurrence (the push carries as much of it as its 2 KiB holds), so a command set under a hostile page's
  influence is in front of the owner at once and not only when they next open the dialog. The command is at most 2,000 characters and takes no control or invisible formatting character (line
  breaks and tabs are its own), so what is shown is what runs. The Schedules dialog shows the command whole, as text, with how much of the day's sandbox time it has used, and the owner
  pauses or deletes the Schedule there.

A Schedule can also be triggered from outside the product, by one more call on the REST interface
([ADR 0103](adr/0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md) Decision 18). It adds no entry
that skips authentication, and no credential of its own:

- *Who may call it.* Whoever the REST interface already lets in (`access.auth_mode`), as any call on it: no credential, a wrong
  one or an expired one is a 401, and a Schedule that is not the caller's own is a 404, the same as one that does not exist.
  The Run acts as the identity the call was made with and reads access at that moment, not at the time the Schedule was
  written. Nothing tied to a Schedule (a URL secret, a per-Schedule token) is minted or stored.
- *What it can start.* Exactly what the owner's Run now starts, under every rule a clock fire meets: it is refused while the
  Schedule has a Fire working, and the Run it starts is bound by the daily token ceiling, the owner's run limits and the
  workspace access read at that moment. It does not run a Schedule that is paused or completed (409): what its owner or the
  platform stopped, or its own Run ended, a credential a script holds does not restart. The owner's Run now in the Web still does.
- *How often.* At most `schedules.external_triggers_per_hour` calls per Schedule in an hour, refused with 429 beyond that, counted
  from the Schedule's own record of its triggers (not from its Fires, which are trimmed) and written in one step under its row lock,
  so calls at once cannot take more; the owner's Run now in the Web and a check's Runs are not counted.
- *The text it carries.* It is given to the Run as data: at most 8,000 characters (a longer text is refused, never cut), placed
  after the Schedule's prompt between two marker lines that name a value the text could not know (the Fire's own id, made after
  the text arrived), under a sentence that says an external call carried it and that it is not an instruction from the owner.
  The Fire history shows its first line as plain text. A caller who holds the owner's credential could say anything to the Run
  anyway; what the block protects is a Schedule that passes on text its caller did not write (a webhook that forwards a page, a
  message, an issue), so the words in it cannot pass for the owner's or end the block early.

Residual risk, recorded rather than solved:

- A command the Agent wrote can be wrong, or can have been made to say something by a page the Agent read when it wrote it, and
  it runs again and again until its owner notices. A hostile page that steers a Fire's Run can make it attach a command: what
  that buys is the sandbox's own power (the network the owner's policy allows, the conversation's files), for at most the time
  limit every `schedules.min_check_interval_minutes` and at most `schedules.max_check_minutes_per_day` minutes of sandbox time a
  day. The streak of failures pauses a Schedule only when a check *fails*: a command that exits cleanly and prints nothing
  never counts as one, and it runs every slot until its owner reads the notice that it was set, sees its command and used
  minutes in the dialog, and pauses or deletes the Schedule. What a command prints reaches a
  Run as data a model reads, so a page the script fetched can still try to steer that Run through it; the block says it is
  data, and the Run holds no more than any Fire's Run does. A check keeps no state across a Run that began while it ran, and
  runs again.
- The text an external call carries, like the output of a check, is data a model reads: the block says so and cannot be closed
  from inside, but that is an instruction to the model and not a control. What bounds a Run that is talked into acting on it is
  what any Fire's Run holds (no tool a Schedule's Run does not have), the daily token ceiling and the rate above.
- A scratch copy of the carried files is made at each check, so a workspace of many megabytes costs that much input and output
  every few minutes; above 512 MiB the check fails and says so.
- Untrusted content read in a turn that holds `create_schedule` — a page, a file, a tool result —
  can become a recurring instruction that runs under the owner's authority. The tool's description
  tells the model never to act on such text, which is an instruction, not a control. What bounds the
  harm is the minimum interval, the cap on active Schedules, the Schedule's token ceiling, one create
  per Run, the `changed_by` mark that lets the owner see what the Agent wrote, and the owner's own
  pause and delete in the Schedules dialog.

## Agent Browser Boundary

The Agent Browser ([ADR 0032](adr/0032-the-agent-browser.md)) renders a public page for
the agent's `read_resource` and lets the `browser` tool drive one, in a Chromium that runs in a
pool container, outside the answering process. The Agent gains no process, path, socket,
or binary from it, and an owner authorizes nothing: it is a deployment capability, not a
Connection. What the browser loads is untrusted, so the boundary
is the deployment's network, which fails closed, and DlightRAG checks only the URLs it
hands over and accepts back.

- **URLs.** The first URL passes the direct read's rules before the browser sees it:
  an HTTP(S) scheme, no embedded credentials or credential query parameters, and a host
  that resolves only to public unicast addresses. The URL the page ends at is checked for
  the same form, without a lookup, and a page that ends at one the rules refuse fails as
  `final_url_refused` with nothing admitted. Everything between, redirects,
  subresources, a script's requests, and a page's own navigations, is confined by the
  network below, not by DlightRAG. The `browser` tool's `navigate` checks the scheme,
  embedded credentials, and public resolution, before any browser is leased, and a URL
  they refuse ends the call with the reason. It leaves out the credential-parameter rule,
  which guards what becomes an Agent Resource, not where a page may go: a verification link
  from a mailbox often carries such a parameter.
- **Topology.** Each pool member sits alone on an `internal: true` network that has no
  route out and none to any other member. The egress proxy is on the default network
  and on every member network, and so are `dlightrag-api`, `dlightrag-mcp`, and
  `dlightrag-reader`. Members are kept apart because the server runs with `--unsafe`,
  which lets any client that can connect choose a browser's launch arguments and
  executable: only DlightRAG's processes may reach a member, and a compromised member
  must not be able to drive another. How to add a member without breaking that is in
  [Operations](operations.md#agent-browser-pool).
- **Egress.** Every browser launch carries the proxy, a Squid container
  (`agent-browser/egress/squid.conf`) that admits public destinations only: it denies
  loopback, RFC 1918, link-local (where cloud metadata lives), CGNAT, multicast,
  reserved, and documentation ranges and their IPv6 equivalents, the same set as
  `network_admission`, and admits ports 80 and 443 with `CONNECT` only to 443. The
  launch carries no bypass list, so loopback requests go through it too, and the
  connection never uses Playwright's `expose_network`, which would route browser
  traffic back through the application's own network. Every context, a render's and an
  Agent Page's alike, is made by one function in the adapter that passes no proxy
  option of its own, so each inherits the launch proxy. A missing or wrong proxy setting
  therefore reaches nothing beyond the member's network. Denials appear as `TCP_DENIED`
  in the proxy's log.
- **Sessions.** Every render uses a temporary anonymous context with no cookies,
  storage, or service workers, and downloads off. Each Agent Page is an anonymous context
  of its own in the Run's browser, empty at the start and with service workers blocked,
  with downloads on only so the tool can read them. Cookies and storage never outlive the
  Run, and two Agent Pages never share any
  ([when one closes](architecture.md#agent-browser)). The browser is launched for one
  connection and closed with it, and the lease gives a pool container to one Run at a
  time. The browser holds no credential of the owner.
- **Downloads.** A download is copied over the Playwright protocol into a temporary
  directory made for that file alone, under a fixed name that neither the page nor the model
  supplies, and read from it. The pool's copy is cancelled and deleted whatever the
  outcome, and the directory is removed when the copy ends. What a call admits, and the
  caps on a download's size, time, and number, are in
  [Resource reading](resource-reading.md#browser-captures-and-downloads).
- **Upload.** `upload` exists only where the Run has an Agentspace (execution `sandbox`). It reads
  regular files the Agentspace tools could read, through the same path rules and the same
  integrity latch, checked again once it holds the file, and hands them to a file input, at
  most 50 MiB in a call, measured before any file is read: it sends Agentspace files to
  whatever page asks for them, so it is as much authority as the page can borrow from the
  model's judgment. A Child holds it as its parent does. A file that is, contains or reproduces
  a protected Skill's document is refused before it reaches the page, by the checks an Artifact
  is put to ([ADR 0046](adr/0046-a-skills-documents-are-its-authors-to-publish.md)).
- **Chromium's sandbox.** The container runs as the unprivileged `pwuser` under
  Playwright's recommended seccomp profile, with an init process and memory and process
  limits. `answer.agent.browser.chromium_sandbox` (default `true`) is whether each launch
  asks for Chromium's own sandbox, which the server honors only because it runs with
  `--unsafe`; without that flag, or with the setting `false`, Chromium runs with
  `--no-sandbox`. Whether a host can start the sandbox depends on its user namespaces and
  the seccomp profile; the operator states it, and DlightRAG does not probe for it. A host
  that cannot start it fails every launch and the pool is unreachable until the host is
  relaxed or the setting is `false` ([Operations](operations.md#agent-browser-pool));
  nothing runs unsandboxed on a guess. With `false` the container and its network are the
  isolation boundary. `GET /health` reports the setting.
- **Evidence.** Rendered and captured text is the browser's assertion. DlightRAG attests
  the binding between the returned page, the Resource Handle, and the URL; it does not
  attest that an anonymous GET serves the same page, and a site may serve a browser what it
  does not serve a client. The acquisition `browser_render`, `browser_capture`, or
  `browser_download` on every row says which tier produced it. Page text, snapshots, dialog
  messages, and screenshots are untrusted model context, never Evidence, like any fetched
  page: only `capture` and a downloaded file become Resources, and a download is Evidence
  only once it is read. How a Resource is cited, and the rule that keeps a signed or
  script-made URL private, are in
  [Resource reading](resource-reading.md#browser-captures-and-downloads).
- **Verification walls.** A CAPTCHA or any other human-verification check surfaces as an
  HTTP error or as page text. The `browser` tool's description tells the model to stop that
  path and report it, and a sign-up behind one is no exception. DlightRAG never solves,
  bypasses, or outsources one and holds no solver integration, and it holds no stealth
  patch: a page that refuses an automated browser is detected and named — `blocked`, or
  `verification_required` for a check the page is running — with the marker that named it,
  and a headed browser is a browser with a display rather than a spoofed identity. What is
  left to the model is what a screenshot can show it: a vision model could read a check
  from one.

Residual risks, recorded rather than solved:

- A page can try to steer the Agent through what it says, and the browser gives it forms
  as well as URLs to act through. As with Bash, the boundary is the deployment's egress,
  not a filter.
- A frame names the full URL of the page, so a token-bearing verification link appears in
  the result the model reads and in the Run's record of it.
- The application services share each member network with it, so a compromised pool
  container can reach their listeners. With the development default
  `access.auth_mode: none` those listeners are unauthenticated; a deployment that renders
  pages for untrusted callers sets access ([Authentication Modes](#authentication-modes)).
- UDP, WebRTC included, is not proxied. The member networks give it no route out.
- Squid resolves and checks a destination itself, unlike the direct read, which pins
  the validated address for its connection. The window between Squid's check and its
  connection is small but not zero.
- A pool container serves one Run at a time by lease, not one Run in its lifetime: a
  renderer compromise that outlives its browser can meet the next Run that leases the
  container. The server limits no clients, so a connection of a holder whose lease has
  expired, a worker that stalled rather than died, may still be open when the next Run
  leases the container, and the two browsers then share it until that connection ends.

### Agent Accounts

The Agent may register on a third-party site and sign in again later
([ADR 0034](adr/0034-agent-accounts-and-the-agent-mailbox.md); the actions are in
[Retrieval and Answer](retrieval-answer.md#agent-accounts-and-the-agent-mailbox)). What
makes that safe is that no password is ever anywhere the model, or anything it can steer,
could read, and that the owner and the deployment decide whether it is offered `register`.

- **An identity of its own.** No credential, name, address, or other personal information
  of the owner enters a form, and the tool's description says so. A mailbox alias is 16
  characters of an unkeyed hash of the owner and the site and carries nothing of the owner.
  The browser holds no credential of the owner either.
- **DlightRAG makes the password and never shows it.** It generates with `secrets` exactly
  the number of characters `register` asked for, 20 when the call asks for none, from letters,
  digits, and `-._`, which HTML, JSON, form, and percent-encoding leave as they are, and it
  begins and ends with a letter or a digit, because Chromium trims a dot from either end of a
  downloaded file's name. The length is the agent's to choose for the site it meets — the
  platform's own number could not keep up with the fields it would be asked to fill — and
  nothing else about the password is: the randomness, the alphabet, and the sealing stay here.
  A site whose field takes fewer characters than the call asked for is refused rather than
  fitted, and the refusal names the field's limit and the length asked for, so no password is
  ever shortened to fit. So a password has exactly one spelling to
  look for. The model
  names fields by ref and never types or sees a password. No tool argument, result, Session
  Entry, event, trace, log, or error carries one.
- **Sealed under the key ring.** A parent's account is stored per owner, sealed under the
  deployment key ring with a label and a binding of its own
  ([Secret handling](personal-mcp-connections.md#secret-handling-and-key-ring)). Without a
  ring, register and login fail closed, and an envelope no key opens is unusable until the
  site's password reset replaces it. No route, view, export, or result returns a password.
  The Settings routes list an owner's accounts by site, identity, and two dates, and return
  no envelope, key id, or account id either; no route edits an account.
- **The owner and the deployment bound `register`.** `register` is offered only to a Run
  whose deployment allows it and whose owner has not turned off the Agent's new sign-ups
  ([how a Run gets it](retrieval-answer.md#agent-accounts-and-the-agent-mailbox)), and the
  deployment's setting is a ceiling no switch exceeds. That is the whole of what is enforced:
  a Run that cannot register is not offered `register`, so DlightRAG makes no password for it.
  The rest is an instruction: the tool's description tells such a Run not to create an account
  by filling a sign-up form itself, and nothing in the browser stops a model that disregards
  it. Turning registration off withdraws no account and no `login`: removing an account is the
  owner's own act in Settings, which deletes the saved sign-in and the sealed password and
  leaves the account on the site. Both are owner-scoped Web routes, so another owner's account
  is as unknown to them as one nobody has, and their writes meet the CSRF check above in every
  authentication mode.
- **Filled only into the account's own site.** A password goes only into a password field in
  an `https` frame whose registrable domain, by the pinned Public Suffix List's eTLD+1 with
  its private section, is the account's site, judged by the frame's own address and not the
  page's, so an iframe of another site is refused and a stored password cannot be sent to a
  site it does not belong to. The list is the snapshot the pinned `tldextract` package
  bundles, and it is never fetched or cached. A page that is not `https`, or has an IP
  address, a bare public suffix, or a name under no public suffix for a host, has no site and
  fills nothing. Every ref is checked before any field is filled.
- **Redacted from every text a page returns.** The driver prints a filled value wherever it
  describes the page: the accessibility snapshot prints a password input's value in clear,
  the serialized HTML carries it once the page mirrors it into the input's `value` attribute,
  a form that submits with GET puts it into the page's URL, and the error of a failed fill
  quotes it in its call log. So every filled password is replaced by `********` in the
  page's URL and title, the snapshot (before `find` filters its lines, so no query can probe
  a value), dialog messages, the names, URLs, and bytes of downloads, the text a field reads
  back, the first line of a driver error, and the serialized HTML of a capture, always before
  a text is cut. A failed fill's error is decided outside the handler that caught it and never
  kept, chained, or logged, and a failed or changed fill empties the fields it filled. The set
  of filled passwords belongs to the Agent Session and the Run, outlives its page, and also
  redacts the mail it reads.
- **No screenshot of a filled password.** A browser draws a password field as dots, but that
  is its own decision and the page's to change, and a script can turn the field into a text
  field. With any password filled, a screenshot first reads every input and textarea of each
  frame, password fields included, and the frame's visible text, and refuses when one holds a
  filled password or cannot be read, comparing in DlightRAG's process so no password is ever
  sent into a page. A filled form is screenshotted after it is submitted, not before.
- **Children register for the Run.** A Child has `register` when its Run may register, but
  its account is held in the worker's memory under its Agent Session until the Run settles,
  with a random mailbox alias, so nothing durable is written for the owner that the parent
  did not make ([ADR 0025](adr/0025-a-child-inherits-capability-not-authority.md)). A Child
  may sign in with the owner's accounts, which is capability.
- **Mail is untrusted.** Anyone who learns a mailbox alias can write to it, so mail is
  context and never Evidence, the result says so, and a link in it is opened with `navigate`
  under its first-URL check. DlightRAG reads the bucket and never writes or deletes. The
  bucket's keys are `.env` secrets that live only in DlightRAG's processes: an Agent's own
  processes get no `DLIGHTRAG_*` variable.

Residual risks, recorded rather than solved:

- The tool's descriptions are instructions, not controls. `type` and `click` act on any form,
  so a model that disregards them can fill a sign-up form itself, with a password of its own
  choosing, whether or not its Run may register. That password is in the model's context, and
  redaction does not find it: it replaces only the passwords DlightRAG filled.
- A site and its scripts necessarily see the password, and it crosses the pool's internal
  network unencrypted inside the Playwright protocol. One password for each account confines
  a leak to that account.
- A downloaded file has the password masked by its exact bytes, so one a site compresses or
  encodes into the file, in an archive, a PDF stream, or base64, is admitted with it. A
  password a page prints as text can be confirmed by `wait(text=…)`, and one a page draws on
  a canvas, generates with CSS (`content: attr(...)`), or shows inside shadow DOM, which the
  locators do not pierce, escapes the screenshot check.
- Registrations of one owner on one site that run at once leave the last envelope. A Child's
  account stays on the site after its Run, under a mailbox alias nothing reads again.
- A mailbox alias anyone can write to can be flooded until a listing no longer reaches its
  newest mail, and retention is the deployment's
  ([bucket contract](configuration.md#agent-mailbox)).
- Redaction finds a password by its exact spelling. A generated password has no spelling that
  a browser or an encoder changes, but a page that rewrites a value on purpose, by encoding,
  splitting, or reordering it, is not found.
- Backups hold envelopes a retained copy of their key can still open, as for Connections, the
  Public Suffix List snapshot is as old as the pinned `tldextract` release and may split or
  share an account wrongly, and whether a site's terms allow an automated sign-up is the
  site's to say: DlightRAG does not read them, as `read_resource` does not read `robots.txt`.

## Answer Artifact Browser Boundary

Artifact descriptors expose validated media and owner-scoped URLs, never raw
blob bytes or Agentspace paths. Authenticated data/Markdown uses
`Cache-Control: private, no-store`; active/unknown formats download with
`nosniff`.

Published SVG is sanitized of scripts, handlers, animation, external loads, and
nested SVG data URLs, then served under CSP sandbox. A Run's stored SVG Resource,
such as a file a page downloaded, is served inline only under the same sandbox
policy.

PDF preview is not sandboxed, because Chromium refuses to instantiate its PDF
viewer in a sandboxed frame — `sandbox=""` and every flag alike — and a sandboxed
PDF frame therefore renders nothing at all. What holds that frame is the route:
same-origin, `inline`, and `nosniff`, so it can only ever be read as a PDF and
never as HTML, and Chromium renders it in its own extension origin and process.
Isolating the document by origin, which is what an untrusted PDF wants, needs a
second origin this single-origin deployment does not have.

HTML never executes as a same-origin document. After explicit consent, the
browser inserts authenticated inert bytes into one `srcdoc` iframe with
`sandbox="allow-scripts"` but without same-origin, forms, popups, downloads,
frames, workers, storage, device permissions, or application bridge. A prepended
CSP blocks normal fetch/subresource paths. The wrapper's only parent signal is a
private one-way Escape-close token removed before Artifact code executes. Close
or switch destroys the iframe; the Canvas keeps the bytes it drew for the one
Artifact it last loaded, so reopening that Artifact redraws them instead of
reading the route again, and either replaces the other. That is a page-lifetime
hold in the reader's own tab, not a shared or persistent cache: the route's
`no-store` and this hold agree that no other reader and no later page sees those
bytes, and a publication with a new digest is read afresh.

This isolates DlightRAG cookies, storage, and authenticated DOM. It provides no
CPU/memory quota, executes no server code, and is not an absolute browser-egress
guarantee. Chromium is the active-preview security regression baseline.

## Reader-Activated External Video

A recognized prose link may offer a separate official player (ADR 0026), even
without a preview card. Recognition is local; only the reader's Play action
invokes the authenticated, CSRF-protected resolver. Anonymous oEmbed acquisition
reuses public-HTTP DNS pinning and redirect validation, with a 4-second
admission-inclusive deadline and 64 KiB response cap. Provider HTML never enters
the document: the pinned MIT oembed.com registry supplies publisher endpoints
and permitted domain families. A standard video response with one permitted
HTTPS iframe supplies the player URL and geometry. Small official mappings can
survive missing metadata; they are not the supported-provider list. The browser
checks the response against permissions already projected with the selected
link and refuses the application's own hostname. A registry candidate can still
return non-video or SDK-only content, which stays a link. No paid service or
provider SDK is used.

The resulting cross-origin iframe grants scripts, its own origin, presentation,
autoplay, encrypted media, fullscreen and picture-in-picture—not top navigation,
forms or popups. It sends at most the application's origin as cross-origin
referrer. The provider can observe the reader's IP/browser and its own cookies
subject to browser rules; existing cover images also contact their host before
Play. Selecting another video, removing the Answer or closing its Canvas destroys
the player. Player redirects/subresources are controlled by the provider and
browser, not the backend's DNS-pinned transport; this is not absolute browser
egress confinement. This capability does not relax Markdown sanitization or the HTML
Artifact boundary above, fetch a video into a Run, or rewrite stored Answers.

## Deployment Posture

| Deployment | Recommended posture |
|---|---|
| Local | Loopback REST/MCP + `none` |
| Trusted internal | `simple` behind network restriction |
| Enterprise multi-user | `jwt` with an issuer's published keys; Access Rules for workspace policy |
| SaaS (many owners) | `jwt` as above, the Agent's sandboxes on Kubernetes with Kata and default-deny egress ([SaaS Deployment](operations.md#saas-deployment)) |

Public MCP requires non-loopback bind, authentication, and explicit
`interfaces.mcp.allowed_hosts`/`allowed_origins`; browser clients also need
`access.cors_allow_origins`. Host/Origin DNS-rebinding protection remains active
even with bearer auth.

### Web Push (Notices)

Web Push ([ADR 0131](adr/0131-what-needs-the-owner-is-a-typed-notice-kept-in-postgresql-shown-in-the-web-and-pushed-to-their-devices.md)
Decision 12) crosses a security boundary because a browser supplies the HTTPS endpoint URL the server
posts to, and because delivery happens outside an interactive request:

- **Endpoint SSRF allowlist.** `notices.push.endpoint_hosts` (default: `fcm.googleapis.com`,
  `updates.push.services.mozilla.com`, `web.push.apple.com`, `notify.windows.com`) bounds every
  subscription. An endpoint is accepted only on `https` default port whose host equals or is a
  subdomain of one of those hosts; disallowed hosts are refused at registration (`422`) and never
  contacted, and outbound requests disable HTTP redirects.
- **Sealed secrets under the key ring.** The deployment's P-256 VAPID private key is sealed with
  `CredentialCipher` under label `web-push-vapid` (binding `("vapid",)`), and each subscription's
  endpoint and `p256dh`/`auth` keys are sealed under label `web-push-subscription` bound to
  `subscription_id`. Of the endpoint only its SHA-256 `endpoint_hash` is kept plain, for uniqueness. Both stores
  implement `SealedStore` so key ring maintenance re-seals them on rotation, and without a key ring
  Web Push fails closed.
- **Send-time authorization.** Deployment Notices are sent to a subscription only while its stored
  principal was confirmed no longer ago than `standing.max_age_days` (the age a Schedule's identity
  and a conversation's recorded standing are held to; the browser renewing the subscription confirms it)
  and passes `deployment_notices.read` against the current access rules,
  so a demoted administrator stops receiving them at once.
- **CSRF.** `PUT` and `DELETE /web/api/push/subscription` require the Web's double-submit CSRF
  token in every auth mode.
- **What a push carries.** Outbound payloads are encrypted with RFC 8291 (`aes128gcm`) and signed
  with RFC 8292 (VAPID, `sub` set to the registration origin). A payload is
  `{v: 1, notice_id | count, title, body, severity, url, tag}`, at most 2 KiB (a body, then a title,
  is cut with an ellipsis to fit), and `url` is the Notice's own page in the Web (`/web/notices/<id>`,
  or `/web/notices` for a summary), never an external address. `title` and `body` are the words the
  registry fixes for the Notice's type in the subscription's locale, over the Notice's parameters:
  identifiers, counts and enumerations, a Schedule's, Connection's or workspace's name cut to 80
  characters, an error's kind and never its message, and the operator's own note. Two types carry
  text a Run wrote, which a hostile page can have steered: `schedule.flagged` puts the one line its
  Run wrote (plain text, one line, at most 200 characters, inside the server's words) in the
  body, and `schedule.check_set` puts the check command a Run set (plain text, at most 2,000
  characters, cut to fit the payload) in it. Nothing else a model wrote reaches a push: not an
  Answer, a goal's reason, a reasoning trace or an error's text. No credential or key is in one.

### Runtime Policies

A Runtime Policy ([ADR 0042](adr/0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)) changes what every user is
offered or how far automatic work is trusted, at once, with no restart, so who may change one and what is kept of a change
are part of the deployment's posture:

- **Who.** Only a caller who holds `runtime_policy.manage`, which is deployment-wide (`admin`, or a rule that names the action over
  every workspace; [Actions And Presets](#actions-and-presets)). Every route needs it, reading included: a policy lists the people
  it targets. Settings offers the Runtime policies page to a holder alone (the bootstrap's `can_manage_runtime_policies`, a hint
  for the page: the routes check the action on every call), and a caller who is not one is refused with 403 at the route, which the
  page shows as a plain refusal and never retries.
- **Two administrators never overwrite each other unseen.** A write the page makes names the version it read (`If-Match`), and the
  store compares, replaces and records the change under one lock of the policy's own, so of writers who read the same version
  exactly one writes and the rest get 409 and are shown what the policy holds now. A script that names no version replaces
  whatever is there, and its write is kept in the history as any other.
- **Audit.** Every write, and every return to the default, is kept in `dlightrag_runtime_policy_changes`, in the transaction of the write: the policy, when, the
  caller's user id (`changed_by`), the document it replaced (the stored one, or the code default where the policy held none) and the document it left (none for a return to the default, which deletes the stored one). A
  document names the people a rule targets, so the history is the deployment's record and not an owner's: it has no `owner_id`, is
  not exported or erased with an owner's data (a rule's value, often a person's address or group, may therefore stay in it up to a year after that person is erased), and is bounded to a policy's newest 100 changes and none older than a year
  ([Retention](trust/retention.md)). A refused document, or a write refused as stale, leaves no row.
- **A refusal never repeats its input.** A document the policy cannot hold is refused with 422 naming where it is wrong and never
  what was sent (`hide_input_in_errors`), since a rule's value is often a person's address; the same holds for the reason a stored
  document that no longer fits is listed with.

### Model Connections

A Model Connection ([ADR 0127](adr/0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)) is one account at one endpoint: where a model, an embedding, a
reranker or a Web provider is to be called, and with which keys. No model or Web key is in `.env` or
`config.yaml`: startup refuses `DLIGHTRAG_MODELS__{CHAT,EMBEDDING,RERANK}__*` and
`DLIGHTRAG_ANSWER__WEB_SOURCES__*`. Its secret,
`{"keys": [...], "headers": {...}}`, is sealed under the deployment key ring with the label
`model-connection`, bound to the Connection and its `secret_version`, so an envelope opens for no other
consumer, no other Connection, and no other version of its own secret. Everything about it needs
`models.manage`, which ordinary callers never hold, and no response, log line, audit row or error message
ever carries a key, a header value, an envelope or a response body of a provider.

- **Write-only.** A request may carry keys and request headers; a Connection is read back as its name, the
  host it calls, a six-digit tag of its first key, its state, its secret version, how its last check went,
  and who changed it and when.
- **The endpoint never changes.** It is validated at creation by the deployment's `models.endpoint_policy`
  (`require_https`, `allow_private_hosts`; [Configuration](configuration.md#model-connections-and-bindings)): its host
  is resolved, and a name that leads to a private address, or a number shorthand such as `2130706433`, is
  refused. The same check runs again before a key is sent. A new endpoint is a new Connection, and
  credentials belong in the keys and headers, never in the URL. No model client follows a redirect or
  reads a proxy from the environment, so a redirect cannot carry a key or header to another host; a name that changes its answer after the check
  (DNS rebinding) is the deployment's network egress to contain (network policy, the cloud metadata
  service's own protection, an egress proxy), not the product's. A reader
  replica reads Connections and changes none.
- **Headers are headers.** A Connection's request headers are sent as HTTP headers on the OpenAI and
  Anthropic wires, never in a request body; the Gemini, embedding, rerank and Web wires send none, and a use
  on them is refused for a Connection that holds some.
- **Rotation** replaces the secret one version on. It is saved even when its check fails, and the failure
  comes back as a warning, since the old key may already be dead. **Revocation** erases the envelope at once.
- **A check** is one real request through the production adapter of the wire a use names (a 16-token chat
  completion, an embedding of the dimension asked for, a rerank of two documents, a Web provider's cheapest
  request; a pool's keys at once), with no retries and no redirect followed, under a 30-second bound. It
  records the time, the outcome, the latency and a short failure class (`unauthorized`, `rate_limited`,
  `timeout`, ...) and keeps nothing the provider said. A Web adapter that calls a fixed host (Exa, Tavily,
  DeepSeek) takes only a Connection with no endpoint of its own or that host.
- **Audit.** `dlightrag_model_config_audit` records who created, renamed, rotated, retired, revoked and
  checked a Connection, and when, in the transaction of the change; one structured log line carries the same
  fields.
- **Credentials are not pinned.** A Run pins the Model Bindings revision it was accepted with, never a key:
  it resolves its Connection's current secret on each call, so a rotation reaches a Run under way and a
  revoked Connection fails its next call as `model_connection_revoked`, never by switching to another
  model. Revocation reaches every process within one notification, or one resynchronization period if one is
  lost; a request already sent completes. A Web chain is the exception: a revoked position is unavailable like
  a cooling one and the walk goes on. A key ring that cannot open a secret defers the Run as a dependency
  outage.
- **The first-start seed** is the one place keys are plaintext on disk: the setup wizard writes them as
  `model-seed.yaml` (mode `0600`, by the user the service runs as, in the working directory, never in an
  argument) and a writer applies and deletes the file at its first start. Where Model Bindings exist it is
  deleted unread; one that fails its check stays for the operator to fix, and `/health`, open to anyone who
  reaches the port, says only where and at which step, in fixed words, never why or a key.
- **The ring** that seals them is the one every sealed secret of the deployment uses: Connection Grants,
  Agent Accounts, the Web Push VAPID key and the push subscriptions
  ([consumers and labels](personal-mcp-connections.md#secret-handling-and-key-ring)). It is a file in the
  working directory, not in the database, so a database backup holds only sealed envelopes
  ([Backup](operations.md#backup-and-moving-to-another-machine)). Its rotation re-seals
  every consumer, a bounded page of each a minute ([Key Ring Rotation](operations.md#key-ring-rotation));
  losing it makes every Connection's keys unreadable until an administrator rotates them in again.

### Personal Connection Authorization

Personal MCP Connections authorize with OAuth PKCE and state, deposit each callback
once into an encrypted inbox, and keep credentials sealed under the deployment key
ring; the [contract](personal-mcp-connections.md) has the details. A callback URL
carries the code and state in its query: the Web strips them before its own
logging, and operators must redact them in upstream proxies and external tracing,
which are outside this application. Removing live ciphertext does not erase
backups.
