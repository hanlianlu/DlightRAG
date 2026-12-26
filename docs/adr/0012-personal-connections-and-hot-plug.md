# ADR 0012 — Personal MCP Connections, Hot-Plug Bindings, and Tool Surface

**Domain**: Models, Policies & Observability

## Status

Accepted and implemented. Owner-scoped Streamable-HTTP Personal MCP Connections, versioned Run bindings,
database-linearized pre-dispatch authorization, whole-catalogue tool availability, on-demand
resource reads, and pinned server instructions are live.

## Context

Eligible users authorize personal Streamable-HTTP MCP servers whose tools automatically join their future
Answer Runs. Durable Runs ([ADR 0007](0007-unified-durable-runs-and-execution-lanes.md)) execute and
recover across Connection edits, OAuth token refreshes, and revocations, while large remote MCP
catalogues (dozens of tools, multi-hundred-KiB input schemas) and server-hosted documentation resources
impose competing demands on reliability, context capacity, and prompt-prefix stability
([ADR 0015](0015-prompt-prefix-stability-and-cache-anchored-accounting.md)).

## Decision

### 1. Owner-Scoped Connections, Immutable Generations, and Pinned Bindings

- **Owner authorization unit**: `application/connections/` manages owner-scoped Streamable-HTTP MCP
  Connections (every owner path and foreign key carries `owner_id`; every owner is eligible across
  `none`, `simple`, and `jwt`, with `none` and `simple` admitting the sole deployment owner). There is no
  deployment-declared outbound MCP and no stdio transport.
- **Broad Connection authorization**: Enabling a Connection authorizes all of its current and future
  discovered tools — including writes — with no per-tool or per-call approval; OAuth scope expansion
  still requires provider consent.
- **Immutable Generations and sealed Grants**: Discovery publishes immutable Connection Generations
  holding endpoint, catalogue digest, tool schemas, and `initialize` instructions. Credential Grants are
  sealed under the deployment key ring and periodically re-sealed by `KeyRingMaintenance`
  ([ADR 0127](0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)).
  Publication affects future Runs only; generation metadata stays until no retained Run pins it
  (`Connections.maintain` collects unpinned metadata and expired flows), while retired credentials erase
  immediately.
- **Atomic Run pinning**: Answer acceptance atomically writes normalized Run Connection Bindings
  (`dlightrag_answer_connection_pins`, via `PGConnectionPinWriter`) to each selected generation and
  pins the same tool definitions in `AgentRunPlan`. Execution restores them through
  `agent_modules/connections/module.py` and a host-injected `ConnectionToolResolver`, handing the harness
  ordinary, secret-free `AgentTool`s (`engine/agent/run/bindings.py`). Hot-plug internals stay private to
  Connections.

### 2. Linearized Pre-Dispatch Authority Gate and Effect Integrity

- **Zero-I/O revocation gate**: Disable, deletion, and Grant revocation are re-verified immediately
  before network I/O at a database-linearized gate (`dispatch_gate`). A gate that commits first is in
  flight; a revoke that commits first permits zero external network I/O.
- **OAuth preflight and single effect authority**: OAuth refresh uses a Grant-leased token-only preflight
  followed by the full effect gate so SDK authentication never silently replays a foreground effect.
  Existing Effect Intent/Settlement, never-replay semantics, Run/Child leases, fencing, and cancellation
  remain the sole durable effect authority — there is no `InvocationPermit` table or second runtime.

### 3. Whole-Catalogue Tool Surface and Visible Cost

- **Hold every pinned tool**: Every enabled Connection's pinned tools (`mcp__<connection>__<tool>`) are in the Run's
  Plan with their whole definitions. A request declares them all flat or, where [ADR
  0137](0137-seldom-used-tools-are-listed-by-name-and-loaded-when-wanted.md) is in force, lists each by name and
  declares it once the model loads it. Either way there is no `search_tools` meta-tool, no ranking, no per-Run
  declaration budget and no per-tool filtering: the model is shown every authorized tool and chooses, and the tool
  array that opens a Run's requests stays byte-stable for provider prefix caching ([ADR
  0015](0015-prompt-prefix-stability-and-cache-anchored-accounting.md)). The size is bounded at the owner instead:
  enabling a Connection past `max_enabled_tools` is refused ([Connection policy](../personal-mcp-connections.md)).
- **Transparent declaration cost**: The Connections projection computes `tool_count` and `declaration_tokens` (using
  the runtime token estimator over the catalogue's tool definitions, shown even while disabled). The Connection
  enable switch is the sole product control; acceptance measures the definitions of every tool the Run holds, listed
  or declared, against model capacity and refuses overfull Runs before admission rather than truncating definitions.

### 4. On-Demand MCP Resource Tools

Any Run with at least one enabled Connection holding a published catalogue (and an active Grant where
named) composes one shared set of three read-only, replayable tools across all Connections:
`mcp_list_resources`, `mcp_list_resource_templates` and `mcp_read_resource`. Binary resources are
described, never passed as raw bytes.

- **Token addressing and live execution**: a tool names a Connection by the readable token the prompt
  lists, never a raw id. Each call opens a fresh session with no resource cache, under the Connection's
  transport, header, redaction and result-size policies.
- **Live authority gate and watcher**: every call verifies the pinned generation's endpoint and catalogue
  digest, the enabled and consented head, the Grant and the Run or Child fence, and a watcher cancels an
  in-flight read on revocation or lease loss. Returned content is live, never pinned into the generation.

The tool arguments and result contract are in
[Personal MCP Connections](../personal-mcp-connections.md).

### 5. Pinned and Attributed Server Instructions

- **Bounded capture**: Discovery captures the server's `initialize` `instructions` text on the immutable
  generation, bounded by `answer.agent.connections.max_instruction_bytes` (default 32 KiB, range 1–128
  KiB). Exceeding the bound rejects the catalogue candidate whole without truncation; prepared inputs
  enforce a 128 KiB ceiling; credentials are redacted and whitespace-only text is omitted.
- **Reference framing**: Pinned instructions are sent as a separate reference message ahead of the transcript
  (after the system prompt) — never as system prompt prose — naming available resource Connection tokens, declaring the
  block non-authoritative data, and wrapping each server's text in `[External server guidance — <label>]`
  … `[End external server guidance — <label>]`. Children inheriting neither Connection nor resource tools
  omit external guidance.

## Consequences & Boundaries

- **Operational guarantees**: Recovery always reconstructs the exact tool schemas and server instructions
  pinned at acceptance while revoking a Connection or Grant stops subsequent network dispatch
  immediately; Settings exposes declaration token cost upfront and server documentation loads on demand
  without bloating every turn.
- **Trade-offs and limits**: A large enabled catalogue weighs on every request with its full definitions where
  they are declared whole, and with its list and what has been loaded under [ADR
  0137](0137-seldom-used-tools-are-listed-by-name-and-loaded-when-wanted.md); server instructions are
  remote-authored text whose prompt-injection risk is mitigated by attribution and reference framing rather
  than eliminated; product network, transport, quota, and secret policies may deny an authorized call but
  never grant user authority.
- **Non-goals**: Global admin MCP catalogues, stdio or deployment-declared outbound MCP, a `search_tools`
  search over the catalogue, MCP prompts and apps, resource subscriptions, and discovery-time resource
  pinning.
