# Personal Connections with versioned Run bindings

## Status

Accepted and implemented. The [Personal MCP Connections contract](../personal-mcp-connections.md) owns the operational detail.

## Context

Each eligible user manages and authorizes personal Streamable-HTTP MCP Connections whose tools appear automatically in that owner's future Answer Runs. Durable Runs may execute or recover after a Connection changes, while disable/revoke must stop later external dispatch without duplicating existing effect authority.

## Decision

Application owns one owner-scoped Connections module (`application/connections/`) with immutable Connection Generations and Credential Grants. Answer acceptance atomically writes a normalized Run Connection Binding to each selected generation (`dlightrag_answer_connection_pins`, validated by `PGConnectionPinWriter` in the accepting transaction) and pins the same tool definitions in the Run's `AgentRunPlan`. Execution restores those definitions through the Connections Module (`agent_modules/connections/module.py`), which calls a host-injected `ConnectionToolResolver` under the claim of the worker running the Run; the harness receives ordinary `AgentTool`s, and the contracts it holds (`engine/agent/run/bindings.py`) are secret-free.

Connection publication affects future Runs. Disable, deletion, and Grant revocation are checked again at a database-linearized gate (`dispatch_gate`) immediately before network I/O; a gate that commits first is in flight, while revoke that commits first permits zero I/O. The Effect Intent/Effect Settlement, never-replay behavior, Run/Child Session leases, fencing, and cancellation remain the only durable effect authority. There is no `InvocationPermit` table or second runtime.

The hot-plug mechanics (heads, generations, change notification) stay private to Connections. The one seam a second consumer has proved is the singleton-row compare-and-swap head, `RevisionedHeadStore` (`adapters/postgres/revisioned_head.py`), which the model bindings and the model catalogue use ([ADR 0127](0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)); Connections do not. Models, Skills, Memory, and other integrations keep their existing owners.

See the [Personal MCP Connections contract](../personal-mcp-connections.md) and [canonical vocabulary](../domain-language.md).

## Considered options

- **Global admin catalogue:** rejected because it grants one deployment-wide surface rather than representing each user's external account authorization.
- **Universal plugin/protocol framework:** rejected because MCP is the only real consumer and a driver registry would expose speculative, shallow abstractions.
- **Mutable current catalogue at execution:** rejected because recovery could silently change tool definitions or external identity.
- **A second durable permit/runtime:** rejected because existing pending-effect, fencing, cancellation, and never-replay semantics already own uncertain effects.

## Consequences

Every owner/FK path includes owner identity; every owner is eligible in every authentication mode, and `none` and `simple` admit every caller as the one deployment owner. A Connection authorizes all of its current and future discovered tools, including possible writes, with no per-tool or per-call approval; OAuth scope expansion still requires provider consent.

Pins preserve local definitions, not remote code/data, availability, or external isolation. Product network, transport, quota, and secret policies may deny an otherwise authorized call but can never grant user authority. Generation metadata stays until no retained Run pins it; a retired credential is erased without waiting for that. The transport is Streamable HTTP only: there is no deployment-declared outbound MCP and no stdio Connection. OAuth refresh uses a Grant-leased SDK token-only preflight followed by the complete effect gate, rather than letting SDK authentication replay a foreground effect. Writer maintenance (`Connections.maintain`) collects only unpinned metadata and expired authorization flows; re-sealing Grants under the active key belongs to the writer's key-ring upkeep (`KeyRingMaintenance` in `application/key_ring_maintenance.py`), shared with the other sealed consumers. See the contract for operational limits.
