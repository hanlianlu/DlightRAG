# ADR 0122 — OpenSandbox Isolation, Tool Settlement, and Region-Addressed Editing

**Domain**: Agent Harness, Context & Tools

## Status

Accepted and implemented. Every Agent process executes inside a per-Run OpenSandbox container with code-declared mounts and pinned egress, read-only Tool calls run concurrently up to sixteen at a time with deterministic source-order settlement, `edit` supports region-addressed edits alongside exact text, and the durable event-sourced agent kernel remains owned in-house.

## Context

A shell and file tools for an Agent raise three tensions: **confinement** (a subprocess in the answering
container reaches the corpus, configuration, credentials and internal networks, while kernel sandboxing leaves
macOS unconfined and ignores egress, and an in-memory agent SDK loop would cost crash recovery, forking and
deterministic settlement), **batch throughput vs. deterministic state** (research turns issue several reads;
settling in completion order makes citations, frozen evidence
([ADR 0015](0015-prompt-prefix-stability-and-cache-anchored-accounting.md)) and budgets depend on timing), and
**layout-as-identity edits** (exact `old_text` forces echoing large blocks or brittle regex scripts).

## Decision

### 1. Per-Run OpenSandbox Isolation and Code-Declared Mounts

`execution_environment` is `disabled` (no Agentspace, path, or process tools) or `sandbox` (the sole enabled mode; zero unconfined host-process fallback):

- **Run-scoped lifecycle**: one sandbox per Run, created on the first process call, shared by parent and
  Children, destroyed at settlement; a sweep kills sandboxes whose Run lease is gone (Schedule check sandboxes
  are their own, [ADR 0007](0007-unified-durable-runs-and-execution-lanes.md)). `bash` is never replayed;
  `grep` and `find` are replayable.
- **Engine port and in-app file plane**: `ExecutionEnvironment` keeps file operations (`read`, `write`, `edit`, quota/integrity scans, epoch handoffs, spills, Inventory) in the application on the Agentspace volume and sends only `run` across `ProcessSandbox`/`SandboxProvider` (`engine/agent/environment/sandbox.py`). `adapters/opensandbox` is the sole importer of the `opensandbox` SDK (enforced by import-linter).
- **Allow-list equals mount list**: a sandbox mounts only the Run's Agentspace epoch (read-write, at the
  application's path) and code-declared read-only layers (core declares none; a layer or Skill root
  overlapping the corpus or project tree fails startup). Skills are copied into the workspace
  ([ADR 0046](0046-a-skills-documents-are-its-authors-to-publish.md)). The Agent Browser
  ([ADR 0032](0032-the-agent-browser.md)) and Connections
  ([ADR 0012](0012-personal-connections-and-hot-plug.md)) widen no mount, and the process environment holds no
  application secret.
- **Hardened image, pinned egress**: sandboxes run the application image as a non-root user with a read-only
  environment, `no_new_privs` and a seccomp deny-list. Egress is the `sandbox_egress` Runtime Policy pinned at
  acceptance ([ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)), enforced
  outside the sandbox with non-public ranges always denied.
- **Two deployment shapes, one code path**:

| Concern | Single Operator (Compose) | Multi-Tenant SaaS (Kubernetes) |
|---|---|---|
| Runtime | Docker runtime (`opensandbox` service) | Kubernetes runtime with Kata VM (`secure_runtime: kata`; gVisor unsupported with network policy) |
| Agentspace storage | Named volume `subPath` per epoch | `ReadWriteMany` PVC `subPath` per epoch |
| Egress | `open` over non-public deny floor | `allowlist` over non-public floor + operator overlay (`deny.always`, `reachable.ports.cap`) |
| `execd` access | Per-sandbox app-generated token | Server-signed token (`auth_signing_key_file`) |

- **No silent fallback, in-house kernel**: a sandbox outage defers the Run (`agent_sandbox`) and there is no
  host-process fallback; every `bash` call is a fresh shell, never regex-filtered. The durable
  PostgreSQL-backed runtime stays ours instead of an in-memory SDK loop, keeping commit-before-call, replay
  contracts and forking.

### 2. Concurrent Read-Only Tool Batches with Source-Order Settlement

- **Explicit contract fact**: `ToolDeclaration.read_only` (default false, pinned in the Plan) declares calls
  that mutate nothing outside the Run's read record. It is never inferred from names or MCP hints, so remote
  Connection tools stay sequential and unreplayed.
- **Bounded groups and deterministic settlement**: Adjacent read-only executable calls run concurrently up to `MAX_CONCURRENT_TOOL_CALLS = 16` per Agent Session; any mutating or non-executable call is a strict barrier. Runtime commits one `ToolEffectPending` per group (`concurrent_attempt_ids`), runs the group concurrently, and gates all shared state (evidence admission/citation numbering, [ADR 0015](0015-prompt-prefix-stability-and-cache-anchored-accounting.md) evidence freezing, image budget, attachment allowance / lineage adoption, trace, and host persistence) behind `ToolRuntime.in_source_order()` before committing each result sequentially under lease/attempt verification. In-flight public Resource fetches deduplicate cleanly inside the Resource registry.
- **Recovery and cancellation**: Crash recovery closes pending calls individually in source order using each tool's independent `replay_policy` (`replayable` re-runs; `never` settles `outcome_unknown`, e.g., searches). Cancellation closes all pending group calls as `outcome_unknown` and trailing calls as `interrupted`.

### 3. Region-Addressed `edit` Tool (Contract v4)

`edit` is one atomic tool with three mutually exclusive targets per operation, no regexes, line numbers or
fuzzy diffs: a unique `old_text`; a `symbol` (a named Python definition today, other languages behind the same
schema later); or `start_marker` and `end_marker` literal lines, replacing what lies between. All operations of
a call resolve against the original text and apply all or nothing, preserving encoding and newlines; refusals
name candidates and fallbacks.

## Consequences & Boundaries

- **Pinning and runtime costs**: `opensandbox` SDK, server, `execd`, and egress image versions are pinned in lockstep by `scripts/verify_release_contract.py`. Each process call pays an HTTP hop to `execd`, a Run's first process waits for container start (60s create timeout), and Docker runtime enforces memory without a swap limit or disk quota (Agentspace quota remains application-enforced).
- **Accepted residuals**: Because sandboxes run the application image, installed package source is readable inside the sandbox even though corpus, config, and project trees are absent; single-operator `opensandbox` holds `docker.sock`; and a crash mid-batch can leave up to 16 calls `outcome_unknown`. Revisit batch bounds or edit descriptions if grouped searches hit provider rate limits or if `symbol`/marker share drops below half of region edits.
