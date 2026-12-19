# Unified durable Runs and execution lanes

## Status

Accepted and implemented. The [captured local campaign](../run-runtime.md#load-evidence) confirms the local worker bounds, the Corpus Mutation admission limit, and failure behavior; the Query admission limit is a configured default, not a reached load-test boundary.

## Context

Caller-awaited Retrieval, durable Answer Runs, and durable Ingest Jobs on separate lifecycle and concurrency machinery cannot give a deployment one coherent overload, recovery, cancellation, or observation model, which the recorded 10,000 local Query submissions need.

## Decision

One storage-neutral `RunRuntime` owns the lifecycle of the closed `run_kind` values `retrieval`, `answer`, and `corpus_mutation`. These are values on one Run record, not separate runtime classes or modules. Corpus Mutation actions are `ingest`, `replace`, `delete`, `retry`, `reset`, and `delete_workspace` (Workspace Delete). Creation remains use-case-shaped, returns HTTP 202, and shares `/runs/{run_id}` status, cancellation, and event observation. A stable submission key and normalized fingerprint make identical retries return the existing Run and changed input conflict.

The only public states are `queued`, `running`, `succeeded`, `failed`, and `cancelled`. A multi-document Corpus Mutation with any failed document is `failed` and retains every per-document result; there is no partial lifecycle state or successful partial outcome. An ambiguous destructive mutation stays `running` with `phase=waiting_for_repair` until it can safely resume or an administrator explicitly supersedes it with a full reset: a Corpus Reset or a Workspace Delete.

`RunRuntime` has a Query Lane for Retrieval and Answer and a Corpus Mutation Lane for every Corpus Mutation action (ingest, replace, delete, retry, reset, and Workspace Delete). Query is only an execution lane; there is no `QueryRun` aggregate or runtime. An Answer's internal retrieval is a Retrieval Stage, not a nested Run. Each lane bounds its workers per process and its nonterminal Runs deployment-wide: every process runs Query workers, only writer processes run Corpus Mutation workers, and the Corpus Mutation admission limit is independent of the Query one. The bounds are configuration, and [Configuration](../configuration.md#runruntime-lanes-and-retention) holds their current defaults. Deployment configuration owns process count and total active capacity.

Across the deployment, at most one Corpus Mutation Run owns a given Workspace at a time. While it executes LightRAG's in-process pipeline it holds its fenced Run lease and one local execution slot; LightRAG owns parallelism within that pipeline. Different Workspaces may execute concurrently across writer processes. A deferred or `waiting_for_repair` Run releases its local slot but preserves the Workspace mutation barrier, so later mutations cannot compound uncertain state.

## Consequences

Answer, top-level Retrieval and Corpus Mutation all run through the one Runtime: Retrieval is durable on the Query Lane, and an Answer's internal Retrieval Stage executes directly under the Answer's lease and capacity. Corpus Mutation has its own lane in the same Runtime, and its local worker bounds and admission limit are validated with controlled one-process fake-executor evidence, [recorded with its limits](../run-runtime.md#load-evidence). No parallel Answer, inline top-level Retrieval, or Ingest Job lifecycle exists.

The Application is one process topology with writer and reader roles: only writer processes accept, claim and execute Corpus Mutations (a reader registers no Corpus Mutation executor and refuses a corpus write at acceptance). No ingress-only or worker-only process modes exist, and adding one needs evidence.

This preserves ADR 0001's Application → Engine dependency direction: Runtime accepts generic prepared envelopes and injected executors rather than importing Answer or RAG request types.
