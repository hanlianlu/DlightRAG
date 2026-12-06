# ADR 0122 — the Agent's processes run in an OpenSandbox sandbox, and the agent kernel stays ours

## Status

Accepted and implemented, 2026-12-05. Step 0 (the spike) ran on macOS Docker Desktop on 2026-12-04 and passed
with the amendments recorded under [Spike results](#spike-results-step-0-2026-12-04); steps 1–3 landed the same
day. The Linux-host check and step 4, the SaaS profile, ran on 2026-12-05 in a Linux VM with nested
virtualization on a Mac, not on production hardware, and passed with the findings under
[SaaS profile results](#saas-profile-results-step-4-2026-12-05); the SaaS profile's create latency is still to be
measured on production nodes before the first tenant. Supersedes the confinement mechanism of
[ADR 0024](0024-the-agent-sees-only-its-workspace.md) (Landlock in the answering process, the scrubbed child
environment, the `trust` mode) and the deployment shape of the browser pool in
[ADR 0032](0032-the-agent-browser.md) (fixed `agent-browser-*` services behind a Squid proxy). It keeps every
product property those ADRs state: the Agent sees only its Agentspace and the layers capabilities declare in
code, retrieval is the only path to the corpus, a Child shares its parent's Agentspace, and the browser is a
capability reached through a tool. It rejects rebuilding the agent kernel on the Strands Agents SDK.

**摘要**：评估了两件事。(1) 用 Strands Agents SDK（1.69.0，2026-12-03）替换 agent 内核：**不采用**。我们的内核是
PostgreSQL 上的持久化、带 fencing 的事件溯源循环（请求快照先落库、按效果契约重放、工具批次中途崩溃可恢复、按轮分叉、子会话
持久），Strands 的循环在内存里、会话持久化没有分布式锁、恢复时后台任务直接记失败；它也缺 Gemini Interactions API、
MCP resources、只读调用并发上限，并且每周发版、minor 里带破坏性变更。工具集大部分是领域工具，Strands 替不掉，能省的只有
通用文件工具，而这些工具带着 Agentspace 语义（spill、按区域编辑、配额、Skill 文本遮罩）。(2) 用 OpenSandbox（1.3.0，
2026-11-30）统一沙盒：**采用**。Agent 的所有进程（bash、Python、rg/fd、Skill 脚本）进入每个 Run 一个的沙盒容器，
只挂载该 Run 的 Agentspace 和代码里声明的只读层；出网由沙盒的出口策略按 Run 钉住。删掉 Landlock、环境变量黑名单、
`trust` 模式和“不可用就裸跑”的降级。单兵部署用 Docker 运行时，SaaS 用 Kubernetes 运行时加 Kata（服务器拒绝 gVisor 与网络策略同用），代码同一条路径，
只差配置。浏览器池第二阶段迁入同一套沙盒。2026-12-05 在 Mac 上的嵌套 Linux VM（Lima，非生产硬件）里补做了 Linux 主机检查
和第 4 步 SaaS 形态（k3s + Kata 4.4.0 + NFS RWX + 默认拒绝出网）：都通过，没有需要另走的代码路径；Kata 冷启动超过
adapter 的 60 秒请求超时，记为待办（上生产前实测）；K8s 上 execd 的 200 ms 收尾等待无法从部署侧调低，已改为由 adapter 在两种运行时的创建请求里统一传入。

## Context

The product has to serve two shapes with one code path:

- **Single operator ("单兵")**: one person, one machine, Docker Compose, `auth_mode: none`, often macOS with
  Docker Desktop. The Agent should be strong: it installs packages, runs long scripts, drives a browser.
- **SaaS**: many owners on shared infrastructure, `jwt`, horizontal workers. One owner's Agent must not reach
  another owner's files, the deployment's network, or the cloud metadata endpoint.

Today's isolation serves neither well:

- **Confinement is in-process and patch-shaped.** Every Agent process is a child of the answering process.
  `environment/confinement.py` applies a Landlock allow-list, `environment/child.py` builds the child environment
  from a deny-list of secret-looking variable names, and the corpus tree is mounted in the same container. On
  macOS, or a kernel or profile without Landlock, the Run proceeds unconfined and records `unavailable`
  (ADR 0024). The single-operator path on a Mac therefore runs the Agent with the host user's full view.
- **Egress is unenforced for the Agent.** ADR 0024 leaves egress to the deployment. Only the browser has a
  policy (Squid, denying non-public destinations); `bash` can reach `169.254.169.254`, the Compose network and
  PostgreSQL's port. For SaaS that is the disqualifying gap.
- **The browser pool is fixed.** Two pool members and a headed one are Compose services, so concurrency is a
  Compose edit and every Run's Chromium shares a container with other Runs' contexts.

The request that opened this record also asked whether the Strands Agents SDK should become the harness core,
with its model configuration, tools, MCP client, Skills and session layers replacing ours. That was evaluated
against the latest releases and is recorded under [Considered options](#considered-options).

Facts below are from primary sources as of 2026-12-04: OpenSandbox `release-1.3.0` (repository now
`opensandbox-group/OpenSandbox`, Apache-2.0, server, SDK and images versioned together) and `strands-agents`
1.69.0 (repository now `strands-agents/harness-sdk`).

## Decision

### 1. One sandbox per Run, leased like the browser

- `sandbox` replaces `trust` as the only enabled execution mode: `disabled | sandbox`. A configuration that
  names `trust` fails validation; no alias.
- A Run's **RunSandbox** is created on first need (the first process the Run spawns), shared by the Run's Agent
  Sessions (a Child shares its parent's Agentspace, ADR 0025), and killed at settlement before the
  coordinator's terminal write. It is the browser's lease model (ADR 0032) applied to processes: the lease
  counts as live exactly while the Run's lease does, the sandbox's TTL is renewed while a process runs or is
  called, and the sandbox carries `run_id` and the fencing epoch as metadata. A call renews it once half of it is
  spent, and one task renews it every half TTL while any command of the Run is in flight, so a command may outlast
  the TTL. Upstream's renew-on-access ([OSEP-0009](https://github.com/opensandbox-group/OpenSandbox/blob/main/oseps/0009-auto-renew-sandbox-on-ingress-access.md))
  excludes the Docker runtime's direct access, so the application renews itself. A sandbox the service no longer
  has (an expired TTL after a long quiet stretch) is created again on the next process call; the files are on
  the volume, so only background processes are lost.
- A sweeper lists sandboxes by metadata and kills any whose Run lease is no longer live. The OpenSandbox TTL is
  the backstop, not the mechanism.
- Recovery needs nothing new: `bash` and the other process tools are `replay_policy="never"`, so a recovered
  attempt settles them `outcome_unknown` and starts a fresh sandbox on first need. No process state is durable
  today either.

### 2. The port stays; the process half moves into the sandbox

`ExecutionEnvironment` keeps its shape. An engine port, `ProcessSandbox`, carries its `run`, and a new
adapter, `adapters/opensandbox`, implements it through the sandbox's command API, streaming stdout/stderr into
the same `ProcessOutputSink`. It is the only module that imports the `opensandbox` SDK. The `rg` and `fd` the
search tools call are the image's, found on the sandbox's `PATH`, so the application no longer discovers,
version-checks or downloads them (`SearchToolchain` and its settings are deleted); the image build enforces
their minimum versions.

File operations (`read`, `write`, `edit`, integrity and quota scans, epoch copies, spills, the Agentspace
Inventory) stay where they are, in the application, on the Agentspace volume. The sandbox mounts that same
volume's epoch directory at the same absolute path the application uses (named volume with `subPath` on Docker, a `ReadWriteMany` PVC on
Kubernetes). ADR 0022's epoch handoff and its integrity refusals (links, special files) keep working unchanged,
and nothing about the durable Run moves into a component without fencing.

### 3. The allow-list becomes the mount list

The sandbox sees nothing it is not given: no corpus, no configuration, no project tree, no other Run, no
application environment. Every tree is mounted at the absolute path the application uses, so no path is
translated between the application's file tools and the sandbox's processes. ADR 0024's declared layers map
one to one onto mounts:

| ADR 0024 layer | Sandbox mount |
|---|---|
| The Run's Agentspace epoch | read-write, the working directory |
| Operator-global Skill root | read-only, executable |
| The binding owner's Skill shard | read-only, executable, owner's `subPath` only |

The rule that the allow-list is code, and the composition-time refusal of any layer that overlaps the corpus or
the application tree, stay. A deny-list over environment variables is no longer needed and is deleted: the
sandbox's environment is exactly what the adapter passes.

The sandbox image is the application's own image: the same interpreter, the packages the built-in Skills call
(SciPy, polars, pyarrow, fpdf2, openpyxl), `rg`, `fd`, `echarts-render`, `html-report` and the packaged
built-in Skills' assets, so the toolchain is today's by construction and there is no second image to keep in
step. It carries no configuration or secret (configuration is mounted into the application's container, not
baked), and the installed package it contains is the runtime prefix ADR 0024 already let the Agent read. The
sandbox overrides its entrypoint and runs as its `USER app` (uid 1000).

### 4. Egress is pinned per Run and enforced by the sandbox

The sandbox's network policy is a Runtime Policy read at the door and pinned into the Run (ADR 0042), so a
recovered attempt applies the policy its acceptance saw. Enforcement uses OpenSandbox's `dns+nft` mode (the
default `dns` mode does not enforce IP or CIDR rules). Two shipped defaults:

- **Single operator**: allow public destinations, deny the non-public ranges Squid denies today
  (RFC 1918, link-local including the metadata address, loopback, CGNAT, documentation and multicast ranges).
- **SaaS**: default-deny, with an operator allow-list (package indexes, the deployment's model endpoints if a
  Skill needs them) and the same non-public deny floor as an operator overlay that no Run policy can lift.

### 5. No silent fallback

If the sandbox service is unreachable or refuses a create, the Run defers as a dependency outage with the
existing backoff and ten-deferral budget, and fails `dependency_unavailable` after that. There is no
unconfined host-process path. `/health` reports the sandbox runtime as a closed value
(`disabled`, `opensandbox:docker`, `opensandbox:kubernetes`, with `+kata` when a secure runtime is
configured) where it reported the Landlock ABI. The Agent is still not told.

### 6. Two deployment shapes, one code path

| | Single operator | SaaS |
|---|---|---|
| OpenSandbox runtime | Docker (Compose service, `docker.sock`) | Kubernetes (BatchSandbox or agent-sandbox provider) |
| Isolation | runc + dropped capabilities + seccomp, plus the in-sandbox `[hardening]` floor | Kata via `[secure_runtime]`, plus the same in-sandbox floor |
| Agentspace volume | named volume, `subPath` per epoch | `ReadWriteMany` PVC, `subPath` per epoch |
| Egress default | public allowed, non-public denied | deny, operator allow-list, non-public floor |
| Warm start | none until measured to matter | none: a pooled pod is made before its Run and cannot take the Run's own `subPath` |

OpenSandbox's own tenants are not used: DlightRAG is the sandbox service's only client and holds its API
key; owners are separated by a sandbox per Run, the mount list, and (in SaaS) the secure runtime. Its server is
single-replica; a restart leaves running sandboxes running, and a Run that cannot reach it defers.

### 7. The browser follows in a second slice

The `browser` tool, `RunAgentBrowser`, the Agent Page, Agent Accounts, the mailbox and the live view keep their
contracts. What changes is where Chromium runs: `PooledBrowserProvider` is replaced by a provider that creates a
browser sandbox from the existing `dlightrag-agent-browser` image on first need, connects Playwright through
the sandbox's port proxy, and applies the non-public deny floor as its egress policy. The fixed
`agent-browser-1`, `agent-browser-2` and `agent-browser-headed` services and their endpoint configuration are
deleted. Squid is deleted only if the spike proves `dns+nft` refuses every probe Squid refuses (below);
otherwise the browser sandbox runs in OpenSandbox's `forward` egress mode with Squid as its upstream.

## Considered options

### Rebuild the kernel on the Strands Agents SDK — rejected

Strands 1.69.0 is a capable SDK: hooks and middleware that can rewrite or cancel tool calls, plugins (Skills,
context offloading, goal loops), providers for Anthropic, OpenAI Chat and Responses, Gemini and Bedrock, an
`MCPClient` that is a tool provider, a `Sandbox` abstraction, interrupts, OpenTelemetry. It fails here on the
properties this product is built on, not on features:

- **Durability.** Our loop is a pure interpreter over a persisted `OperationState`: the request snapshot
  commits before each provider call, each tool effect settles by its replay contract under the Run's lease and
  epoch, a crash mid-batch recovers on another worker, Forks open at a recorded turn, Children are durable
  roster rows. Strands' loop state lives in the process; its session managers persist a snapshot per message
  or per invocation and take no distributed lock (our Run lease would supply that), in-flight background
  tasks become `failed` on restore, conversation-manager rewrites are not persisted through the repository
  session manager (issue #5695), and its graph restore restarts from the entry point (#5671).
  A layered design is conceivable: middleware can short-circuit `InvokeModelStage` and `ExecuteToolStage`,
  so a wrapper could commit the request snapshot before a model call and return a recorded result instead
  of dispatching a settled effect, and our providers could be wrapped as custom `Model` subclasses. What
  Strands would then own is the loop's control flow only, while persistence, recovery, compaction, Children
  and fencing stay ours, and three gaps remain: executors are concurrent or sequential for the whole agent
  with no per-tool read-only marking, no cap and no custom executor (ADR 0029 cannot be expressed); what
  the loop does with a dangling `toolUse` after a crash is undocumented; and the Python SDK splits an
  interrupted batch across cycles rather than resuming it.
- **Provider wires.** No Gemini Interactions API (ADR 0030 depends on it). The Responses model drops
  non-text assistant history and can emit a reply twice (#6587). A `drop_block` retry latches on a shared model
  instance and affects every conversation on it (#6343): a multi-tenant bug by construction.
- **Prompt-prefix stability (ADR 0015).** Open issues on cache points moving with history management (#6393),
  summarizer calls billed as uncached writes (#5883), cache points sent to models that refuse them (#6342).
- **Tool execution.** No concurrency cap and no read-only distinction (#5889, #762); ADR 0029 runs up to
  sixteen read-only calls at once and settles them in source order.
- **MCP.** No resources support found in `MCPClient`; ADR 0062 reads resources on demand. Our client pins DNS
  per request against SSRF, which a SaaS deployment needs.
- **What it would remove is small.** Most tools are domain tools Strands has no equivalent for
  (`search_knowledge_base`, `read_resource`, `attach_artifact`, goals, schedules, memory, owner Skills,
  `spawn_agent`, the browser with accounts). Its vended file and shell tools would replace `ls`/`find`/`grep`/
  `read`/`write`/`edit`/`bash`, which carry Agentspace semantics they lack: spills and continuations, region
  edits (ADR 0072), quotas and integrity, protected Skill text (ADR 0061), required reads (ADR 0057).
  `AgentSkills` is progressive disclosure only; required reads, gate cards, delivery verifiers and sealed
  artifacts would still be ours. Its model configuration covers chat calls; embedding, rerank, vision, the
  catalogue's reasoning maps and capacity scheduling would stay.
- **Churn.** Roughly one or two releases a week, breaking changes in minors (1.64–1.68 each carried some), the
  repository renamed, and `strands-agents-tools` deprecated in favour of tools shipped a month ago.

Revisit if Strands gains effect-level durable execution with external fencing, or if DlightRAG decides to ship
its retrieval and memory as Strands plugins for Strands users — an interop package, not a kernel swap.

### Use Strands' `Sandbox` abstraction with an OpenSandbox backend — rejected

It would put a Strands dependency under our port to gain an interface with the same operations as
`ExecutionEnvironment`. Strands ships Docker and SSH sandboxes, and no OpenSandbox backend exists.

### Keep Landlock and add an egress proxy for `bash` — rejected

It fixes egress and leaves macOS unconfined, the corpus mounted beside the Agent, the secret deny-list, and a
shared kernel and container between owners. It is more patching of the same shape.

### Isolate with OpenSandbox's in-sandbox `isolation` sessions (bubblewrap) inside one shared sandbox — rejected

It is a second mechanism inside the first, and it brings back the shared-container property this record removes.

### Use the OpenSandbox MCP server instead of the SDK — rejected

The Agent would see sandbox lifecycle as tools, and the Run would lose the lease, the mount list and the pinned
egress policy, which are the point.

## Consequences

### Landing order

Each slice is one bounded package with its own review; the next starts after the previous merges.

0. **Spike (gate for everything else).** Run `opensandbox-server` 1.3.x in Compose on macOS Docker Desktop and
   on Linux. Prove, with one script kept as the integration test's seed:
   named-volume `subPath` mounts read-write and read-only; the async SDK on Python 3.14 (installs and imports;
   not in the classifiers); command streaming and interrupt; `dns+nft` refusing `169.254.169.254`,
   `10.0.0.0/8`, `host.docker.internal`, the Compose network's PostgreSQL port, and a DNS name that resolves to
   a private address, while a public HTTPS fetch and `pip install` succeed; issue #1702 (egress sidecar port
   probe on Docker Desktop) not reproducing or worked around; create-to-first-command latency. The outcome
   decides Squid's fate in slice 3 and whether a warm pool is needed.
1. **Process sandbox.** `adapters/opensandbox` (the `run` half of `ExecutionEnvironment`, the RunSandbox lease,
   the sweeper), the application image as the sandbox image, the mount list from declared layers, the pinned egress
   policy, the `/health` value, the Compose service and its configuration. Delete `confinement.py`, `child.py`,
   the Landlock helper, the local process spawning in `local.py`, the `trust` literal and its validation sites,
   and the tests that exercise only those. Unit tests use a fake of the port; one integration test runs against
   the real service: the corpus is not visible, a declared data layer is read-only, a Skill script runs, a denied
   destination is refused.
2. **Docs.** ADR 0024 and ADR 0032 get a "superseded in part by 0122" status line;
   [architecture](../architecture.md), [configuration](../configuration.md), [security](../security.md),
   [operations](../operations.md) and the domain language's Execution Environment term are revised.
3. **Browser sandbox.** The provider in [Decision 7](#7-the-browser-follows-in-a-second-slice), the deleted
   Compose services, and Squid deleted or moved behind `forward` mode per the spike.
4. **SaaS profile.** The Kubernetes runtime with Kata, the RWX PVC and the default-deny policy,
   documented as a deployment shape in Operations. No code path differs from slice 1. Done 2026-12-05
   ([Operations](../operations.md#saas-deployment), [results](#saas-profile-results-step-4-2026-12-05)).

This is harness work: it is not specific to any vertical and goes to DlightRAG with the next export.

### Spike results (step 0, 2026-12-04)

OpenSandbox 1.3.0 in Compose on macOS Docker Desktop, SDK client on Python 3.14.7. All ten checks passed; one
was partial (sidecar start, below). Figures are p50/p95 over n=10 unless stated.

| Check | Result |
|---|---|
| Async SDK on Python 3.14 | Works (installs, creates, streams, kills). |
| Arbitrary image | `python:3.14-slim` and `dlightrag:local` both start; the image's `USER` and `PATH` hold. `rg` and `fd` are present. SciPy, polars and pyarrow were missing only because that local image predated their addition to the dependencies. |
| Volumes | Read-write `subPath` on a named volume is visible both ways at once; a read-only mount refuses writes; a sibling `subPath` is invisible to `ls`, `../`, `find` and `grep`. |
| Commands | Incremental stdout/stderr, exit codes, working directory, explicit environment (none of the server's 14 variable names leaks), timeout, interrupt (grandchildren reaped), background logs. |
| Egress, single operator | With the non-public deny set, every probe that connects without a policy times out (nft drop): the Docker host's published ports, a container on the default bridge, a container on another Compose network, the metadata address, and `nip.io` names resolving to private addresses. Public HTTPS and `pip install` work. |
| Egress, SaaS | Default deny plus two package-index domains: `pip install` works, everything else is NXDOMAIN or dropped; `patch_egress_rules` takes effect on the next request. A sandbox process cannot change its own policy (the sidecar's policy API answers 401 without a token). |
| Sidecar start (#1702) | 1 failure in 80 policy creates (`SANDBOX_START_FAILED`, a host port already in use), and 1 `COMMAND_STREAM_INCOMPLETE` in about 100 first commands, not reproduced. |
| Latency | Create to first command complete: 0.55/0.60 s without a policy, 1.89/1.90 s with one. A warm command round trip is 0.21 s, all of it execd's `EXECD_API_GRACE_SHUTDOWN` (200 ms default); at `10ms` it is 13 ms with output intact over 15 runs and 8 policy rounds. |
| Server restart | Sandboxes, their background processes and policies survive `docker restart` and a recreated server container; `Sandbox.connect` reattaches. |
| Limits | CPU, memory and a 4096 pids limit apply; capabilities dropped as configured, `no-new-privileges`, seccomp on. |

What the spike changes in this decision:

- **Volume names.** `pvc.claimName` must match `^[a-z0-9]([-a-z0-9]*[a-z0-9])?$`, so the Agentspace, owner Skills
  and data-layer volumes get explicit hyphenated Compose `name:`s. The existing volumes are copied into the new
  ones once, after a backup, and the old ones are kept until the copy is verified; a data layer's volume is never
  deleted as part of this. The adapter passes `createIfNotExists=False`, so a missing volume is a
  refusal (`PVC_NOT_FOUND`), never a silently created empty one.
- **`subPath` is a bind of the volume's host directory**, not a Docker subpath. A missing directory is created
  `root:root` without error, and the server cannot check it for links. The application therefore creates and
  owns every `subPath` before it creates the sandbox, and the path components are application-generated
  identifiers checked not to be links, which the epoch handoff's integrity refusals already guarantee for the
  Agentspace.
- **The sandbox runs as the image's user.** The application image's `USER app` (uid 1000) is the
  application's own uid, so files the Agent writes are the application's to read and copy. This is why the
  sandbox image is the application image rather than a separate one.
- **Every sandbox gets a policy.** Without one, a sandbox reaches the Docker host's published ports, every
  container on the bridge and other Compose networks, and other sandboxes' unauthenticated `execd`. The
  non-public deny set is therefore part of every policy, single operator included, and is never optional.
- **Server configuration that ships**: `publish_host = "${OPENSANDBOX_PUBLISH_HOST:-127.0.0.1}"` (the default
  `0.0.0.0` publishes each sandbox's unauthenticated `execd` to the LAN; the bridge-gateway address upstream
  documents fails on Docker Desktop, and loopback fails on a Linux host, so the address is per platform),
  `EXECD_API_GRACE_SHUTDOWN=10ms` through `[docker] sandbox_env` (since step 4, the adapter's create request on
  both runtimes instead), and `execd`'s access token if the Docker runtime can enforce one (to be settled in
  slice 1).
- **Transient failures.** The adapter retries a create once on `SANDBOX_START_FAILED`. A command whose stream
  ends without a terminal event returns a model-visible failure on that call; it is not retried, because a
  process call is not replayable.
- **The sweeper matches two labels**: `opensandbox.io/id` on the sandbox and `opensandbox.io/egress-sidecar-for`
  on its egress sidecar, which carries no id label.
- **Squid is deleted in slice 3.** `dns+nft` refused every address-layer probe Squid refuses. Squid's port rule
  (80 and 443 only) is re-expressed as a policy port rule if the schema allows it with a default-allow policy,
  and dropped otherwise; slice 3 settles which.
- **Limits that do not hold on Docker Desktop.** The server sets no memory-swap limit, so `memory=1Gi` reaches
  about 2 GiB; a `disk` quota is accepted and not enforced. The Agentspace quota stays the application's own
  check, as today. Both are rechecked on a Linux host before the SaaS profile.
- **Not covered**: concurrent creates, TTL expiry and renewal, Kata and Kubernetes, the `deny.always`
  operator overlay on Docker, and a real metadata service (Docker Desktop has none listening, so the spike
  shows the rule is installed and the traffic dropped, not a refused call to a live service).

The spike's script and configuration are in the session scratchpad; slice 1 rewrites what it needs as the
integration test rather than keeping the script.

### Audit amendments (2026-12-04)

An audit of slice 1 against OpenSandbox 1.3.0, the pinned release, changed the following. The adapter is
pre-aligned to 1.3.1 where that also works on 1.3.0.

- **A command may outlast the TTL.** A call renewed the sandbox only when it started, so a command with no
  timeout was ended with its sandbox under a Run that was alive. Now one task per sandbox renews it every half TTL
  while any command is in flight, and ends with the last. A renewal that fails is tried again an eighth of a TTL
  later, since half a TTL later is the moment it expires; one the service answers "gone" ends the task and leaves
  the Run to the command's own failure and the next call. Live, with `ttl_seconds=60`, `sleep 90` as the first
  command was ended at 62 s without the task and finished at 96 s with it.
- **Kata, not gVisor.** The server answers 400 to `secure_runtime = "gvisor"` together with a `network_policy`, and
  every sandbox has one. Upstream recommends [Kata](https://github.com/opensandbox-group/OpenSandbox/blob/main/docs/guides/secure-container.md).
- **`publish_host` is per platform**: loopback on Docker Desktop, the docker0 gateway on a Linux host, where a port
  bound to loopback is not reachable through `host-gateway` (`OPENSANDBOX_PUBLISH_HOST`).
- **The in-sandbox floor is on, from a file baked into the application image** (`docker/opensandbox-isolation.toml`,
  [privilege reduction](https://github.com/opensandbox-group/OpenSandbox/blob/main/docs/guides/privilege-reduction.md)):
  `no_new_privs` and the seccomp deny-list are active, and `cap_drop` is `degraded` because `execd` runs as the image's
  `app` user and lacks `CAP_SETPCAP`; the processes have no capability in effect either way. The application logs the
  state once per process, as information when it is what the file asks for and as a warning when a layer it expects
  active does not hold (`IMAGE_PROFILE`, held to the file by a test). **Landlock is written in the file and off.** It is active on Docker Desktop's kernel (ABI 8),
  and with it on the 1.3.0 launcher writes its skipped and rejected paths (`/lib64`, `/workspace`, `/data`, and the
  `/etc` files Docker bind-mounts) to the stderr of every command, with no setting to silence them, and the file's
  paths are the Compose deployment's, so the `host` backend's Agentspace is unwritable. Turn it on when the launcher
  is quiet and its paths can follow the mount list.
- **The execd access token is the Docker runtime's.** A Kubernetes server that signs access
  (`[execd] auth_signing_key_file`) rejects a create that sets `EXECD_ACCESS_TOKEN`, so the adapter sends it, and its
  header, only for `runtime: docker`.
- **The role label is a setting of the adapter**, `agent-run` by default, and the sweeper lists by the same value. The
  integration suite uses `integration-test`, so the sweeper of an application sharing the server does not kill its
  sandboxes as orphans.
- **Failures.** A 409 on create (a delete during creation) is an outage, not a refusal; 1.3.1's
  `DOCKER::SANDBOX_NOT_RUNNING` means the sandbox is gone; and a sandbox whose state is neither `Running` nor
  `Pending` is killed, not only closed. On 1.3.0 a stopped container reads `Failed` in `get_info`, answers `renew`
  normally, and fails a command as a connection error, which the state check turns into "gone".

### SaaS profile results (step 4, 2026-12-05)

**Test bed, not production.** Everything below ran in one Linux VM on a Mac: Lima 2.3.0 (`vmType: vz`, nested
virtualization) on an Apple M4 Max under macOS 27.2, Ubuntu 26.04.1 LTS arm64 (kernel 7.0.0-38, 4 vCPUs, 8 GiB,
no swap, nothing of the Mac mounted). Docker Engine 29.10.1; k3s 1.37.3 with its own network policy controller;
Kata Containers 4.4.0 (`qemu` shim, QEMU 11.1.3, guest kernel 6.18.62); OpenSandbox 1.3.0 (Compose service of
this repository; the `base`, `controller` and `server` charts of the `release-1.3.0` tag); the application image
built from main at `bedcaa20`. No real data and no real keys. Latencies are a nested VM's and say nothing about
production. The isolation and egress results follow from the configuration and are expected to hold on production
hardware, which is still to be shown.

Linux host, Docker runtime (the check step 0 left open):

| Check | Result |
|---|---|
| Integration suite (`tests/integration/test_opensandbox_sandbox.py`) | 9 of 9 pass with `OPENSANDBOX_PUBLISH_HOST` at the docker0 gateway. A natively running client must resolve `host.docker.internal` to that gateway, as the application's container does through `host-gateway`. |
| `publish_host` | `execd`'s and the sidecar's ports bind the gateway address only. With loopback, the create fails ("egress sidecar did not become ready", connection refused): the ADR's per-platform rule holds. |
| `execd` token | Another container on the host is answered 401 without the token or with a wrong one. |
| Named-volume `subPath`, from inside the application image | The sandbox runs as uid 1000 in the Agentspace at the application's path; its writes are the application's to read; a sibling Run's directory is absent. |
| Egress | Open: the metadata address, `10.0.0.1`, a listener on the docker0 gateway, a service on the Compose network, the VM's LAN address and a `nip.io` name for a private address are all dropped; public HTTPS works. Allowlist: only the listed domains resolve; a public IP is dropped. |
| Latency | Create to first command 1.7–2.5 s with a policy; a warm command 13 ms. |
| Limits | `memory.max` holds (a 900 MiB allocation under 512 MiB is killed); `memory.swap.max` equals the memory limit, so a host with swap allows as much again in swap; a disk quota is accepted and not enforced (overlay2 on ext4). |

Kubernetes with Kata (step 4), through the same adapter, with settings only (`runtime: kubernetes`,
`secure_runtime: kata`, `storage.backend: volume`):

| Check | Result |
|---|---|
| Own kernel | The sandbox reports kernel 6.18.62 on a 7.0.0 host. The server checks the RuntimeClass at startup. |
| RWX PVC | A static NFS volume, one claim in the application's namespace and one of the same name in the sandbox namespace on the same export: the Run's epoch mounts by `subPath` at the application's path, writes are visible to the application, a sibling Run is absent, the sandbox is listed by its `run_id` metadata. |
| Egress, allowlist | The metadata address, the API server's and the sandbox service's Service addresses, a pod address, the node address and a public IP are dropped; a `nip.io` name for a private address and unlisted domains are NXDOMAIN; the listed package index works. |
| Egress, open | The same floor holds; public HTTPS works; ports outside the operator's `reachable.ports.cap` (53, 80, 443) are dropped. |
| Operator overlay | A Run policy that allows the Service range and the metadata address is still refused: `deny.always` in the egress image wins. |
| `execd` signing | The endpoint is the pod address with a server-derived header; no token or a wrong one is 401, the derived one 200. The adapter sends no token on Kubernetes, as slice 1 decided. |
| Ingress NetworkPolicy | With the sandbox namespace open only to the application's and the service's namespaces, a pod elsewhere is refused on `execd`'s port, the application still drives its sandbox and creates still succeed. |
| Operator-global Skills | A host path on the node, allowed by the server, mounts read-only under Kata. |

Findings, one left open and one changed in code:

- **Kata in the nested VM** needed `cpu_features = ""` (QEMU has no `pmu` property for the nested vCPU), and
  `kata-deploy` fails unless its default shim is one it installs. Both are test-bed or install notes, in
  Operations.
- **Create latency (open).** A Kata cold start took 54–119 s from create to first command in the nested VM,
  more than the adapter's fixed 60 s request timeout, so a create was an outage until the probe raised that
  constant; the abandoned pod lived until its TTL, which the sweeper would have ended sooner. The image was
  already on the node, so the time is the nested VM's Kata and container start, not a pull. Production nodes were
  not measured: measure create to first command there, with the image pre-pulled, before the first tenant; if it
  does not fit, the request timeout becomes a setting.
- **`execd`'s close grace on Kubernetes (changed).** A warm command took 0.40–0.60 s; with
  `EXECD_API_GRACE_SHUTDOWN=10ms` in the create request's environment, 0.21–0.31 s. Compose set it through
  `[docker] sandbox_env`, which Kubernetes lacks, and a BatchSandbox template cannot add it because the server's
  merge replaces the containers list. So the adapter now sends it in every create request, on both runtimes,
  and the Compose setting is gone: one value in one place. On the Linux host the Docker path still measures
  12 ms a warm command and passes the integration suite.
- **The operator-global Skills** are a host path in this shape too, the same path on every node; a volume for them
  would suit a cluster better, and is not needed to run.

OpenSandbox 1.3.1-rc.1 (2026-12-04) changes nothing these results depend on; what it changes for the deployment
is in [Operations](../operations.md#opensandbox-131).

### Versions

OpenSandbox's SDK still carries an Alpha classifier and its minors have carried breaking changes (1.3.0:
`execd` as init by default, removed routes, renamed metrics). The server image, `execd` image and the
`opensandbox` SDK are pinned to one release and held together by `scripts/verify_release_contract.py`, as the
Playwright pin is.

### What this costs

- The single-operator stack gains one service (`opensandbox-server`, which holds the Docker socket and is
  therefore root on the host). That is the same trust a Compose user already gives Docker.
- Each process call crosses an HTTP hop to `execd`. `rg` and `fd` calls pay it too; the spike measures it.
- A Run's first process waits for a container start. Measured in the spike; a client-side pool is the remedy
  if it matters.
- Code removed is modest (the confinement and child-environment modules, the local spawner, the browser pool's
  fixed endpoints, three Compose services); the gain is isolation that holds on every platform and egress that
  is enforced, not line count.
