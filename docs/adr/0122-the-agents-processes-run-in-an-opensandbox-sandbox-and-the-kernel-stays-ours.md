# ADR 0122 — the Agent's processes run in an OpenSandbox sandbox, and the agent kernel stays ours

**Summary / 摘要**

The Agent's processes (`bash`, `grep` and `find`, a Skill's scripts) run in one OpenSandbox sandbox per Run, created on
the Run's first process and killed when the Run settles. The sandbox mounts the Run's Agentspace read-write and each
read-only layer a capability declares in code, at the paths the application uses, and nothing else; a Skill reaches it
as a copy in the Agentspace, never as a mount. Egress is a Runtime Policy pinned into the Run and enforced outside the
sandbox, with the non-public ranges denied in every profile. There is no unconfined fallback: a sandbox service that
does not answer defers the Run. A single operator runs the Docker runtime from Compose, many owners run Kubernetes with
Kata, with the same code and different settings. The Agent Browser stays the Playwright pool of ADR 0032. The agent
kernel stays ours: a PostgreSQL-backed, fenced, event-sourced loop that the in-memory loop of the Strands Agents SDK
cannot replace.

Agent 的进程（`bash`、`grep`、`find`、Skill 脚本）在每个 Run 一个的 OpenSandbox 沙盒里运行：Run 的第一个进程触发创建，
Run 结算时销毁。沙盒只挂载该 Run 的 Agentspace（可写）和代码里声明的只读层，路径与应用所见一致；Skill 以 Agentspace
里的副本出现，不作为挂载。出网是钉进 Run 的 Runtime Policy，由沙盒之外执行，任何档位都拒绝非公网地址。没有不受限的
后备路径：沙盒服务不应答时，Run 延后。单兵部署用 Compose 里的 Docker 运行时，多租户用 Kubernetes 加 Kata，代码相同、
只差配置。Agent 浏览器仍是 ADR 0032 的 Playwright 池。agent 内核保持自有：PostgreSQL 上带 fencing 的事件溯源循环，
Strands Agents SDK 的内存循环替代不了。

## Status

Accepted and implemented. The Agent Browser is not in the sandbox: Chromium runs in the pool of
[ADR 0032](0032-the-agent-browser.md). The Kubernetes with Kata shape has been run on a nested-virtualization test host,
not on production nodes ([Operations](../operations.md#saas-deployment)).

## Context

The product serves two shapes with one code path:

- **Single operator ("单兵")**: one person, one machine, Docker Compose, `auth_mode: none`, often macOS with Docker
  Desktop. The Agent should be strong: it installs packages, runs long scripts, drives a browser.
- **SaaS**: many owners on shared infrastructure, `jwt`, horizontal workers. One owner's Agent must not reach another
  owner's files, the deployment's network, or the cloud metadata endpoint.

[ADR 0024](0024-the-agent-sees-only-its-workspace.md) states the property: the Agent's processes see only the
Agentspace and the read-only layers a capability declares. A process that is a child of the answering process cannot
hold it. It inherits the process's filesystem view, its environment and its network, and a confinement applied inside
that process depends on a kernel feature (Landlock) that a macOS host does not have and on a deny-list of secret-looking
variable names. Neither governs the network, so a shell could reach `169.254.169.254`, the Compose network or
PostgreSQL's port, which is the disqualifying gap for SaaS.

The request that opened this record also asked whether the Strands Agents SDK should become the harness core, with its
model configuration, tools, MCP client, Skills and session layers replacing ours. It should not, for the reasons under
[Considered options](#considered-options).

## Decision

### 1. One sandbox per Run, held for as long as the Run's claim

- `execution_environment` is `disabled` or `sandbox`, and `sandbox` is the only enabled mode: any other value fails
  configuration validation. With `disabled` a Run has no Agentspace and no path or process tools.
- A Run's sandbox is created on the first process the Run spawns, shared by the Run's Agent Sessions (a Child shares its
  parent's Agentspace, [ADR 0025](0025-a-child-inherits-capability-not-authority.md)), and killed when the Run settles,
  before the coordinator's terminal write. It is the lease model of the browser
  ([ADR 0032](0032-the-agent-browser.md)) applied to processes. The sandbox carries a role label (`agent-run`), the
  `run_id` and the fencing epoch as metadata.
- Its TTL (`answer.agent.sandbox.ttl_seconds`) is the backstop for a worker that died. A call renews it once half of it
  is spent, and one task renews it every half TTL while any command of the Run is in flight (a failed renewal is tried
  again an eighth of a TTL later), so a command may outlast the TTL. Upstream's renew-on-access
  ([OSEP-0009](https://github.com/opensandbox-group/OpenSandbox/blob/main/oseps/0009-auto-renew-sandbox-on-ingress-access.md))
  excludes the Docker runtime's direct access, so the application renews itself.
- A sweeper, run by every process that is not a reader, lists the sandboxes of its role every minute and kills any whose
  Run is not running with a live lease at the epoch the sandbox was made for, or whose metadata names no Run and epoch. A
  recovered attempt claims a newer epoch, so its predecessor's sandbox is an orphan at once. The role is a field of the
  adapter's settings, so a test suite that shares a server with a running application uses another and that
  application's sweeper does not kill its sandboxes. A Schedule's check command ([ADR 0103](0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md)
  Decision 17) runs in a sandbox of the same kind with no Run behind it: its metadata says `holder: check`, which the sweeper
  leaves alone, since there is no lease to lose; the check kills its own sandbox when it ends, and the TTL is the backstop.
- A sandbox the service does not have (an expired TTL after a long quiet stretch, or one stopped from outside) is created
  again on the next process call; a command that fails because its sandbox went away is told that processes started
  earlier are gone. A sandbox the service still holds in any state but `Running` or `Pending` is killed before another is
  created, not only dropped, so it does not stay until its TTL. The files are on the volume, so only background processes
  are lost.
- Recovery needs nothing of its own: no process state is durable. `bash` is `replay_policy="never"`, so a recovered
  attempt settles an interrupted call `outcome_unknown` and starts a fresh sandbox on first need; `grep` and `find` are
  replayable reads and run again.

### 2. The port is the engine's, the sandbox is an adapter's

`ExecutionEnvironment` keeps the file operations in the application and sends one thing across a port: `run`. The engine
names `ProcessSandbox` and `SandboxProvider` (`engine/agent/environment/sandbox.py`) and no sandbox product;
`adapters/opensandbox` implements them through the sandbox's command API, streaming stdout and stderr into the Run's
`ProcessOutputSink`, and is the only module that imports the `opensandbox` SDK (an import-linter contract holds it).

File operations (`read`, `write`, `edit`, the integrity and quota scans, epoch copies, spills, the Agentspace Inventory)
stay in the application, on the Agentspace volume, and nothing about the durable Run moves into a component without
fencing. The sandbox mounts that volume's epoch directory at the absolute path the application uses, so the epoch
handoff and its integrity refusals (a link or a special file in the Agentspace;
[ADR 0022](0022-session-owned-memory-and-run-owned-products.md),
[RunRuntime](../run-runtime.md#agent-session-recovery)) apply to what the sandbox's processes write. The `rg` and `fd`
the search tools call are the image's, found on the sandbox's `PATH`.

### 3. The allow-list is the mount list

The sandbox sees nothing it is not given: no corpus, no configuration, no project tree, no other Run, no application
environment. A sandbox gets two kinds of mount, each at the absolute path the application uses, so no path is translated
between the application's file tools and the sandbox's processes:

| Mount | Access |
|---|---|
| The Run's Agentspace epoch | read-write, the working directory |
| Each layer a capability declares in code (`DeclaredLayer`), such as a shared data store | read-only, named to the capability's scripts by an environment variable the layer declares |

The core declares no layer; a capability declares the layers it needs where it is composed. The list is code and not
configuration, and composition fails at startup for a declared layer that equals, contains or is contained by the corpus
working directory or the project tree.

A Skill is not a mount. `load_skill` lays down every file of the Skill but its kit under `skills/<name>/` in the
Agentspace, and `materialize_skill` lays the kit down below it, for the built-in, operator-global and owner tiers alike;
a required read of a Skill's document ([ADR 0057](0057-a-skill-names-what-a-run-must-read.md)) is a `read` of that copy.
The operator-global and owner Skill roots are read by the application only; each is checked at startup against the same
forbidden trees, because a copy of a root inside one would copy what the Agent may not see.

Where the mounts come from is `answer.agent.sandbox.storage.backend`:

- `volume` (Compose, Kubernetes): each tree is a `subPath` of the named volume the application mounts there, a Docker
  named volume or a `ReadWriteMany` claim of that name in the sandbox namespace. A `subPath` is a bind of the volume's
  directory, which the service creates as root when it is missing and cannot check for links, so the application creates
  every directory itself as its own user and refuses a link in any component before it creates the sandbox. The sandbox
  is asked never to create a volume, so a missing one is a refusal. The service accepts only volume names of lowercase
  letters, digits and hyphens, so the Compose volumes a sandbox mounts have explicit names that follow the project, and
  the application refuses at start a name the service would refuse.
- `host`: a natively running application binds each tree at its own path, with no link in any component.

A sandbox's environment is the image's own variables plus what the adapter passes: a writable `HOME` and temporary
directory inside the Agentspace, a fixed locale, time zone and terminal, and each declared layer's variable. Nothing of
the application's environment reaches it, so there is no deny-list to maintain.

The sandbox image is the application's own image (`answer.agent.sandbox.image`), so the toolchain a Run's scripts use is
the one the application ships and there is no second image to keep in step: the interpreter and the packages the lock
installs, `rg` and `fd` (the Dockerfile pins them and fails the build below a minimum version), `node`, `markitdown`,
`uv` (at the `UV_VERSION` the build already uses), and the chart renderers `echarts-render` and `html-report`. The venv
is root-owned and read-only, so a library the image lacks is not installed into it: a process runs
`uv run --with <package> python ...` or `uv pip install --target <directory in the workspace> <package>`, and what it
installs, its cache included, lives under its `HOME` in the Agentspace and never in the image. That install is a fetch
like any other and follows the Run's egress profile, so an `allowlist` deployment lets `pypi.org` and
`files.pythonhosted.org` through. It carries no configuration or secret (configuration is mounted
into the application's container, not baked in), and the installed package it contains is readable inside the sandbox.
It runs as the image's `USER app` (uid 1000), the application's own, so what the Agent writes is the application's to
read and copy; the image's own `CMD` does not run, because the SDK's default entrypoint holds the sandbox open.

The image carries `execd`'s isolation file (`docker/opensandbox-isolation.toml`), so every sandbox starts with a floor
under the processes the Agent runs: `no_new_privs` and a seccomp deny-list are on. The capability layer reports
`degraded`, because `execd` runs as `app` and lacks `CAP_SETPCAP`, and the processes have no capability in effect either
way. Landlock is written in the file and off: the launcher writes its own diagnostics to the stderr of every command,
which the Agent would read in every tool result, and the file's paths are the Compose deployment's, so a natively
running application would find its Agentspace unwritable. The application logs the state of each layer when the first
sandbox's `execd` reports it (tried again until a read succeeds), as a warning where a layer the file expects active
does not hold or the sandbox reports no hardening state (`IMAGE_PROFILE` in `adapters/opensandbox/hardening.py`, held to
the file by a test).

### 4. Egress is pinned per Run and enforced by the sandbox

Which destinations a sandbox's processes may reach is the `sandbox_egress` Runtime Policy, read at the door and pinned
into the Run ([ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)), so a recovered attempt
applies the policy its acceptance saw, and a Run whose pin cannot be read gets the narrower profile. The service enforces
it in `dns+nft` mode (the default `dns` mode enforces domains only, not IP ranges). Every sandbox is created with a
policy, because without one it reaches the Docker host's published ports, every container on the bridge and other
sandboxes' unauthenticated `execd`. The non-public ranges (RFC 1918, link-local including the metadata address, loopback,
CGNAT, documentation, benchmarking, multicast, reserved, and IPv6 unique-local and link-local) are a constant in code,
listed ahead of every allow in both profiles, so a name that resolves to one of them is refused whatever the allow-list
says. The profile decides the rest:

- `open` (the default until an administrator writes the policy): public destinations are allowed.
- `allowlist`: everything is denied except the domains of `answer.agent.sandbox.egress_allow`.

A deployment for many owners runs `allowlist` and, in the egress image the sandbox service starts beside each sandbox,
an operator overlay (`deny.always` with the cluster's own ranges, and `reachable.ports.cap` with the permitted TCP ports)
that the sidecar evaluates ahead of every Run policy, so no policy can reopen a denied range
([Operations](../operations.md#egress)).

### 5. No silent fallback

If the sandbox service is unreachable, or a create fails the service's way (a start that failed twice, a 409 from a
delete during creation, a timeout), the Run defers as an `agent_sandbox` dependency outage with the usual backoff and
ten deferrals, and fails `dependency_unavailable` after that. A create that fails to start is tried once more. A request
the service refuses (a missing volume, a rejected policy, a bad key, an invalid parameter) is a configuration error, not
an outage: the Agent is told only that the environment could not be started, and the cause is logged for the operator. A
process call that breaks in transit is never retried, because a process call is not replayable: the adapter asks the
sandbox what became of it, and the call fails as that call's own failure (a sandbox that is gone says so, and the next
call creates another), unless the service itself does not answer, which defers the Run as an outage. There is no
unconfined host-process path.

`/health` reports the sandbox runtime as a closed value in `agent_shell_confinement` (`disabled`, `opensandbox:docker`,
`opensandbox:kubernetes`, with `+kata` when a secure runtime is configured), and so does the Run's trace. The Agent is
not told which runtime confines it; what its sandbox gives it is stated on the shell (decision 8).

### 6. Two deployment shapes, one code path

| | Single operator | SaaS |
|---|---|---|
| Sandbox service | the `opensandbox` Compose service, Docker runtime, holding `docker.sock` | OpenSandbox's charts, Kubernetes runtime |
| What holds a sandbox | a container on the host's kernel: dropped capabilities, `no_new_privileges`, a 4096-process limit, plus the in-sandbox floor | a pod in a Kata VM with a kernel of its own (`secure_runtime: kata`), plus the same floor |
| Agentspace volume | named volume, `subPath` per epoch | `ReadWriteMany` PVC in the sandbox namespace, `subPath` per epoch |
| Egress | `open` over the non-public floor | `allowlist` over the floor, and the operator overlay |
| `execd` access | a random token the application makes for each sandbox | a token the server signs (`[execd] auth_signing_key_file`); the application sends none, because a server that signs access rejects a create that sets one |

The settings are the same fields in both (`runtime`, `secure_runtime`, `storage.backend`, `egress_allow`;
[configuration](../configuration.md#agent)). `runtime` and `secure_runtime` state what the server is configured
with and do not configure it: they set the value `/health` reports, and `runtime` decides whether the application sends
an `execd` token. Kata is the secure runtime because the server refuses gVisor together with
a network policy, and every sandbox has one. The server publishes each sandbox's `execd` on one host address
(`publish_host`), never on all interfaces: loopback on Docker Desktop, the docker0 gateway on a Linux host, where a port
bound to loopback is not reachable through `host-gateway` (`OPENSANDBOX_PUBLISH_HOST`).

OpenSandbox's own tenants are not used: DlightRAG is the sandbox service's only client and holds its API key
(`DLIGHTRAG_ANSWER__AGENT__SANDBOX__API_KEY`, a secret in `.env`), and owners are separated by a sandbox per Run, the
mount list and, in SaaS, the secure runtime. The server is one replica; the sandboxes it started outlive its restart,
and a Run that cannot reach it meanwhile defers. Each sandbox is limited to `answer.agent.sandbox.cpu` and `memory`.
There is no warm pool: a pooled pod is made before its Run and cannot take the Run's own `subPath`. The adapter asks each
sandbox, in the create request on both runtimes, for a 10 ms close grace from `execd` (`EXECD_API_GRACE_SHUTDOWN`), which
otherwise waits before it closes each command's stream (200 ms by default).
[Operations](../operations.md#agent-sandbox-service) has the deployments, [Security](../security.md#answer-resources-and-execution)
what the boundary admits.

### 7. The browser stays outside the process sandbox

The `browser` tool, `RunAgentBrowser`, the Agent Page, Agent Accounts, the mailbox and the live view keep the contracts
of [ADR 0032](0032-the-agent-browser.md) and [ADR 0034](0034-agent-accounts-and-the-agent-mailbox.md). Chromium runs in
the pool of Playwright containers that ADR describes, behind its Squid proxy, not in a Run's sandbox, and a Run's
processes have no display and no browser of their own.

### 8. The shell is told what its sandbox is, and its command text is not judged for reach

Every `bash` call is a fresh `/bin/bash --noprofile --norc -c` that starts in the root of the Run's Agentspace epoch: a
`cd` or a variable lasts for that call only. What a command can reach is what the sandbox mounts and what its egress
policy allows, so a `cd` to any path runs and the sandbox answers for what is there.

The shell's description states, once and in one sentence each: the workspace (the Session's own, with its notes and a
scratch directory the next Run does not get, and that a Resource becomes a file only when `materialize` copies it); how
far the network reaches, from the profile the Run was pinned to at acceptance (`open` reaches public hosts and no
private address, `allowlist` only the operator's domains); that what a command fetches itself is no evidence the Run can
cite and carries none of the request headers the operator declares for a domain, so a source is cited with
`read_resource`; what the image holds (packages such as `numpy` and commands such as `rg`, `fd`, `node` and `uv`, with how to install a package the image lacks into the workspace, which a test
holds against the lock and the Dockerfile); and each read-only layer the Host declared, named by its environment
variable. For a Run that holds Skills, the file tools add that `skills/` is a read-only copy of the activated Skills'
files, which the Session does not carry. The `materialize` tool's own description says what copies and that data to
compute on is copied with `format='original'` and processed with `bash` in the sandbox. The egress comes from the
Module's pin and the layers from the Host's declaration, so the core words nothing of any vertical.

## Considered options

- **Rebuild the kernel on the Strands Agents SDK — not adopted.** It is a capable SDK (hooks, plugins, providers, an
  MCP client, a `Sandbox` abstraction), and it fails on the properties this product is built on. Our loop is an
  interpreter over a persisted operation state (`RunOperationState`): the request snapshot commits before each provider
  call, each tool effect settles by its replay contract under the Run's lease and epoch, a crash mid-batch recovers on
  another worker, Forks open at a recorded turn, and Children are durable roster rows. Strands keeps its loop state in
  the process, its session managers take no distributed lock and in-flight background tasks become `failed` on restore;
  a layered design (its middleware around our persistence) would leave it owning control flow only. It has no Gemini
  Interactions API ([ADR 0030](0030-gemini-uses-the-stateless-interactions-api.md)), and no read-only marking or
  concurrency cap for a tool batch ([ADR 0029](0029-read-only-calls-run-at-once-and-settle-in-source-order.md) runs up
  to sixteen read-only calls at once). Its MCP client has no resources support
  ([ADR 0062](0062-mcp-tools-are-declared-whole-and-resources-read-on-demand.md)), where ours also pins DNS per request
  against SSRF, which a SaaS deployment needs. It ships breaking changes in minor releases. Most of our tools are
  domain tools it has no equivalent for, and its file and shell tools lack the Agentspace semantics ours carry (spills
  and continuations, region edits ([ADR 0072](0072-the-edit-tool-addresses-a-region-not-only-a-string.md)), quotas and
  integrity, protected Skill text ([ADR 0061](0061-a-protected-skills-text-is-masked-at-the-readers-edge.md)), required
  reads ([ADR 0057](0057-a-skill-names-what-a-run-must-read.md))), so what it would remove is small.
- **Use Strands' `Sandbox` abstraction with an OpenSandbox backend — not adopted.** It would put a Strands dependency
  under our port to gain an interface with the same operations as `ExecutionEnvironment`; Strands ships Docker and SSH
  sandboxes and no OpenSandbox backend.
- **Keep Landlock in the answering process and add an egress proxy for `bash` — not adopted.** It fixes egress and
  leaves macOS unconfined, the corpus mounted beside the Agent, the secret deny-list, and one kernel and container shared
  between owners: more patching of the same shape.
- **Isolate with OpenSandbox's in-sandbox `isolation` sessions (bubblewrap) inside one shared sandbox — not adopted.** It
  is a second mechanism inside the first and brings back the shared container.
- **Use the OpenSandbox MCP server instead of the SDK — not adopted.** The Agent would see sandbox lifecycle as tools,
  and the Run would lose the lease, the mount list and the pinned egress policy, which are the point.
- **Refuse a `cd` out of the workspace root by reading the command text — not adopted.** It is a behavioural recovery and
  no boundary (an absolute path reads the same without a `cd`), and its refusal, which told the model to run `pwd`,
  taught a Run to prefix most of its later commands with `pwd;`.

## Consequences

The `opensandbox` SDK, the server, `execd` and the egress image are one release, pinned in `pyproject.toml`, `uv.lock`
and `docker-compose.yml` and held together by `scripts/verify_release_contract.py`, as the Playwright pin is. The SDK
carries an Alpha classifier and its minor releases have carried breaking changes.

What it costs:

- The single-operator stack runs one more service, `opensandbox`, which holds the Docker socket and is therefore root on
  the host: the trust a Compose user already gives Docker.
- Each process call crosses an HTTP hop to `execd`; `rg` and `fd` calls pay it too.
- A Run's first process waits for a container start.
- On the Docker runtime the server sets no swap limit of its own, so a sandbox may use as much swap again as its memory
  limit, and a disk quota is accepted and not enforced. The Agentspace quota is the application's own check.
- The adapter waits 60 seconds for the service to answer a create, fixed in the adapter and not a setting; a create that
  outlasts it is an outage the Run defers on. A Kata cold start took longer than that in the nested test VM, and
  create-to-first-command has not been measured on production nodes.
- A sandbox's image holds the installed package, so its source is readable inside the sandbox
  ([ADR 0024](0024-the-agent-sees-only-its-workspace.md)).
