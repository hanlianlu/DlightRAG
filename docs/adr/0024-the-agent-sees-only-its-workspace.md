# The Agent's processes see only the Agentspace

A Run's Agent is given a shell. If that shell were a child of the answering process it
would inherit everything that process can see: the corpus ingest tree, the application's
own files, and its credentials. The Agent's processes see only the Agentspace and
the read-only layers a capability declares in code, and the corpus is reached through
retrieval.

## Status

Accepted and implemented. The product property stated here is this decision; how the
confinement is built, a sandbox per Run that mounts only the Agentspace and the declared
layers, is [ADR 0122](0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md).

The shape is borrowed from [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness),
whose capability seams separate a swappable seam from the policy attached to it
and whose `fs/*` capability events attach that policy "without importing the
loop"; its browser-use and computer-use capabilities arrive as provider plugins
rather than as kernel features, and its [safety notice](https://github.com/deepseek-ai/deepseek-harness/blob/main/SAFETY.md)
reaches the same conclusion this decision does about what a sandbox in the
application can and cannot promise. The vocabulary here stays DlightRAG's own.

## Context

An Agentspace is deliberately outside the corpus plane: the configuration refuses
an `agent.workspace_root` that equals, contains, or is contained by `working_dir`
(`validate_agent_execution`). That rule governs *where files are written*. It says
nothing about *what a process may read*, and an Agent shell that is an ordinary process
in the answering container would see the corpus tree and the application's environment.

A live Run showed the difference. Asked for page counts, it listed
`/app/dlightrag_storage/inputs/personel/`, walked the parsed sidecars, ran
`pdfinfo`, and `pip install`ed a PDF library into its workspace. Another Run
grepped the parse output to recover page labels, which is cheaper than the retrieval
path it was meant to use. Nothing here was a model misbehaving: the shell was
offered a filesystem and used it.

That matters for two reasons, and only one of them is about isolation.
Retrieval is the product's path to the corpus: it is ranked, budgeted, cited,
authorised per owner, and it is the only path that still exists when a corpus
lives somewhere other than the answering host. An Agent that can open the source
files is not using a worse path, it is using a path that will not be there at
scale. Second, the corpus ingest tree is not only bytes: it is the plane the
application itself parses, stages, and serves, and a shell that can read it can
also read whatever the application leaves there.

## Decision

**Two execution modes.** `disabled` exposes no Agentspace and no path or
Bash tools. `sandbox` runs every Agent process in a sandbox of the Run's own, and it is
the only enabled mode (`execution_environment` is `disabled` or `sandbox`). The
confinement is part of what an enabled execution environment *is*, not a separate
switch, and there is no configuration value that widens what the Agent's processes may
see.

**The pipe is the seam, and the policy is attached to it.** Every Agent process
spawns through one call (`ExecutionEnvironment.run`), rooted at one admitted workspace,
and the adapter sends it to the Run's sandbox. File operations (`read`, `write`, `edit`,
the integrity and quota scans) stay in the application, on the Agentspace volume. The
sandbox is given the Agentspace with full rights and each declared layer read-only,
every one at the absolute path the application itself uses (`SandboxSpec`,
`adapters/opensandbox/mounts.py`), and nothing else: no corpus tree, no deployment
configuration, no project tree, no other Run's workspace, no application environment.
What a process's environment holds is the sandbox image's own variables plus a writable
`HOME` and temporary directory inside the Agentspace and fixed locale and prompts
(`process_environment`). A command that names the corpus returns nothing, because the
sandbox never held it, however the command is spelled.

**The allow-list is code, and its deny set is an invariant.** Deployments may not
extend it. The paths the Agent may see are a product property: a Run that could be
configured into reading the corpus would make "retrieval is the path to knowledge" a
deployment preference rather than a guarantee. Capabilities that need to see more
declare it where they are composed, in code (`DeclaredLayer`), and composition fails at
startup if a declared path equals, contains, or is contained by the corpus working
directory or the project tree (`agent_layers` in `_compose.py`, `DeclaredLayers.refuse`).
This is the same non-overlap rule the configuration already applies to the Agent
Workspace, moved from the layout to the process view. A Skill needs no layer:
`load_skill` resolves names as they are when it is called, so a published Skill is
loadable at once, while the catalog the Run was started with, a stable part of its
prompt prefix, lists it from the next Run. The surfaces that are hot (the runtime model
catalogue overlay, outbound Connections and their per-Run tool bindings) never touch this
list at all.

**Capabilities declare what they need; the core declares nothing.** Skills need
nothing declared: they are documents the Agent reads and may reference executable
assets, and the serving process copies them into the Run's own workspace. `load_skill`
activates a Skill and lays every file of it but its kit down under `skills/<name>/`, and
`materialize_skill` lays the kit down below it, for the built-in, operator-global and
owner tiers alike. No Skill root is a layer and the sandbox is given none of them; a
source checkout keeps the built-ins in the project tree the Agent may not see, and
the operator-global and owner roots are refused at startup for overlapping the deny
set (`skill_roots`), since a copy of one would copy what the Agent may not see. `skills/` is a read-only copy: `write`,
`edit` and `materialize` refuse it, a second activation restores a file a command
changed, and the Session does not carry it (each Run lays down the current version).
Capabilities whose state cannot live in a file, a browser session or a
desktop, are not paths to add: they are providers that run in their own
environment (a driver or an outbound MCP endpoint), reached through a tool, in
the shape DeepSeek Harness uses for browser-use and computer-use
([ADR 0032](0032-the-agent-browser.md)). The Agent's process view therefore does not
grow when such a capability arrives.

**Nothing here narrows how a Run organizes its agents.** A child session shares
its parent Run's working copy, so the confinement root is the same for a child as
for its parent: fan-out, swarms, and workflow-style compositions keep exactly the
file access they have, and a Child's own shell runs in the Run's one sandbox, confined
by the same policy as its parent's ([ADR 0025](0025-a-child-inherits-capability-not-authority.md)).
What holds for every agent of the Run is the same single thing: the corpus is reached
through retrieval, which a Child holds as its parent does, and no new boundary appears
between a parent and its children.

**Egress is pinned per Run and enforced by the sandbox.** The sandbox holds no
application credentials, because its environment is what the adapter passes and nothing
of the application's. Which destinations its processes may reach is a Runtime Policy read
at the door and pinned into the Run (`EGRESS_PROFILE_PIN`,
[ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)), so a
recovered attempt applies the profile its acceptance saw; both profiles deny the
non-public ranges, which keeps the deployment's private network and the metadata endpoint
out of the Agent's reach ([ADR 0122](0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)).

**There is no unconfined path.** A deployment whose sandbox service is unreachable
defers the Run as a dependency outage (`SandboxUnavailable`) rather than running its
processes beside the application. The effective confinement is reported as a closed
value, `disabled` or `opensandbox:<runtime>`, in `/health` as `agent_shell_confinement`
and in the Run's own trace.

**The Agent is not told.** The tool result stays clean: plumbing is not the
model's business, and a model that believes its sandbox is off is a model that
can be talked into reading files directly.

## Considered options

- **Isolate by mount in the answering container: stop mounting the corpus there.**
  Rejected: in a single-deployment installation the process that ingests documents is
  the process that answers questions, so the corpus tree must be mounted for ingestion,
  and an Agent process that runs in that same view sees it. The Agent's processes run
  in a sandbox that is mounted with exactly what they may see instead. Splitting
  ingestion from answering is a real topology and stays available, but it is a
  deployment shape rather than a guarantee this distribution can make.
- **Isolate inside the answering container by identity, namespace or Landlock.**
  Running the Agent's children as another uid, under `unshare`/bubblewrap, or behind a
  Landlock allow-list applied to each child. Rejected: another uid needs `CAP_SETUID` or
  a root start, which a restricted Kubernetes pod security profile forbids, and it leaves
  the application's own readable files in the Agent's view; a namespace needs user
  namespaces or `CAP_SYS_ADMIN`, which are denied in exactly the environments this
  distribution runs in; Landlock needs a Linux kernel at 5.13 or newer, so on a macOS
  development host the Run would proceed unconfined, and none of the three says anything
  about egress or the process environment.
- **Filter commands instead: reject reads of the corpus by inspecting the
  command text, or scan tool output for corpus paths.** Rejected. It is
  bypassable (a path can be assembled, encoded, or opened from inside another
  program) and it breaks legitimate commands (`find . -name '*.pdf'` over the
  Agent's own uploads). Domain language already lists "shell-command filtering as
  a security boundary" as a term to avoid; this decision makes that concrete.
- **Keep the allow-list configurable, with a validated deny set.** Rejected: it
  would make the guarantee one configuration file away from being observable as a
  difference between two deployments of the same version.
- **Move corpus access behind a retrieval service, so the answering process holds
  no corpus credential.** Rejected *in this decision's scope*, not as a design:
  the Agent's processes do not run in the answering process's environment and the
  sandbox's egress denies the non-public ranges (ADR 0122), so the deployment's private
  network, the database among it, is already out of their reach. Removing credentials from the answering *process* protects against
  a compromised application, which is the deployment's boundary to draw.

## Consequences

An Agent process that names the corpus, the deployment's configuration or the project
tree finds nothing, and an Agent that wants knowledge from the corpus has one road to it.
The cost is a sandbox per Run on the deployment's sandbox service, which a deployment
that cannot reach it defers on rather than bypasses.

Residual risks, recorded rather than solved: the sandbox image is the application's own
image, so the installed package's source is readable from inside the sandbox even though
the corpus, the deployment's configuration, and the project tree are not; a capability
that needs a display server or input devices will arrive as a provider with its own
environment rather than as a wider list, and if that ever proves impossible the answer is
a deployment that runs the application inside such an environment, not a longer list; and
the invariant this decision protects is a product property (the Agent reaches the corpus
through retrieval), not a security boundary against a compromised application process.
