# ADR 0054 — MinerU is a workspace package, and the component tiers are written down

## Status

Accepted and implemented: `packages/mineru` is the workspace distribution `dlightrag-mineru`. The
tier rule in decision 1 is enforced in code by the import contracts in the root
[`pyproject.toml`](../../pyproject.toml) and by
[`verify_workspace_wheels.py`](../../scripts/verify_workspace_wheels.py).

## Context

### The axis that decides where a component lives

MinerU and ClickStack are **both sidecars**: a sidecar is a topology — a process that runs beside
the application and is reached through a local interface. The OTel collector is the canonical example,
so `packages/observability` carries a sidecar too. Topology decides nothing about where *our* code
lives.

The axis that does decide it is narrower: **is our part of this component a distribution we own,
install, version and depend on — and is it host-neutral?** "Installed into the application's
environment" is the *consequence* of that, not the test:

| Component | Third-party runtime | Our part is | Installed into the app env? |
|---|---|---|---|
| `dlightrag-observability` | ClickStack containers | a host-neutral library the app imports (`dlightrag_observability.otlp`, used by `_compose.py`) plus a console script the Makefile runs | **yes** |
| `dlightrag-memory` | PostgreSQL | a host-neutral library plus its own MCP server (`dlightrag-memory-mcp`) | **yes** |
| `dlightrag-mineru` | MinerU in its own venv, on the host | a stdlib-only manager the Makefile runs (`dlightrag-mineru`) and a console script of the application that calls its title-aided writer | **no**: a development dependency |
| `chart-render/` | Node + ECharts | a subprocess the agent's Python calls (`echarts-render`, `html-report`), even though the image links it onto `PATH` | no |
| `postgres/` | pgvector image | a Dockerfile and `init.sql` | no |

MinerU is a package because we chose to make the sidecar manager a first-party product surface: it
owns the host half of the parser (the service venv, the MinerU release range, the interpreter-startup
guards, the launchd and systemd units), it is host-neutral, and it is tested on its own. Nothing forces
that choice: a manager written as host shell inside a root component directory would be a correct home
too. The choice is stated here rather than deduced.

Only one step of the manager is product knowledge — resolving the title model's reasoning dialect from
DlightRAG's model catalogue (decision 7). Everything else is host-neutral in nature.

### The Gradio WebUI

MinerU ships a Gradio WebUI that previews how a document parses. It is a MinerU diagnostic tool, not
a DlightRAG surface: it has no authentication, it reuses the API's single backend, and it doubles the
number of services every lifecycle command would manage. The manager therefore does not run it
(decision 6).

## Decision

### 1. The component tiers, stated

- `packages/<name>` — a component **we own** as a distribution the application depends on (by
  import or by console script), which stays **host-neutral**. Each package has an import contract in
  the root `pyproject.toml` that forbids `dlightrag`, the other members, `lightrag` and `fastapi`
  (the observability package also forbids `asyncpg` and `mcp`). It builds a wheel and carries a
  version in the release: the release contract writes the root manifest and each package's.
- `src/dlightrag/` — product code that is not reusable outside this product, and may import
  LightRAG and everything else. `frontend/` builds into it as static assets
  (`src/dlightrag/adapters/http/browser/static/app/`, copied by the `Dockerfile`), so the browser
  shell is product code too.
- root component directories — what the application reaches **out of process**, in either of two
  shapes: a third-party runtime plus the glue that deploys or drives it (`postgres/`,
  `agent-browser/`), or a first-party tool whose interface to the product is an executable on
  `PATH` and whose toolchain is not Python (`chart-render/`, invoked as `echarts-render` and
  `html-report` by the built-in Skills). A root component carries no import surface, so it sits
  outside the Python lock and the release contract — and it therefore **owes a gate** for whatever
  version it pins: `platform-check` holds the Playwright pin across the client, the lock, the pool
  image and Compose; `install-chart-tools.sh` reads `RESVG_VERSION` out of the `Dockerfile`
  instead of repeating it; `echarts` appears once, in `chart-render/package.json`, with its lock.
- `scripts/`, `tests/`, `docs/`, `prompts/`, `.github/` — repository support: tooling, tests,
  documentation, prompt assets, CI.
- `dlightrag_storage/` and `frontend/node_modules/` — runtime state and build output, not source,
  and git-ignored.

"Sidecar" names a topology, never a tier.

### 2. `packages/mineru` is a development dependency

`dlightrag-mineru` is standard-library only (`dependencies = []`), host-neutral, with one console
script:

```text
dlightrag-mineru install                     # service venv, MinerU range, shim, launcher
dlightrag-mineru api [args…]                 # foreground parse backend
dlightrag-mineru service {install|start|stop|status|logs|uninstall}
dlightrag-mineru purge [--yes] [--dry-run]   # removes the service venv it installed
dlightrag-mineru title-aided …               # writes ~/mineru.json from explicit fields
```

It is a member of the `dev` dependency group, not a runtime dependency. The manager has nothing to do
inside the application container — MinerU runs on the host, and the image has no launchd, systemd or
`uv` — so a runtime dependency would ship dead weight and blur the deployment topology
[ADR 0006](0006-configuration-ownership-and-deployment-bindings.md) separates. `uv run` (and
therefore every `make mineru-*`) includes the default groups, while the image's
`uv sync --frozen --no-dev` excludes it.

The wheel gate's invariant is therefore "every member is a dependency of `dlightrag`, a development
dependency, or one of those and not both": `_EXPECTED_DEVELOPMENT_GROUP_MEMBERS` in
`verify_workspace_wheels.py` names the host tools, and a member listed there must be in the `dev`
group and must not be a runtime dependency. The one module of the application allowed to import the
package is `dlightrag.engine.rag.corpus.mineru_title_aided` (the `mineru-is-a-host-tool` import
contract), because every other import would break the image, whose sync excludes the group.

`make mineru-*` is `uv run dlightrag-mineru …`, the same shape as `make hyperdx-bootstrap` →
`uv run dlightrag-observability bootstrap`.

### 3. A package and the gate that verifies it are one change

A workspace member is named in every list that verifies the workspace: `[tool.uv.workspace]` and
`[tool.uv.sources]` in the root manifest, the member and distribution tables and the artifact count in
`verify_workspace_wheels.py`, the version manifests in `verify_release_contract.py` and
`release.py`, and the `Dockerfile`'s dependency layer (which copies each member's `pyproject.toml`).
Adding or removing one changes all of them together, or `uv lock --check`, `make ci` and
`make workspace-wheels` go red on a package nobody can install.

### 4. The service runtime never depends on the application environment

`install` materializes everything the service needs **inside the service venv**:

- the interpreter-startup guards (`_dlightrag_mineru_shim.py`) into the venv's site-packages, behind
  a `dlightrag-mineru.pth` that imports them. They guard five upstream gaps: the image-pixel
  ceiling, the title-level prompt, a bounded title-level request, the hybrid parse effort, and the HTTP
  keep-alive the client's polling needs. The guards ride a `.pth` and not `PYTHONPATH` set by the
  launcher, because `PYTHONPATH` only reaches interpreters the launcher starts, so a direct
  `mineru-api` run (debugging, or another supervisor) would silently lose all five. `install` removes
  the `.pth` before upgrading MinerU and writes it afterwards, because `uv pip install` runs that
  interpreter and `site` would import the guards against a half-installed package;
- the package's env reader, copied as `_env.py` so the launcher and the manager can never drift on
  what `.env.mineru` means;
- a launcher that loads `.env.mineru` (environment first, file second) and `exec`s the MinerU binary.
  It passes the parser only the keys it needs and never the title-aided credential, which the guards
  read from `~/mineru.json`.

launchd and systemd point at absolute paths inside that venv (`<venv>/bin/python
<venv>/dlightrag-mineru/launcher.py`). The manager runs in the application environment and only
authors and drives the units; **no wrapper process sits on the supervised path**, so `KeepAlive` /
`Restart=on-failure` keep acting on MinerU itself.

The launcher, the env reader and the guards run under the service venv's Python (3.13,
`DEFAULT_PYTHON`, because MinerU supports CPython 3.10–3.13 and `onnxruntime` ships no 3.14 build),
not this project's 3.14. A test therefore parses every copied module with
`feature_version=(3, 13)` — a formatter-friendly 3.14 spelling in the copied `env.py` once stopped the
service dead — and compiles the launcher and shim with that interpreter when a service venv is present.

**One anchor.** The project root — the nearest ancestor holding a `pyproject.toml`, else the working
directory — resolves both the service venv (when `MINERU_SERVICE_VENV` is relative) and the env
file (when `MINERU_ENV_FILE` is relative). `install` resolves once and the unit is written from that
resolution, so a later `service install` from another directory cannot point the service at a
different venv. `service install` and `service start` refuse with exit 127 and "run
`dlightrag-mineru install` first" when the launcher is missing.

**An unreadable env file is not an absent one.** `env.EnvFileError` reaches the CLI and the launcher
(exit 1, so the supervisor reports it) instead of falling back to host/port/effort defaults — a sidecar
running on the wrong port looks like it is working.

**`purge` removes the service venv, with guards.** It removes a directory only when it holds
`pyvenv.cfg`, our launcher and our `installed.json` manifest; it refuses a root, a home and the
project; it prints what it would remove under `--dry-run`, and it wants `--yes` otherwise. A service
venv is over a gigabyte on a working host, and leaving removal to `rm -rf` invites the mistake the
guards exist to stop. Purge removes the venv only: `service uninstall` removes the units, and the
order between them is the operator's (purge's report hints at it; nothing enforces it).

### 5. The background service: one specification, two renderers

One `ServiceSpec` is rendered per OS. macOS uses launchd and Linux / WSL2 use `systemd --user`:

| macOS (launchd) | Linux / WSL2 (systemd --user) |
|---|---|
| label `com.hanlianlyu.dlightrag.mineru-api`, domain `gui/$UID` | unit `dlightrag-mineru-api.service` |
| plist `RunAtLoad=true`, `KeepAlive=true`, `WorkingDirectory`=project root, `EnvironmentVariables` (`MINERU_ENV_FILE`), `StandardOutPath`/`StandardErrorPath` in `~/Library/Logs/dlightrag/` | `Type=simple`, `After=network.target`, `Restart=on-failure`, `RestartSec=3`, `WantedBy=default.target`, `Environment=MINERU_ENV_FILE=…` |
| `install` = bootout the label → write plist → bootstrap | `install` = `disable --now` + remove → write unit → `daemon-reload` → `enable --now` |
| `bootstrap` retried 5 times with 0.5 s backoff (quietly), then once more with the error visible — `bootout` is asynchronous | the same write → reload → enable ordering, whose `daemon-reload` failure aborts the install |
| `start` = bootstrap; `stop` = bootout; `uninstall` = bootout + remove plist; `status` = `launchctl print` | `start` = `systemctl --user start`; `stop` = `systemctl --user stop`; `uninstall` = `disable --now` + remove + `daemon-reload`; `status` = `systemctl --user status` |
| `logs` = `tail -n 200 -f` over both log files | `logs` = `journalctl --user -n 200 -f` |

`status` propagates the manager's exit code on both platforms. Every value interpolated into a unit
file comes from `.env.mineru` and is untrusted: a path is quoted and escaped, and a control character
is refused rather than escaped (exit 64).

Exit codes are part of the contract: 64 for an unsupported host, an unknown service action, a pin
outside the derived range, a `purge` awaiting `--yes`, or a unit path that cannot be carried safely; 127
when `uv`, the installed launcher, `mineru-api` or `systemctl` is missing; 1 for a title-aided
refusal, an env file that exists but cannot be read, and a `purge` that refuses a directory which is
not a service venv. The tool is **POSIX-only** — macOS, Linux and WSL2: on a non-POSIX host the CLI
refuses with 64 and names them, and a POSIX host that is neither macOS nor Linux is refused by
`service` with a hint to run `dlightrag-mineru api` in the foreground. There is no mode that quietly
does nothing: a background-service command that silently does nothing is worse than an error.

Tests hold the contract in `tests/unit/test_mineru_package.py`: the rendered plist and unit against
captured artifacts (`tests/unit/fixtures/mineru/`), the `launchctl` and `systemctl` argv sequences
including retry counts and `daemon-reload` ordering, and `systemd-analyze verify` on the rendered unit
(it runs on Linux CI and skips elsewhere; a missing validator fails under `CI` rather than skipping
silently, the rule the chart-render tests follow). Real launchd and systemd behaviour is smoke-tested
by hand.

Known limitation: no `loginctl enable-linger`, so a Linux user service ends with the session.
Changing that is a separate decision.

### 6. There is no Gradio surface

The manager has no Gradio launcher, no `MINERU_GRADIO_*` settings, and no launchd agent or systemd
unit for one; `install`, `stop` and `uninstall` do not touch either.

### 7. The title-aided seam splits along the same axis

Product knowledge stays in the application: `src/dlightrag/engine/rag/corpus/mineru_title_aided.py`
resolves the endpoint's reasoning dialect from DlightRAG's model catalogue and calls the package's
writer, exposed as the application's console script `dlightrag-mineru-title-aided` and wired to
`make mineru-title-aided`. The package writes `~/mineru.json` from explicit fields (`api_key`,
`base_url`, `model`, `extra_body`), merging its section and preserving every other top-level key, so
any host can use it and it imports nothing of ours. The file holds a credential, so it is written
atomically and with mode 0600.

### 8. `.env.example` lives in the package, the live `.env.mineru` at the project root

The template is `packages/mineru/.env.example`, shipping in the source distribution beside the other
members' assets (uv_build's `source-include` reaches the sdist, not the wheel: the template documents a
checkout, and `install` needs no file to run). The **live** file is `.env.mineru` at the project root
(`MINERU_ENV_FILE` overrides), a dotenv file holding the title-aided credential, as
[ADR 0006](0006-configuration-ownership-and-deployment-bindings.md) requires of a credential: the
service's own setting, never `config.yaml`. `corpus.sidecars.mineru` in `config.yaml` is the
application side (endpoint, language, backend), and the two halves stay separate.

**Where a live config file belongs follows the material it configures.** This repository ships as a
repository, not as a package: nothing is published, and `make workspace-wheels` is a local check that
distributes nothing. A checkout-resident deployable keeps its config inside its package —
`packages/observability/stack/.env` sits with the compose stack that reads it, excluded from artifacts
by an explicit `source-exclude`. Host state keeps its config beside that state: MinerU's service venv,
launchd/systemd units and logs live outside this package by design (decision 4), so `.env.mineru`
stays at the project root where those live, next to the application's own `.env`, and a credential
never ends up inside the tracked source tree. The template is code and travels with the package; the
live file is host state and does not.

### 9. The MinerU range is read from the client, and the install extras are derived

Which MinerU major this repository can drive is a property of the LightRAG client it pins, not a
number someone remembers to raise: MinerU 3.x serves the local task API (`POST /tasks`) that the
client calls today, 4.x serves `/v1/parse/jobs`. `install` reads the client's source in the project
environment (never imports it) and installs the matching range (`dlightrag_mineru.version_range`), so
upgrading LightRAG is the whole of a MinerU 4.x upgrade here. `MINERU_MIN_VERSION` and
`MINERU_MAX_VERSION` override either end, an empty `MINERU_MAX_VERSION` lifts the ceiling rather than
falling back to a default, and an exact `MINERU_VERSION` outside the range is refused (exit 64).

`MINERU_INSTALL_EXTRAS`, unset, is derived: `core,mlx` on Apple Silicon for MinerU 3.x, `core`
everywhere else, and nothing for 4.x, which dropped the extras. **The manager detects the platform; it
does not detect a GPU.** The setup wizard does (`prerequisite_setup.has_nvidia_gpu()` looks for
`nvidia-smi` and writes `core,vllm`). That asymmetry is deliberate: a wrong GPU guess produces an
environment whose wheels do not resolve, and the GPU variants (`vllm`, `lmdeploy`, and the driver
requirements behind them) are a choice only the operator can make.

## Consequences

- The release contract carries a fourth manifest (`make release` writes it in lockstep), and the wheel
  gate verifies one more distribution in isolation.
- The wheel gate's member-dependency invariant admits a development dependency as well as a runtime
  one.
- The MinerU compatibility range and the "delete this when upstream fixes it" notes for the five guards
  have a single owner.
- The two platform backends are one specification with two renderers, and `pytest` covers what a shell
  manager's `shellcheck` could not.
- `packages/observability` has the weakest reuse case of the three members — its OTLP transport is
  upstream's, and its stack is a passenger of the code that drives it. The alternative (dissolve the
  exporter into `src/dlightrag/` and move the stack to a root component directory) was considered and
  declined: one owner for the seam and the stack it feeds, with host-neutrality enforced by contract,
  is worth one distribution.
