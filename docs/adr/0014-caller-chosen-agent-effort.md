# Caller-chosen agent effort

One Answer request may name the effort its own answering agent runs at, from the three levels the product offers (`low`, `high`, `max`). The choice rides the shared client contract, is recorded in the accepted Run's input, re-levels **only** that Run's answering role, and leaves every child agent on its own configured level. A Run that names no effort keeps using the deployment's configured level. No agent of a Run runs above the ceiling an administrator's policy set for its caller ([ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)).

## Status

Accepted and implemented. The level names, the request field, the bootstrap offer, the pinning and the composer control are in use, and `docs/interfaces.md` and `docs/configuration.md` describe them.

## Context

`agentic_reasoning` is configured per role in the Model Bindings ([ADR 0127](0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)): one level per role, with `reasoning` inheritance and an explicit `null` disabling typed agentic reasoning. Every caller therefore shares one effort, even though the cost/latency of an answer is a per-question decision — a quick factual lookup and a long multi-source investigation are submitted from the same composer.

The engine already knows how to run an agent at a level other than the configured one: `resolve_reasoning` maps a requested level onto what a model profile supports, clamping to the nearest supported level and preferring the higher one on a tie, and never clamping *down* to `off`. What a caller needed was a way to ask for a level at all, and a place for that ask to live durably.

Two facts about the engine's shape constrain the answer.

**The Run's pinned model profiles state the configuration, not the caller.** `PinnedModelProfile.reasoning_settings` records each role's `{"ordinary", "agentic"}` pair from the Model Bindings revision the Run was accepted with ([ADR 0127](0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)). The Run's guidance to its children (`child_model_guidance`) lists those levels as what each role is configured with, the ceiling is applied over them, and a child's recorded model identity carries them. Writing a caller's choice into the pin would misstate the configuration to every one of those consumers.

**Child roles resolve by name from the same role table, and `query` is the default child role.** `ChildModelRole` includes `query`, `model_role` defaults to `query`, and a child resolves its model through `resolve_child_model` from its own pin. Overriding the `query` role at the pin would therefore re-level subagents, which the product does not promise. The answering agent and a child that happens to ask for the `query` role are different consumers of one name.

## Decision

**The choice is a request field, not a pinned profile.** `AnswerRequestContract` — the one client-facing request vocabulary shared by REST, Web, and MCP — carries `effort: "low" | "high" | "max"`. `client_contracts.normalize_answer_effort` is the single entry point that decides what the three levels are, so the browser control, every public transport, and the engine's durable input cannot drift apart. An unsupported value is refused at the boundary with a validation error; it is never silently downgraded to a different level.

**The accepted Run records it.** The field survives into the immutable `AnswerRunInput` and its prepared payload, and it is part of the submission's idempotency fingerprint, so the same submission id with a different effort is a conflict rather than a replay of the earlier answer. Recovery replays the level from the durable input, never from current configuration. The input is the audit surface for as long as the store retains it: a terminal Run's prepared input is pruned by the existing retention rule, which keeps the fingerprint.

**Only the answering role is re-leveled, for that Run only.** `AnswerModelRuntime.lease_tool_model(bindings, role, agentic_reasoning=…)` builds the tool wrapper from the revision's settings with `agentic_reasoning` explicitly set, and its client cache is keyed by the settings including that level, so a re-leveled Run cannot change what another Run or another role reads. `prepare_orchestrated_run` applies the level (`_agent_reasoning_request`) to the `query` role's model that the Run hands its orchestrator. A child's model is built from its own pin at the level its role was configured with, so a caller's choice never reaches it and a child that asks for `query` gets the configured level. The pinned reasoning settings stay the revision's own pair.

**No agent runs above the Run's ceiling.** The `agent_effort_ceiling` policy is read once at acceptance and pinned in the Run's input as `effort_ceiling` beside `effort` ([ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md)). `request_under_ceiling` lowers the level an agent would run at — the caller's choice, else the role's configured level — to the highest level its model offers at or below the ceiling, for the answering agent and for every child alike. The ceiling caps the effort; it does not change what a level means.

**Fallback stays the engine's business, and a chosen effort never fails a Run.** The request boundary accepts exactly three levels; what a *model* supports is a profile fact, so `resolve_reasoning` keeps clamping a level the endpoint cannot express, preferring the higher neighbour and never choosing `off`. A chosen effort is applied, clamped to the nearest level the answering model's ladder has, lowered to the ceiling, or ignored, and the Run's trace states which: `agent_effort` is `{requested, ceiling, effective}` plus `ignored` (`raw_kwargs` or `no_level`) or `above_ceiling` where they apply (`agent_effort_trace`), because the stored `effort` alone misreports a clamped run and says nothing about a choice that never applied. Two configurations ignore it: an answering model that names no non-off level has nothing to clamp to, and a role that owns its reasoning through raw model kwargs cannot take a typed level at all (applying one would bypass the single-owner validation, since `model_copy` re-validates nothing).

**The offer is what applies.** The Web control offers the efforts the answering profile can actually express (`offered_answer_efforts`) at or below the caller's ceiling (`agent_effort_offer`), so a model whose ladder ends at `high` never advertises `max`; a role that owns its reasoning through raw kwargs offers none, and the control hides. `get_capabilities` reports the same levels (`answer_agent_effort_levels`), so an API caller can check before submitting instead of discovering an ignored field afterwards.

**The deployment's own level is reported, not invented.** Bootstrap carries `agent_effort: {levels, default}`, where `default` is the level a Run runs at when the caller chooses nothing — the answering role's configured level, lowered to the ceiling — *when it is one of the offered levels*, and `null` otherwise. The composer shows that level, marks it `Default`, and stores nothing until the caller picks one, so a caller who never touches the control runs exactly what the deployment configured, including a level the three-level control cannot name.

**Where the control lives.** The composer carries one trigger for it: a `dl-menu` of the offered levels with `menuitemradio` rows, arrow/Home/End/Escape keys, and a `Default` marker on the deployment's level. The stored choice is the caller's own override.

## Considered options

- **Pinning the caller's choice in `PinnedModelProfile.reasoning_settings`.** Rejected: the pin states the configuration the Run was accepted with, which its children's guidance and the ceiling read, so an override there would misstate it.
- **Letting the choice propagate to subagents.** Rejected: a subagent's level is part of what the deployment configured for that child role, spawn guidance already publishes those effective levels, and silently re-leveling children would make one caller's choice change another agent's cost and behavior.
- **A per-deployment whitelist of allowed levels.** Rejected: the endpoint's support is a model-profile fact the engine already resolves by clamping, and a second configuration knob would create two places that decide what a level means. The ceiling is a cap on the effort, not a second vocabulary.
- **A five-level control (`minimal … max`).** Rejected: the product offers three deliberate steps; a longer ladder multiplies labels, parity questions, and UI states without a measured need.
- **Storing the deployment default as the caller's choice on first render.** Rejected: it converts a deployment fact into a durable user preference the caller never made, and it would freeze today's default into every browser.

## Consequences

Effort is an auditable part of one accepted Run: the prepared input carries it, the idempotency fingerprint distinguishes it, and recovery replays it. The Model Bindings keep exactly one owner for the default level, and no configuration key exists for the caller's choice.

Residual risks, to revisit rather than extend silently: a strict endpoint refuses a level it cannot express — best-effort profiles mark every level supported, so the request is sent and the provider judges — and that refusal is classified (`is_provider_reasoning_rejection`) so the run failure names the reasoning control and its remedy instead of reading as a generic provider rejection; the three-level vocabulary is a product decision, so a fourth step needs its own argument and its own labels; and a deployment whose configured level is outside the three shows no `Default` marker, which is deliberate but means the control starts unselected there.

Stop conditions: effort selection being used to bypass a deployment's cost intent rather than express it; child-role levels being requested through this field; or measurements showing the level makes no difference to answer quality at the top of the ladder, which would argue for dropping the highest step instead of adding more.
