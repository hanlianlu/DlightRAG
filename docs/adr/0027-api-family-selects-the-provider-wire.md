# API Family selects the provider wire, not the model or its authority

One configured model endpoint may be called through Chat Completions or the
Responses API. DlightRAG selects that wire explicitly per model, keeps the model
catalogue and Agent Session authoritative, and preserves Chat as a supported
family instead of treating every OpenAI-compatible endpoint as one uniform
Responses implementation.

## Status

Accepted and implemented. [Configuration](../configuration.md#api-family) covers
role selection, verification, and remaining limits. [ADR 0030](0030-gemini-uses-the-stateless-interactions-api.md)
adds the `interactions` API Family, which only `provider: gemini` uses and always does.

This decision extends the [API Family](../domain-language.md#configuration-and-deployment)
term. The Agent Session's Entry Tree stays the only history authority, and a
provider response or conversation identity is never a second one
([ADR 0019](0019-turn-accurate-forking-and-the-carry-point.md) states how a
continuation derives its history from it). Provider-reported input and cache usage
continue to anchor context accounting
([ADR 0015](0015-prompt-prefix-stability-and-cache-anchored-accounting.md)); a
measured mismatch is a reason to revisit accounting rather than silently change
context composition.

## Context

The `openai` provider covers direct DeepSeek, OpenRouter, OpenAI and arbitrary
compatible base URLs through five entrypoints (`complete`, `complete_tool_turn`,
`complete_tool_turn_streaming`, `stream_tool_text` and `stream` in
`engine/ai/providers/openai_compatible.py`). OpenAI recommends its Responses API
for agentic work; OpenRouter offers a stateless Responses endpoint; and DeepSeek
documents native Responses support for its Flash model at `POST /responses`.

The useful difference is structural. Chat Completions puts visible text, tool
calls, and provider-specific reasoning fields into one assistant message.
Responses emits ordered typed items for reasoning, function calls, function
outputs, and assistant text, with typed stream events and terminal states. That
shape fits a durable tool loop better, but the name does not make implementations
identical: direct DeepSeek requires complete plaintext reasoning replay when a
later request carries tools, does not support remote conversation continuation,
and silently ignores some unsupported parameters; OpenRouter is stateless and
rejects `previous_response_id`; OpenAI supports encrypted reasoning and optional
remote state.

Three facts constrain the design:

1. `ModelProfile` and its catalogue describe one model endpoint's capacity,
   image support, and reasoning ladder. Unknown endpoints deliberately receive a
   permissive fallback and let the provider reject unsupported capabilities.
   Selecting another wire for the same endpoint must not duplicate those facts.
2. The Agent Session Entry Tree and its Context Projection are the durable
   transcript. A provider-native item is replay material attached to one complete
   Assistant Entry, not another transcript.
3. Tools are composed, authorized, executed, and settled locally. A hosted tool
   that happens to share a Responses item type is not the same operation and may
   not bypass the local intent/settlement boundary.

Zero Data Retention is not an API-family property. `store=false` disables ordinary
remote response state where the endpoint honours it; it does not prove the
absence of provider logs, caches, legal retention, or a contractual ZDR control.
Direct DeepSeek publicly documents disk-backed context caching and no OpenAI-like
contractual ZDR switch. This decision therefore minimizes remote state without
introducing a `zdr` product setting or claim.

## Decision

**API Family is one explicit per-model setting.** Its closed values are
`chat_completion | response | interactions` (`ApiFamily` in
`engine/ai/contracts.py`), and omission means `chat_completion`. The provider,
model, endpoint, and API Family are separate facts: `provider=openai` selects the
OpenAI-compatible implementation, while API Family selects either
`client.chat.completions` or `client.responses`. There is no separate provider
name such as `openai_responses`. `response` requires `provider: openai`,
`interactions` requires `provider: gemini` ([ADR 0030](0030-gemini-uses-the-stateless-interactions-api.md)),
and `anthropic` keeps its own provider implementation under the default family;
`ModelSettings` refuses every other pairing.

**One provider owns two transports.** Chat keeps its wire projection. Response
has one common item/request/stream implementation
(`engine/ai/providers/openai_response.py`); DlightRAG has no user-visible
`responses_dialect` configuration and no provider class per vendor. The model's
`ReasoningProfile.format` plus API Family decides how a resolved reasoning level
is written. A vendor-specific exception enters only after a falsifying contract
test proves the common subset cannot express the endpoint. It stays at the
provider edge and never reaches Session, Tool, or compaction code.

**The model catalogue remains a model catalogue.** `ModelProfile`, runtime
overlays, and `FALLBACK_MODEL_PROFILE` keep their meanings and precedence (runtime
overlay, built-in catalogue, then the permissive fallback). A known or explicitly
configured endpoint may use Response; an uncatalogued endpoint uses the same
permissive model fallback and the common Responses subset, logs that it resolved
to the fallback profile, and fails explicitly if the provider rejects the request.
DlightRAG never retries by deleting tools, images, or reasoning, and never
changes API Family after an error.

**Endpoint identity and invocation identity are distinct.** The model endpoint
identity (`provider`, `model`, safe endpoint fingerprint) resolves catalogue
facts. The invocation identity (`ModelInvocationFingerprint`) adds API Family and
pins a Run's wire, opaque replay, and transport capability caches. Chat-native
state can never satisfy a Response invocation identity, or the reverse, and a
stored identity without an explicit API Family is refused rather than defaulted.

**The common Response contract is deliberately stateless.** Every request is
rebuilt from the selected local Context Projection. It sets `store=false`,
`background=false` and `truncation="disabled"`, keeps remote conversation state
disabled, and does not use `previous_response_id`, Conversations, background
execution, WebSocket continuation, hosted Web Search, File Search, remote MCP,
Code Interpreter, hosted files, or remote compaction. Raw `model_kwargs` cannot
override a field the product owns (`RESPONSE_RESERVED_MODEL_KWARGS`). `truncation`
stays disabled so the local context policy, not a provider, chooses what the
model sees.

**Response is parity, not new authority.** It supports all five provider
entrypoints, local function tools, `tool_choice=auto`, parallel Tool batches,
streaming and non-streaming text, structured output, user images, and images
carried by local Tool results. A Tool result image is projected into its own
`function_call_output`; Chat projects those images into one user message after
the batch. The canonical Tool and attachment contracts do not change.

**Complete native output is replay material, never a partial settlement.** One
complete Assistant Entry may retain the finalized ordered provider items needed
by the same invocation identity. On the next request those native items replace,
not accompany, a synthesized copy of the same assistant output. Cross-family or
cross-model continuation drops opaque replay and reconstructs from canonical
text and Tool calls (`messages_for_model`). A same-identity envelope that claims
replay state but is malformed fails rather than silently discarding reasoning.
Text and argument stream deltas remain ephemeral; no Tool executes until the whole
provider response reaches a valid completed terminal state and the existing
validation accepts its calls.

**Existing domain outcomes do not expand for provider transport states.** A
completed response with function calls maps to `tool_use`; completed text maps to
`stop`; a token-cap incomplete response maps to `length`. Refusal, filtering,
failed, cancelled, or missing terminal events are typed provider failures, not an
empty successful Assistant turn. Structured JSON Schema may use the existing
narrow retry to JSON Object only after an explicit unsupported-format rejection,
with the rejection cache keyed by invocation identity.

**Remote-state minimization is fixed behavior, not a ZDR claim.** Response sends
`store=false` and excludes persistent hosted features. There is no
`retention_requirement`, `retention_attestation`, or `zdr` configuration. Provider
logs, caching, agreements, and routing policies remain deployment facts. An
OpenRouter ZDR routing control or contractual provider qualification requires a
separate decision; success here must never be reported as ZDR. Which endpoints are
live-verified, and that official OpenAI is experimental, is stated in
[Configuration](../configuration.md#api-family).

## Considered options

- **Replace Chat Completions everywhere.** Rejected: arbitrary configured
  endpoints may implement only Chat, and Chat remains useful for existing models.
  A qualified endpoint may prefer Response without imposing that choice globally.
- **Add an `openai_responses` provider.** Rejected: provider and wire would become
  one overloaded name, duplicate model configuration, and invite the inference
  that OpenAI-compatible means OpenAI-hosted or ZDR-qualified.
- **Add `responses_dialect=openai|deepseek|openrouter|generic`.** Rejected: the
  common stateless subset plus the existing reasoning format owns every difference
  established so far. A new public noun without a distinct owner would duplicate
  `ModelProfile` and base-endpoint facts.
- **Put API Family into `ModelProfile`.** Rejected: capacity and modality belong
  to the model endpoint; the same endpoint can support both wires. Invocation
  identity, not capacity identity, owns the choice.
- **Require every Response endpoint to appear in the catalogue.** Rejected: it
  contradicts the deliberate permissive fallback used by custom endpoints. The
  generic path remains explicit and non-adaptive.
- **Probe, auto-detect, or fall back between API families.** Rejected: a 400/404
  can mean model, policy, schema, or routing failure, and a compatible endpoint may
  silently ignore a parameter. Retrying another family adds cost and changes the
  request without proving capability.
- **Use provider conversation state for cheaper continuation.** Rejected: it
  would make restart, fork, and compaction depend on remote state and create a
  second history authority.
- **Treat `store=false` as ZDR.** Rejected: application response storage, abuse
  logs, prompt caches, legal retention, and contractual controls are separate
  facts.

## Consequences

A provider failure never authorizes a silent family, Tool, image, reasoning, or
privacy downgrade. Chat remains available for every endpoint, and a role chooses
Response per assignment.

Revisit this decision if the common Response transport requires a change to Tool
definitions, local Tool execution/settlement, Session ancestry, Fork Point,
Context Projection, or compaction authority; if replay requires a remote response
identity; if an endpoint can succeed only after silently dropping a requested
capability; or if measured native replay makes the existing context estimator or
compaction trigger materially unsafe. Hosted tools, remote state, WebSocket
continuation, server-side compaction, and a product ZDR policy remain separate
future decisions.
