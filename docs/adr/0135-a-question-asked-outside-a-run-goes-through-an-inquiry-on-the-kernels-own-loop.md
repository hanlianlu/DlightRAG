# ADR 0135 — A Question Asked Outside a Run Is an Inquiry on the Kernel's Own Loop

**Domain**: Agent Harness, Context & Tools

## Status

Accepted and implemented. `engine/agent/inquiry.py` puts one question with a typed answer to a model on the Agent Session runtime, with a Session held in memory and nothing durable.

## Context

- Code that works where there is no Run needs judgements from a model: which record is meant, on which page a document prints a table, whether two names are one thing. Some take one reply. Others need the model to open pages and search before it can say.
- The first such code wrote its own loop beside the harness: its own steps, its own words for a refused reply, its own limits. Two loops drift, and what the harness learns of providers, repeated calls and truncated replies reaches only one of them.
- A Run or a Child Session is the wrong size for it. Both are durable, have an owner, a lease, a place in a lane, and hold a workspace ([ADR 0007](0007-unified-durable-runs-and-execution-lanes.md)). Such questions come by the thousand from a maintenance pass, belong to nobody, and are worthless once answered.
- Agent frameworks agree on the shape of the answer to this: an agent call with a typed output, where a reply that does not validate goes back to the model with the error. [Pydantic AI](https://pydantic.dev/docs/ai/core-concepts/output/) does so for validators the caller writes too, the [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/structured-outputs) and [LangChain](https://docs.langchain.com/oss/python/langchain/structured-output) through a synthetic output Tool, and the [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/agents/) takes the schema natively and makes durable sessions optional.

## Decision

### 1. An Inquiry Is the Kernel's Loop Without a Run

- `inquire(model, system=, question=, answer=, settle=, tools=, ...)` drives an `AgentSessionRuntime` over `MemoryAgentSessionRepository`. Turns, Tool batches, the retry of an unavailable provider, the guard against repeated calls and the turn ceiling with its closing turn without Tools are the runtime's own.
- It is part of the Kernel and imports nothing of the Run layer. It holds no Module, Skill, environment, Evidence or owner, and writes no record.
- The caller gives the model as a `ToolModelFunc`. A caller that pays for a turn once wraps the function it passes and keeps the turns; the inquiry knows nothing of it.

### 2. The Answer Has a Shape and a Check

- Every request carries the answer's JSON schema as the provider's response format, beside the Tools. A synthetic output Tool is not used: the providers served take both in one request, and several refuse a forced Tool choice while the model reasons.
- The provider is not trusted with the shape. One may hold only a request without Tools to the schema, so the reply is validated here, and the caller's `settle` then checks what no schema can say.
- A reply that is cut off, does not fit or is refused goes back to the same Session with the reason, up to `repairs` times. The reply itself is never repaired: a guess would stand as the model's word.
- The conversation only grows, so what was said stays word for word at the front of the next request, where a provider's prompt cache finds it ([ADR 0015](0015-prompt-prefix-stability-and-cache-anchored-accounting.md)).

### 3. No Answer Is Told From No Question

- `InquiryUnanswered`: the model had its turns and gave no answer that could be taken.
- `ProviderUnavailableError`: the provider did not answer. The question may be asked again as it is.
- `InquiryFailed`: the provider refused a request, or a turn it gave cannot be carried out. A caller that keeps turns lets go of the last one.
- `AgentOperationCancelled` raised by the model function ends the inquiry at once and unretried, which is how a caller stops at a budget or a deadline.

## Consequences & Boundaries

- One loop in the product. A provider's quirk, a guard or a limit is handled once, for a Run and for a background question alike.
- An inquiry that is interrupted is asked again from its start. What must survive a restart is a Run's.
- It does not compact: a question whose reading would outgrow the model's context is one to split, and it ends as `InquiryFailed`.
- **Non-goals**: no scheduling, budget, cache or telemetry span of its own; those are the caller's and the model's.
