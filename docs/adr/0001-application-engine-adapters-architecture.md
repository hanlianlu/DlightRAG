# Application, Engine, and Adapters

DlightRAG exposes four visible code zones plus one private composition root: inbound Adapters call Application use cases and consume transport-neutral contracts from their owning leaf modules, Application owns the product's use cases (Answer among them), Modules are the capabilities a Run may hold, Engine is the agent harness and the libraries it is built on, and outbound Adapters implement narrow ports owned by Application, Modules or Engine. This keeps the request path short without flattening distinct execution and persistence responsibilities.

## Status

Accepted and implemented for source ownership and dependency direction. Pending product interfaces and persistence changes are governed by later ADRs without changing this decision.

Amended by [ADR 0128](0128-the-agent-harness-owns-the-run-capabilities-plug-into-it-as-modules-and-answer-is-a-product-use-case-on-top.md) (2026-12-05): the zones are four, with the Modules between Application and Engine; Engine is the agent harness and its libraries, and Answer is an Application use case rather than an Engine owner; the Engine DAG is the one below. The request path, the Engine-to-Application prohibition, the composition root and the public facade stand.

## Decision

The installable product uses these zones:

1. **Application** — product use cases (Answer is one of them, `application/answer`), authorization, caller-facing service projections, configuration, lifecycle, and health.
2. **Modules** (`agent_modules/<name>`) — the capabilities a Run may hold, each behind the agent harness's Module contract.
3. **Engine** — the agent harness (`engine/agent`, a kernel and the Run layer `engine/agent/run`) and the libraries it and the Modules are built on (`runtime`, `ai`, `rag`, `evidence`, `markdown`, `web_sources`), as sibling owners with an explicit dependency DAG.
4. **Adapters** — HTTP and MCP inbound protocols plus concrete outbound mechanisms such as PostgreSQL and observability.

The ordinary request path is:

```text
HTTP / MCP -> Application -> Modules and Engine
```

A private root composition module wires concrete Adapters into Application, builds the registry of Modules, and then leaves the request path. Application does not import concrete persistence or transport implementations. Inbound Adapters call Application facades and may import transport-neutral Answer contracts from the Application's Answer leaf modules; they do not import the Answer executor or orchestration internals. No module anywhere under `engine` may import Application or a Module, directly or indirectly, and Engine does not import Adapters. A Module imports Engine, not Application, an Adapter or another Module.

Engine ownership remains a DAG rather than a directory hierarchy:

- AI depends on no other product module;
- RAG and Web sources depend on AI at most, Evidence on AI and the Markdown grammar, and the Markdown grammar on nothing;
- Runtime depends on nothing above `engine.dependencies`;
- the agent harness depends on AI, Runtime, Evidence, Markdown and Web sources, never on RAG.

Of the Modules, only the corpus Module imports RAG; Application imports Engine and the Modules, RAG included.

A shared Runtime therefore accepts generic prepared envelopes and composition-injected operation executors; it does not import the agent harness, Answer or RAG request models. Concrete persistence is exposed through owner-specific semantic ports rather than through a universal database or corpus interface.

Offline index repair remains an installed PostgreSQL Adapter operator command rather than an Application use case. Its Adapter-side composition may call Engine behavior while writers are stopped; no composition entrypoint lives under Engine and there is no exception to the Engine-to-Application prohibition. Corpus Reset remains an authorized Application operation because it mutates product corpus state through the running service.

Application is the only public in-process Python facade. REST is the public remote interface; internal HTTP clients used by CLI or evaluation remain Adapter machinery rather than a second product SDK.

## Consequences

The source tree communicates ownership directly instead of introducing classification-only layers or feature-local copies of shared persistence. Fast and Research remain Answer strategies, the agent harness remains product-neutral, and RAG remains the Engine owner that composes upstream LightRAG behavior with DlightRAG-specific corpus semantics.

This ADR intentionally does not freeze REST paths, lifecycle states, configuration keys, storage classes, or persistence schemas. Those contracts are governed by their owning decisions and may change without weakening the Application → Engine dependency direction or the Engine → Application prohibition recorded here.
