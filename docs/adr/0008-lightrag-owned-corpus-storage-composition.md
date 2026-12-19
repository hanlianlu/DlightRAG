# Keep corpus storage composition owned by LightRAG

## Status

Accepted and implemented. The `runtime-pg` gate (`tests/e2e/test_pg_lightrag_smoke.py`) observes
delete convergence of the composition on the supported PostgreSQL image, without claiming
storage-neutral proof of LightRAG internals.

## Context

LightRAG already composes KV, vector, graph, and document-status storage. Wrapping that composition in a second DlightRAG-wide storage abstraction would duplicate upstream contracts and make DlightRAG responsible for infrastructure migration. The product depends on PostgreSQL alone, so no other implementation is offered.

## Decision

The corpus storage composition is fixed and remains LightRAG's responsibility. The four implementations are `PGKVStorage`, `PGVectorStorage`, `PGTableGraphStorage`, and `PGDocStatusStorage`. They are named once in code (`adapters/postgres/corpus/lightrag_storage.py`), no setting selects them, and startup confirms through LightRAG's `verify_storage_implementation()` that LightRAG still registers them under their types. `PGTableGraphStorage` is the graph implementation and must never be silently replaced with AGE or `PGGraphStorage`.

DlightRAG retains its explicit database-credential/environment bridge. Resolved DlightRAG deployment bindings take precedence and are deliberately applied over inherited LightRAG environment values; unset bindings continue to use upstream behavior.

DlightRAG owns only its narrow product behavior and auxiliary projections: metadata governance and filtering, BM25 labels, visual fusion, source locators, federation, authorization projection, and composite mutation completion. It does not add an aggregate corpus backend, per-Workspace storage binding or epoch, migration coordinator, or complete-backend conformance suite.

Moving the corpus to another PostgreSQL remains an operator/infrastructure blue-green procedure. DlightRAG does not provision databases, execute infrastructure migration, dual-write, or manage cutover state. Composite corpus mutations run as durable Corpus Mutation Runs; operators and infrastructure, not this repository, own drain and cutover automation.

## Consequences

Writer processes use LightRAG's public storage lifecycle; reader processes (`service_role='reader'`) attach the same PostgreSQL storages through a read-only pool that issues no DDL. Infrastructure owns topology, capacity, credentials, backup, and recovery, while LightRAG owns the storage interfaces and DlightRAG remains limited to product semantics it actually adds.
