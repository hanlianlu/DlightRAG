# Configuration ownership and deployment bindings

DlightRAG gives every effective setting one deployment-time owner. Non-secret product behavior and integration choices belong in `config.yaml`; credentials belong in `.env` for local operation or a secret store in an orchestrator; container topology belongs in Docker Compose or the equivalent deployment manifest. Nested `DLIGHTRAG_*` overrides remain available for secrets, service discovery, process-role bindings, and exceptional operator overrides, but deployment descriptors must not restate application defaults or policy already present in YAML. A deployment that runs the checked-in `config.yaml` keeps its own access policy (auth mode, issuer, audience, Access Rules) in `.env`, so its identity provider and people stay out of the repository.

## Status

Accepted and implemented for the bundled Docker Compose stack.

Amended by [ADR 0127](0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md) (2026-12-04): model and Web provider secrets are not in `.env`, and
the endpoints, models and Web chains that use them are not in `config.yaml`; they are Model Connections
and Model Bindings in PostgreSQL, and a deployment that still sets the retired variables fails at startup.
What `.env` and `config.yaml` own otherwise, and the rule that one setting has one owner, stand.

## Consequences

A deployment may use the same typed setting through YAML or through a topology override, but must not configure it in both places. Container mounts should align with canonical application paths whenever possible rather than adding path overrides. The bundled Compose stack grants `config.yaml` through a top-level `configs` resource rather than treating it as a data volume. A Kubernetes deployment should mount its complete non-secret `config.yaml` from a ConfigMap, inject credentials from Secrets, and reserve manifest environment variables for values created by that deployment topology, such as Service DNS and listener or process-role bindings. Neither orchestrator interprets the mounted application's fields to derive storage topology.
