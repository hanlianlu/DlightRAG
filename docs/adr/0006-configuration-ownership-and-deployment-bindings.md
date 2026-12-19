# Configuration ownership and deployment bindings

DlightRAG gives every effective setting one owner. Non-secret product behavior and integration choices belong in `config.yaml`; the secrets a deployment owns (the database password, the sandbox service key, the Agent Mailbox keys, an observability ingestion key, access secrets) belong in `.env` for local operation or a secret store in an orchestrator; container topology belongs in Docker Compose or the equivalent deployment manifest. Nested `DLIGHTRAG_*` overrides remain available for secrets, service discovery, process-role bindings, and exceptional operator overrides, but deployment descriptors must not restate application defaults or policy already present in YAML. A deployment that runs the checked-in `config.yaml` keeps its own access policy (auth mode, issuer, audience, Access Rules) in `.env`, so its identity provider and people stay out of the repository.

Model and Web provider credentials, and the endpoints, models and Web chains that use them, are in neither file: they are Model Connections and Model Bindings in PostgreSQL ([ADR 0127](0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)). The variables `DLIGHTRAG_MODELS__{CHAT,EMBEDDING,RERANK,CATALOGUE}` and `DLIGHTRAG_ANSWER__WEB_SOURCES` (with their nested names) are refused at startup like any setting a section does not have, whichever source brings it (every settings section forbids an unknown key), and the `models` section of `config.yaml` holds process settings only (`ModelsSettings` in `engine/ai/settings.py` forbids any other key).

## Status

Accepted and implemented for the bundled Docker Compose stack.

## Consequences

A deployment may use the same typed setting through YAML or through a topology override, but must not configure it in both places. Container mounts should align with canonical application paths whenever possible rather than adding path overrides. The bundled Compose stack grants `config.yaml` through a top-level `configs` resource rather than treating it as a data volume. A Kubernetes deployment should mount its complete non-secret `config.yaml` from a ConfigMap, inject credentials from Secrets, and reserve manifest environment variables for values created by that deployment topology, such as Service DNS and listener or process-role bindings. Neither orchestrator interprets the mounted application's fields to derive storage topology.
