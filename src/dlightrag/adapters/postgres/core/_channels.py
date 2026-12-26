# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Every PostgreSQL NOTIFY channel DlightRAG uses, declared once.

Stores NOTIFY and subscribe by these names only. A payload is a wake hint, never
authority: whoever it wakes re-reads the rows it names.
"""

# The Run's wake digest; wakes what waits on that Run's children, such as guidance.
RUN_ACTIVITY_CHANNEL = "dlightrag_run_activity"
# The Run's wake digest; wakes every worker's cancel-pending rescan.
RUN_CANCEL_CHANNEL = "dlightrag_run_cancel"
# The Run's id; wakes cross-replica SSE subscribers when run events commit.
RUN_EVENTS_CHANNEL = "dlightrag_run_events"
# The Run's lane ("query" or "corpus_mutation"); wakes idle workers to claim queued Runs.
RUN_QUEUED_CHANNEL = "dlightrag_run_queued"
# The owner; wakes Connection refresh loops and in-flight dispatch watchers.
CONNECTIONS_CHANGED_CHANNEL = "dlightrag_connections_changed"
# The flow owner's worker id; wakes that worker's OAuth callback wait.
CONNECTION_OAUTH_CHANNEL = "dlightrag_connection_oauth"
# The published revision; wakes every process's model catalogue reload.
MODEL_CATALOGUE_CHANNEL = "dlightrag_model_catalogue_changed"
# The published bindings revision; wakes every process's reading of the Model Bindings head.
MODEL_BINDINGS_CHANNEL = "dlightrag_model_bindings_changed"
# The Model Connection's id; wakes every process's reading of that Connection's secret.
MODEL_CONNECTIONS_CHANNEL = "dlightrag_model_connections_changed"

CHANNELS = (
    RUN_ACTIVITY_CHANNEL,
    RUN_CANCEL_CHANNEL,
    RUN_EVENTS_CHANNEL,
    RUN_QUEUED_CHANNEL,
    CONNECTIONS_CHANGED_CHANNEL,
    CONNECTION_OAUTH_CHANNEL,
    MODEL_CATALOGUE_CHANNEL,
    MODEL_BINDINGS_CHANNEL,
    MODEL_CONNECTIONS_CHANNEL,
)

__all__ = [
    "CHANNELS",
    "CONNECTIONS_CHANGED_CHANNEL",
    "CONNECTION_OAUTH_CHANNEL",
    "MODEL_BINDINGS_CHANNEL",
    "MODEL_CATALOGUE_CHANNEL",
    "MODEL_CONNECTIONS_CHANNEL",
    "RUN_ACTIVITY_CHANNEL",
    "RUN_CANCEL_CHANNEL",
    "RUN_EVENTS_CHANNEL",
    "RUN_QUEUED_CHANNEL",
]
