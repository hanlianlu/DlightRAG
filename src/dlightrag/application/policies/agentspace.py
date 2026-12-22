# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What an administrator may change about Agentspace snapshot and disk retention while running."""

from typing import Final

from pydantic import BaseModel, ConfigDict, Field

#: Runtime policy key for Agentspace snapshot history and finished working-tree retention.
AGENTSPACE_RETENTION: Final = "agentspace_retention"

#: Default number of committed snapshots kept per conversation (each branch head is always kept).
DEFAULT_SNAPSHOT_HISTORY: Final = 32

#: Default number of days a finished run's temporary working directory stays on disk before sweep.
DEFAULT_WORKING_TREE_DAYS: Final = 7


class AgentspaceRetentionSettings(BaseModel):
    """How much Agentspace history and scratch disk state the deployment keeps.

    Kept deliberately small — two knobs an administrator can reason about at a glance:
    how many committed snapshots a conversation keeps, and how long finished runs'
    temporary working directories wait before background cleanup.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        hide_input_in_errors=True,
    )

    snapshot_history: int = Field(
        default=DEFAULT_SNAPSHOT_HISTORY,
        ge=1,
        le=200,
        title="Snapshots kept per conversation",
        description=(
            "How many committed Agentspace snapshots a conversation keeps for file browsing and "
            "recovery. Each branch's current head is always preserved."
        ),
        json_schema_extra={
            "title_zh": "每个对话保留的快照数",
            "description_zh": (
                "每个对话保留多少个已提交的 Agentspace 快照，用于文件查看与版本恢复。"
                "各分支的当前最新快照始终保留。"
            ),
        },
    )
    working_tree_days: int = Field(
        default=DEFAULT_WORKING_TREE_DAYS,
        ge=1,
        le=365,
        title="Working trees kept after a run finishes (days)",
        description=(
            "How many days a finished run's temporary working directory stays on disk before the "
            "background sweep reclaims it. Committed snapshots are unaffected."
        ),
        json_schema_extra={
            "title_zh": "运行结束后临时工作目录保留天数",
            "description_zh": (
                "已结束运行的临时工作目录在磁盘上保留多少天后由后台清理回收。"
                "不影响已提交的 Agentspace 快照。"
            ),
        },
    )
