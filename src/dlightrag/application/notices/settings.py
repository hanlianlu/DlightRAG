# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Notices settings an administrator changes while the deployment runs (ADR 0131 Decision 13).

One whole, deployment-wide document of the Runtime Policy ``notices`` (ADR 0042): no caller is
told apart, and it is read where it is used, so a change holds on the next look. It is no
configuration: nothing here is read at start.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

#: The Runtime Policy's key.
NOTICES = "notices"


class NoticesSettings(BaseModel):
    """Whether the page offers push, how push is paced, and how long a resolved Notice is kept."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        str_strip_whitespace=True,
        hide_input_in_errors=True,
    )

    push: bool = Field(
        default=True,
        title="Web Push",
        json_schema_extra={
            "title_zh": "网页推送",
            "description_zh": "开：页面提供推送并向设备发送；关：不向任何设备发送。",
        },
        description="On: the page offers push and devices are sent it. Off: no device is sent anything.",
    )
    push_coalesce_seconds: int = Field(
        default=120,
        ge=0,
        le=3_600,
        title="Coalescing wait (seconds)",
        json_schema_extra={
            "title_zh": "合并等待（秒）",
            "description_zh": "需要处理的通知等待多少秒，合并成一条推送发出。",
        },
        description="Seconds that `action` Notices wait to go as one message.",
    )
    push_hourly_cap: int = Field(
        default=6,
        ge=1,
        le=60,
        title="Pushes per device per hour",
        json_schema_extra={
            "title_zh": "每台设备每小时推送数",
            "description_zh": "一台设备每小时最多收到的推送数。",
        },
        description="Pushes one device receives in an hour.",
    )
    retention_days: int = Field(
        default=90,
        ge=7,
        le=3_650,
        title="Resolved Notices kept (days)",
        json_schema_extra={
            "title_zh": "已解决通知的保留天数",
            "description_zh": "已解决的通知保留多少天后由清理删除。",
        },
        description="Days a resolved Notice is kept before the sweep deletes it.",
    )


__all__ = ["NOTICES", "NoticesSettings"]
