# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The limits an administrator sets on the messages that wake a conversation (ADR 0019, ADR 0042).

One whole, deployment-wide document of the Runtime Policy ``conversation_messages``: no caller is
told apart. A Run is accepted with what it said, as every Runtime Policy's answer is pinned, so a
change holds for the next Run accepted and never moves one that has been.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

#: The Runtime Policy's key.
CONVERSATION_MESSAGES = "conversation_messages"


class ConversationMessageSettings(BaseModel):
    """How far a message may wake a conversation, for the messages a Run sends to its owner's others."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        hide_input_in_errors=True,
    )

    wake_chain_limit: int = Field(
        default=20,
        ge=1,
        le=1_000,
        title="Messages in a chain",
        json_schema_extra={
            "title_zh": "一条消息链的长度",
            "description_zh": "一条链上相互唤醒的消息条数，超过后下一条只送达；用户或定时任务启动的一轮会开始新的链。",
        },
        description="Messages of one chain that wake one another; the next is only delivered. A turn a person or a Schedule starts begins a new chain.",
    )
    wake_per_hour: int = Field(
        default=60,
        ge=1,
        le=10_000,
        title="Wakes per owner per hour",
        json_schema_extra={
            "title_zh": "每位用户每小时唤醒数",
            "description_zh": "一位用户名下，每小时最多能唤醒对话的消息条数。",
        },
        description="Messages an hour that may wake a conversation, for one owner.",
    )
    wake_per_conversation_per_hour: int = Field(
        default=12,
        ge=1,
        le=10_000,
        title="Wakes per conversation per hour",
        json_schema_extra={
            "title_zh": "每个对话每小时被唤醒数",
            "description_zh": "无论是谁发来，每小时最多能唤醒同一个对话的消息条数；超过后消息只送达。",
        },
        description="Messages an hour that may wake any one conversation, whoever sends them; past it a message is only delivered.",
    )


__all__ = ["CONVERSATION_MESSAGES", "ConversationMessageSettings"]
