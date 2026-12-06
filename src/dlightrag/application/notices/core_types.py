# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Notice types the harness itself raises (ADR 0131 Decision 9).

Each producer imports its type from here and builds its drafts with it, so a type's shape, its
words and the producers that raise it have one definition. A vertical registers its own types at
its own composition, beside these.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field

from dlightrag.application.notices.model import AudienceKind, Resolution, Severity, TargetKind
from dlightrag.application.notices.registry import (
    Name,
    NoticeParams,
    NoticeRegistry,
    NoticeType,
    Words,
)

_OWNER = (AudienceKind.OWNER,)
_DEPLOYMENT = (AudienceKind.DEPLOYMENT,)
_ERROR_KIND_MAX_CHARS = 64
_NOTE_TITLE_MAX_CHARS = 80
_NOTE_BODY_MAX_CHARS = 160

#: An error is its kind, an identifier of ours, and never its message.
type ErrorKind = Annotated[
    str,
    BeforeValidator(
        lambda value: value[:_ERROR_KIND_MAX_CHARS] if isinstance(value, str) else value
    ),
    Field(min_length=1, max_length=_ERROR_KIND_MAX_CHARS),
]


class ScheduleParams(NoticeParams):
    name: Name


class ScheduleFireParams(NoticeParams):
    name: Name
    error_kind: ErrorKind
    slot: datetime


class GoalBlockedParams(NoticeParams):
    rounds: int = Field(ge=0)
    max_rounds: int = Field(ge=1)


class ConnectionParams(NoticeParams):
    label: Name


#: How the Model Bindings head fails to serve, as every process reads it from the database.
type BindingsFault = Literal["unconfigured", "unreadable", "sealed_unreadable"]


class ModelsParams(NoticeParams):
    state: BindingsFault


class EmbeddingMismatchParams(NoticeParams):
    workspace: Name


class OperatorNoteParams(NoticeParams):
    title: str = Field(min_length=1, max_length=_NOTE_TITLE_MAX_CHARS)
    body: str = Field(default="", max_length=_NOTE_BODY_MAX_CHARS)


class OverflowParams(NoticeParams):
    overflowed_type: str = Field(min_length=1, max_length=64)


SCHEDULE_PAUSED = NoticeType(
    name="schedule.paused",
    params=ScheduleParams,
    severities=(Severity.ACTION,),
    resolution=Resolution.PRODUCER,
    audiences=_OWNER,
    target=TargetKind.SCHEDULE,
    words={
        "en": Words(
            "Schedule “{name}” was paused",
            "It stopped after runs failed or were refused. Open it to see why, then resume it.",
        ),
        "zh": Words(
            "定时任务「{name}」已暂停",
            "运行失败或被拒绝后已停止。打开查看原因，再恢复。",
        ),
    },
)

SCHEDULE_FIRE_FAILED = NoticeType(
    name="schedule.fire_failed",
    params=ScheduleFireParams,
    # A one-time Schedule will not fire again, so its failure waits on the owner.
    severities=(Severity.INFO, Severity.ACTION),
    resolution=Resolution.READER,
    audiences=_OWNER,
    target=TargetKind.SCHEDULE,
    words={
        "en": Words(
            "A run of “{name}” did not go through",
            "The latest problem was {error_kind}. Open the Schedule to see its runs.",
        ),
        "zh": Words(
            "「{name}」的一次运行没有成功",
            "最近的问题：{error_kind}。打开定时任务查看运行记录。",
        ),
    },
)

GOAL_BLOCKED = NoticeType(
    name="goal.blocked",
    params=GoalBlockedParams,
    severities=(Severity.ACTION,),
    resolution=Resolution.PRODUCER,
    audiences=_OWNER,
    target=TargetKind.CONVERSATION,
    words={
        "en": Words(
            "A goal is blocked",
            "It stopped at round {rounds} of {max_rounds} and waits for you. "
            "Open the conversation to read why and resume.",
        ),
        "zh": Words(
            "目标已阻塞",
            "目标停在第 {rounds}/{max_rounds} 轮，等你处理。打开对话查看原因并继续。",
        ),
    },
)

CONNECTION_NEEDS_AUTHORIZATION = NoticeType(
    name="connection.needs_authorization",
    params=ConnectionParams,
    severities=(Severity.ACTION,),
    resolution=Resolution.PRODUCER,
    audiences=_OWNER,
    target=TargetKind.SETTINGS,
    words={
        "en": Words(
            "“{label}” needs to be authorized again",
            "Its sign-in no longer works, so its tools are unavailable. "
            "Open Settings to reconnect it.",
        ),
        "zh": Words(
            "「{label}」需要重新授权",
            "它的登录已失效，相关工具暂时不可用。打开设置重新连接。",
        ),
    },
)

MODELS_UNAVAILABLE = NoticeType(
    name="models.unavailable",
    params=ModelsParams,
    # Unconfigured waits on an administrator; every other state is the product broken.
    severities=(Severity.ALERT, Severity.ACTION),
    resolution=Resolution.PRODUCER,
    audiences=_DEPLOYMENT,
    target=TargetKind.SETTINGS,
    words={
        "en": Words(
            "The models are not available",
            "State: {state}. Open Settings to fix the model configuration.",
        ),
        "zh": Words(
            "模型暂时无法使用",
            "状态：{state}。打开设置修复模型配置。",
        ),
    },
)

#: One process's finding, not the database's: another process cannot tell it is gone, so it is
#: raised where a build fails and resolved where a build succeeds, and never reconciled.
MODELS_EMBEDDING_MISMATCH = NoticeType(
    name="models.embedding_mismatch",
    params=EmbeddingMismatchParams,
    severities=(Severity.ALERT,),
    # A corpus nobody builds again never clears itself, so an administrator may end it too.
    resolution=Resolution.READER,
    audiences=_DEPLOYMENT,
    target=TargetKind.SETTINGS,
    words={
        "en": Words(
            "A corpus cannot be served",
            "The embedding differs from what “{workspace}” holds. "
            "Rebuild it with dlightrag-rebuild-vdb.",
        ),
        "zh": Words(
            "语料库无法使用",
            "嵌入模型与「{workspace}」所存的不一致。请用 dlightrag-rebuild-vdb 重建。",
        ),
    },
)

OPERATOR_NOTE = NoticeType(
    name="operator.note",
    params=OperatorNoteParams,
    severities=(Severity.INFO, Severity.ACTION, Severity.ALERT),
    resolution=Resolution.READER,
    audiences=_DEPLOYMENT,
    words={
        "en": Words("{title}", "{body}"),
        "zh": Words("{title}", "{body}"),
    },
)

NOTICES_OVERFLOW = NoticeType(
    name="notices.overflow",
    params=OverflowParams,
    severities=(Severity.ALERT,),
    resolution=Resolution.PRODUCER,
    audiences=(AudienceKind.OWNER, AudienceKind.DEPLOYMENT),
    words={
        "en": Words(
            "Too many open notices",
            "New “{overflowed_type}” notices are dropped until some are cleared.",
        ),
        "zh": Words(
            "未处理的通知太多",
            "在清理一些之前，新的「{overflowed_type}」通知不再保存。",
        ),
    },
)

CORE_TYPES = (
    SCHEDULE_PAUSED,
    SCHEDULE_FIRE_FAILED,
    GOAL_BLOCKED,
    CONNECTION_NEEDS_AUTHORIZATION,
    MODELS_UNAVAILABLE,
    MODELS_EMBEDDING_MISMATCH,
    OPERATOR_NOTE,
    NOTICES_OVERFLOW,
)


def core_registry() -> NoticeRegistry:
    """The types every deployment has."""
    return NoticeRegistry(CORE_TYPES)


__all__ = [
    "CONNECTION_NEEDS_AUTHORIZATION",
    "CORE_TYPES",
    "GOAL_BLOCKED",
    "MODELS_EMBEDDING_MISMATCH",
    "MODELS_UNAVAILABLE",
    "NOTICES_OVERFLOW",
    "OPERATOR_NOTE",
    "SCHEDULE_FIRE_FAILED",
    "SCHEDULE_PAUSED",
    "BindingsFault",
    "ConnectionParams",
    "EmbeddingMismatchParams",
    "GoalBlockedParams",
    "ModelsParams",
    "OperatorNoteParams",
    "OverflowParams",
    "ScheduleFireParams",
    "ScheduleParams",
    "core_registry",
]
