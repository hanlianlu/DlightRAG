# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Notice types the harness itself raises (ADR 0042 §4).

Each producer imports its type from here and builds its drafts with it, so a type's shape, its
words and the producers that raise it have one definition. A vertical registers its own types at
its own composition, beside these.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import AfterValidator, BeforeValidator, Field

from dlightrag.agent_modules.schedules.flag import MESSAGE_MAX_CHARS, one_line, plain_script
from dlightrag.agent_modules.schedules.tools import CHECK_COMMAND_MAX_CHARS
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


class ScheduleCheckSetParams(NoticeParams):
    """What a Run set a Schedule's check command to: the command, as plain text, and when it runs."""

    name: Name
    command: Annotated[
        str, AfterValidator(plain_script), Field(min_length=1, max_length=CHECK_COMMAND_MAX_CHARS)
    ]
    cron: str = Field(min_length=1, max_length=256)
    zone: str = Field(min_length=1, max_length=64)


class ScheduleCappedParams(NoticeParams):
    name: Name
    minutes: int = Field(ge=1)


class ScheduleFireParams(NoticeParams):
    name: Name
    error_kind: ErrorKind
    slot: datetime


#: The one line a Run wrote to tell its owner something, the text ``schedule.flagged`` carries: plain
#: text on one line, at most 200 characters, shown as text and never as a link. The other text of a
#: Run's that a Notice carries is ``schedule.check_set``'s command (ADR 0042 §4).
type RunLine = Annotated[
    str, AfterValidator(one_line), Field(min_length=1, max_length=MESSAGE_MAX_CHARS)
]


class ScheduleFlaggedParams(NoticeParams):
    """What a run that told its owner something leaves: whose Schedule, which slot, and the one
    line the run wrote."""

    name: Name
    slot: datetime
    message: RunLine


class GoalBlockedParams(NoticeParams):
    rounds: int = Field(ge=0)
    max_rounds: int = Field(ge=1)


class GoalCompletedParams(NoticeParams):
    rounds: int = Field(ge=0)
    max_rounds: int = Field(ge=1)


class ConversationTurnParams(NoticeParams):
    """A turn that did not start names the conversation it is in by the Notice's target, and carries nothing."""


class HumanWaitParams(NoticeParams):
    """Why a Run paused to wait for its owner: structured clarification or Live Browser takeover."""

    wait_kind: Literal["ask_user", "browser_takeover"]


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

SCHEDULE_UNCONFIRMED = NoticeType(
    name="schedule.unconfirmed",
    params=ScheduleParams,
    severities=(Severity.ACTION,),
    # Seeing it is all it asks; the next time the skipping begins is a new opening.
    resolution=Resolution.READER,
    ends_when_read=True,
    audiences=_OWNER,
    target=TargetKind.SCHEDULE,
    words={
        "en": Words(
            "Schedule “{name}” is waiting for you",
            "Nobody has confirmed the sign-in it acts under in too long, so its runs are being skipped. "
            "Edit it, or pause and resume it, to renew it; it then goes on by itself.",
        ),
        "zh": Words(
            "定时任务「{name}」在等你确认",
            "它所用的登录身份已经很久没有人确认，所以它的运行被跳过了。"
            "编辑它，或者暂停再恢复，来刷新；之后它会自动继续。",
        ),
    },
)

SCHEDULE_CHECK_PAUSED = NoticeType(
    name="schedule.check_paused",
    params=ScheduleParams,
    severities=(Severity.ACTION,),
    resolution=Resolution.PRODUCER,
    audiences=_OWNER,
    target=TargetKind.SCHEDULE,
    words={
        "en": Words(
            "Schedule “{name}” was paused",
            "Its check command failed several times in a row. Open it to see why, then resume it.",
        ),
        "zh": Words(
            "定时任务「{name}」已暂停",
            "检查命令连续失败后已停止。打开查看原因，再恢复。",
        ),
    },
)

SCHEDULE_CHECK_SET = NoticeType(
    name="schedule.check_set",
    params=ScheduleCheckSetParams,
    severities=(Severity.ACTION,),
    # The owner is waited on to look at what the Agent set to run unattended; once they have, it is
    # over, and the next command it sets is a new opening.
    resolution=Resolution.READER,
    ends_when_read=True,
    audiences=_OWNER,
    target=TargetKind.SCHEDULE,
    words={
        "en": Words(
            "“{name}” now runs a command by itself",
            "A run of this Schedule set a check command. It runs on {cron} ({zone}) in the "
            "sandbox with no model, and starts a run only when it prints something. "
            "The command: {command}",
        ),
        "zh": Words(
            "「{name}」现在会自己运行一条命令",
            "这个定时任务的一次运行设置了检查命令。它按 {cron}（{zone}）在沙箱里运行，不调用模型，"
            "只有它有输出时才会启动一次运行。命令：{command}",
        ),
    },
    body_max_chars=CHECK_COMMAND_MAX_CHARS + 400,
)

SCHEDULE_CHECK_CAPPED = NoticeType(
    name="schedule.check_capped",
    params=ScheduleCappedParams,
    severities=(Severity.INFO,),
    resolution=Resolution.READER,
    ends_when_read=True,
    audiences=_OWNER,
    target=TargetKind.SCHEDULE,
    words={
        "en": Words(
            "“{name}” has used up today's checks",
            "Its check command used {minutes} minutes of sandbox time today, the daily limit. "
            "Its checks start again tomorrow.",
        ),
        "zh": Words(
            "「{name}」今天的检查次数用完了",
            "它的检查命令今天已用掉 {minutes} 分钟沙箱时间，达到每日上限。明天继续检查。",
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

SCHEDULE_FLAGGED = NoticeType(
    name="schedule.flagged",
    params=ScheduleFlaggedParams,
    # The run found what its owner asked to be told, and nothing is wrong: they are waited on to
    # look, which is what ``action`` means, and ``info`` would never reach their phone.
    severities=(Severity.ACTION,),
    # A heads-up is over once it has been seen, and the next one must be a new opening, not an
    # occurrence of one they read and left open.
    resolution=Resolution.READER,
    ends_when_read=True,
    audiences=_OWNER,
    target=TargetKind.CONVERSATION,
    words={
        "en": Words("“{name}” has something for you", "The run says: “{message}”"),
        "zh": Words("「{name}」有情况要告诉你", "这次运行说：「{message}」"),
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

GOAL_COMPLETED = NoticeType(
    name="goal.completed",
    params=GoalCompletedParams,
    # A finished autonomous goal waits on its owner to review the result; ``action`` delivers
    # Web Push when configured, while ``info`` would never reach a device.
    severities=(Severity.ACTION,),
    resolution=Resolution.READER,
    ends_when_read=True,
    audiences=_OWNER,
    target=TargetKind.CONVERSATION,
    words={
        "en": Words(
            "A goal finished",
            "It completed after {rounds} of {max_rounds} rounds. "
            "Open the conversation to review the result.",
        ),
        "zh": Words(
            "目标已完成",
            "目标在第 {rounds}/{max_rounds} 轮完成。打开对话查看结果。",
        ),
    },
)

CONVERSATION_TURN_REFUSED = NoticeType(
    name="conversation.turn_refused",
    params=ConversationTurnParams,
    severities=(Severity.ACTION,),
    # What waited in the conversation (a message queued behind a run, or one that asked for a turn)
    # was not started: its owner can no longer query the workspaces it was started in, or has not
    # written in the conversation for so long that no one is trusted to be at it
    # (the Runtime Policy ``standing``), or the access rules changed since they last wrote in it to look at
    # something that was never confirmed of them. Seeing it is all it asks: the next such refusal is a new opening.
    resolution=Resolution.READER,
    ends_when_read=True,
    audiences=_OWNER,
    target=TargetKind.CONVERSATION,
    words={
        "en": Words(
            "A message in a conversation was not sent",
            "You can no longer query its workspaces, you have not written in it for a long time, or "
            "the access rules changed since you did. Open it and send a message to renew it, and "
            "choose workspaces you can read.",
        ),
        "zh": Words(
            "对话里有一条消息没有发出",
            "你已无法查询它的工作区，或你很久没有在这个对话里发言，或你上次发言之后访问规则变了。"
            "打开对话，发一条消息来刷新，并改选你能读取的工作区。",
        ),
    },
)

RUN_WAITING_FOR_HUMAN = NoticeType(
    name="run.waiting_for_human",
    params=HumanWaitParams,
    severities=(Severity.ACTION,),
    resolution=Resolution.PRODUCER,
    audiences=_OWNER,
    target=TargetKind.CONVERSATION,
    words={
        "en": Words(
            "A run is waiting for your input",
            "The agent paused ({wait_kind}) and needs your response before it can continue. "
            "Open the conversation to reply or hand back control.",
        ),
        "zh": Words(
            "有任务正在等待你的回复",
            "助手已暂停（{wait_kind}），需要你的回复才能继续。打开对话回复或交回控制权。",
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
    SCHEDULE_UNCONFIRMED,
    SCHEDULE_CHECK_PAUSED,
    SCHEDULE_CHECK_SET,
    SCHEDULE_CHECK_CAPPED,
    SCHEDULE_FIRE_FAILED,
    SCHEDULE_FLAGGED,
    GOAL_BLOCKED,
    GOAL_COMPLETED,
    CONVERSATION_TURN_REFUSED,
    RUN_WAITING_FOR_HUMAN,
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
    "CONVERSATION_TURN_REFUSED",
    "CORE_TYPES",
    "GOAL_BLOCKED",
    "GOAL_COMPLETED",
    "MODELS_EMBEDDING_MISMATCH",
    "MODELS_UNAVAILABLE",
    "NOTICES_OVERFLOW",
    "OPERATOR_NOTE",
    "RUN_WAITING_FOR_HUMAN",
    "SCHEDULE_CHECK_CAPPED",
    "SCHEDULE_CHECK_PAUSED",
    "SCHEDULE_CHECK_SET",
    "SCHEDULE_FIRE_FAILED",
    "SCHEDULE_FLAGGED",
    "SCHEDULE_PAUSED",
    "SCHEDULE_UNCONFIRMED",
    "BindingsFault",
    "ConnectionParams",
    "ConversationTurnParams",
    "EmbeddingMismatchParams",
    "GoalBlockedParams",
    "GoalCompletedParams",
    "HumanWaitParams",
    "ModelsParams",
    "OperatorNoteParams",
    "OverflowParams",
    "ScheduleCappedParams",
    "ScheduleCheckSetParams",
    "ScheduleFireParams",
    "ScheduleFlaggedParams",
    "ScheduleParams",
    "core_registry",
]
