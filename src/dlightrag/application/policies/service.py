# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Runtime Policies: the settings an administrator changes while the deployment runs.

Configuration is read when a process starts. A Runtime Policy is read when a request needs it,
from PostgreSQL, so a change holds on the next request of every process, with no restart and no
rebuild. One document is kept per policy and replaced whole, and the application knows each
policy by its key: the shape its document must have, and the document that holds until one is
written.
"""

import datetime
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Any, Final, Protocol, cast

from pydantic import BaseModel, Field, StrictBool, ValidationError

from dlightrag.application.access.control import AccessSubject
from dlightrag.application.access.standing import (
    STANDING,
    StandingAge,
    StandingSettings,
)
from dlightrag.application.answer.client_contracts import AnswerEffort
from dlightrag.application.errors import (
    ApplicationConflictError,
    ApplicationInputError,
    ApplicationNotFoundError,
    ApplicationUnavailableError,
)
from dlightrag.application.notices import settings as notices_settings
from dlightrag.application.policies import agentspace as agentspace_settings
from dlightrag.application.policies.shape import LOCALES, describe_document
from dlightrag.application.policies.targeted import Targeted, resolve
from dlightrag.application.web_conversations import message_settings
from dlightrag.engine.agent.environment.sandbox import EgressProfile

#: Whether a reader is offered the thumbs under an answered message.
ANSWER_FEEDBACK = "answer_feedback"

#: The highest agent effort an Answer may run at, whatever its caller chooses; ``max`` is no
#: ceiling at all.
AGENT_EFFORT_CEILING = "agent_effort_ceiling"

#: How many Answers one owner may have queued or running at once; no value is no limit.
ACTIVE_ANSWER_RUNS = "active_answer_runs"

#: How many tokens one owner's Answer Runs may spend in a rolling 24-hour window; no value is no limit.
OWNER_DAILY_TOKEN_LIMIT = "owner_daily_token_limit"  # noqa: S105 - LLM token budget policy key, not a secret

#: How far the processes of an Answer's Agent may reach out: ``open`` allows the public network,
#: ``allowlist`` only the operator's domains. Both always deny the non-public ranges (ADR 0122).
SANDBOX_EGRESS = "sandbox_egress"

#: A limit is a whole number of Answers, one or more. A JSON ``true`` or ``2.0`` is no count.
type ActiveRunLimit = Annotated[int, Field(strict=True, ge=1)] | None

#: A daily token cap is a whole number of tokens, one or more. A JSON ``true`` or ``2.0`` is no count.
type OwnerDailyTokenLimit = Annotated[int, Field(strict=True, ge=1)] | None


@dataclass(frozen=True, slots=True)
class PolicyWords:
    """What the administrator reads of one policy in one language, each part saying one thing and no part another's.

    ``title`` names it. ``description`` says what it is and what it governs, in two or three sentences, and nothing
    of its values (a field says those) or of what a change does. ``consequence`` is what a change does to what is
    already there, said before it is saved; a policy whose change reaches only what comes after it has none, and
    the page says once, for every policy, that a change applies at once. ``nothing`` is the policy's word for a
    value that is nothing ("no limit"), for a page that shows one."""

    title: str
    description: str
    consequence: str | None = None
    nothing: str | None = None


@dataclass(frozen=True, slots=True)
class Policy[D: BaseModel]:
    """One policy the application knows: its key, the shape of its document, the document that
    holds until an administrator writes one, and its words.

    A policy is added by adding one of these to ``POLICIES``; nothing else here changes, and the page
    an administrator edits policies on shows it, drawn from the model and these words. Most are
    targeted (:func:`targeted`); one that is the deployment's own, with no caller to tell apart, is
    a plain document. Its words are written in every language the Web speaks.
    """

    key: str
    document: type[D]
    initial: D
    words: Mapping[str, PolicyWords]
    targeted: bool = False

    def __post_init__(self) -> None:
        if set(self.words) != set(LOCALES):
            raise ValueError(f"the policy {self.key} needs words for exactly {', '.join(LOCALES)}")


def targeted[T](
    key: str, shape: type[Targeted[T]], default: T, words: Mapping[str, PolicyWords]
) -> Policy[Targeted[T]]:
    """A policy whose document is a default and the rules that give some callers another value."""
    return Policy(key, shape, shape(default=default), words, targeted=True)


#: What the page says, once, where the deployment has no access rules: ``runtime_policy.manage`` is held by every
#: signed-in user there, as every Action is, so the page is not hidden from anyone and is not an administrator's alone.
OPEN_ADMINISTRATION_NOTE: Final = MappingProxyType(
    {
        "en": (
            "This deployment has no access rules, so every signed-in user can read and change these settings."
        ),
        "zh": "这个部署没有配置访问规则，所有已登录的用户都能查看和修改这些设置。",
    }
)


def open_administration_note(locale: str) -> str:
    """The sentence the page shows where every signed-in user may change the policies, in ``locale``."""
    language = locale.replace("_", "-").split("-")[0].lower()
    return OPEN_ADMINISTRATION_NOTE.get(language) or OPEN_ADMINISTRATION_NOTE[LOCALES[0]]


def _words(
    en: tuple[str, str],
    zh: tuple[str, str],
    *,
    consequence: tuple[str, str] | None = None,
    nothing: tuple[str, str] | None = None,
) -> Mapping[str, PolicyWords]:
    """A policy's words in both languages: ``(title, description)`` of each, what a change does to what is already
    there, and its word for nothing."""
    return {
        "en": PolicyWords(
            *en, consequence[0] if consequence else None, nothing[0] if nothing else None
        ),
        "zh": PolicyWords(
            *zh, consequence[1] if consequence else None, nothing[1] if nothing else None
        ),
    }


POLICIES: Mapping[str, Policy[Any]] = MappingProxyType(
    {
        policy.key: policy
        for policy in (
            targeted(
                ANSWER_FEEDBACK,
                Targeted[StrictBool],
                True,
                _words(
                    (
                        "Answer feedback",
                        "Whether people are offered the thumbs up and down under an answered message.",
                    ),
                    ("回答反馈", "是否向用户显示回答消息下方的赞与踩。"),
                    consequence=(
                        "Turning it off for someone takes the thumbs away from their next request; the "
                        "judgements they already gave stay.",
                        "对某些人关闭后，他们的下一次请求起不再显示赞与踩；已经给出的评价保留。",
                    ),
                ),
            ),
            targeted(
                AGENT_EFFORT_CEILING,
                Targeted[AnswerEffort],
                "max",
                _words(
                    (
                        "Agent effort ceiling",
                        "The highest effort an Answer's agents may reason at, whatever the person chooses. "
                        "`max` is no ceiling.",
                    ),
                    (
                        "代理推理强度上限",
                        "回答中的代理最高可以使用的推理强度，无论用户自己选了什么。`max` 表示没有上限。",
                    ),
                    consequence=(
                        "It applies to the Answers people submit after you save. An Answer already accepted, "
                        "and the queued messages and goal rounds that continue it, keep the ceiling it was "
                        "accepted with.",
                        "保存之后用户提交的回答按新上限受理。已受理的回答，以及接续它的排队消息和 goal "
                        "轮次，沿用受理时的上限。",
                    ),
                ),
            ),
            targeted(
                ACTIVE_ANSWER_RUNS,
                Targeted[ActiveRunLimit],
                None,
                _words(
                    (
                        "Answers in progress",
                        "How many Answers one owner may have queued or running at once.",
                    ),
                    ("进行中的回答数", "一位用户同时最多可以有多少个排队或运行中的回答。"),
                    consequence=(
                        "A lower limit refuses the new Answers of an owner who is already at it, and cancels "
                        "nothing; queued messages and goal rounds of such an owner wait for a place.",
                        "调低后，已达到上限的用户新提交的回答会被拒绝，已有的不会被取消；这类用户的排队消息和 "
                        "goal 轮次会等待名额。",
                    ),
                    nothing=("no limit", "不限"),
                ),
            ),
            targeted(
                OWNER_DAILY_TOKEN_LIMIT,
                Targeted[OwnerDailyTokenLimit],
                None,
                _words(
                    (
                        "Daily token limit per owner",
                        "How many tokens one owner's Answer Runs may spend over the last 24 hours.",
                    ),
                    (
                        "每位用户每日令牌上限",
                        "一位用户的回答运行在过去 24 小时内最多可以消耗多少令牌。",
                    ),
                    consequence=(
                        "A lower cap refuses new Answers and blocks goal rounds once the owner's "
                        "rolling 24-hour spend reaches it, and cancels nothing already in progress.",
                        "调低后，当用户在过去 24 小时内的令牌消耗达到上限时，新提交的回答会被拒绝且 "
                        "goal 轮次会被阻塞，正在运行的不会被取消。",
                    ),
                    nothing=("no limit", "不限"),
                ),
            ),
            targeted(
                SANDBOX_EGRESS,
                Targeted[EgressProfile],
                "open",
                _words(
                    (
                        "Sandbox network reach",
                        "How far the Agent's processes may reach out from their sandbox: the public network "
                        "(`open`), or only the operator's allowed domains (`allowlist`). Non-public ranges "
                        "are denied either way.",
                    ),
                    (
                        "沙箱网络范围",
                        "代理的进程可以从沙箱访问到哪里：公网（`open`），或只有运维配置的允许域名"
                        "（`allowlist`）。两种情况下都禁止访问非公网地址。",
                    ),
                    consequence=(
                        "It applies to the Answers people submit after you save; an Answer already accepted "
                        "keeps the reach it was accepted with.",
                        "保存之后用户提交的回答按新范围受理；已受理的回答沿用受理时的范围。",
                    ),
                ),
            ),
            Policy(
                STANDING,
                StandingSettings,
                StandingSettings(),
                _words(
                    (
                        "Trust in an identity kept while its person is away",
                        "The product keeps a person's identity to act for them when they are not there: a "
                        "Schedule's, the one a conversation recorded of whoever spoke in it last, and a "
                        "device's Web Push registration. This says how long such an identity is trusted.",
                    ),
                    (
                        "人不在场时对已保存身份的信任期",
                        "产品会保存用户的身份，在用户不在场时代表他们行事：定时任务的身份、对话里记录的最后一位"
                        "发言者，以及设备的网页推送注册。这里规定这类身份被信任多久。",
                    ),
                    consequence=(
                        "Past the limit a Schedule's Fire is skipped, with its reason noted (it does not count "
                        "as a failure and the Schedule is not paused) and its owner is told once. A goal round "
                        "is not started and its goal is blocked until its owner resumes it. Queued messages and "
                        "a turn a message asked for wait where they are, and their owner is told once. A device "
                        "stops receiving the deployment's Notices. Lowering the number does this at once to "
                        "every identity last confirmed longer ago than the new number. Raising it, or the "
                        "person confirming, starts what waits again by itself, except a blocked goal, which its "
                        "owner resumes. A person confirms by editing the Schedule or pausing and resuming it, "
                        "writing in the conversation, or visiting from the device.",
                        "超过期限后，定时任务的触发被跳过并记下原因（不算失败，定时任务也不会被暂停），并通知"
                        "一次它的所有者；goal 轮次不再启动，goal 被阻塞，直到所有者恢复它；排队消息和被唤醒的"
                        "轮次留在原处等待，并通知一次所有者；设备不再收到部署级通知。调小会让身份上次确认距今"
                        "超过新天数的这些立刻停下。调大，或对应的人确认之后，等待中的会自己重新开始，只有被阻塞"
                        "的 goal 要所有者自己恢复。确认的方式：编辑定时任务或暂停再恢复、在对话里发言、用该设备"
                        "访问页面。",
                    ),
                ),
            ),
            Policy(
                message_settings.CONVERSATION_MESSAGES,
                message_settings.ConversationMessageSettings,
                message_settings.ConversationMessageSettings(),
                _words(
                    (
                        "Messages between conversations",
                        "How far a message one conversation's agent sends may wake another conversation of "
                        "the same owner. A message that only waits is never limited.",
                    ),
                    (
                        "对话之间的消息",
                        "一个对话里的代理发出的消息，最多能唤醒同一用户的其他对话到什么程度。只等待、不唤醒的"
                        "消息不受限制。",
                    ),
                    consequence=(
                        "Lower limits stop messages from waking conversations at once; the messages are still "
                        "delivered and read by the next turn.",
                        "调低后，消息立刻不再唤醒对话；消息仍会送达，并在下一轮被读取。",
                    ),
                ),
            ),
            Policy(
                notices_settings.NOTICES,
                notices_settings.NoticesSettings,
                notices_settings.NoticesSettings(),
                _words(
                    (
                        "Notices and push",
                        "Whether the page offers Web Push, how push is paced, and how long a resolved Notice "
                        "is kept.",
                    ),
                    ("通知与推送", "页面是否提供网页推送、推送的节奏，以及已解决的通知保留多久。"),
                    consequence=(
                        "Turning push off stops every device from receiving pushes at once; Notices stay in "
                        "the Web. A shorter retention deletes the resolved Notices older than it at the next "
                        "sweep.",
                        "关闭推送后所有设备立刻不再收到推送，通知仍保留在网页里。缩短保留期后，更早的已解决通知"
                        "会在下一次清理时被删除。",
                    ),
                ),
            ),
            Policy(
                agentspace_settings.AGENTSPACE_RETENTION,
                agentspace_settings.AgentspaceRetentionSettings,
                agentspace_settings.AgentspaceRetentionSettings(),
                _words(
                    (
                        "Agentspace retention",
                        "How many Agentspace snapshots each conversation keeps, and how long finished "
                        "runs' temporary working directories stay on disk.",
                    ),
                    (
                        "Agentspace 保留策略",
                        "每个对话保留多少个 Agentspace 快照，以及已结束运行的临时工作目录在磁盘上保留多久。",
                    ),
                    consequence=(
                        "Lowering the snapshot count trims older snapshots the next time a conversation "
                        "finishes a run, always keeping each branch's current head. Lowering the working-tree "
                        "days lets the next background sweep reclaim older finished directories. Committed "
                        "snapshots still end when the conversation itself is deleted or expires.",
                        "调低快照数后，对话下次运行结束时会清理更早的快照，各分支当前最新快照始终保留。"
                        "调低临时工作目录天数后，下一次后台清理会回收更早结束的目录。"
                        "已提交快照仍随对话删除或到期一同清理。",
                    ),
                ),
            ),
        )
    }
)


class UnknownPolicyError(ApplicationNotFoundError):
    """No policy has this key. Nothing is kept under a key the application does not know."""

    def __init__(self) -> None:
        super().__init__(f"No runtime policy has that key; the keys are {', '.join(POLICIES)}")


class PolicyDocumentError(ApplicationInputError):
    """A document does not fit the policy it was written for."""


class PolicyUnreadableError(ApplicationUnavailableError):
    """The document kept for a policy no longer fits it, so what it says cannot be known.

    The policy is never read as its code default instead: a policy can switch something off for
    the people it names, and a default would switch it back on for them. It answers again once
    an administrator replaces the document.
    """


#: The version of a policy nobody has written: what ``If-Match`` names to say "I read it as its code default".
UNWRITTEN: Final = "0"

#: How many changes of one policy are kept, and how long: a change older than either is deleted in the write
#: that pushes it out (``docs/trust/retention.md``). A document names the people its rules target, so a change
#: is not kept for ever.
HISTORY_KEEP = 100
HISTORY_KEEP_DAYS = 365


def version_of(updated_at: datetime.datetime | None) -> str:
    """The token that names one written state of a policy: its write time to the microsecond, in UTC.

    The page sends back the version it read, and a write is refused if the policy has been written since.
    A policy nobody has written has the version ``"0"``."""
    if updated_at is None:
        return UNWRITTEN
    return (
        updated_at.astimezone(datetime.UTC)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


@dataclass(frozen=True, slots=True)
class StoredPolicy:
    """A policy document as the store keeps it, with who last wrote it and when."""

    value: Mapping[str, Any]
    updated_at: datetime.datetime
    updated_by: str


@dataclass(frozen=True, slots=True)
class PolicyChange:
    """One write of a policy, as the history keeps it: who, when, and the document before and after.

    ``previous`` is the document the change replaced: the one stored, or the code default where the policy held
    none (never written, or restored to the default). ``value`` is the document it wrote, or ``None`` where it
    restored the default, which deletes the stored one so the policy follows the code from then on.
    ``change_id`` orders the history and is the cursor a reader pages by: it only grows, so a write that lands
    between two pages never shifts one."""

    change_id: int
    changed_at: datetime.datetime
    changed_by: str
    previous: Mapping[str, Any] | None
    value: Mapping[str, Any] | None


@dataclass(frozen=True, slots=True)
class PolicyChangePage:
    """A page of a policy's history, and where the next one starts: ``next_before`` is the ``before`` that asks for it,
    or ``None`` when this page held the oldest change kept."""

    changes: Sequence[PolicyChange]
    next_before: int | None


class PolicyVersionConflict(Exception):
    """A write that named the version it read found the policy written since. Raised by the store, with what it
    now holds (``None`` if it was never written), and made ``PolicyConflictError`` by the service."""

    def __init__(self, current: StoredPolicy | None) -> None:
        super().__init__("the policy was written since it was read")
        self.current = current


class PolicyConflictError(ApplicationConflictError):
    """The policy was changed by someone else since the page read it, and the write was refused."""

    def __init__(self, current: StoredPolicy | None) -> None:
        who = (
            ""
            if current is None
            else f" by {current.updated_by} at {version_of(current.updated_at)}"
        )
        super().__init__(
            f"This policy was changed{who} since you read it; nothing was written. Read it again to "
            "see what it holds now."
        )
        self.current = current


class PolicyStore(Protocol):
    """Where policy documents are kept: one per key, replaced whole, the last write standing, and every write
    kept in the history of its policy in the transaction that makes it."""

    async def read_runtime_policy(self, key: str) -> StoredPolicy | None: ...

    async def write_runtime_policy(
        self,
        key: str,
        value: Mapping[str, Any],
        actor: str,
        *,
        expected_version: str | None = None,
        previous_if_unwritten: Mapping[str, Any] | None = None,
    ) -> StoredPolicy:
        """Replace the document. ``expected_version`` is the version the writer read (``None``: whatever
        is there); another one raises ``PolicyVersionConflict``. ``previous_if_unwritten`` is the document the
        history records as the one replaced when there was none, the code default."""
        ...

    async def restore_runtime_policy_default(
        self, key: str, actor: str, *, expected_version: str | None = None
    ) -> bool:
        """Delete the document so the policy follows the code, as a write is made: the version is compared, and
        the change (the document replaced, and none after it) is kept in the same transaction. ``True`` where there
        was a document to delete; a policy that holds none already follows the code and nothing is kept."""
        ...

    async def read_runtime_policy_changes(
        self, key: str, limit: int, before: int | None = None
    ) -> Sequence[PolicyChange]:
        """The newest ``limit`` changes of the policy, newest first; with ``before``, only those older than that change."""
        ...


@dataclass(frozen=True, slots=True)
class PolicyState:
    """A policy as it stands. One nobody has written holds its code default and names neither
    who wrote it nor when."""

    key: str
    document: BaseModel
    updated_at: datetime.datetime | None = None
    updated_by: str | None = None

    @property
    def version(self) -> str:
        return version_of(self.updated_at)


@dataclass(frozen=True, slots=True)
class PolicyDescription:
    """A policy as the page that edits it needs it: what it is called and decides, what it holds and holds by
    default, the shape of its document, and who wrote it last.

    ``document`` is ``None`` when the stored one no longer fits (``unreadable`` says so): the policy is then
    shown, and replaced, and never read as its default."""

    key: str
    title: str
    description: str
    consequence: str | None
    targeted: bool
    shape: Mapping[str, Any]
    default: Mapping[str, Any]
    document: Mapping[str, Any] | None
    version: str
    updated_at: datetime.datetime | None
    updated_by: str | None
    unreadable: str | None = None


class RuntimePolicies:
    """The Runtime Policies of this deployment, for the administrator who edits them and for
    the requests they decide.

    Every call reads the store once and keeps nothing, so a change holds on the next call, in
    this process and in every other one sharing the database.
    """

    def __init__(self, *, store: PolicyStore) -> None:
        self._store = store

    async def read(self, key: str) -> PolicyState:
        """The policy as it stands: what was last written, or its code default."""
        policy = _known(key)
        return _state(policy, await self._store.read_runtime_policy(key))

    async def write(
        self,
        key: str,
        document: Mapping[str, Any],
        actor: str,
        *,
        expected_version: str | None = None,
    ) -> PolicyState:
        """Replace the policy's document whole, whoever wrote the one before; the last write
        stands. A document that does not fit the policy is refused and nothing is kept.

        A writer that names the ``expected_version`` it read is refused, with ``PolicyConflictError``, if the
        policy has been written since: the page that edits a policy always names it, so two administrators
        never overwrite one another unseen. Every write is kept in the policy's history."""
        policy = _known(key)
        try:
            valid = policy.document.model_validate(document)
        except ValidationError as exc:
            raise PolicyDocumentError(_describe(exc)) from None
        try:
            stored = await self._store.write_runtime_policy(
                key,
                valid.model_dump(mode="json"),
                actor,
                expected_version=expected_version,
                previous_if_unwritten=policy.initial.model_dump(mode="json"),
            )
        except PolicyVersionConflict as conflict:
            raise PolicyConflictError(conflict.current) from None
        return _state(policy, stored)

    async def restore(
        self, key: str, actor: str, *, expected_version: str | None = None
    ) -> PolicyState:
        """Return the policy to what the code says, by deleting the document stored for it.

        It follows the code from then on: a default the code changes later reaches it, which a stored copy of
        today's default would not. The change is kept in its history with the document it replaced. Refused, with
        ``PolicyConflictError``, as a write is when the policy was written since the version the caller names.
        A policy that holds none is returned as it is, and nothing is recorded."""
        policy = _known(key)
        try:
            await self._store.restore_runtime_policy_default(
                key, actor, expected_version=expected_version
            )
        except PolicyVersionConflict as conflict:
            raise PolicyConflictError(conflict.current) from None
        return PolicyState(policy.key, policy.initial)

    async def describe(self, locale: str) -> list[PolicyDescription]:
        """Every policy the application knows, for the page an administrator edits them on, in ``locale``.

        A policy whose stored document no longer fits is described all the same, with no document and the
        reason, so the page can replace it."""
        return [await self._describe(policy, locale) for policy in POLICIES.values()]

    async def describe_one(self, key: str, locale: str) -> PolicyDescription:
        """One policy as :meth:`describe` gives it."""
        return await self._describe(_known(key), locale)

    def describe_state(self, state: PolicyState, locale: str) -> PolicyDescription:
        """A policy as :meth:`describe` gives it, from a state already in hand: what a write answers with, so the
        page shows the state it wrote and not one a later writer made."""
        return _present(_known(state.key), locale, state=state)

    async def _describe(self, policy: Policy[Any], locale: str) -> PolicyDescription:
        stored = await self._store.read_runtime_policy(policy.key)
        try:
            state = _state(policy, stored)
        except PolicyUnreadableError as exc:
            if stored is None:
                raise
            return _present(policy, locale, stored=stored, unreadable=str(exc))
        return _present(policy, locale, state=state)

    async def changes(
        self, key: str, limit: int = 20, before: int | None = None
    ) -> PolicyChangePage:
        """A page of one policy's changes, newest first: who wrote it, when, and what it held before and after.

        ``before`` is the ``next_before`` of the page before; the last page has none."""
        _known(key)
        size = max(1, min(limit, HISTORY_KEEP))
        read = await self._store.read_runtime_policy_changes(key, size + 1, before)
        page = list(read[:size])
        return PolicyChangePage(page, page[-1].change_id if len(read) > size else None)

    async def value_for(self, key: str, subject: AccessSubject) -> Any:
        """What a targeted policy says for the caller a request is from."""
        return resolve(cast("Targeted[Any]", (await self.read(key)).document), subject)

    async def effort_ceiling(self, subject: AccessSubject) -> AnswerEffort:
        """The highest agent effort an Answer may run at for this caller; ``max`` is no ceiling."""
        return cast(AnswerEffort, await self.value_for(AGENT_EFFORT_CEILING, subject))

    async def active_run_limit(self, subject: AccessSubject) -> int | None:
        """How many Answers this caller's owner may have queued or running; None is no limit."""
        return cast("int | None", await self.value_for(ACTIVE_ANSWER_RUNS, subject))

    async def owner_daily_token_limit(self, subject: AccessSubject) -> int | None:
        """How many tokens this caller's owner may spend over the last 24 hours; None is no limit."""
        return cast("int | None", await self.value_for(OWNER_DAILY_TOKEN_LIMIT, subject))

    async def sandbox_egress(self, subject: AccessSubject) -> EgressProfile:
        """How far this caller's Answers may reach out from their sandbox; ``open`` until written."""
        return cast(EgressProfile, await self.value_for(SANDBOX_EGRESS, subject))

    async def standing_age(self) -> StandingAge:
        """How long an identity kept for work with no one present is trusted, as it is set now.

        Read at the moment an identity is judged, by each of the three places that judge one, so a
        change holds for the next judgement and reaches an identity already past the new age."""
        state = await self.read(STANDING)
        return StandingAge(days=cast(StandingSettings, state.document).max_age_days)

    async def conversation_messages(self) -> message_settings.ConversationMessageSettings:
        """The limits on messages that wake a conversation, as set now: read at the door of a Run."""
        state = await self.read(message_settings.CONVERSATION_MESSAGES)
        return cast(message_settings.ConversationMessageSettings, state.document)

    async def notices(self) -> notices_settings.NoticesSettings:
        """The Notices settings as they are now: read where they are used, never at start."""
        state = await self.read(notices_settings.NOTICES)
        return cast(notices_settings.NoticesSettings, state.document)

    async def agentspace_retention(self) -> agentspace_settings.AgentspaceRetentionSettings:
        """The Agentspace retention limits as they are set now: read at commit and sweep time."""
        state = await self.read(agentspace_settings.AGENTSPACE_RETENTION)
        return cast(agentspace_settings.AgentspaceRetentionSettings, state.document)


def _present(
    policy: Policy[Any],
    locale: str,
    *,
    state: PolicyState | None = None,
    stored: StoredPolicy | None = None,
    unreadable: str | None = None,
) -> PolicyDescription:
    """One policy's description: from its state, or from the stored row that no longer fits (``unreadable``)."""
    language = locale.replace("_", "-").split("-")[0].lower()
    words = policy.words.get(language) or policy.words[LOCALES[0]]
    updated_at = state.updated_at if state is not None else (stored.updated_at if stored else None)
    updated_by = state.updated_by if state is not None else (stored.updated_by if stored else None)
    return PolicyDescription(
        key=policy.key,
        title=words.title,
        description=words.description,
        consequence=words.consequence,
        targeted=policy.targeted,
        shape=describe_document(
            policy.document, targeted=policy.targeted, locale=language, nothing=words.nothing
        ),
        default=policy.initial.model_dump(mode="json"),
        document=None if state is None else state.document.model_dump(mode="json"),
        version=version_of(updated_at),
        updated_at=updated_at,
        updated_by=updated_by,
        unreadable=unreadable,
    )


def _known(key: str) -> Policy[Any]:
    try:
        return POLICIES[key]
    except KeyError:
        raise UnknownPolicyError() from None


def _state(policy: Policy[Any], stored: StoredPolicy | None) -> PolicyState:
    if stored is None:
        return PolicyState(policy.key, policy.initial)
    try:
        document = policy.document.model_validate(stored.value)
    except ValidationError as exc:
        # Where the kept document is wrong, never what it holds: it names people.
        places = ", ".join(_location(error["loc"]) for error in exc.errors(include_input=False))
        raise PolicyUnreadableError(
            f"The stored '{policy.key}' runtime policy no longer fits its document ({places}); "
            "it is unavailable until an administrator replaces it"
        ) from None
    return PolicyState(policy.key, document, stored.updated_at, stored.updated_by)


def _describe(exc: ValidationError) -> str:
    """Name each invalid field and why. A policy names people, so what was submitted is never
    repeated. A refusal of the document as a whole has no field to name."""
    return "; ".join(
        f"{_location(error['loc'])}: {error['msg']}" if error["loc"] else error["msg"]
        for error in exc.errors(include_input=False, include_url=False)
    )


def _location(loc: tuple[int | str, ...]) -> str:
    return ".".join(str(part) for part in loc)
