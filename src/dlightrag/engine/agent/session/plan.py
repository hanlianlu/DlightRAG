# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The canonical immutable execution contract accepted for one Agent run."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from types import MappingProxyType
from typing import Any

from dlightrag.engine.agent.session.effects import ReplayPolicy, canonical_json
from dlightrag.engine.agent.tools.contracts import RepeatGuard, ToolDeclaration
from dlightrag.engine.ai.tokens import declaration_tokens

AGENT_RUN_PLAN_SCHEMA_VERSION = 4


@dataclass(frozen=True, slots=True)
class AgentToolPlan:
    """One pinned provider definition and execution/replay contract."""

    definition_json: str
    replay_policy: ReplayPolicy
    contract_version: int
    input_schema_digest: str
    read_only: bool
    compactable: bool = True
    repeat_guard: RepeatGuard = "failed_until_mutation"
    _definition_cache: dict[str, Any] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _name_cache: str = field(default="", init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        definition = self._definition_cache
        if definition is None:
            parsed = json.loads(self.definition_json)
            if not isinstance(parsed, dict):
                raise ValueError("Agent Tool Plan definition is not an object")
            definition = parsed
            object.__setattr__(self, "_definition_cache", definition)
        name = definition.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Agent Tool Plan requires a named definition")
        object.__setattr__(self, "_name_cache", name)
        if self.replay_policy not in {"replayable", "never"}:
            raise ValueError("Agent Tool Plan replay policy must be replayable or never")
        if self.repeat_guard not in {"failed_until_mutation", "until_mutation", "window"}:
            raise ValueError("Agent Tool Plan repeat_guard is invalid")
        if self.contract_version < 1:
            raise ValueError("Agent Tool Plan contract version must be positive")
        if len(self.input_schema_digest) != 64:
            raise ValueError("Agent Tool Plan schema digest must be SHA-256")

    @classmethod
    def _from_definition(
        cls,
        *,
        definition: dict[str, Any],
        replay_policy: ReplayPolicy,
        contract_version: int,
        input_schema_digest: str,
        read_only: bool,
        compactable: bool,
        repeat_guard: RepeatGuard,
    ) -> AgentToolPlan:
        instance = object.__new__(cls)
        object.__setattr__(instance, "definition_json", canonical_json(definition))
        object.__setattr__(instance, "replay_policy", replay_policy)
        object.__setattr__(instance, "contract_version", contract_version)
        object.__setattr__(instance, "input_schema_digest", input_schema_digest)
        object.__setattr__(instance, "read_only", read_only)
        object.__setattr__(instance, "compactable", compactable)
        object.__setattr__(instance, "repeat_guard", repeat_guard)
        object.__setattr__(instance, "_definition_cache", definition)
        object.__setattr__(instance, "_name_cache", "")
        instance.__post_init__()
        return instance

    @classmethod
    def from_tool(cls, tool: ToolDeclaration) -> AgentToolPlan:
        return cls._from_definition(
            definition=asdict(tool.definition),
            replay_policy=tool.replay_policy,
            contract_version=tool.contract_version,
            input_schema_digest=tool.input_schema_digest,
            read_only=tool.read_only,
            compactable=tool.compactable,
            repeat_guard=tool.repeat_guard,
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> AgentToolPlan:
        definition = payload.get("definition")
        if not isinstance(definition, Mapping):
            raise ValueError("Agent Tool Plan definition must be an object")
        raw_guard = payload.get("repeat_guard", "failed_until_mutation")
        return cls._from_definition(
            definition=dict(definition),
            replay_policy=payload["replay_policy"],
            contract_version=int(payload["contract_version"]),
            input_schema_digest=str(payload["input_schema_digest"]),
            read_only=bool(payload.get("read_only", False)),
            compactable=bool(payload.get("compactable", True)),
            repeat_guard=raw_guard,  # type: ignore[arg-type]
        )

    @property
    def definition(self) -> dict[str, Any]:
        cached = self._definition_cache
        if cached is None:
            parsed = json.loads(self.definition_json)
            if not isinstance(parsed, dict):
                raise ValueError("Agent Tool Plan definition is not an object")
            cached = parsed
            object.__setattr__(self, "_definition_cache", cached)
        return dict(cached)

    @property
    def name(self) -> str:
        return self._name_cache

    def canonical_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "definition": self.definition,
            "replay_policy": self.replay_policy,
            "contract_version": self.contract_version,
            "input_schema_digest": self.input_schema_digest,
            "read_only": self.read_only,
            "compactable": self.compactable,
        }
        if self.repeat_guard != "failed_until_mutation":
            payload["repeat_guard"] = self.repeat_guard
        return payload


@dataclass(frozen=True, slots=True)
class AgentRunPlan:
    """One versioned Plan serialized identically at acceptance and execution."""

    model_role: str
    context_policy_revision: str
    tools: tuple[AgentToolPlan, ...]
    model_identity_json: str = "{}"
    model_profile_json: str = "{}"
    prompt_revision: str = "answer-prompts-v1"
    provider_attempt_limit: int = 2
    compaction_attempt_limit: int = 3
    max_pending_steers: int = 16
    max_pending_follow_ups: int = 16
    host_contract_version: int = 1
    schema_version: int = AGENT_RUN_PLAN_SCHEMA_VERSION
    _model_identity_cache: dict[str, Any] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _model_profile_cache: dict[str, Any] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _canonical_json_cache: str | None = field(default=None, init=False, repr=False, compare=False)
    _digest_cache: str | None = field(default=None, init=False, repr=False, compare=False)
    _tools_by_name_cache: Mapping[str, AgentToolPlan] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _read_only_tools_cache: frozenset[str] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _repeat_guards_cache: Mapping[str, RepeatGuard] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _protected_tools_cache: frozenset[str] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not self.model_role.strip():
            raise ValueError("Agent Run Plan model role cannot be empty")
        if not self.context_policy_revision.strip():
            raise ValueError("Agent Run Plan context policy revision cannot be empty")
        if self.schema_version != AGENT_RUN_PLAN_SCHEMA_VERSION:
            raise ValueError("Agent Run Plan schema version is not current")
        if not self.prompt_revision:
            raise ValueError("Agent Run Plan prompt revision cannot be empty")
        if (
            self.provider_attempt_limit < 1
            or self.compaction_attempt_limit < 1
            or self.max_pending_steers < 1
            or self.max_pending_follow_ups < 1
            or self.host_contract_version < 1
        ):
            raise ValueError("Agent Run Plan bounded policies must be positive")
        if self._model_identity_cache is None:
            parsed_identity = json.loads(self.model_identity_json)
            if not isinstance(parsed_identity, dict):
                raise ValueError("Agent Run Plan model identity must be an object")
            object.__setattr__(self, "_model_identity_cache", parsed_identity)
        if self._model_profile_cache is None:
            parsed_profile = json.loads(self.model_profile_json)
            if not isinstance(parsed_profile, dict):
                raise ValueError("Agent Run Plan model profile must be an object")
            object.__setattr__(self, "_model_profile_cache", parsed_profile)
        names = [tool.name for tool in self.tools]
        if len(names) != len(set(names)):
            raise ValueError("Agent Run Plan tool names must be unique")

    @classmethod
    def _from_dicts(
        cls,
        *,
        model_role: str,
        context_policy_revision: str,
        tools: tuple[AgentToolPlan, ...],
        model_identity: dict[str, Any],
        model_profile: dict[str, Any],
        prompt_revision: str = "answer-prompts-v1",
        provider_attempt_limit: int = 2,
        compaction_attempt_limit: int = 3,
        max_pending_steers: int = 16,
        max_pending_follow_ups: int = 16,
        host_contract_version: int = 1,
        schema_version: int = AGENT_RUN_PLAN_SCHEMA_VERSION,
    ) -> AgentRunPlan:
        instance = object.__new__(cls)
        object.__setattr__(instance, "model_role", model_role)
        object.__setattr__(instance, "context_policy_revision", context_policy_revision)
        object.__setattr__(instance, "tools", tools)
        object.__setattr__(instance, "model_identity_json", canonical_json(model_identity))
        object.__setattr__(instance, "model_profile_json", canonical_json(model_profile))
        object.__setattr__(instance, "prompt_revision", prompt_revision)
        object.__setattr__(instance, "provider_attempt_limit", provider_attempt_limit)
        object.__setattr__(instance, "compaction_attempt_limit", compaction_attempt_limit)
        object.__setattr__(instance, "max_pending_steers", max_pending_steers)
        object.__setattr__(instance, "max_pending_follow_ups", max_pending_follow_ups)
        object.__setattr__(instance, "host_contract_version", host_contract_version)
        object.__setattr__(instance, "schema_version", schema_version)
        object.__setattr__(instance, "_model_identity_cache", model_identity)
        object.__setattr__(instance, "_model_profile_cache", model_profile)
        object.__setattr__(instance, "_canonical_json_cache", None)
        object.__setattr__(instance, "_digest_cache", None)
        object.__setattr__(instance, "_tools_by_name_cache", None)
        object.__setattr__(instance, "_read_only_tools_cache", None)
        object.__setattr__(instance, "_repeat_guards_cache", None)
        object.__setattr__(instance, "_protected_tools_cache", None)
        instance.__post_init__()
        return instance

    @classmethod
    def from_tools(
        cls,
        tools: Sequence[ToolDeclaration],
        *,
        model_role: str,
        context_policy_revision: str,
        model_identity: Mapping[str, Any] | None = None,
        model_profile: Mapping[str, Any] | None = None,
        prompt_revision: str = "answer-prompts-v1",
        provider_attempt_limit: int = 2,
    ) -> AgentRunPlan:
        return cls._from_dicts(
            model_role=model_role,
            context_policy_revision=context_policy_revision,
            tools=tuple(
                AgentToolPlan.from_tool(tool) for tool in sorted(tools, key=lambda item: item.name)
            ),
            model_identity=dict(model_identity or {}),
            model_profile=dict(model_profile or {}),
            prompt_revision=prompt_revision,
            provider_attempt_limit=provider_attempt_limit,
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> AgentRunPlan:
        raw_tools = payload.get("tools")
        if not isinstance(raw_tools, list | tuple):
            raise ValueError("Agent Run Plan tools must be an array")
        if any(not isinstance(tool, Mapping) for tool in raw_tools):
            raise ValueError("Agent Run Plan tool entries must be objects")
        return cls._from_dicts(
            model_role=str(payload["model_role"]),
            context_policy_revision=str(payload["context_policy_revision"]),
            tools=tuple(AgentToolPlan.from_payload(tool) for tool in raw_tools),  # type: ignore[arg-type]
            model_identity=dict(payload.get("model_identity") or {}),
            model_profile=dict(payload.get("model_profile") or {}),
            prompt_revision=str(payload["prompt_revision"]),
            provider_attempt_limit=int(payload["provider_attempt_limit"]),
            compaction_attempt_limit=int(payload["compaction_attempt_limit"]),
            max_pending_steers=int(payload["max_pending_steers"]),
            max_pending_follow_ups=int(payload["max_pending_follow_ups"]),
            host_contract_version=int(payload["host_contract_version"]),
            schema_version=int(payload["schema_version"]),
        )

    def canonical_payload(self) -> dict[str, Any]:
        identity = (
            dict(self._model_identity_cache)
            if self._model_identity_cache is not None
            else json.loads(self.model_identity_json)
        )
        profile = (
            dict(self._model_profile_cache)
            if self._model_profile_cache is not None
            else json.loads(self.model_profile_json)
        )
        return {
            "schema_version": self.schema_version,
            "model_role": self.model_role,
            "context_policy_revision": self.context_policy_revision,
            "model_identity": identity,
            "model_profile": profile,
            "prompt_revision": self.prompt_revision,
            "provider_attempt_limit": self.provider_attempt_limit,
            "compaction_attempt_limit": self.compaction_attempt_limit,
            "max_pending_steers": self.max_pending_steers,
            "max_pending_follow_ups": self.max_pending_follow_ups,
            "host_contract_version": self.host_contract_version,
            "tools": [tool.canonical_payload() for tool in self.tools],
        }

    def canonical_json(self) -> str:
        cached = self._canonical_json_cache
        if cached is None:
            cached = canonical_json(self.canonical_payload())
            object.__setattr__(self, "_canonical_json_cache", cached)
        return cached

    @property
    def digest(self) -> str:
        cached = self._digest_cache
        if cached is None:
            cached = sha256(self.canonical_json().encode("utf-8")).hexdigest()
            object.__setattr__(self, "_digest_cache", cached)
        return cached

    @property
    def tools_by_name(self) -> Mapping[str, AgentToolPlan]:
        cached = self._tools_by_name_cache
        if cached is None:
            cached = MappingProxyType({tool.name: tool for tool in self.tools})
            object.__setattr__(self, "_tools_by_name_cache", cached)
        return cached

    @property
    def read_only_tools(self) -> frozenset[str]:
        cached = self._read_only_tools_cache
        if cached is None:
            cached = frozenset(tool.name for tool in self.tools if tool.read_only)
            object.__setattr__(self, "_read_only_tools_cache", cached)
        return cached

    @property
    def repeat_guards(self) -> Mapping[str, RepeatGuard]:
        cached = self._repeat_guards_cache
        if cached is None:
            guards: dict[str, RepeatGuard] = {tool.name: tool.repeat_guard for tool in self.tools}
            cached = MappingProxyType(guards)
            object.__setattr__(self, "_repeat_guards_cache", cached)
        return cached

    @property
    def compact_protected_tools(self) -> frozenset[str]:
        cached = self._protected_tools_cache
        if cached is None:
            cached = frozenset(tool.name for tool in self.tools if not tool.compactable)
            object.__setattr__(self, "_protected_tools_cache", cached)
        return cached

    @property
    def tool_schema_tokens(self) -> int:
        return declaration_tokens(tool.definition for tool in self.tools)


__all__ = [
    "AGENT_RUN_PLAN_SCHEMA_VERSION",
    "AgentRunPlan",
    "AgentToolPlan",
]
