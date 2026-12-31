# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""One Application double that keeps the real Application's shape.

A hand-rolled ``AsyncMock()`` root with ``SimpleNamespace`` services accepts any
member and any arguments, so a transport could call a method a service no longer
has, or pass arguments the real one rejects, and its tests still passed. This
double is derived from ``Application`` instead: the root admits only its public
attributes, every service admits only the members of the class its property
returns, and each service method is ``create_autospec`` of the real one. Reading
or setting an unknown member raises ``AttributeError``; a call the real signature
rejects raises ``TypeError``.

Services and their methods are built when a test first reaches them, so a double
costs only what the test touches.

A service property annotated with one of the application's own classes, such as a
cursor codec, is autospecced from that class too, and so is each field of a service that is a
dataclass of services (``Answers``). A property typed as a builtin
or a generic alias (``bool``, ``str``, ``Mapping[...]``) stays a plain MagicMock,
so a test that reads one assigns it a real value.

The double models Application's shape, not its lifecycle: access after
``aclose``, and the branches where ``connections``, ``model_catalogue``, or
``corpus_mutations`` are unavailable, are not simulated.

Configure a service through its autospecced methods (``return_value``,
``side_effect``); assigning a plain mock or a lambda over one drops the signature
check. Pass a service by keyword only when a test needs a real one. A stateful
hand-built fake stays behind the autospec instead, through ``delegate``.
"""

import dataclasses
import inspect
import types
import typing
from collections.abc import Sequence
from types import FunctionType
from typing import Any
from unittest.mock import NonCallableMagicMock, create_autospec

from dlightrag.agent_modules.goals.goal_service import GoalService
from dlightrag.application.access.control import (
    AccessControl,
    access_control_from_settings,
)
from dlightrag.application.agent_accounts import AgentAccounts
from dlightrag.application.answer.service import Answers
from dlightrag.application.application import Application
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.connections.service import Connections
from dlightrag.application.corpus_admin.mutations import CorpusMutationService
from dlightrag.application.corpus_admin.service import CorpusAdmin
from dlightrag.application.health import ApplicationHealth
from dlightrag.application.live_browser.service import LiveBrowserService
from dlightrag.application.memory.service import MemoryService
from dlightrag.application.model_catalogue.service import ModelCatalogueAdmin
from dlightrag.application.model_connections.publication import ModelBindingsAdmin
from dlightrag.application.model_connections.service import ModelConnections
from dlightrag.application.notices.push import PushService
from dlightrag.application.notices.service import Notices
from dlightrag.application.policies.service import (
    RuntimePolicies,
)
from dlightrag.application.privacy import Privacy
from dlightrag.application.provenance import RunAttestationCache
from dlightrag.application.retrieval.service import RetrievalService
from dlightrag.application.runs import RunService
from dlightrag.application.schedules.service import ScheduleService
from dlightrag.application.settings.projections import access_settings
from dlightrag.application.skills import SkillProtection
from dlightrag.application.web_conversations.service import WebConversationService
from dlightrag.engine.agent.skill_protection import ProtectedTextIndex
from tests.support.standing import age_of, utc_now

# Application imports its service types under TYPE_CHECKING only, so its property
# annotations resolve against these names. A new service type fails loudly here.
_ANNOTATED_TYPES: dict[str, Any] = {
    service_type.__name__: service_type
    for service_type in (
        AccessControl,
        AgentAccounts,
        Answers,
        ApplicationHealth,
        Connections,
        CorpusAdmin,
        CorpusMutationService,
        LiveBrowserService,
        MemoryService,
        ModelBindingsAdmin,
        ModelCatalogueAdmin,
        ModelConnections,
        Notices,
        Privacy,
        PushService,
        RetrievalService,
        RunService,
        RuntimePolicies,
        ScheduleService,
        WebConversationService,
        GoalService,
    )
}

_PUBLIC_ATTRIBUTES = sorted(name for name in dir(Application) if not name.startswith("_"))


def _unwrap_service_type(hint: object) -> tuple[type | None, bool]:
    """Return ``(service_class, is_optional)`` for ``T`` or ``T | None``."""
    if isinstance(hint, type):
        return hint, False
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        args = [arg for arg in typing.get_args(hint) if arg is not type(None)]
        if len(args) == 1 and isinstance(args[0], type):
            return args[0], True
    return None, False


def _service_types() -> tuple[dict[str, type], frozenset[str]]:
    """Map each service property of Application to its class, and name optional ``T | None`` ones."""
    services: dict[str, type] = {}
    optional: set[str] = set()
    for name in _PUBLIC_ATTRIBUTES:
        member = inspect.getattr_static(Application, name)
        if isinstance(member, property) and name != "config":
            hint = typing.get_type_hints(member.fget, localns=_ANNOTATED_TYPES)["return"]
            service_type, is_optional = _unwrap_service_type(hint)
            if service_type is None:
                raise TypeError(f"Application.{name} is annotated {hint!r}, not one class")
            services[name] = service_type
            if is_optional:
                optional.add(name)
    return services, frozenset(optional)


_SERVICE_TYPES, _OPTIONAL_SERVICES = _service_types()


def _class_properties(service_type: type) -> dict[str, type]:
    """Map each member of a service that holds another application class to that class.

    A member is a property annotated to return one, or a field of a dataclass (``Answers``) that
    groups several services.
    """
    properties: dict[str, type] = {}
    for name in dir(service_type):
        member = inspect.getattr_static(service_type, name)
        if name.startswith("_") or not isinstance(member, property):
            continue
        hint = typing.get_type_hints(member.fget).get("return")
        if isinstance(hint, type) and hint.__module__ != "builtins":
            properties[name] = hint
    if dataclasses.is_dataclass(service_type):
        for field in dataclasses.fields(service_type):
            if isinstance(field.type, type):
                properties[field.name] = field.type
    return properties


_PROPERTY_CLASSES = {kind: _class_properties(kind) for kind in _SERVICE_TYPES.values()}


def _is_method(owner: type, name: str) -> bool:
    """Whether ``name`` is a method of ``owner`` other than a dunder, which mocks manage."""
    member = inspect.getattr_static(owner, name, None)
    return not name.startswith("__") and isinstance(
        member, FunctionType | staticmethod | classmethod
    )


def _attach_method(parent: NonCallableMagicMock, owner: type, name: str) -> Any:
    """Autospec one method as an ``owner`` instance has it, and attach it to ``parent``.

    Autospeccing a one-method class builds only that method, bound like the real one
    (``self`` dropped), instead of every member of ``owner``.
    """
    holder = type(owner.__name__, (), {name: inspect.getattr_static(owner, name)})
    method = getattr(create_autospec(holder, instance=True, spec_set=True), name)
    parent.attach_mock(method, name)
    return method


class _ServiceDouble(NonCallableMagicMock):
    """A service spec'd on its class whose members are autospecced on first access."""

    def _get_child_mock(self, /, **kwargs: Any) -> Any:
        name = str(kwargs.get("_new_name"))
        if _is_method(self.__class__, name):
            return _attach_method(self, self.__class__, name)
        value_class = _PROPERTY_CLASSES[self.__class__].get(name)
        if value_class is not None:
            value = create_autospec(value_class, instance=True, spec_set=True)
            self.attach_mock(value, name)
            return value
        return super()._get_child_mock(**kwargs)


class _NoCreators:
    """A catalog in which no workspace names a creator."""

    async def workspace_creators(self, workspaces: Sequence[str]) -> dict[str, str]:
        return {}


class _UnprotectedSkills(SkillProtection):
    """The content gate of a deployment whose index holds no protected documents.

    The real object is built from the process's Skill bundle factory, which this double
    does not compose, and an autospecced method would hand a non-string back to every
    reader projection that asks for masked text. An empty index is the one protection
    state whose every answer is known -- the identity -- so a test that does not pass its
    own ``skill_protection`` gets a working gate. A test that needs real masking passes a
    populated ``SkillProtection`` (or a stand-in with the same two members) by keyword.
    """

    def __init__(self) -> None:
        pass

    @property
    def index(self) -> ProtectedTextIndex:
        return ProtectedTextIndex.empty()

    def mask(self, text: str) -> str:
        return text

    async def ensure_index(self) -> ProtectedTextIndex:
        return ProtectedTextIndex.empty()


class _ApplicationDouble(NonCallableMagicMock):
    """Admits Application's public attributes and builds each on first access."""

    @property
    def access_control(self) -> AccessControl:
        """The real policy over this double's config, as the Application composes it.

        Derived on each read, so a test that reconfigures access sees its own policy;
        a test may also assign a policy of its own.
        """
        assigned = self.__dict__.get("_assigned_access_control")
        if assigned is not None:
            return assigned
        return access_control_from_settings(
            access_settings(self.config),
            creators=_NoCreators(),
            standing_age=age_of(),
            clock=utc_now,
        )

    @access_control.setter
    def access_control(self, policy: AccessControl) -> None:
        self.__dict__["_assigned_access_control"] = policy

    def _get_child_mock(self, /, **kwargs: Any) -> Any:
        name = str(kwargs.get("_new_name"))
        if name == "skill_protection":
            return _UnprotectedSkills()
        if name == "attestation_cache":
            return RunAttestationCache()
        if name in _OPTIONAL_SERVICES:
            return None
        if name in _SERVICE_TYPES:
            return _ServiceDouble(spec_set=_SERVICE_TYPES[name], **kwargs)
        if _is_method(Application, name):
            return _attach_method(self, Application, name)
        return super()._get_child_mock(**kwargs)


def application_double(config: DlightragConfig, **services: object) -> Any:
    """Return an Application-shaped double that holds ``config``.

    Each service not passed by keyword is built on first access, spec'd on its
    class, and each of its methods is ``create_autospec`` of the real one on first
    access: async methods are AsyncMocks and sync methods MagicMocks, both bound to
    the real signatures. ``astart`` and ``aclose`` are autospecced the same way.
    """
    unknown = sorted(services.keys() - _SERVICE_TYPES.keys())
    if unknown:
        raise TypeError(f"Application has no service named {', '.join(unknown)}")
    double = _ApplicationDouble(spec_set=_PUBLIC_ATTRIBUTES, name="application")
    double.config = config
    for name, service in services.items():
        setattr(double, name, service)
    return double


def delegate(service: Any, behaviour: object, *methods: str, **renamed: str) -> None:
    """Answer each named autospecced method of ``service`` with ``behaviour``'s method.

    The call still meets the real signature first, so a hand-built fake keeps its
    state and behaviour without accepting calls the real service would refuse. A
    name the real service lacks raises ``AttributeError``. A property, or an async
    fake for a sync method, raises ``TypeError``: neither would ever answer a call.

    ``method="name"`` answers ``method`` with the behaviour's ``name`` instead, for a behaviour
    that plays several services and so cannot give each method its own name.
    """
    service_type = service.__class__
    for name, behaves_as in (*((name, name) for name in methods), *renamed.items()):
        member = inspect.getattr_static(service_type, name)
        if isinstance(member, property):
            raise TypeError(f"{service_type.__name__}.{name} is a property; assign it a value")
        answer = getattr(behaviour, behaves_as)
        if inspect.iscoroutinefunction(answer) and not inspect.iscoroutinefunction(member):
            raise TypeError(
                f"{service_type.__name__}.{name} is sync; nothing would await an async fake"
            )
        getattr(service, name).side_effect = answer


def require_every_parameter(service: Any, behaviour: object, *methods: str) -> None:
    """Refuse a fake that has no place for a keyword-only parameter the real method takes.

    ``delegate`` meets each call with the real signature first, so a fake may take less than the
    real method when its tests never pass the rest. A fake behind a real transport takes everything
    the transport passes, and one that does not fails each request it serves with a ``TypeError``
    the browser can only show as an answer that never arrives; this names the parameter instead.
    Keyword-only parameters are where a service grows, and the ones a fake must match by name.
    """
    service_type = service.__class__
    for name in methods:
        real = inspect.signature(inspect.getattr_static(service_type, name)).parameters
        fake = inspect.signature(getattr(behaviour, name)).parameters
        if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in fake.values()):
            continue
        dropped = [
            parameter.name
            for parameter in real.values()
            if parameter.kind is inspect.Parameter.KEYWORD_ONLY and parameter.name not in fake
        ]
        if dropped:
            raise TypeError(
                f"{type(behaviour).__name__}.{name} does not take {', '.join(dropped)}, "
                f"which {service_type.__name__}.{name} does"
            )
