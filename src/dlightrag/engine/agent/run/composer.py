# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Compose a Run's tools and system sections from the Modules it holds (ADR 0001 §4)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from dlightrag.engine.agent.run.bindings import (
    ConnectionSurface,
    RunConnectionBinding,
    RunToolClaim,
)
from dlightrag.engine.agent.run.contract import (
    EVERY_REQUEST,
    Accepted,
    Admission,
    ChildExclusion,
    ClosingModule,
    DeclaredTool,
    Door,
    Module,
    PromptSection,
    ReferenceSection,
    RereadingModule,
    ResolvingModule,
    RunEnd,
    RunServices,
    Shape,
)
from dlightrag.engine.agent.run.errors import InvalidToolConfigurationError
from dlightrag.engine.agent.run.source_access import recording_source_access
from dlightrag.engine.agent.run.tool_loading import (
    OnDemandTools,
    load_tools_declaration,
    load_tools_tool,
    tool_list,
)
from dlightrag.engine.agent.run.wrappers import apply_traits
from dlightrag.engine.agent.tools.contracts import AgentTool, ToolDeclaration
from dlightrag.engine.agent.tools.registry import DuplicateToolError, ToolRegistry
from dlightrag.engine.ai.messages import LOAD_TOOLS

logger = logging.getLogger(__name__)

#: A caller's tool list asking for ``read`` keeps what ``read`` did before ADR 0016 split
#: ``read_resource`` from it, and a Child can always ask its parent.
_READ = "read"
_READ_RESOURCE = "read_resource"
_ASK_PARENT = "ask_parent"

type Registry = Sequence[Module[Any]]
#: A Module is held when its key is a key here; the value is its pin.
type Pins = Mapping[str, object]


@dataclass(frozen=True, slots=True)
class Composition:
    """The tools one Session holds, in order, and the sections its Modules offer."""

    tools: tuple[DeclaredTool, ...]
    sections: tuple[PromptSection, ...]
    #: What the Modules read of the Session's shape, and bind with.
    shape: Shape
    references: tuple[ReferenceSection, ...] = ()
    #: The part of ``tools`` the Session holds and does not declare; it lists them and loads them.
    on_demand: tuple[DeclaredTool, ...] = ()

    @property
    def declarations(self) -> tuple[ToolDeclaration, ...]:
        return tuple(tool.declaration for tool in self.tools)

    def system_sections(self, *, child: bool = False) -> tuple[str, ...]:
        """The text of every section the Session's final tool set switches on, in order.

        A Child that narrowed a tool away is not told what the tool was for.
        """
        held = {tool.declaration.name for tool in self.tools}
        shown = [
            section
            for section in self.sections
            if section.when_held & held and not (child and section.parent_only)
        ]
        return tuple(section.text for section in sorted(shown, key=lambda found: found.order))

    def reference_texts(self) -> tuple[str, ...]:
        """The text of every reference the Session's final tool set switches on, in order, and then
        the list of the tools it loads when wanted."""
        held = {tool.declaration.name for tool in self.tools}
        shown = [reference for reference in self.references if reference.when_held & held]
        texts = tuple(reference.text for reference in sorted(shown, key=lambda found: found.order))
        return (*texts, tool_list(self.on_demand)) if self.on_demand else texts


def compose(
    modules: Registry,
    pins: Pins,
    *,
    child: bool = False,
    tool_names: tuple[str, ...] | None = None,
    loading: bool = False,
) -> Composition:
    """Concatenate the held Modules' declarations in registry order, then narrow them.

    Membership and narrowing are decided here once: a caller's list narrows what the Run
    composed and never fails the spawn, so a name this Run does not offer is not there to keep,
    and one a Child may never hold is dropped whatever it asked for (ADR 0019).

    A Session that is ``loading`` declares no tool that has a group, unless its caller named it, and
    holds the loader for them as its last tool (ADR 0137). A caller that names the loader also gets
    the other tools that have a group.
    """
    shape = Shape(
        held=frozenset(pins), child=child, child_sentence=child_guidance_sentence(modules)
    )
    declared, sections, references = _declare(modules, pins, shape)
    try:
        registry = ToolRegistry(tool.declaration for tool in declared)
    except DuplicateToolError as exc:
        raise InvalidToolConfigurationError(exc.names) from exc
    names = tool_names
    if names is not None:
        if _READ in names:
            names = tuple(dict.fromkeys((*names, _READ_RESOURCE)))
        if loading and LOAD_TOOLS in names:
            grouped = (tool.declaration.name for tool in declared if tool.group is not None)
            names = tuple(dict.fromkeys((*names, *grouped)))
        names = tuple(name for name in names if name in registry)
        if child and _ASK_PARENT in registry:
            names = tuple(dict.fromkeys((*names, _ASK_PARENT)))
    by_name = {tool.declaration.name: tool for tool in declared}
    chosen = registry.resolve(names, exclude=child_forbidden_tools(modules) if child else ())
    if len(chosen) != len(declared):
        # The tools a Session holds describe each other as it holds them, so once a caller or the
        # Child rules narrowed them they are declared again; the names chosen above are the same.
        shape = replace(shape, tools=frozenset(tool.name for tool in chosen))
        declared, sections, references = _declare(modules, pins, shape)
        by_name = {tool.declaration.name: tool for tool in declared}
    tools = tuple(by_name[tool.name] for tool in chosen)
    named = frozenset(tool_names or ())
    on_demand = tuple(
        tool
        for tool in tools
        if loading and tool.group is not None and tool.declaration.name not in named
    )
    if on_demand:
        tools = (*tools, DeclaredTool(load_tools_declaration(), EVERY_REQUEST))
        shape = replace(shape, on_demand=frozenset(tool.declaration.name for tool in on_demand))
    return Composition(
        tools=tools,
        sections=tuple(sections),
        shape=shape,
        references=tuple(references),
        on_demand=on_demand,
    )


def _declare(
    modules: Registry, pins: Pins, shape: Shape
) -> tuple[list[DeclaredTool], list[PromptSection], list[ReferenceSection]]:
    declared: list[DeclaredTool] = []
    sections: list[PromptSection] = []
    references: list[ReferenceSection] = []
    for module in modules:
        if module.key not in pins:
            continue
        part = module.declare(pins[module.key], shape)
        declared.extend(part.tools)
        sections.extend(part.sections)
        references.extend(part.references)
    return declared, sections, references


@dataclass(frozen=True, slots=True)
class Admitted:
    """What the registry's Modules said at the door, each under its key."""

    admissions: Mapping[str, Admission[Any]]

    @property
    def pins(self) -> dict[str, object]:
        """The Modules the Run holds, each with its pin."""
        return {
            key: admission.pin
            for key, admission in self.admissions.items()
            if admission.pin is not None
        }

    @property
    def stored(self) -> dict[str, Any]:
        """Everything to write into the Run's prepared input."""
        return {
            name: value
            for admission in self.admissions.values()
            for name, value in admission.stored.items()
        }

    @property
    def connection_bindings(self) -> tuple[RunConnectionBinding, ...]:
        return tuple(
            binding
            for admission in self.admissions.values()
            for binding in admission.connection_bindings
        )

    @property
    def connection_surface(self) -> tuple[ConnectionSurface, ...]:
        return tuple(
            entry
            for admission in self.admissions.values()
            for entry in admission.connection_surface
        )


async def admit(modules: Registry, door: Door) -> Admitted:
    """Ask each Module, in registry order, whether the Run holds it."""
    return Admitted({module.key: await module.admit(door) for module in modules})


async def readmit(modules: Registry, door: Door, admitted: Admitted) -> Admitted:
    """Ask again only the Modules whose answer can have gone stale; the rest keep theirs."""
    return Admitted(
        {
            module.key: (
                await module.admit(door)
                if isinstance(module, RereadingModule) and module.rereads_when_stale
                else admitted.admissions[module.key]
            )
            for module in modules
        }
    )


async def resolve_all(
    modules: Registry, accepted: Accepted, claim: RunToolClaim
) -> dict[str, object]:
    """What the Modules that read the world before a Run composes made of it, each under its key.

    Asked once per attempt, in registry order, before the Run's first Session composes: a Module
    that cannot hold the Run says so here, ahead of any model call.
    """
    resolved: dict[str, object] = {}
    for module in modules:
        if isinstance(module, ResolvingModule):
            value = await module.resolve(accepted, claim)
            if value is not None:
                resolved[module.key] = value
    return resolved


def restore_pins(modules: Registry, accepted: Accepted, run: RunServices) -> dict[str, object]:
    """The Modules this process holds the Run with, each with the pin it executes with."""
    pins: dict[str, object] = {}
    for module in modules:
        pin = module.restore(accepted, run)
        if pin is not None:
            pins[module.key] = pin
    return pins


def bind(
    modules: Registry, pins: Pins, composition: Composition, run: RunServices
) -> list[AgentTool]:
    """Build the tools a composition names, in its order, each with what its traits ask.

    Modules bind in registry order, so what an earlier one gives a later one (the preparations a
    Skill's subject names) is there when it binds. Binding acquires nothing, so a bind that
    raises leaves nothing behind. Every tool is then noted for what it did to a source, which is
    the substrate's and not a Module's: it is what keeps a Skill's record of the Session's reading
    current (ADR 0090).
    """
    shape = composition.shape
    wanted = {tool.declaration.name for tool in composition.tools}
    built: dict[str, AgentTool] = {}
    # The loader is the harness's own, as no Module's: it looks names up in this composition.
    if composition.on_demand:
        definitions = (tool.declaration.definition for tool in composition.tools)
        built[LOAD_TOOLS] = load_tools_tool(OnDemandTools.among(definitions, shape.on_demand))
    preparers = dict(run.subject_preparers)
    for module in modules:
        if module.key not in pins:
            continue
        # Each Module is given its own mapping of what the ones before it gave: it cannot add to
        # what the next one reads except through what it returns.
        bound = module.bind(
            pins[module.key], shape, replace(run, subject_preparers=dict(preparers))
        )
        preparers.update(bound.subject_preparers)
        for name, build in bound.tools.items():
            if name in wanted:
                built[name] = build()
    if missing := wanted - built.keys():
        raise ValueError(f"declared and not bound: {', '.join(sorted(missing))}")
    return [
        recording_source_access(
            apply_traits(built[tool.declaration.name], tool.traits, run),
            evidence=run.evidence,
            ledger=run.delivery_ledger,
            environment=run.environment,
            scheduler=run.access,
            # The Run's own Session keeps the file; a Child's reading reaches it through its outcome.
            keeps_file=not run.child_session_id,
        )
        for tool in composition.tools
    ]


async def close_session(modules: Registry, pins: Pins, run: RunServices, end: RunEnd) -> None:
    """Close what a Run's Modules did, in the reverse of registry order.

    One that fails is logged and the rest are closed; a cancellation is held until the last.
    """
    cancellation: asyncio.CancelledError | None = None
    for module in reversed(modules):
        if module.key not in pins or not isinstance(module, ClosingModule):
            continue
        try:
            await module.close(pins[module.key], run, end)
        except asyncio.CancelledError as exc:
            cancellation = cancellation or exc
        except Exception:
            logger.warning("Failed to close a Module of the Run", exc_info=True)
    if cancellation is not None:
        raise cancellation


def child_forbidden_tools(modules: Registry) -> frozenset[str]:
    """The tools no Child holds: what the registry's Modules keep from it."""
    return frozenset(name for module in modules for name in _names(module.child_exclusions))


def _names(exclusions: Sequence[ChildExclusion]) -> tuple[str, ...]:
    return tuple(name for exclusion in exclusions for name in exclusion.tools)


def child_guidance_sentence(modules: Registry) -> str:
    """The Child guidance's sentence about what a Child may not hold, as the registry states it.

    It is the same for every Run of the process, whatever the Run holds. A group stands where
    the Module that words it stands, and says its text once over the tools every Module put in it.
    """
    texts: dict[str, str] = {}
    closing: list[str] = []
    tools: dict[str, list[str]] = {}
    for module in modules:
        for exclusion in module.child_exclusions:
            tools.setdefault(exclusion.group, []).extend(exclusion.tools)
            if exclusion.text:
                if exclusion.group in texts:
                    raise ValueError(f"Child exclusion group {exclusion.group!r} has two texts")
                texts[exclusion.group] = exclusion.text
            if exclusion.closes:
                closing.append(exclusion.group)
    if unworded := tools.keys() - texts.keys():
        raise ValueError(f"Child exclusion group {sorted(unworded)[0]!r} has no text")
    if closing and closing != list(texts)[-1:]:
        # The list's last item carries its "and": the group that closes it stands last, or the
        # sentence every Child's provider request carries would not parse.
        raise ValueError(
            "the Child exclusion group that closes the sentence must be the last of the registry's"
        )
    return "".join(
        text.replace("{tools}", ", ".join(tools[group])) for group, text in texts.items()
    )


def check_child_sentence(modules: Registry) -> str:
    """The Child sentence of a process's whole registry, which must name the group that ends it.

    A process checks this once, when it composes its registry, so a Module placed where the
    sentence cannot parse stops the process there and not at the first Run that spawns a Child.
    """
    sentence = child_guidance_sentence(modules)
    if sentence and not any(
        exclusion.closes for module in modules for exclusion in module.child_exclusions
    ):
        raise ValueError("no Child exclusion group closes the sentence")
    return sentence


__all__ = [
    "Admitted",
    "Composition",
    "Pins",
    "Registry",
    "admit",
    "bind",
    "check_child_sentence",
    "child_forbidden_tools",
    "child_guidance_sentence",
    "close_session",
    "compose",
    "readmit",
    "resolve_all",
    "restore_pins",
]
