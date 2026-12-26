# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Accepting an Answer Run, continuing it, and following it to its result."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import aclosing, asynccontextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from functools import partial
from typing import Any, cast

from dlightrag.agent_modules.profile_memory.memory import memory_enabled
from dlightrag.agent_modules.schedules.tools import schedule_tools_offered
from dlightrag.application.answer.accepted_policies import POLICIES_KEY, AcceptedPolicies
from dlightrag.application.answer.capabilities import AnswerCapabilities
from dlightrag.application.answer.client_contracts import (
    ANSWER_EFFORT_LEVELS,
    AnswerEffort,
    offered_answer_efforts,
)
from dlightrag.application.answer.errors import UnsupportedResourceCapabilityError
from dlightrag.application.answer.execution.acceptance import (
    AgentSeed,
    AnswerHistoryBudget,
    accept_history,
    reserved_memory_text,
)
from dlightrag.application.answer.execution.input import (
    AnswerRunInput,
    AnswerRunRequest,
    AttachmentReference,
    LinkReference,
    PinnedModelProfile,
    build_current_answer_resources,
    child_model_guidance,
    in_memory_attachment_loader,
    model_reasoning_settings,
    new_resource_identity,
)
from dlightrag.application.answer.records.envelope import accepted_input_envelope
from dlightrag.application.answer.records.routing import RoutingAcceptance
from dlightrag.application.answer.resources.admission import (
    is_image_resource,
    require_readable_attachment,
)
from dlightrag.application.answer.resources.images import prepare_query_images
from dlightrag.application.answer.results import AnswerResult, restore_answer_result
from dlightrag.application.answer.service.contracts import (
    AGENT_CONTROL_CONTENT_LIMIT,
    INPUT_REFERENCE_KINDS,
    ActiveRunLimitError,
    AgentEffortOffer,
    AnswerCapabilityPlanner,
    AnswerCapabilityReader,
    AnswerConnectionsChangedError,
    AnswerHistoryResource,
    AnswerInputArtifact,
    AnswerRequest,
    AnswerRequestError,
    AnswerResourcePreparer,
    AnswerRunAcceptor,
    AnswerRunRepository,
    Caller,
    DailyTokenLimitError,
    QueryImageRuntime,
    RetrievalPlanning,
    RunAccess,
    RunPolicies,
    RunScheduler,
)
from dlightrag.application.answer.service.lookup import get_answer_run, list_answer_artifacts
from dlightrag.application.errors import WorkspaceAccessRevokedError, require_head
from dlightrag.application.runs import (
    RunAdmission,
    RunCancelledError,
    RunCreation,
    RunEvent,
    RunFailedError,
    RunRuntimeUnavailableError,
)
from dlightrag.engine.agent.environment.sandbox import EgressProfile
from dlightrag.engine.agent.run.bindings import (
    ConnectionSurface,
    StaleConnectionBindingError,
    decode_connection_surface,
)
from dlightrag.engine.agent.run.composer import Admitted, Registry, admit, compose, readmit
from dlightrag.engine.agent.run.contract import Door
from dlightrag.engine.agent.run.execution.lineage import RunBlobReader
from dlightrag.engine.agent.run.resources.models import ResourceInput
from dlightrag.engine.agent.session.ids import LaneId, SessionId
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.ai.bindings import Bindings, BindingsSource
from dlightrag.engine.ai.capacity import CONTEXT_POLICY_REVISION, ModelProfile
from dlightrag.engine.ai.fingerprints import model_invocation_fingerprint
from dlightrag.engine.ai.reasoning import request_under_ceiling
from dlightrag.engine.ai.settings import CHAT_MODEL_SELECTORS, ChatModelSelector
from dlightrag.engine.evidence.model import EVIDENCE_SCHEMA_REVISION
from dlightrag.engine.rag.retrieval.models import MetadataFilter, RetrievalOptions
from dlightrag.engine.rag.workspace.workspaces import require_canonical_workspace_id
from dlightrag.engine.runtime.records import (
    ActiveRunLimitExceededError,
    ArtifactReferenceKind,
    OwnerDailyTokenLimitExceededError,
    PendingArtifact,
    PendingArtifactReference,
    RunAccessScope,
    artifact_digest,
    run_request_fingerprint,
)
from dlightrag.engine.sources import safe_source_filename


@dataclass(frozen=True, slots=True)
class _AcceptanceProjection:
    history: tuple[Mapping[str, Any], ...]
    episodic_summary: str
    image_descriptions: tuple[str, ...]
    pinned_models: tuple[PinnedModelProfile, ...]
    agent_run_plan: AgentRunPlan
    connection_surface: tuple[ConnectionSurface, ...]
    admitted: Admitted


def _attachment_bytes(resources: Sequence[ResourceInput]) -> list[bytes]:
    """Return the inline bytes an accepted run must persist with its input."""
    return [resource.content for resource in resources if resource.content is not None]


def _require_readable_uploads(uploads: Sequence[tuple[str | None, str | None, bytes]]) -> None:
    """One admission rule for every transport: the Engine decides what a Run reads."""
    for filename, declared_mime, content in uploads:
        require_readable_attachment(filename, declared_mime, content)


def _normalized_request(request: AnswerRequest) -> AnswerRunRequest:
    """Project one public request into durable acceptance input, without I/O."""
    if not request.workspaces:
        raise AnswerRequestError("at least one canonical workspace is required")
    try:
        workspaces = tuple(
            require_canonical_workspace_id(workspace) for workspace in request.workspaces
        )
    except ValueError:
        raise AnswerRequestError("workspaces must be canonical workspace ids") from None
    links: list[LinkReference] = []
    attachments: list[AttachmentReference] = []
    for resource in request.resources:
        if resource.url is not None:
            links.append(
                LinkReference(
                    url=resource.url,
                    filename=resource.filename,
                    ordinal=len(links),
                    mime_type=resource.declared_mime,
                )
            )
            continue
        if resource.content is None:
            raise ValueError("durable answer resources need inline bytes or an HTTPS link")
        attachments.append(
            AttachmentReference(
                digest=artifact_digest(resource.content),
                filename=safe_source_filename(resource.filename),
                mime_type=resource.declared_mime or "application/octet-stream",
                ordinal=len(attachments),
                byte_size=len(resource.content),
            )
        )
    return AnswerRunRequest(
        query=request.query,
        workspaces=workspaces,
        history=tuple(dict(message) for message in request.history),
        episodic_summary=request.episodic_summary,
        retrieval=request.retrieval,
        filters=(
            request.filters.model_dump(exclude_none=True, mode="json") if request.filters else None
        ),
        semantic_highlights=request.semantic_highlights,
        links=tuple(links),
        attachments=tuple(attachments),
        parent_run_id=request.parent_run_id,
        continuation_kind=request.continuation_kind,
        goal_id=request.goal_id,
        goal_revision=request.goal_revision,
        goal_round=request.goal_round,
        agent_session_id=request.agent_session_id,
        agent_lane_id=request.agent_lane_id,
        source_lane_id=request.source_lane_id,
        requested_skill=request.requested_skill,
        effort=request.effort,
        timezone=request.timezone,
        independent=request.independent,
        history_attachments=tuple(
            AttachmentReference(
                digest=resource.digest,
                filename=safe_source_filename(resource.filename),
                mime_type=resource.mime_type,
                ordinal=ordinal,
                byte_size=resource.byte_size,
            )
            for ordinal, resource in enumerate(request.history_resources)
        ),
    )


def _artifact_references(request: AnswerRunInput) -> list[PendingArtifactReference]:
    """Describe every accepted input upload's durable replay slot."""
    references = [
        PendingArtifactReference(
            resource_id=attachment.resource_id,
            reference_kind="current_attachment",
            ordinal=attachment.ordinal,
            digest=attachment.digest,
            filename=attachment.filename,
            mime_type=attachment.mime_type,
        )
        for attachment in request.attachments
    ]
    references.extend(
        PendingArtifactReference(
            resource_id=attachment.history_resource_id,
            reference_kind="history_attachment",
            ordinal=attachment.ordinal,
            digest=attachment.digest,
            filename=attachment.filename,
            mime_type=attachment.mime_type,
        )
        for attachment in request.history_attachments
    )
    return references


class AnswerRuns:
    """Accept, continue, and follow this deployment's durable Answer Runs."""

    def __init__(
        self,
        *,
        store: AnswerRunRepository,
        blob_store: RunBlobReader,
        coordinator: RunScheduler,
        retrieval: RetrievalPlanning,
        capabilities: AnswerCapabilityPlanner,
        capability_view: AnswerCapabilityReader,
        models: QueryImageRuntime,
        resources: AnswerResourcePreparer,
        bindings: BindingsSource,
        policies: RunPolicies,
        modules: Registry,
        access: RunAccess | None = None,
        run_retention_seconds: int = 365 * 24 * 3600,
    ) -> None:
        self._store = store
        self._blob_store = blob_store
        self._coordinator = coordinator
        self._retrieval = retrieval
        self._capabilities = capabilities
        self._capability_view = capability_view
        self._models = models
        self._resources = resources
        #: The head a submission pins, read once at the door (ADR 0127).
        self._bindings = bindings
        #: The capabilities a Run may hold, which each say at the door whether this one does.
        self._modules = modules
        self._policies = policies
        #: What the access rules looked at of whoever submits, and the answer to whether a Run nobody
        #: submits may still read its workspaces; none where the deployment has no rules.
        self._access = access
        self._admission = RunAdmission(
            run_kind="answer",
            lane="query",
            runtime="Answer",
            retention_seconds=int(run_retention_seconds),
            input_error=AnswerRequestError,
            scheduler=coordinator,
        )

    @staticmethod
    def _continuation_fingerprint(request: AnswerRequest) -> str:
        """Hash one continuation as the caller submitted it.

        The admission fingerprint decides whether a keyed submission is a replay or a
        conflict, so it has to describe what the caller asked for. A continuation's
        Session is its parent's and a Fork mints its own Lane per attempt; neither is
        the caller's input, and leaving the Lane in makes every retry of an identical
        submission look like changed input.
        """
        fields = dict(_normalized_request(request).as_request())
        fields.pop("agent_session_id", None)
        fields.pop("agent_lane_id", None)
        return run_request_fingerprint(fields)

    async def create(
        self,
        *,
        request: AnswerRequest,
        owner_id: str,
        caller: Caller | None,
        idempotency_key: str | None = None,
        idempotency_fingerprint: str | None = None,
        policies: AcceptedPolicies | None = None,
        confirmed_at: datetime | None = None,
    ) -> RunCreation:
        """Accept one durable run and return its descriptor without waiting.

        A keyed replay is resolved before any link is materialized or any input
        is prepared, so a retried submission never repeats acceptance work. The
        accepted run outlives this call and is read back through :meth:`get`,
        :meth:`subscribe`, and :meth:`cancel`.
        """
        creation = await self.accept(
            request=request,
            owner_id=owner_id,
            caller=caller,
            policies=policies,
            idempotency_key=idempotency_key,
            idempotency_fingerprint=idempotency_fingerprint,
            acceptor=self._store,
            confirmed_at=confirmed_at,
        )
        if creation is None:
            raise RuntimeError("Answer run acceptance returned no descriptor")
        return RunCreation.from_runtime(creation)

    async def accept[T](
        self,
        *,
        request: AnswerRequest,
        owner_id: str,
        caller: Caller | None,
        acceptor: AnswerRunAcceptor[T],
        idempotency_key: str | None = None,
        idempotency_fingerprint: str | None = None,
        policies: AcceptedPolicies | None = None,
        confirmed_at: datetime | None = None,
    ) -> T | None:
        """Accept one durable run through ``acceptor``, which may link it atomically.

        The Run store accepts the run alone; a Web conversation's acceptor also
        writes its turn in the same transaction. Both go through one pipeline.

        ``caller`` is who submits, which the Runtime Policies are read for. They are read once,
        here, after a replay has been answered: the Run is accepted under what they said and
        carries it, so a change to a policy never reaches a Run already accepted. A Run nobody
        submits (a queued message, a goal's next round, a turn a message woke) names ``policies``
        instead: the values the Run it continues was accepted under, which are then the Run's own and
        which the Runtime Policies are not asked for, since asked for no one they would give the
        defaults, the widest values a rule can tighten. The values the Run is accepted under are kept
        in its accepted input either way, for the Runs that continue it. ``confirmed_at`` is when the
        person ``caller`` stands for last confirmed who they are, where that is not now (a Schedule's
        identity says when its owner last did): the standing is trusted on it by the Runs nobody submits.
        """
        run_request = _normalized_request(request)
        fingerprint = idempotency_fingerprint or run_request_fingerprint(run_request.as_request())
        replay = await self._admission.replay(
            acceptor,
            submitted_by=owner_id,
            idempotency_key=idempotency_key,
            fingerprint=fingerprint,
        )
        if replay is not None:
            return replay
        if policies is None:
            # A person is present: every set of workspaces this acceptance takes is asked of the rules
            # here, whichever transport named it and however (chosen, carried from the conversation, a
            # Schedule's), so an entrance that forgets to ask still starts nothing the person may not read.
            await self.require_query(caller, run_request.workspaces)
        else:
            # What is accepted under given values is not a person's own submission: the rules are asked
            # now, with what they looked at of the person whose values these are.
            run_request = await self._still_readable(owner_id, run_request, policies)
        uploads = tuple(
            (resource.filename, resource.declared_mime, resource.content)
            for resource in request.resources
            if resource.content is not None
        )
        if uploads:
            # Deciding an upload by its bytes decodes it, so it runs off the event loop.
            await asyncio.to_thread(_require_readable_uploads, uploads)
        self._admission.require_runtime()
        # The head is read once, here: the profiles, fingerprints, Agent Plan identity and the pin
        # this acceptance writes are all this snapshot's, whatever is published meanwhile.
        bindings = require_head(self._bindings)
        run_request, attachment_bytes = await self._resources.pin_current_image_links(
            bindings,
            run_request,
            _attachment_bytes(request.resources),
        )
        if run_request.links or run_request.attachments or run_request.history_attachments:
            await self._capabilities.refresh_vlm(bindings)
        # Pinning may narrow the live query profile, and the VLM refresh may remove resource
        # viewing: what the Run can represent is decided here, after both.
        self._require_representable(bindings, run_request)
        acceptance_resources = await build_current_answer_resources(
            links=run_request.links,
            attachments=run_request.attachments,
            attachment_loaders=[
                in_memory_attachment_loader(content) for content in attachment_bytes
            ],
        )
        acceptance_resources.extend(
            self._history_resource_input(owner_id, resource)
            for resource in request.history_resources
        )
        # The Runtime Policies are read once, and the Run is pinned to what they said. A document
        # that cannot be read refuses the submission: a default would admit it without the limit
        # or the ceiling the document sets for this caller.
        accepted_policies = policies or await self.read_policies(caller, confirmed_at)
        effort_ceiling = accepted_policies.effort_ceiling
        active_run_limit = accepted_policies.active_run_limit
        owner_daily_token_limit = accepted_policies.owner_daily_token_limit
        async with self._prepare_input(
            bindings,
            run_request,
            resources=acceptance_resources or None,
            idempotency_fingerprint=fingerprint,
            effort_ceiling=effort_ceiling,
            sandbox_egress=accepted_policies.sandbox_egress,
            owner_id=owner_id,
            caller=caller,
        ) as prepare:
            for attempt in range(2):
                # Each Module says whether the Run holds it, and what to pin: read once per
                # attempt, so the tools are what the Run was accepted with.
                run_input, admitted = await prepare()
                run_input = replace(run_input, run_connection_bindings=admitted.connection_bindings)
                prepared_input = dict(run_input.as_request())
                prepared_input.update(admitted.stored)
                prepared_input[POLICIES_KEY] = accepted_policies.as_json()
                try:
                    return await self._admission.admit(
                        partial(
                            acceptor.accept_run,
                            artifacts=[
                                PendingArtifact(content=content) for content in attachment_bytes
                            ],
                            references=_artifact_references(run_input),
                            connection_bindings=admitted.connection_bindings,
                            routing=RoutingAcceptance(
                                context_policy_revision=CONTEXT_POLICY_REVISION,
                                model_fingerprints={
                                    item.role: item.fingerprint.as_json()
                                    for item in run_input.pinned_models
                                },
                                agent_session_id=run_input.agent_session_id,
                                agent_lane_id=run_input.agent_lane_id,
                                source_lane_id=run_input.source_lane_id,
                            ),
                        ),
                        submitted_by=owner_id,
                        access_scope=RunAccessScope(kind="owner", scope_id=owner_id),
                        idempotency_key=idempotency_key,
                        fingerprint=fingerprint,
                        payload=prepared_input,
                        accepted_input=accepted_input_envelope(prepared_input),
                        active_run_limit=active_run_limit,
                        owner_daily_token_limit=owner_daily_token_limit,
                    )
                except ActiveRunLimitExceededError as exc:
                    raise ActiveRunLimitError(exc.limit) from exc
                except OwnerDailyTokenLimitExceededError as exc:
                    raise DailyTokenLimitError(exc.limit, spent=exc.spent) from exc
                except StaleConnectionBindingError as exc:
                    replay = await self._admission.replay(
                        acceptor,
                        submitted_by=owner_id,
                        idempotency_key=idempotency_key,
                        fingerprint=fingerprint,
                    )
                    if replay is not None:
                        return replay
                    if attempt == 1:
                        raise AnswerConnectionsChangedError() from exc
        raise RuntimeError("Answer acceptance exhausted its bounded attempts")

    async def require_query(self, caller: Caller | None, workspaces: Sequence[str]) -> None:
        """Refuse, with the access rules' own denial, a set of workspaces the caller may not query.

        What ``accept`` asks of every person's submission, available beforehand to a command that changes
        durable state first (a goal is created or resumed) and must not leave it changed by a refusal.
        """
        if self._access is not None:
            await self._access.require_query(caller, workspaces=workspaces)

    async def rules_fingerprint(self) -> str:
        """What a refusal by the access rules depends on, as one string: it differs when the rules or the
        age an identity is trusted for do (``AccessControl.fingerprint``), and is constant where there are none."""
        return "no-rules" if self._access is None else await self._access.fingerprint()

    async def read_policies(
        self, caller: Caller | None, confirmed_at: datetime | None = None
    ) -> AcceptedPolicies:
        """What the Runtime Policies say for this caller as they stand now, and what the access rules look at of them.

        What a person's own submission is accepted under, and what a continuation they trigger is narrowed with
        (``narrowest``). A document that cannot be read raises, and nothing is accepted under a default.
        """
        return AcceptedPolicies(
            effort_ceiling=await self._policies.effort_ceiling(caller),
            active_run_limit=await self._policies.active_run_limit(caller),
            sandbox_egress=await self._policies.sandbox_egress(caller),
            standing={}
            if self._access is None
            else dict(await self._access.standing(caller, confirmed_at=confirmed_at)),
            owner_daily_token_limit=await self._policies.owner_daily_token_limit(caller),
        )

    async def _still_readable(
        self, owner_id: str, request: AnswerRunRequest, accepted: AcceptedPolicies
    ) -> AnswerRunRequest:
        """The request narrowed to the workspaces its owner can still query, as the rules stand now.

        What a rule withdrawn since takes away is taken from a Run nobody submits at its acceptance, as it
        is from a person's next turn; the Run it follows keeps what it was accepted with. None left
        refuses it: a Run that read nothing it was started for is not the Run that was asked for.
        """
        if self._access is None:
            return request
        readable = set(
            await self._access.readable(
                accepted.standing, owner_id=owner_id, workspaces=request.workspaces
            )
        )
        narrowed = tuple(workspace for workspace in request.workspaces if workspace in readable)
        if not narrowed:
            raise WorkspaceAccessRevokedError
        return request if narrowed == request.workspaces else replace(request, workspaces=narrowed)

    def _require_representable(self, bindings: Bindings, request: AnswerRunRequest) -> None:
        """Fail closed before a run row exists when the answering model cannot take the images."""
        if self._capabilities.current_profiles(bindings)["query"].supports_images:
            return
        if any(
            is_image_resource(filename=attachment.filename, mime_type=attachment.mime_type)
            for attachment in (*request.attachments, *request.history_attachments)
        ) or any(
            is_image_resource(filename=link.filename or link.url, mime_type=link.mime_type)
            for link in request.links
        ):
            raise UnsupportedResourceCapabilityError()

    def _history_resource_input(
        self,
        owner_id: str,
        resource: AnswerHistoryResource,
    ) -> ResourceInput:
        async def load() -> bytes:
            artifact = await self.read_input_artifact(
                owner_id=owner_id,
                run_id=resource.run_id,
                ordinal=resource.source_ordinal,
                reference_kind=resource.reference_kind,
            )
            if artifact is None:
                raise RunRuntimeUnavailableError("Accepted answer input artifact is unavailable")
            return artifact.content

        return ResourceInput(
            filename=resource.filename,
            declared_mime=resource.mime_type,
            loader=load,
        )

    async def continuation_workspaces(
        self, *, owner_id: str, run_id: str
    ) -> tuple[str, ...] | None:
        """Return a terminal Answer's workspace set for current authorization."""
        record = await get_answer_run(self._store, owner_id=owner_id, run_id=run_id)
        if record is None or not record.terminal:
            return None
        return tuple(str(item) for item in record.request_input().get("workspaces") or ())

    async def follow_up(
        self,
        *,
        owner_id: str,
        caller: Caller | None,
        run_id: str,
        query: str,
        idempotency_key: str | None = None,
        authorized_workspaces: Sequence[str] | None,
    ) -> RunCreation | None:
        """Append one turn to the selected run's Lane tip through normal acceptance."""
        request = await self.continuation_request(
            owner_id=owner_id,
            run_id=run_id,
            query=query,
            include_answer=True,
            authorized_workspaces=authorized_workspaces,
        )
        if request is None:
            return None
        return await self.create(
            request=request,
            owner_id=owner_id,
            caller=caller,
            idempotency_key=idempotency_key,
            idempotency_fingerprint=self._continuation_fingerprint(request),
        )

    async def fork(
        self,
        *,
        owner_id: str,
        caller: Caller | None,
        run_id: str,
        query: str,
        idempotency_key: str | None = None,
        authorized_workspaces: Sequence[str] | None,
    ) -> RunCreation | None:
        """Start a sibling branch from the state the selected run settled at."""
        request = await self.continuation_request(
            owner_id=owner_id,
            run_id=run_id,
            query=query,
            include_answer=False,
            authorized_workspaces=authorized_workspaces,
        )
        if request is None:
            return None
        return await self.create(
            request=request,
            owner_id=owner_id,
            caller=caller,
            idempotency_key=idempotency_key,
            idempotency_fingerprint=self._continuation_fingerprint(request),
        )

    async def continuation_request(
        self,
        *,
        owner_id: str,
        run_id: str,
        query: str,
        include_answer: bool,
        authorized_workspaces: Sequence[str] | None,
    ) -> AnswerRequest | None:
        """Build one continuation's request after transport authorization.

        History is derived from the branch point, so a continuation injects none:
        every accepted Run records an Agent Session, and the fold at that point is
        the context. It is the caller's arrival at this endpoint, not history, that
        says whether the Run continues the Lane or branches from a Fork Point:
        ``include_answer`` is that choice of kind (a Follow-Up appends to the Lane
        tip, a Fork opens at the recorded Fork Point).
        """
        text = query.strip()
        if not text:
            raise AnswerRequestError("continuation query cannot be empty")
        if len(text) > AGENT_CONTROL_CONTENT_LIMIT:
            raise AnswerRequestError("continuation query exceeds 20000 characters")
        record = await get_answer_run(self._store, owner_id=owner_id, run_id=run_id)
        if record is None or not record.terminal:
            return None
        if authorized_workspaces is None:
            raise ValueError("continuation requires a currently authorized workspace set")
        accepted = record.request_input()
        session_id = str(accepted.get("agent_session_id") or "")
        if not session_id:
            # Every accepted Run records its Session. A parent without one was written by
            # an older release, and acceptance would otherwise mint a fresh Session and
            # answer the continuation with no history at all.
            raise AnswerRequestError("the parent Run has no Agent Session to continue")
        history_resources: list[AnswerHistoryResource] = []
        for reference_kind, items in (
            ("history_attachment", accepted.get("history_attachments") or ()),
            ("current_attachment", accepted.get("attachments") or ()),
        ):
            history_resources.extend(
                AnswerHistoryResource(
                    run_id=run_id,
                    source_ordinal=int(item.get("ordinal") or 0),
                    digest=str(item.get("digest") or ""),
                    filename=str(item.get("filename") or "attachment"),
                    mime_type=str(item.get("mime_type") or "application/octet-stream"),
                    byte_size=int(item.get("byte_size") or 0),
                    reference_kind=reference_kind,  # type: ignore[arg-type]
                )
                for item in items
                if isinstance(item, Mapping) and item.get("digest")
            )
        link_resources = tuple(
            ResourceInput(
                url=str(item.get("url") or ""),
                filename=(str(item["filename"]) if item.get("filename") else None),
                declared_mime=(str(item["mime_type"]) if item.get("mime_type") else None),
            )
            for item in accepted.get("links") or ()
            if isinstance(item, Mapping) and item.get("url")
        )
        filters = accepted.get("filters")
        parent_lane_id = str(accepted.get("agent_lane_id") or LaneId.main().value)
        continuation_kind = "follow_up" if include_answer else "fork"
        agent_lane_id = parent_lane_id if include_answer else LaneId.new().value
        return AnswerRequest(
            query=text,
            workspaces=tuple(str(item) for item in authorized_workspaces),
            episodic_summary=str(accepted.get("episodic_summary") or ""),
            retrieval=RetrievalOptions(
                top_k=(int(accepted["top_k"]) if accepted.get("top_k") is not None else None),
                chunk_top_k=(
                    int(accepted["chunk_top_k"])
                    if accepted.get("chunk_top_k") is not None
                    else None
                ),
                federated_rerank=bool(accepted.get("federated_rerank")),
            ),
            filters=(
                MetadataFilter.model_validate(filters) if isinstance(filters, Mapping) else None
            ),
            semantic_highlights=bool(accepted.get("semantic_highlights")),
            resources=link_resources,
            history_resources=tuple(history_resources),
            parent_run_id=run_id,
            continuation_kind=continuation_kind,
            # What the parent was accepted as: a conversation asked to be independent stays so, and
            # a continuation that names no zone of its own is asked from the one its parent was.
            independent=bool(accepted.get("independent")),
            timezone=str(accepted["timezone"]) if accepted.get("timezone") else None,
            agent_session_id=session_id,
            agent_lane_id=agent_lane_id,
            source_lane_id=(parent_lane_id if not include_answer else None),
        )

    async def wait(self, *, owner_id: str, run_id: str) -> AnswerResult:
        """Follow one owned run to its terminal state and project its result.

        Cancelling this wait detaches this observer only; use the common Run
        service to stop the run itself.
        """
        if await get_answer_run(self._store, owner_id=owner_id, run_id=run_id) is None:
            raise RunFailedError(
                "answer_run_missing",
                "Answer run disappeared before it finished.",
            )
        async with aclosing(
            self._coordinator.subscribe(owner_id=owner_id, run_id=run_id)
        ) as events:
            async for _event in events:
                pass
        final = await self._store.get_run(owner_id=owner_id, run_id=run_id)
        if final is None:
            raise RunFailedError(
                "answer_run_missing",
                "Answer run disappeared before it finished.",
            )
        if final.status == "succeeded":
            return restore_answer_result(final.result or {})
        if final.status == "cancelled":
            raise RunCancelledError(final.run_id)
        raise RunFailedError(
            final.error_kind or "answer_stream_failed",
            final.error_message or "Answer run failed.",
        )

    async def answer(
        self,
        request: AnswerRequest,
        *,
        owner_id: str,
        caller: Caller | None,
        idempotency_key: str | None = None,
    ) -> AnswerResult:
        """Create one durable answer run and wait for its canonical result."""
        creation = await self.create(
            request=request,
            owner_id=owner_id,
            caller=caller,
            idempotency_key=idempotency_key,
        )
        return await self.wait(owner_id=owner_id, run_id=creation.run.run_id)

    async def answer_stream(
        self,
        request: AnswerRequest,
        *,
        owner_id: str,
        caller: Caller | None,
        idempotency_key: str | None = None,
    ) -> AsyncGenerator[RunEvent]:
        """Create one durable answer run and follow its events until it ends."""
        creation = await self.create(
            request=request,
            owner_id=owner_id,
            caller=caller,
            idempotency_key=idempotency_key,
        )
        run = creation.run
        async with aclosing(
            self._coordinator.subscribe(owner_id=owner_id, run_id=run.run_id)
        ) as events:
            async for event in events:
                yield RunEvent.from_runtime(event)

    async def capabilities(self) -> AnswerCapabilities:
        """Return the public image-capability snapshot after its allowed re-probe, for the head;
        a deployment with none has no answer model to ask."""
        head = self._bindings.head()
        if head is None:
            return AnswerCapabilities(answer=None, vlm_status="unknown")
        return await self._capability_view.read(head)

    async def agent_effort_offer(self, caller: Caller | None) -> AgentEffortOffer:
        """Return the agent efforts this deployment applies for ``caller``, and the level
        their Answers run at when they choose none.

        One call states both, so a control can neither advertise a level the run would
        ignore nor mark a default it is not offering. A role that owns its reasoning
        through raw model kwargs applies no typed level at all, so it offers none; an
        uncatalogued model offers all three because its best-effort profile maps
        every level. The caller's ceiling takes the levels above it away, and the default
        is the level the Run will run at: the deployment's own, lowered to the ceiling
        where it is above it. A ceiling policy that cannot be read raises.
        """
        head = self._bindings.head()
        if head is None:
            return AgentEffortOffer(levels=(), default=None)
        settings = head.options("query")
        if settings.raw_agentic_reasoning_keys:
            return AgentEffortOffer(levels=(), default=None)
        ceiling = await self._policies.effort_ceiling(caller)
        # One fact about this deployment is stated by a transport (the efforts the browser may
        # offer) and enforced by the run (the level it applies), so both read the same
        # resolution the run itself will use.
        profile = self._capabilities.current_profiles(head)["query"]
        top = ANSWER_EFFORT_LEVELS.index(ceiling)
        levels: tuple[AnswerEffort, ...] = tuple(
            level
            for level in offered_answer_efforts(profile)
            if ANSWER_EFFORT_LEVELS.index(level) <= top
        )
        running = request_under_ceiling(
            profile.reasoning, settings.effective_agentic_reasoning, ceiling
        )
        default = cast(AnswerEffort, running) if running is not None and running in levels else None
        return AgentEffortOffer(levels=levels, default=default)

    async def read_input_artifact(
        self,
        *,
        owner_id: str,
        run_id: str,
        ordinal: int,
        reference_kind: ArtifactReferenceKind | None = None,
    ) -> AnswerInputArtifact | None:
        """Read one owned run's accepted input upload by its ordinal.

        Resources a worker fetched mid-run are run state, never accepted input,
        so they are not readable here; a current-turn upload takes precedence
        over a history upload sharing its ordinal.
        """
        references = await list_answer_artifacts(self._store, owner_id=owner_id, run_id=run_id)
        if references is None:
            return None
        reference = next(
            (
                item
                for kind in (
                    (reference_kind,) if reference_kind is not None else INPUT_REFERENCE_KINDS
                )
                for item in references
                if item.reference_kind == kind and item.ordinal == ordinal
            ),
            None,
        )
        if reference is None:
            return None
        pieces = [
            piece
            async for piece in self._blob_store.stream(owner_id=owner_id, digest=reference.digest)
        ]
        if not pieces:
            return None
        content = b"".join(pieces)
        return AnswerInputArtifact(
            reference_kind=reference.reference_kind,
            ordinal=reference.ordinal,
            filename=reference.filename,
            mime_type=reference.mime_type,
            digest=reference.digest,
            content=content,
        )

    @asynccontextmanager
    async def _prepare_input(
        self,
        bindings: Bindings,
        request: AnswerRunRequest,
        *,
        resources: list[ResourceInput] | None,
        idempotency_fingerprint: str,
        effort_ceiling: AnswerEffort,
        sandbox_egress: EgressProfile,
        owner_id: str,
        caller: Caller | None,
    ) -> AsyncIterator[Callable[[], Awaitable[tuple[AnswerRunInput, Admitted]]]]:
        """Resolve one normalized request into the input its Run is accepted with."""
        # Drawn once per accepted Run, so a retried binding attempt keeps the handles
        # acceptance measured with, and every resume mints them again.
        resource_identity = new_resource_identity()
        async with self._project_acceptance(
            bindings,
            request,
            resources=resources,
            effort_ceiling=effort_ceiling,
            sandbox_egress=sandbox_egress,
            resource_identity=resource_identity,
            owner_id=owner_id,
            caller=caller,
        ) as project:

            async def prepare() -> tuple[AnswerRunInput, Admitted]:
                projection = await project()
                return (
                    AnswerRunInput(
                        query=request.query,
                        workspaces=request.workspaces,
                        history=projection.history,
                        episodic_summary=projection.episodic_summary,
                        retrieval=request.retrieval,
                        filters=request.filters,
                        semantic_highlights=request.semantic_highlights,
                        links=request.links,
                        attachments=request.attachments,
                        history_attachments=request.history_attachments,
                        pinned_models=projection.pinned_models,
                        context_policy_revision=CONTEXT_POLICY_REVISION,
                        model_bindings_revision=bindings.revision,
                        evidence_schema_revision=EVIDENCE_SCHEMA_REVISION,
                        idempotency_fingerprint=idempotency_fingerprint,
                        resource_identity=resource_identity,
                        agent_run_plan=projection.agent_run_plan,
                        connection_surface=projection.connection_surface,
                        image_descriptions=projection.image_descriptions,
                        parent_run_id=request.parent_run_id,
                        continuation_kind=request.continuation_kind,
                        goal_id=request.goal_id,
                        goal_revision=request.goal_revision,
                        goal_round=request.goal_round,
                        agent_session_id=request.agent_session_id or SessionId.new().value,
                        agent_lane_id=request.agent_lane_id,
                        source_lane_id=request.source_lane_id,
                        effort=request.effort,
                        timezone=request.timezone,
                        independent=request.independent,
                        effort_ceiling=effort_ceiling,
                    ),
                    projection.admitted,
                )

            yield prepare

    @asynccontextmanager
    async def _project_acceptance(
        self,
        bindings: Bindings,
        request: AnswerRunRequest,
        *,
        resources: list[ResourceInput] | None,
        effort_ceiling: AnswerEffort,
        sandbox_egress: EgressProfile,
        resource_identity: str,
        owner_id: str,
        caller: Caller | None,
    ) -> AsyncIterator[Callable[[], Awaitable[_AcceptanceProjection]]]:
        """Resolve the exact shared-history envelopes without building the run rig."""
        model_profiles = self._capabilities.current_profiles(bindings)
        resolved = await self._resources.resolve(
            resources,
            bindings=bindings,
            models=self._capabilities.request_model_context(bindings, model_profiles),
            confirm_image_context=partial(
                self._capabilities.confirmed_live_answer_context, bindings
            ),
            resource_identity=resource_identity,
        )
        try:
            workspaces = list(request.workspaces)
            self._retrieval.warm(workspaces)
            models = resolved.models
            model_profiles["extract"] = models.extract
            model_profiles["query"] = models.query
            model_profiles["vlm"] = models.vlm
            pinned_models = self._pin_model_profiles(bindings, model_profiles)
            web_search = resolved.web_sources is not None and resolved.web_sources.search_enabled
            # Each Module says whether the Run holds it, once, before the Run costs a model call:
            # a refusal spends none, and a retry after a stale binding reads no policy again. Only
            # the Modules whose answer can go stale in between are asked again (``readmit``). What
            # the Door carries of the models and the Web chains is known as soon as they resolve.
            door = Door(
                owner_id=owner_id,
                caller=caller,
                person_started=schedule_tools_offered(request.continuation_kind),
                web_search=web_search,
                model_guidance=child_model_guidance(pinned_models, effort_ceiling=effort_ceiling),
                egress=sandbox_egress,
                agent_session_id=request.agent_session_id,
                continuation_kind=request.continuation_kind,
                goal_id=request.goal_id,
                independent=request.independent,
            )
            admitted = await admit(self._modules, door)
            attempts = 0
            image_descriptions = tuple(
                await prepare_query_images(
                    query_images=resolved.current_images,
                    describer=self._models.query_image_describer(bindings),
                )
                if resolved.current_images
                else ()
            )
            budget = AnswerHistoryBudget(
                query=request.query,
                profiles=model_profiles,
                planner_for=partial(self._retrieval.planner_for, bindings),
                schema=await self._retrieval.schema_for(workspaces),
                image_descriptions=image_descriptions,
                episodic_summary=request.episodic_summary,
                timezone=request.timezone,
            )

            async def project() -> _AcceptanceProjection:
                nonlocal admitted, attempts
                if attempts:
                    admitted = await readmit(self._modules, door, admitted)
                attempts += 1
                try:
                    connection_surface = decode_connection_surface(
                        [entry.as_json() for entry in admitted.connection_surface]
                    )
                except ValueError:
                    raise AnswerRequestError(
                        "This Run's Connection instructions exceed what a Run may pin"
                    ) from None
                # The standing memory block a Run reserves room for is the one its pin allows.
                budgeted = replace(
                    budget,
                    memory_text=reserved_memory_text(enabled=memory_enabled(admitted.stored)),
                )

                composition = compose(self._modules, admitted.pins)
                tools = composition.declarations
                agent_run_plan = AgentRunPlan.from_tools(
                    tools,
                    model_role="query",
                    context_policy_revision=CONTEXT_POLICY_REVISION,
                    model_identity=asdict(model_invocation_fingerprint(bindings.options("query"))),
                    model_profile=asdict(models.query),
                )
                accepted = accept_history(
                    budgeted,
                    history=request.history,
                    seed=AgentSeed(
                        tools=tools,
                        sections=composition.system_sections(),
                        query_images=resolved.query_images,
                        resource_manifest=resolved.resource_manifest,
                        image_budget=resolved.image_budget,
                        references=composition.reference_texts(),
                    ),
                )
                return _AcceptanceProjection(
                    history=accepted.history,
                    episodic_summary=accepted.episodic_summary,
                    image_descriptions=image_descriptions,
                    pinned_models=pinned_models,
                    agent_run_plan=agent_run_plan,
                    connection_surface=connection_surface,
                    admitted=admitted,
                )

            yield project
        finally:
            if resolved.registry is not None:
                await resolved.registry.aclose()

    @staticmethod
    def _pin_model_profiles(
        bindings: Bindings,
        profiles: Mapping[ChatModelSelector, ModelProfile],
    ) -> tuple[PinnedModelProfile, ...]:
        return tuple(
            PinnedModelProfile(
                role=role,
                fingerprint=model_invocation_fingerprint(bindings.options(role)),
                profile=profiles[role],
                reasoning_settings=model_reasoning_settings(bindings.options(role)),
            )
            for role in CHAT_MODEL_SELECTORS
        )
