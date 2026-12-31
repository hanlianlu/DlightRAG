# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""MCP tools for durable Answer runs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal, cast

from mcp.types import ToolAnnotations
from pydantic import Field

from dlightrag.adapters.mcp import server as mcp_server
from dlightrag.adapters.mcp.contracts import (
    AnswerInput,
    AnswerRunInput,
)
from dlightrag.adapters.mcp.errors import ToolRejection
from dlightrag.adapters.mcp.server import (
    AttachmentsParam,
    FederatedRerankParam,
    HistoryParam,
    IdempotencyKeyParam,
    mcp_app,
)
from dlightrag.application.access.control import (
    AccessAction,
    AccessDeniedError,
    corpus_mutation_access_action,
)
from dlightrag.application.access.scope import (
    current_request_scope,
)
from dlightrag.application.answer.client_contracts import (
    AnswerTimezone,
    conversation_history_as_dicts,
)
from dlightrag.application.answer.resources.links import answer_link_resources
from dlightrag.application.answer.results import project_answer_result
from dlightrag.application.answer.service.contracts import AnswerRequest as ServiceAnswerRequest
from dlightrag.application.application import Application
from dlightrag.application.errors import ApplicationInputError
from dlightrag.application.provenance import attest_projected_artifacts
from dlightrag.application.retrieval.service import RetrieveProjection, retrieval_response_payload
from dlightrag.application.runs import (
    RunView,
    validate_run_cursor,
)
from dlightrag.engine.rag.retrieval.models import MetadataFilter, RetrievalOptions


@mcp_app.tool(
    name="answer",
    description=(
        "Start an LLM-generated answer backed by retrieved context from the default or "
        "selected workspaces. Returns immediately with a run_id and its initial status; "
        "the answer itself is NOT returned here. Poll get_run with that run_id "
        "until status is succeeded, failed, or cancelled, and call cancel_run to "
        "stop a run you no longer need. A run survives this call, this connection, and a "
        "server restart."
    ),
    annotations=ToolAnnotations(read_only_hint=False, idempotent_hint=False),
)
async def answer_tool(
    query: Annotated[str, Field(description="The question to answer")],
    top_k: Annotated[
        int | None,
        Field(default=None, description="Retrieval candidate count override for this answer"),
    ] = None,
    chunk_top_k: Annotated[
        int | None,
        Field(default=None, description="Vector chunk candidate count override for this answer"),
    ] = None,
    federated_rerank: FederatedRerankParam = False,
    workspaces: Annotated[
        list[str] | None,
        Field(default=None, description="Workspace names to search. Omit for default."),
    ] = None,
    all_workspaces: Annotated[
        bool,
        Field(
            default=False,
            description="Search all workspaces visible to the current caller.",
        ),
    ] = False,
    filters: Annotated[
        dict[str, Any] | None,
        Field(default=None, description="Metadata filters for structured queries."),
    ] = None,
    attachments: AttachmentsParam = Field(default_factory=list),
    semantic_highlights: Annotated[
        bool,
        Field(default=False, description="Include semantic highlight phrases in cited sources."),
    ] = False,
    history: HistoryParam = None,
    effort: Annotated[
        Literal["low", "high", "max"] | None,
        Field(
            default=None,
            description=(
                "Agent effort for this answer's own answering agent. "
                "Omit for the deployment's configured level. It never runs above the "
                "ceiling an administrator set for you; get_capabilities lists the levels "
                "that apply."
            ),
        ),
    ] = None,
    timezone: AnswerTimezone = None,
    independent: Annotated[
        bool,
        Field(
            default=False,
            description=(
                "Run with no way to read, copy from or message the owner's other conversations, "
                "and without the messages other conversations sent this one. Memory is not "
                "affected."
            ),
        ),
    ] = False,
    idempotency_key: IdempotencyKeyParam = None,
) -> dict[str, Any]:
    args = mcp_server.parse_args(AnswerInput, locals())
    application = await mcp_server.ensure_application()
    max_attachments = application.config.answer.generation.max_attachments
    if len(args.attachments) > max_attachments:
        raise ToolRejection(f"Too many attachments; at most {max_attachments} are allowed")
    resolved_workspaces = await mcp_server.resolve_authorized_query_workspaces(
        application,
        workspaces=args.workspaces,
        all_workspaces=args.all_workspaces,
    )
    creation = await application.answers.runs.create(
        request=ServiceAnswerRequest(
            query=args.query,
            effort=args.effort,
            timezone=args.timezone,
            independent=args.independent,
            workspaces=tuple(resolved_workspaces),
            retrieval=RetrievalOptions(
                top_k=args.top_k,
                chunk_top_k=args.chunk_top_k,
                federated_rerank=args.federated_rerank,
            ),
            filters=mcp_server.parse_args(MetadataFilter, args.filters, within="filters")
            if args.filters
            else None,
            semantic_highlights=args.semantic_highlights,
            history=tuple(conversation_history_as_dicts(args.history) or ()),
            resources=tuple(answer_link_resources(args.attachments)),
        ),
        idempotency_key=args.idempotency_key,
        owner_id=mcp_server.owner_id(),
        caller=current_request_scope(),
    )
    return mcp_server.run_descriptor(creation.run)


@mcp_app.tool(
    name="get_run",
    description=(
        "Return the common lifecycle state of a durable run. status is queued, running, "
        "succeeded, failed, or cancelled; cancel_requested reports whether cancellation was "
        "asked for. A succeeded run carries its operation-owned result. A failed run carries "
        "error_kind and error_message. An unknown run id, or one owned by another caller, "
        "is reported as not found."
    ),
    annotations=ToolAnnotations(read_only_hint=True),
)
async def get_run_tool(
    run_id: Annotated[str, Field(description="Run id returned by a creation tool.")],
) -> dict[str, Any]:
    args = mcp_server.parse_args(AnswerRunInput, locals())
    application = await mcp_server.ensure_application()
    record = await _authorized_run(application, args.run_id, cancel=False)
    result: dict[str, Any] | None = None
    if record.result is not None:
        if record.run_kind == "retrieval":
            result = retrieval_response_payload(
                application.retrieval.project_stored(
                    record.result,
                    RetrieveProjection(
                        downloadable_workspaces=frozenset(),
                        visual_workspaces=frozenset(
                            await mcp_server.authorized_workspace_names(
                                AccessAction.WORKSPACE_READ_VISUAL_ASSET,
                                [
                                    str(value)
                                    for value in record.request_input().get("workspaces") or ()
                                ],
                                application=application,
                            )
                        ),
                        include_download_links=False,
                    ),
                )
            )
        elif record.run_kind == "answer":
            if record.status == "succeeded":
                projected = project_answer_result(
                    record.result,
                    visual_workspaces=await mcp_server.authorized_workspace_names(
                        AccessAction.WORKSPACE_READ_VISUAL_ASSET,
                        [str(value) for value in record.request_input().get("workspaces") or ()],
                        application=application,
                    ),
                    run_id=record.run_id,
                    artifact_url_prefix=None,
                    reader=await mcp_server.request_reader(application),
                )
                result = await attest_projected_artifacts(
                    projected,
                    runs=application.runs,
                    config=application.config,
                    owner_id=record.access_scope_id,
                    run_id=record.run_id,
                    records_pruned=record.events_trimmed_at is not None,
                    cache=application.attestation_cache,
                )
            else:
                usage = record.result.get("usage")
                result = (
                    {"usage": {str(k): v for k, v in cast(Mapping[Any, Any], usage).items()}}
                    if isinstance(usage, Mapping)
                    else None
                )
        else:
            result = dict(record.result)
    return {
        **mcp_server.run_descriptor(record),
        "phase": record.phase,
        "durable_progress_version": record.durable_progress_version,
        "result": result,
        "error_kind": record.error_kind,
        "error_message": record.error_message,
        "repair_reason": record.repair_reason,
        "repair_remedy": record.repair_remedy,
        "finished_at": record.finished_at.isoformat() if record.finished_at else None,
    }


@mcp_app.tool(
    name="cancel_run",
    description=(
        "Request cancellation of a durable run and return its state. A queued run is "
        "cancelled immediately; a running one is cancelled once its "
        "worker observes the request, so status may still be running with cancel_requested "
        "true. Cancelling an already finished run changes nothing. An unknown run id, or "
        "one owned by another caller, is reported as not found."
    ),
    annotations=ToolAnnotations(read_only_hint=False, idempotent_hint=True),
)
async def cancel_run_tool(
    run_id: Annotated[str, Field(description="Run id returned by a creation tool.")],
) -> dict[str, Any]:
    args = mcp_server.parse_args(AnswerRunInput, locals())
    application = await mcp_server.ensure_application()
    record = await _authorized_run(application, args.run_id, cancel=True)
    outcome = await application.runs.cancel(owner_id=record.access_scope_id, run_id=args.run_id)
    if outcome.run is None:
        raise ToolRejection(f"Run not found: {args.run_id}")
    if outcome.outcome == "rejected":
        raise ToolRejection("Run cancellation is no longer safe after upstream handoff")
    return mcp_server.run_descriptor(outcome.run)


@mcp_app.tool(
    name="steer_answer_run",
    description="Queue one ordered steering instruction for a live Run.",
    annotations=ToolAnnotations(read_only_hint=False, idempotent_hint=False),
)
async def steer_answer_run_tool(
    run_id: Annotated[str, Field(description="Run id")],
    instruction: Annotated[str, Field(min_length=1, max_length=20_000)],
) -> dict[str, Any]:
    receipt = await (await mcp_server.ensure_application()).answers.control.steer(
        owner_id=mcp_server.owner_id(), run_id=run_id, instruction=instruction
    )
    if receipt is None:
        raise ToolRejection("Run is not a live Run")
    return {
        "run_id": receipt.run_id,
        "control_sequence": receipt.control_sequence,
        "kind": receipt.kind,
    }


async def _authorized_run(application: Application, run_id: str, *, cancel: bool) -> RunView:
    record = await application.runs.get_global(run_id=run_id)
    if record is None:
        raise ToolRejection(f"Run not found: {run_id}")
    if record.access_scope_kind == "owner":
        if record.access_scope_id != mcp_server.owner_id():
            raise ToolRejection(f"Run not found: {run_id}")
        return record
    change = corpus_mutation_access_action(record.request_input().get("action")) if cancel else None
    try:
        await mcp_server.access_gate(application).check_run(
            workspace=record.access_scope_id, submitted_by=record.submitted_by, change=change
        )
    except AccessDeniedError:
        # A denied caller learns no more than a missing run would tell it.
        raise ToolRejection(f"Run not found: {run_id}") from None
    return record


async def _mcp_continuation(
    run_id: str,
    query: str,
    *,
    fork: bool,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    application = await mcp_server.ensure_application()
    owner_id = mcp_server.owner_id()
    parent_workspaces = await application.answers.runs.continuation_workspaces(
        owner_id=owner_id, run_id=run_id
    )
    authorized_workspaces: list[str] | None = None
    if parent_workspaces is not None:
        authorized_workspaces = await mcp_server.resolve_authorized_query_workspaces(
            application,
            workspaces=list(parent_workspaces),
            all_workspaces=False,
        )
    method = application.answers.runs.fork if fork else application.answers.runs.follow_up
    creation = await method(
        owner_id=owner_id,
        caller=current_request_scope(),
        run_id=run_id,
        query=query,
        idempotency_key=idempotency_key,
        authorized_workspaces=authorized_workspaces,
    )
    if creation is None:
        raise ToolRejection("Continuation requires a terminal owned run")
    return mcp_server.run_descriptor(creation.run)


@mcp_app.tool(
    name="follow_up_answer_run",
    description="Append one turn to the tip of a terminal run's Lane.",
    annotations=ToolAnnotations(read_only_hint=False, idempotent_hint=False),
)
async def follow_up_answer_run_tool(
    run_id: Annotated[str, Field(description="Terminal run id")],
    query: Annotated[str, Field(min_length=1, max_length=20_000, description="Follow-up question")],
    idempotency_key: IdempotencyKeyParam = None,
) -> dict[str, Any]:
    return await _mcp_continuation(run_id, query, fork=False, idempotency_key=idempotency_key)


@mcp_app.tool(
    name="fork_answer_run",
    description="Start a sibling branch from the state one terminal run settled at.",
    annotations=ToolAnnotations(read_only_hint=False, idempotent_hint=False),
)
async def fork_answer_run_tool(
    run_id: Annotated[str, Field(description="Terminal run id")],
    query: Annotated[str, Field(min_length=1, max_length=20_000, description="Branch question")],
    idempotency_key: IdempotencyKeyParam = None,
) -> dict[str, Any]:
    return await _mcp_continuation(run_id, query, fork=True, idempotency_key=idempotency_key)


@mcp_app.tool(
    name="get_answer_transcript",
    description="Return the bounded transcript tail for one owned run.",
    annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True),
)
async def get_answer_transcript_tool(
    run_id: Annotated[str, Field(description="Run id")],
    limit: Annotated[int, Field(default=20, ge=1, le=100)] = 20,
) -> dict[str, Any]:
    application = await mcp_server.ensure_application()
    transcript = await application.answers.observation.transcript_tail(
        owner_id=mcp_server.owner_id(),
        run_id=run_id,
        limit=limit,
        reader=await mcp_server.request_reader(application),
    )
    if transcript is None:
        raise ToolRejection(f"Answer run not found: {run_id}")
    return {
        "run_id": transcript.run_id,
        "status": transcript.status,
        "messages": list(transcript.messages),
    }


@mcp_app.tool(
    name="list_runs",
    description="List this caller's durable runs, oldest first.",
    annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True),
)
async def list_runs_tool(
    after: Annotated[str | None, Field(default=None, description="Cursor run id")] = None,
    limit: Annotated[int, Field(default=50, description="Page size")] = 50,
) -> dict[str, Any]:
    try:
        cursor = validate_run_cursor(after)
    except ApplicationInputError as exc:
        raise ToolRejection(str(exc)) from None
    application = await mcp_server.ensure_application()
    rows = await application.runs.list(
        owner_id=mcp_server.owner_id(), after_run_id=cursor, limit=limit
    )
    return {"runs": [mcp_server.run_descriptor(record) for record in rows]}


@mcp_app.tool(
    name="list_answer_artifacts",
    description="List artifact descriptors for one owned answer run.",
    annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True),
)
async def list_answer_artifacts_tool(
    run_id: Annotated[str, Field(description="Run id")],
) -> dict[str, Any]:
    application = await mcp_server.ensure_application()
    owner_id = mcp_server.owner_id()
    record = await application.runs.get(owner_id=owner_id, run_id=run_id)
    if record is None or record.run_kind != "answer":
        raise ToolRejection(f"Answer run not found: {run_id}")
    if record.status != "succeeded" or record.result is None:
        raise ToolRejection("Answer artifacts are not available until the run has succeeded")
    projected = project_answer_result(
        record.result,
        run_id=run_id,
        artifact_url_prefix=None,
        reader=await mcp_server.request_reader(application),
    )
    projected = await attest_projected_artifacts(
        projected,
        runs=application.runs,
        config=application.config,
        owner_id=owner_id,
        run_id=run_id,
        records_pruned=record.events_trimmed_at is not None,
        cache=application.attestation_cache,
    )
    return {
        "artifacts": projected["artifacts"],
        "artifact_outcome": projected["artifact_outcome"],
    }


@mcp_app.tool(
    name="read_answer_artifact",
    description="Read up to 1 MiB of one artifact as base64, returning the next offset.",
    annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True),
)
async def read_answer_artifact_tool(
    run_id: Annotated[str, Field(description="Run id")],
    resource_id: Annotated[str, Field(description="Artifact resource id")],
    offset: Annotated[int, Field(default=0, description="Byte offset")] = 0,
    length: Annotated[int, Field(default=1_048_576, description="Max bytes")] = 1_048_576,
) -> dict[str, Any]:
    import base64

    application = await mcp_server.ensure_application()
    owner_id = mcp_server.owner_id()
    start = max(0, offset)
    chunk = await application.answers.artifacts.read(
        owner_id=owner_id,
        run_id=run_id,
        resource_id=resource_id,
        offset=start,
        length=min(max(0, length), 1_048_576),
    )
    if chunk is None:
        raise ToolRejection("artifact not found")
    return {
        "data": base64.b64encode(chunk).decode("ascii"),
        "offset": start,
        "next_offset": start + len(chunk),
        "bytes": len(chunk),
    }
