#!/usr/bin/env python3
# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Measure Answer latency on the running local stack (ADR 0124, Landing order step 0b).

A later refactor moves Fast Answers onto the agent kernel; this script records what Fast costs
today so that change can be held against it. It creates a dedicated Corpus Workspace, ingests four
of this repository's own docs (plain Markdown, which LightRAG routes to its in-process `legacy`
parser, so no MinerU or Docling is involved), waits until the documents are finalized, then runs 20
fixed queries one after another as Answers and records, per Run:

- `wall_s`: from acceptance (`AnswerRuns.create` returned) to the terminal state;
- `ttft_s`: to the first `token` event a subscriber sees. The Run coordinator commits tokens in
  batches (`TOKEN_BATCH_SECONDS`, 0.25 s), so this runs up to 0.25 s above the model's own first
  chunk, which `model_first_chunk_s` reports from the generation span's `completion_start_time`;
- `queued_s` / `executing_s`: the Run's own `created_at` -> `started_at` -> `finished_at`;
- every model call (completions, embeddings, rerank) with its role, model, duration and tokens.

Model calls are read off the telemetry seam: the script swaps `OtlpTelemetry` for a subclass that
notes each observation and still forwards it, so what the deployment exports is unchanged. A call is
attributed to the Run whose `run-answer` span encloses it. If another process claimed a Run, the
script has no spans for it and says so (`executed_locally: false`).

It runs the Application in-process (`create_application`), so it needs no REST credentials, and
the owner is a plain string (`adr0124-baseline`), which no other owner can see. Like the
`dlightrag-mcp` service, the process turns off the goal-recovery and Schedule scans, and it also
turns off the Session Memory Pass (background work after a Run settles, which would add model
calls the measurement does not look at). These are this process's environment only; nothing is
persisted. The process is a whole Application, so while it runs it also claims Runs as the other
processes do (leases make that safe). It is not read-only: it creates and then deletes one
Workspace, and the Runs it made stay under its owner, as a deleted Workspace's history does.

`--commit` names the commit the running image was built from; the JSON also holds the corpus
files' hashes, because the docs change and a comparison needs the same text.

Run it inside the application container, whose `/app` has `src` and `config.yaml`:

    docker cp scripts/measure_fast_latency.py <api-container>:/tmp/adr0124/
    docker cp docs <api-container>:/tmp/adr0124/docs
    docker exec <api-container> /bin/bash --noprofile --norc -c \
        'cd /app && python /tmp/adr0124/measure_fast_latency.py --docs-dir /tmp/adr0124/docs \
         --commit <sha> --output /tmp/adr0124/fast.json'
    docker cp <api-container>:/tmp/adr0124/fast.json <scratch>/fast.json

The JSON is the raw record; what a later comparison needs from it is summarized in
`docs/research/adr-0124-fast-baseline-2026-12.md`.

`--mode research` measures the same queries on the agentic path; `--keep` leaves the Workspace.
"""

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import aclosing, asynccontextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any
from uuid import uuid7

from dlightrag import __version__, create_application
from dlightrag.application.access.scope import RequestScope
from dlightrag.application.answer.service.contracts import AnswerRequest
from dlightrag.application.application import Application
from dlightrag.application.corpus_admin.service import workspace_id_for_name
from dlightrag.engine.ai.providers.base import provider_usage_buckets

OWNER = "adr0124-baseline"
WORKSPACE = "adr0124_baseline"
CORPUS = ("architecture.md", "retrieval-answer.md", "run-runtime.md", "security.md")

# (kind, query): short factual questions, then multi-part ones, all answerable from CORPUS.
QUERIES: tuple[tuple[str, str], ...] = (
    ("short", "What does a Fast answer do, in one sentence?"),
    ("short", "How long is a Run's lease and how often does the worker renew it?"),
    ("short", "Which authentication modes does DlightRAG support?"),
    ("short", "Can the default Workspace be deleted?"),
    ("short", "What is a Corpus Reset?"),
    ("short", "Which model role does Fast use for its generation call?"),
    ("short", "What happens when a reranker fails three times in a row?"),
    ("short", "What does the retrieval planner never see?"),
    ("short", "Which module is the only importer of Playwright?"),
    ("short", "How many consecutive reclaims without progress fail a Run as abandoned?"),
    ("multi", "Compare Fast and Research: which tools, planning and Agent Operation does each use?"),
    ("multi", "Walk through the query pipeline from accepting the Retrieval Run to the federated merge, and say where reranking happens."),
    ("multi", "How does a Run recover when its worker dies: lease expiry, reclaim, and the abandonment bound?"),
    ("multi", "What do Ingest, Delete and Retry each do to a document's visibility, and what happens when a delete's outcome is uncertain?"),
    ("multi", "What happens on graceful shutdown to Runs that are cancel-pending versus running, and to a Corpus Mutation?"),
    ("multi", "How do the none, simple and jwt authentication modes differ, and when is a non-loopback listener allowed with none?"),
    ("multi", "Which import-layering rules keep the Engine, Application and adapters apart, and how are they enforced?"),
    ("multi", "How is a document published during ingestion, and what happens to one whose finalization fails?"),
    ("multi", "Explain the reranker circuit breaker: when it opens, how long it waits, and how a 4xx response counts."),
    ("multi", "What do Corpus Reset and Workspace Delete each keep and remove: data, access, Run history, Conversations?"),
)  # fmt: skip

# Process-local, like the compose file's settings for the MCP service; the Run path is unchanged.
PROCESS_ENV = {
    "DLIGHTRAG_DEPLOYMENT__GOAL_RECOVERY": "false",
    "DLIGHTRAG_DEPLOYMENT__SCHEDULES": "false",
    "DLIGHTRAG_ANSWER__AGENT__MEMORY_CONSOLIDATION__ENABLED": "false",
    "DLIGHTRAG_OBSERVABILITY__SERVICE_NAME": "dlightrag-latency-baseline",
}

# Observations that are one provider request, and what each is for. A completion is labelled by
# the innermost span of ROLE_BY_SCOPE around it (the planner's sits in `plan-retrieval`, the
# answer's in `generate-answer`); one outside them all keeps its own name.
MODEL_CALLS = {
    "generate-completion": "llm",
    "generate-agent-turn": "llm",
    "compact-session": "llm",
    "embed-text": "embedding",
    "call-rerank-model": "rerank",
}
ROLE_BY_SCOPE = {
    "plan-retrieval": "planner",
    "retrieve-context": "retrieval",
    "generate-answer": "answer",
    "highlight-sources": "highlight",
}

_RUN: ContextVar[str | None] = ContextVar("measure_run", default=None)
_PATH: ContextVar[tuple[str, ...]] = ContextVar("measure_path", default=())


@dataclass
class Call:
    """One observation: what ran, under which spans, for how long, and what it spent."""

    name: str
    path: tuple[str, ...]
    model: str | None
    provider: str | None
    reasoning: str | None
    context: str | None
    started: float = field(default_factory=time.monotonic)
    seconds: float = 0.0
    usage: dict[str, int] = field(default_factory=dict)
    first_chunk_at: float | None = None
    retries: int | None = None
    error: str | None = None

    @property
    def role(self) -> str:
        for scope in reversed(self.path):
            if scope in ROLE_BY_SCOPE:
                return ROLE_BY_SCOPE[scope]
        return self.name

    def record(self) -> dict[str, Any]:
        return {
            "kind": MODEL_CALLS[self.name],
            "role": self.role,
            "under": " > ".join(self.path[1:]),  # the spans between the Run and this call
            "context": self.context,
            "model": self.model,
            "provider": self.provider,
            "reasoning": self.reasoning,
            "seconds": round(self.seconds, 3),
            "retries": self.retries,
            "usage": self.usage,
            "error": self.error,
        }


class _Spy:
    """Forward an observation's updates, keeping the facts the script needs."""

    def __init__(self, inner: Any, call: Call) -> None:
        self._inner, self._call = inner, call

    def update(self, **kwargs: Any) -> None:
        if usage := kwargs.get("usage_details"):
            with suppress(Exception):
                self._call.usage = dict(provider_usage_buckets(usage))
        if isinstance(output := kwargs.get("output"), Mapping) and "retry_count" in output:
            self._call.retries = output["retry_count"]
        if (started := kwargs.get("completion_start_time")) is not None:
            self._call.first_chunk_at = started.timestamp()
        if kwargs.get("level") == "ERROR":
            self._call.error = str(kwargs.get("error_type") or "error")
        self._inner.update(**kwargs)


def install_recorder(runs: dict[str, list[Call]]) -> None:
    """Replace `OtlpTelemetry`, which `_compose` imports when it builds the Application."""
    from dlightrag_observability import otlp

    class RecordingTelemetry(otlp.OtlpTelemetry):
        @asynccontextmanager
        async def observe(
            self, name: Any, *, metadata: Any = None, **rest: Any
        ) -> AsyncIterator[Any]:
            meta = metadata if isinstance(metadata, Mapping) else {}
            run_id = str(meta.get("run_id") or "") if name == "run-answer" else _RUN.get()
            reasoning = str(meta.get("reasoning_effective") or "") or None
            context = str(meta.get("context") or "") or None
            call = Call(
                name, _PATH.get(), rest.get("model"), rest.get("provider"), reasoning, context
            )
            if run_id:
                runs[run_id].append(call)
            run_token, path_token = _RUN.set(run_id or None), _PATH.set((*call.path, name))
            try:
                async with super().observe(name, metadata=metadata, **rest) as observation:
                    yield _Spy(observation, call)
            except BaseException as exc:
                call.error = call.error or type(exc).__name__
                raise
            finally:
                call.seconds = time.monotonic() - call.started
                # A generator resumed in another Context cannot reset what it set there.
                with suppress(ValueError):
                    _RUN.reset(run_token)
                with suppress(ValueError):
                    _PATH.reset(path_token)

    otlp.__dict__["OtlpTelemetry"] = RecordingTelemetry


class _BytesReader:
    """The async `read(n)` an upload source offers."""

    def __init__(self, data: bytes) -> None:
        self._data, self._at = data, 0

    async def read(self, size: int) -> bytes:
        chunk, self._at = self._data[self._at : self._at + size], self._at + size
        return chunk


def say(message: str) -> None:
    print(f"[{datetime.now(UTC):%H:%M:%S}] {message}", file=sys.stderr, flush=True)


def stats(values: Sequence[float]) -> dict[str, float | int]:
    """p50, p90 (linear interpolation between ranks), min and max of the values."""
    if not values:
        return {"n": 0}
    ordered = sorted(values)

    def at(p: float) -> float:
        rank = (len(ordered) - 1) * p
        low = int(rank)
        high = min(low + 1, len(ordered) - 1)
        return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)

    return {
        "n": len(ordered),
        "p50": round(at(0.5), 3),
        "p90": round(at(0.9), 3),
        "min": round(ordered[0], 3),
        "max": round(ordered[-1], 3),
    }


async def wait_terminal(app: Application, run_id: str, timeout: float) -> Any:
    """Poll a Run (of any kind, so a Corpus Mutation too) until it is terminal."""
    async with asyncio.timeout(timeout):
        while (view := await app.runs.get_global(run_id=run_id)) is None or not view.terminal:
            await asyncio.sleep(1)
    return view


async def ingest(
    app: Application, workspace: str, docs_dir: Path, timeout: float
) -> dict[str, Any]:
    uploads = [(name, _BytesReader((docs_dir / name).read_bytes())) for name in CORPUS]
    run_id = str(uuid7())
    staged = await app.corpus_mutations.stage_uploads(
        workspace=workspace, run_id=run_id, uploads=uploads
    )
    started = time.monotonic()
    creation = await app.corpus_mutations.create_staged_batch(
        workspace=workspace, run_id=run_id, staged=staged, submitted_by=OWNER
    )
    run = await wait_terminal(app, creation.run.run_id, timeout)
    if run.status != "succeeded":
        raise RuntimeError(f"ingest Run {run.status}: {run.error_kind} {run.error_message}")
    # The Run ends once LightRAG settled each document; a document is searchable once it is
    # finalized, which is when it lists as processed and its metadata becomes readable.
    ready: list[dict[str, Any]] = []
    async with asyncio.timeout(timeout):
        while len(ready) < len(CORPUS):
            if failed := (await app.corpora.failed_file_snapshot(workspace))["failed"]:
                raise RuntimeError(f"documents failed to ingest: {failed}")
            files = (await app.corpora.file_panel_snapshot(workspace))["files"]
            ready = [f for f in files if await app.corpora.get_metadata(workspace, f["doc_id"])]
            await asyncio.sleep(1)
    storage = await app.corpora.get_workspace_storage_status(workspace) or {}
    return {
        "documents": sorted(Path(file["file_path"]).name for file in ready),
        "bytes": sum((docs_dir / name).stat().st_size for name in CORPUS),
        # The docs change with the repository; a comparison needs the same text.
        "sha256": {n: hashlib.sha256((docs_dir / n).read_bytes()).hexdigest()[:16] for n in CORPUS},
        "chunks": storage.get("ingested_chunks_total"),
        "ingest_s": round(time.monotonic() - started, 1),
        "parser": "lightrag legacy (in-process); no external parser",
    }


def stage_totals(calls: Sequence[Call]) -> dict[str, dict[str, float | int]]:
    """Seconds and counts of the observations that are not themselves a provider request."""
    totals: dict[str, dict[str, float | int]] = {}
    for call in calls:
        if call.name not in MODEL_CALLS:
            entry = totals.setdefault(call.name, {"n": 0, "seconds": 0.0})
            entry["n"] += 1
            entry["seconds"] = round(entry["seconds"] + call.seconds, 3)
    return dict(sorted(totals.items()))


async def answer_once(
    app: Application,
    spans: dict[str, list[Call]],
    workspace: str,
    mode: str,
    query: str,
    timeout: float,
) -> dict[str, Any]:
    request = AnswerRequest(query=query, workspaces=(workspace,), mode=mode)
    creation = await app.answers.runs.create(
        request=request, owner_id=OWNER, caller=RequestScope.anonymous()
    )
    accepted, accepted_wall = time.monotonic(), time.time()
    run_id = creation.run.run_id
    first_token: float | None = None
    event_counts: Counter[str] = Counter()
    events: Any = app.runs.subscribe(owner_id=OWNER, run_id=run_id)  # an async generator
    try:
        async with asyncio.timeout(timeout), aclosing(events):
            async for event in events:
                event_counts[event.event_type] += 1
                if event.event_type == "token" and first_token is None:
                    first_token = time.monotonic() - accepted
    except TimeoutError:
        await app.runs.cancel(owner_id=OWNER, run_id=run_id)
    wall = time.monotonic() - accepted
    final = await app.runs.get(owner_id=OWNER, run_id=run_id)
    calls = spans.get(run_id, [])
    chunks = [c.first_chunk_at for c in calls if c.first_chunk_at is not None]
    result = (final.result if final else None) or {}
    created = final.created_at if final else None
    started = final.started_at if final else None
    finished = final.finished_at if final else None
    return {
        "run_id": run_id,
        "status": final.status if final else "missing",
        "error": final.error_kind if final and final.status != "succeeded" else None,
        "wall_s": round(wall, 3),
        "ttft_s": None if first_token is None else round(first_token, 3),
        "model_first_chunk_s": round(min(chunks) - accepted_wall, 3) if chunks else None,
        "queued_s": round((started - created).total_seconds(), 3) if created and started else None,
        "executing_s": round((finished - started).total_seconds(), 3)
        if started and finished
        else None,
        "executed_locally": bool(calls),
        "answer_chars": len(str(result.get("answer") or "")),
        "sources": len(result.get("sources") or ()),
        "events": dict(event_counts),
        "calls": [c.record() for c in calls if c.name in MODEL_CALLS],
        "stages": stage_totals(calls),
    }


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in runs if r["status"] == "succeeded"]

    def column(rows: list[dict[str, Any]], key: str) -> list[float]:
        return [r[key] for r in rows if r[key] is not None]

    counts = [Counter((c["kind"], c["role"]) for c in r["calls"]) for r in ok]
    roles = sorted({role for count in counts for role in count})
    models = {
        (c["kind"], c["role"], c["provider"], c["model"], c["reasoning"])
        for r in ok
        for c in r["calls"]
    }
    llm_usage = [[c["usage"] for c in r["calls"] if c["kind"] == "llm"] for r in ok]
    return {
        "runs": len(runs),
        "succeeded": len(ok),
        "failed": [
            {"run_id": r["run_id"], "status": r["status"], "error": r["error"]}
            for r in runs
            if r not in ok
        ],
        "wall_s": stats(column(ok, "wall_s")),
        "ttft_s": stats(column(ok, "ttft_s")),
        "model_first_chunk_s": stats(column(ok, "model_first_chunk_s")),
        "queued_s": stats(column(ok, "queued_s")),
        "excluding_first_run": {
            "wall_s": stats(column(ok[1:], "wall_s")),
            "ttft_s": stats(column(ok[1:], "ttft_s")),
        },
        "model_calls_per_run": stats([sum(count.values()) for count in counts]),
        "model_calls_by_role": {
            f"{kind}/{role}": {
                "per_run_median": median(count[(kind, role)] for count in counts),
                "total": sum(count[(kind, role)] for count in counts),
            }
            for kind, role in roles
        },
        "llm_tokens_per_run": {
            bucket: stats([sum(u.get(bucket, 0) for u in usage) for usage in llm_usage])
            for bucket in ("input", "output", "total", "cache_read_input_tokens")
        },
        "models": [
            dict(zip(("kind", "role", "provider", "model", "reasoning"), m, strict=True))
            for m in sorted(models, key=str)
        ],
        "not_executed_locally": [r["run_id"] for r in runs if not r["executed_locally"]],
    }


async def run(args: argparse.Namespace, report: dict[str, Any]) -> None:
    spans: dict[str, list[Call]] = defaultdict(list)
    install_recorder(spans)
    app = await create_application()
    workspace = workspace_id_for_name(args.workspace)
    created = False
    try:
        if await app.corpora.workspace_exists(workspace):
            raise SystemExit(f"workspace {workspace!r} exists; refusing to reuse or delete it")
        await app.corpora.create_workspace(workspace, display_name=args.workspace, created_by=OWNER)
        created = True
        say(f"workspace {workspace} created; ingesting {len(CORPUS)} documents")
        report["ingestion"] = await ingest(app, workspace, args.docs_dir, args.ingest_timeout)
        say(f"ingested: {report['ingestion']}")
        runs: list[dict[str, Any]] = report.setdefault("runs", [])  # kept if a later query raises
        queries = QUERIES[: args.limit]
        for index, (kind, query) in enumerate(queries, 1):
            measured = await answer_once(app, spans, workspace, args.mode, query, args.run_timeout)
            runs.append({"index": index, "kind": kind, "query": query, **measured})
            say(f"{index}/{len(queries)} {measured['status']} wall={measured['wall_s']}s")
        report |= {"package_version": __version__, "summary": summarize(runs)}
    finally:
        report["cleanup"] = {"kept": created}
        if created and not args.keep:
            try:
                creation = await app.corpus_mutations.create_workspace_delete(
                    workspace=workspace, submitted_by=OWNER
                )
                deleted = await wait_terminal(app, creation.run.run_id, args.ingest_timeout)
                gone = not await app.corpora.workspace_exists(workspace)
                report["cleanup"] = {"delete_run": deleted.status, "workspace_gone": gone}
            except Exception as exc:  # report it; the Workspace is then still to be deleted by hand
                report["cleanup"] = {
                    "failed": f"{type(exc).__name__}: {exc}",
                    "workspace": workspace,
                }
        say(f"cleanup: {report['cleanup']}")
        await app.aclose()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="where to write the JSON summary"
    )
    parser.add_argument(
        "--docs-dir", type=Path, default=Path(__file__).resolve().parents[1] / "docs"
    )
    parser.add_argument("--mode", choices=("fast", "research", "auto"), default="fast")
    parser.add_argument(
        "--commit", default="unknown", help="the commit the stack's code was built from"
    )
    parser.add_argument("--workspace", default=WORKSPACE)
    parser.add_argument(
        "--limit", type=int, default=len(QUERIES), help="run only the first N queries"
    )
    parser.add_argument("--keep", action="store_true", help="keep the Workspace and its documents")
    parser.add_argument("--run-timeout", type=float, default=300.0)
    parser.add_argument("--ingest-timeout", type=float, default=1200.0)
    args = parser.parse_args()
    os.environ.update(PROCESS_ENV)
    report: dict[str, Any] = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "source_commit": args.commit,
        "mode": args.mode,
        "owner": OWNER,
        "workspace": args.workspace,
    }
    try:
        asyncio.run(run(args, report))
    finally:
        args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
        print(json.dumps(report.get("summary", report), indent=2, default=str))
    return 1 if report.get("summary", {}).get("failed", True) else 0


if __name__ == "__main__":
    sys.exit(main())
