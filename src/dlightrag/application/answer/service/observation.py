# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a reader observes of one owned Answer."""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, runtime_checkable
from uuid import UUID

from dlightrag.application.answer.service.contracts import (
    ACTIVITY_FILTERS,
    ACTIVITY_PAGE_DEFAULT_LIMIT,
    ACTIVITY_PAGE_MAX_LIMIT,
    ActivityCounts,
    ActivityFilter,
    ActivityPage,
    AgentTranscriptTail,
    AnswerRunRepository,
    ChildObservation,
)
from dlightrag.application.answer.service.lookup import get_answer_run
from dlightrag.application.answer.service.transcript import (
    masked_store_message,
    project_activity_messages,
    project_timeline_messages,
    public_control_record,
    public_question_record,
    public_search_hit,
    public_transcript_entry_detail,
    public_transcript_message,
    split_terms,
    tool_call_ids,
    without_reasoning,
)
from dlightrag.application.answer.views.child_roster import (
    ChildRosterCursor,
    ChildRosterCursorCodec,
    ChildRosterCursorError,
    ChildRosterPage,
    ChildRosterPageRequest,
    child_result_lineage,
    public_child_status,
)
from dlightrag.application.answer.views.overview import (
    FINDINGS_MAX,
    RunOverview,
    agent_rollups,
    excerpt_of,
    findings_of,
    overview_totals,
    run_usage,
)
from dlightrag.application.answer.views.timeline import (
    MAIN_AGENT,
    RunStepSearch,
    RunTimelinePosition,
    RunTimelineStep,
    agent_identities,
    page_of,
    with_page_content,
)
from dlightrag.application.answer.views.timeline_index import (
    RunTimelineToken,
    TimelineIndex,
    TimelineIndexCache,
)
from dlightrag.engine.agent.skill_protection import ReaderView
from dlightrag.engine.runtime.records import RunRecord


@runtime_checkable
class _DeltaTimelineStepReader(Protocol):
    async def load_run_timeline_steps_delta(
        self,
        *,
        owner_id: str,
        run_id: str,
        after_sequences: Mapping[str, int],
        through_sequences: Mapping[str, int],
    ) -> tuple[Mapping[str, Any], ...]: ...


@dataclass(frozen=True, slots=True)
class StepSearchResult(RunStepSearch):
    """RunStepSearch extended with match-centered snippets and whole-run per-agent hit counts."""

    snippets: Mapping[tuple[str, int], str] = field(default_factory=dict)
    agent_counts: Mapping[str, int] = field(default_factory=dict)


class AnswerObservation:
    """What a reader sees of one owned Answer's agents: its roster, transcripts, overview and searches."""

    def __init__(
        self,
        *,
        store: AnswerRunRepository,
        child_roster_cursor_secret: bytes,
    ) -> None:
        self._store = store
        self._child_roster_codec = ChildRosterCursorCodec(child_roster_cursor_secret)
        # The Run's derived index is built once per Run version here and shared by the overview
        # and the step search; the cache is bounded and disposable, and a page pays for its own
        # content only.
        self._timeline_indexes = TimelineIndexCache()

    async def children(
        self,
        *,
        owner_id: str,
        run_id: str,
        page: ChildRosterPageRequest | None = None,
        reader: ReaderView,
    ) -> ChildRosterPage | None:
        """Return one bounded newest-first child-roster page, or None if unknown."""
        if await get_answer_run(self._store, owner_id=owner_id, run_id=run_id) is None:
            return None
        requested = page or ChildRosterPageRequest()
        if requested.cursor is not None and str(requested.cursor.run_id) != run_id:
            raise ChildRosterCursorError("child-roster cursor belongs to another run")
        result = await self._store.list_child_sessions_page(
            owner_id=owner_id,
            run_id=run_id,
            page=requested,
        )
        next_cursor = None
        if result.has_more:
            if not result.children:
                raise RuntimeError("child-roster store reported more rows after an empty page")
            last = result.children[-1]
            next_cursor = ChildRosterCursor(
                run_id=UUID(run_id),
                created_at=last["created_at"],
                child_session_id=UUID(str(last["child_session_id"])),
            )
        return ChildRosterPage(
            children=tuple(public_child_status(row, reader=reader) for row in result.children),
            next_cursor=next_cursor,
            fetched_rows=result.fetched_rows,
        )

    async def child(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        limit: int = 20,
        with_transcript: bool = True,
        reader: ReaderView,
    ) -> ChildObservation | None:
        """Return one bounded child observation, or None if unknown.

        A caller that reads the transcript by page asks for none here.
        """
        if await get_answer_run(self._store, owner_id=owner_id, run_id=run_id) is None:
            return None
        row = await self._store.load_child_session(
            owner_id=owner_id, run_id=run_id, child_session_id=child_session_id
        )
        if row is None:
            return None
        cap = max(1, min(int(limit), 100))
        transcript = (
            await self._store.load_agent_transcript(
                owner_id=owner_id,
                run_id=run_id,
                session_id=child_session_id,
                limit=cap,
            )
            if with_transcript
            else ()
        )
        controls = await self._store.list_child_controls(
            owner_id=owner_id,
            run_id=run_id,
            child_session_id=child_session_id,
            limit=cap,
        )
        questions = await self._store.list_child_guidance(
            owner_id=owner_id,
            run_id=run_id,
            child_session_id=child_session_id,
            limit=cap,
        )
        child_subjects = await self._tool_subjects(
            owner_id=owner_id, run_id=run_id, messages=transcript
        )
        return ChildObservation(
            run_id=run_id,
            child=public_child_status(row, reader=reader),
            transcript=tuple(
                public_transcript_message(
                    message,
                    tool_subjects=child_subjects,
                    reader=reader,
                )
                for message in transcript
            ),
            controls=tuple(public_control_record(item, reader=reader) for item in controls),
            questions=tuple(public_question_record(item, reader=reader) for item in questions),
            result=child_result_lineage(row, reader=reader),
        )

    async def _tool_subjects(
        self, *, owner_id: str, run_id: str, messages: Sequence[Mapping[str, Any]]
    ) -> Mapping[str, str]:
        """The bounded Tool subjects for one transcript page, joined from the Run's durable events."""
        call_ids = tool_call_ids(messages)
        if not call_ids:
            return {}
        return await self._store.load_tool_subjects(
            owner_id=owner_id, run_id=run_id, call_ids=call_ids
        )

    async def _session_of(
        self,
        *,
        owner_id: str,
        run_id: str,
        record: RunRecord,
        child_session_id: str | None,
    ) -> tuple[str, bool] | None:
        """The Session a transcript request is about, and whether its agent is still working."""
        if child_session_id is None:
            session_id = str(record.request_input().get("agent_session_id") or "")
            return session_id, not record.terminal
        row = await self._store.load_child_session(
            owner_id=owner_id, run_id=run_id, child_session_id=child_session_id
        )
        if row is None:
            return None
        return child_session_id, str(row.get("status") or "") == "running"

    async def _activity_counts(
        self,
        *,
        owner_id: str,
        run_id: str,
        session_id: str,
        running: bool,
    ) -> ActivityCounts | None:
        if not session_id:
            return None
        raw = await self._store.load_agent_transcript_counts(
            owner_id=owner_id, run_id=run_id, session_id=session_id
        )
        tools = int(raw.get("tools") or 0)
        thinking = int(raw.get("thinking") or 0)
        failed_results = int(raw.get("failed_results") or 0)
        tool_results = int(raw.get("tool_results") or 0)
        compaction = int(raw.get("compaction") or 0)
        assistant_steps = int(raw.get("assistant_steps") or 0)
        other_steps = int(raw.get("other_steps") or 0)
        unmatched_failed = max(0, tools - tool_results) if not running else 0
        return ActivityCounts(
            all=tools + assistant_steps + compaction + other_steps,
            tools=tools,
            thinking=thinking,
            failed=failed_results + unmatched_failed,
            compaction=compaction,
        )

    async def activity_page(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str | None = None,
        before: int | None = None,
        limit: int = ACTIVITY_PAGE_DEFAULT_LIMIT,
        since: int | None = None,
        activity_filter: ActivityFilter = "all",
        include_inline_details: bool = True,
        reader: ReaderView,
    ) -> ActivityPage | None:
        """One page of a Run's main Session or of a Child Session, or None if unknown.

        ``before`` reads the page older than a sequence; ``since`` reads the messages written after
        one, oldest first, which is how a reader that already holds a transcript appends to it.
        ``activity_filter`` narrows the page server-side across the agent's entire transcript so
        category tabs reflect global counts and steps rather than only the newest loaded page.
        """
        record = await get_answer_run(self._store, owner_id=owner_id, run_id=run_id)
        if record is None:
            return None
        bound = await self._session_of(
            owner_id=owner_id, run_id=run_id, record=record, child_session_id=child_session_id
        )
        if bound is None:
            return None
        session_id, running = bound
        cap = max(1, min(int(limit), ACTIVITY_PAGE_MAX_LIMIT))
        normalized_filter: ActivityFilter = (
            activity_filter if activity_filter in ACTIVITY_FILTERS else "all"
        )
        delta = since is not None
        if normalized_filter != "all" and session_id:
            messages_tuple, next_before = await self._store.load_agent_transcript_filtered(
                owner_id=owner_id,
                run_id=run_id,
                session_id=session_id,
                activity_filter=normalized_filter,
                limit=cap,
                before=before,
                since=since,
            )
            messages = list(messages_tuple)
        else:
            # One message beyond the page says whether an older page exists.
            fetched = (
                list(
                    await self._store.load_agent_transcript(
                        owner_id=owner_id,
                        run_id=run_id,
                        session_id=session_id,
                        limit=cap + 1,
                        before=before,
                        since=since,
                    )
                )
                if session_id
                else []
            )
            # A page walks back from the newest and states the cursor that reaches the one before it. A
            # delta keeps the oldest of what it found, so a reader asking again from the last message it
            # holds never skips one, and it states no cursor: the older pages are not its business.
            shortened = len(fetched) > cap
            messages = fetched[:cap] if delta else (fetched[1:] if shortened else fetched)
            next_before = None if delta or not shortened else int(messages[0]["sequence"])
        counts = await self._activity_counts(
            owner_id=owner_id, run_id=run_id, session_id=session_id, running=running
        )
        tool_subjects = await self._tool_subjects(
            owner_id=owner_id, run_id=run_id, messages=messages
        )
        # The Inspector draws a step's thinking in its activity pane; this is the one reader
        # surface that states it, masked and bounded at the projection. The gate walks the page's
        # whole text, so the projection runs off the event loop.
        projected = await asyncio.to_thread(
            project_activity_messages,
            messages,
            tool_subjects=tool_subjects,
            reader=reader,
            include_inline_details=include_inline_details,
        )
        return ActivityPage(
            messages=projected,
            next_before=next_before,
            running=running,
            counts=counts,
        )

    async def activity_entry_detail(
        self,
        *,
        owner_id: str,
        run_id: str,
        sequence: int,
        child_session_id: str | None = None,
        reader: ReaderView,
    ) -> dict[str, Any] | None:
        """One entry's full ReaderView-gated detail (masked tool arguments + turn usage)."""
        record = await get_answer_run(self._store, owner_id=owner_id, run_id=run_id)
        if record is None:
            return None
        bound = await self._session_of(
            owner_id=owner_id, run_id=run_id, record=record, child_session_id=child_session_id
        )
        if bound is None:
            return None
        session_id, _running = bound
        if not session_id:
            return None
        entry = await self._store.load_agent_transcript_entry(
            owner_id=owner_id,
            run_id=run_id,
            session_id=session_id,
            sequence=sequence,
        )
        if entry is None:
            return None
        return await asyncio.to_thread(public_transcript_entry_detail, entry, reader=reader)

    async def _timeline_index(self, *, owner_id: str, run_id: str) -> TimelineIndex | None:
        """The Run's whole timeline index, extended incrementally when steps append.

        None when the Run is unknown: the version row is the owner-scoped existence check. Every
        page and the overview read from this one derivation, so they cannot disagree about which
        steps the Run has, and a page costs its own entries rather than the whole Run. On live
        polls where only new steps appended to existing Sessions, only the delta rows
        (``sequence > cached_last_seq``) and their tool subjects are fetched and merged.
        """
        token_row = await self._store.load_run_timeline_token(owner_id=owner_id, run_id=run_id)
        if token_row is None:
            return None
        token = RunTimelineToken.from_store(token_row)
        held = self._timeline_indexes.get(owner_id, run_id, token)
        if held is not None:
            return held

        cached = self._timeline_indexes.peek(owner_id, run_id)
        if cached is not None:
            delta_cursors = cached.delta_cursors_for(token)
            if delta_cursors == {}:
                refreshed = cached.with_token(token)
                self._timeline_indexes.put(owner_id, run_id, refreshed)
                return refreshed
            if delta_cursors is not None and isinstance(self._store, _DeltaTimelineStepReader):
                through_sequences = {
                    session_id: seq
                    for session_id, seq in token.last_sequences
                    if session_id in delta_cursors
                }
                delta_rows = await self._store.load_run_timeline_steps_delta(
                    owner_id=owner_id,
                    run_id=run_id,
                    after_sequences=delta_cursors,
                    through_sequences=through_sequences,
                )
                delta_call_ids = tuple(
                    dict.fromkeys(
                        str(row.get("call_id") or "") for row in delta_rows if row.get("call_id")
                    )
                )
                delta_subjects = (
                    await self._store.load_tool_subjects(
                        owner_id=owner_id,
                        run_id=run_id,
                        call_ids=delta_call_ids,
                    )
                    if delta_call_ids
                    else {}
                )
                merged = cached.apply_delta(
                    token=token,
                    delta_rows=delta_rows,
                    delta_subjects=delta_subjects,
                )
                if merged is not None:
                    self._timeline_indexes.put(owner_id, run_id, merged)
                    return merged

        agents = agent_identities(
            tuple(
                {"child_session_id": child_session_id, "objective": objective}
                for child_session_id, objective in token.roster
            )
        )
        rows = await self._store.load_run_timeline_steps(owner_id=owner_id, run_id=run_id)
        call_ids = tuple(
            dict.fromkeys(str(row.get("call_id") or "") for row in rows if row.get("call_id"))
        )
        subjects = (
            await self._store.load_tool_subjects(
                owner_id=owner_id,
                run_id=run_id,
                call_ids=call_ids,
            )
            if call_ids
            else {}
        )
        index = TimelineIndex.from_rows(
            token=token,
            agents=agents,
            rows=rows,
            subjects=subjects,
        )
        self._timeline_indexes.put(owner_id, run_id, index)
        return index

    @staticmethod
    def _labelled(
        page: Sequence[RunTimelineStep], reader: ReaderView
    ) -> tuple[RunTimelineStep, ...]:
        """The page's steps with each agent's roster label gated for the reader."""
        return tuple(replace(step, agent_label=reader(step.agent_label)) for step in page)

    async def overview(
        self,
        *,
        owner_id: str,
        run_id: str,
        reader: ReaderView,
    ) -> RunOverview | None:
        """One Run's whole-Run overview: its totals, its agents, and its capped findings.

        The read reuses the derived index the step list reads, so the panel's numbers are the same
        facts the steps state, and every number is the whole Run's rather than a page's. Only the
        capped findings' entries are loaded — the excerpt is the one text a finding carries — and
        they are projected through the same reader view every transcript surface applies;
        the roster's labels are gated at emission too, so a Skill root that becomes protected
        reaches a cached label.

        ``usage`` is the Run result's own record and stays None when the record states none; no
        number here is recomputed from the steps. ``version`` is the derived index's, which the
        route turns into the panel's cache validator.

        None when the Run is unknown, so a caller can answer 404.
        """
        record = await get_answer_run(self._store, owner_id=owner_id, run_id=run_id)
        if record is None:
            return None
        index = await self._timeline_index(owner_id=owner_id, run_id=run_id)
        if index is None:
            return None
        agents = tuple(replace(agent, label=reader(agent.label)) for agent in index.agents)
        findings, findings_total = findings_of(index.steps, index.marks, FINDINGS_MAX)
        if findings:
            messages = await self._store.load_timeline_entries(
                owner_id=owner_id,
                run_id=run_id,
                keys=tuple((finding.session_id, finding.sequence) for finding in findings),
            )
            # The same gate the transcript surfaces apply, so a dossier states no more of a
            # protected document than an agent's own page does. A cold read's gate walks the
            # loaded text, so the projection runs off the event loop.
            projected = await asyncio.to_thread(project_timeline_messages, messages, reader=reader)
            # The projection keys a message by its lower-cased Session; a step carries the
            # Session as its row stated it.
            excerpts = {
                key: excerpt_of(message.get("content")) for key, message in projected.items()
            }
            findings = tuple(
                replace(
                    finding,
                    excerpt=excerpts.get((finding.session_id.lower(), finding.sequence), ""),
                )
                for finding in findings
            )
        return RunOverview(
            run_id=run_id,
            totals=overview_totals(index.steps, index.marks),
            agents=agent_rollups(index.steps, index.marks, agents),
            findings=findings,
            findings_total=findings_total,
            usage=run_usage(record.result),
            version=index.version,
        )

    async def search_steps(
        self,
        *,
        owner_id: str,
        run_id: str,
        query: str,
        limit: int,
        before: RunTimelinePosition | None = None,
        reader: ReaderView,
    ) -> RunStepSearch | None:
        """The Run's steps whose messages hold a search's words, as a paged list read.

        The successor of the timeline read's search mode: the same whole-Run transcript search and
        the same merged index, narrowed to the steps the words found. Thinking steps are excluded —
        a search result is the message's actionable step, and a list states no reasoning — so a
        thought never arrives without the turn it produced. ``before`` is the step the previous
        page stopped in front of, so a page is strictly older than it and walks matches newest page
        first, in the merge's order within the page.

        ``matched`` counts the Run's searchable matches, so a page never reads as the whole result;
        the marks are the whole Run's, so a repeated call's other half does not have to be on this
        page for the row to state it. A query with no words in it matches nothing: it is a search
        that read no words, not a request for the Run.

        None when the Run is unknown, so a caller can answer 404.
        """
        index = await self._timeline_index(owner_id=owner_id, run_id=run_id)
        if index is None:
            return None
        words = query.strip()
        terms: tuple[str, ...] = ()
        matched = 0
        match = "all"
        shown: tuple[RunTimelineStep, ...] = ()
        hit_snippets: dict[tuple[str, int], str] = {}
        agent_counts: dict[str, int] = {}
        if words:
            searched = await self.search_traces(
                owner_id=owner_id, run_id=run_id, query=words, reader=reader
            )
            if searched is None:
                return None
            terms, hits, _total, match = searched
            matched_keys: set[tuple[str, int]] = set()
            for hit in hits:
                key = (str(hit.get("agent") or MAIN_AGENT), int(hit["sequence"]))
                matched_keys.add(key)
                raw_snippet = hit.get("snippet")
                if isinstance(raw_snippet, str) and raw_snippet.strip():
                    hit_snippets[key] = raw_snippet
            # Prefer the actionable step (say/answer/tool/instruction/delivery) when a message
            # emits both a thinking step and an actionable step; allow a matching thinking step
            # through when the entry has no other step (e.g. reasoning + tool-call turn).
            non_thinking_keys = {
                (step.agent, step.sequence)
                for step in index.steps
                if step.kind != "thinking" and (step.agent, step.sequence) in matched_keys
            }
            shown = tuple(
                step
                for step in index.steps
                if (step.agent, step.sequence) in matched_keys
                and (
                    step.kind != "thinking" or (step.agent, step.sequence) not in non_thinking_keys
                )
            )
            matched = len(shown)
            for step in shown:
                agent_counts[step.agent] = agent_counts.get(step.agent, 0) + 1
        page, has_older = page_of(shown, limit=limit, before=before, agents=index.agents)
        # The roster's objective is reader text like any other: it is gated at emission, not when
        # the index was built, so a Skill root that becomes protected reaches a cached label too.
        page = self._labelled(page, reader)
        if page:
            messages = await self._store.load_timeline_entries(
                owner_id=owner_id,
                run_id=run_id,
                keys=tuple((step.session_id, step.sequence) for step in page),
            )
            # The same gate the transcript surfaces apply, so a search row states no more than an
            # agent's own page does. A cold page's gate walks the loaded text, so the projection
            # runs off the event loop.
            projected = await asyncio.to_thread(project_timeline_messages, messages, reader=reader)
            page = with_page_content(page, projected)
        page_snippets = {
            (step.agent, step.sequence): hit_snippets[(step.agent, step.sequence)]
            for step in page
            if (step.agent, step.sequence) in hit_snippets
        }
        return StepSearchResult(
            page=page,
            has_older=has_older,
            matched=matched,
            marks=index.marks,
            terms=terms,
            match=match,
            snippets=page_snippets,
            agent_counts=agent_counts,
        )

    async def search_traces(
        self,
        *,
        owner_id: str,
        run_id: str,
        query: str,
        reader: ReaderView,
    ) -> tuple[tuple[str, ...], tuple[Mapping[str, Any], ...], int, str] | None:
        """Every message of every agent of one Run that holds the words of ``query``.

        Oldest first, each carrying the words in their neighbourhood, naming its agent. Answers the
        words the search read (which is what a client marks), the matches, how many the Run holds
        before the per-agent bound shortened the list, and whether the words as written answered or
        the looser pass did. None when the Run is unknown, so a caller can answer 404.
        """
        record = await get_answer_run(self._store, owner_id=owner_id, run_id=run_id)
        if record is None:
            return None
        # The words as written first, then the same characters loose: a reader who typed two
        # Chinese words gets those words, and only if they match nothing does the looser pass run.
        for loose in (False, True):
            terms = split_terms(query, loose=loose)
            if not terms:
                return ((), (), 0, "all")
            found = await self._store.search_run_transcript(
                owner_id=owner_id,
                run_id=run_id,
                terms=terms,
                require_all=not loose,
            )
            if found:
                break
        total = int(found[0].get("total") or len(found)) if found else 0
        return (
            terms,
            tuple(public_search_hit(hit, reader=reader) for hit in found),
            total,
            "any" if loose else "all",
        )

    @property
    def roster_cursors(self) -> ChildRosterCursorCodec:
        """Return the codec the HTTP adapters share for roster cursors."""
        return self._child_roster_codec

    async def transcript_tail(
        self,
        *,
        owner_id: str,
        run_id: str,
        limit: int = 20,
        reader: ReaderView,
    ) -> AgentTranscriptTail | None:
        """Return a bounded transport-neutral transcript projection."""
        record = await get_answer_run(self._store, owner_id=owner_id, run_id=run_id)
        if record is None:
            return None
        request = record.request_input()
        cap = max(1, min(int(limit), 100))
        session_id = str(request.get("agent_session_id") or "")
        if session_id:
            canonical = await self._store.load_agent_transcript(
                owner_id=owner_id,
                run_id=run_id,
                session_id=session_id,
                limit=cap,
                # A conversation's projection is its lane, which spans the Runs that continued it.
                scope="lane",
            )
            if canonical:
                return AgentTranscriptTail(
                    run_id=run_id,
                    status=record.status,
                    messages=tuple(
                        masked_store_message(
                            # A tail states no reasoning: the field is the activity page's alone.
                            without_reasoning(message),
                            reader=reader,
                        )
                        for message in canonical
                    ),
                )
        # A Run whose Session holds none of its turns yet (still queued, or failed
        # before its question was accepted) projects its accepted invocation and
        # final result through the same transport-neutral message shape.
        messages: list[Mapping[str, Any]] = [
            message for message in request.get("history") or () if isinstance(message, Mapping)
        ]
        query = str(request.get("query") or "")
        if query:
            messages.append({"role": "user", "content": query})
        result = record.result or {}
        answer = str(result.get("answer") or "")
        if answer:
            messages.append({"role": "assistant", "content": answer})
        return AgentTranscriptTail(
            run_id=run_id,
            status=record.status,
            messages=tuple(
                masked_store_message(
                    # An accepted invocation's history is a stored message too: no reasoning here.
                    without_reasoning(message),
                    reader=reader,
                )
                for message in messages[-cap:]
            ),
        )
