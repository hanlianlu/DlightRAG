# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Whether a Run read what its Skill says it must read: the rule, on the facts ``read`` records.

``engine/agent/skill_reads.py`` is the one place that says a document was read. These tests pin the
rule against hand-built facts in the shape ``read`` states them on its settlement, and pin that its
progress fact key is the one the Runtime forwards.
"""

from __future__ import annotations

from dlightrag.engine.agent.skill_reads import (
    FACT_KEYS,
    Activation,
    AttachedFile,
    RequiredRead,
    SkillRead,
    SkillRecord,
    activation_from_facts,
    attached_files_from_events,
    documents_read_to_end,
    fact_values,
    missing_required_reads,
    skill_loads_from_events,
    skill_read,
)
from dlightrag.engine.agent.tools.contracts import TOOL_PROGRESS_FACT_KEYS, bounded_tool_facts

_SKILL = "sealed-report"
_DOC = "references/gotchas.md"
_SHA = "a" * 64
_MD = "c" * 64


def _lines(
    start: int,
    end: int,
    total: int,
    *,
    path: str = _DOC,
    skill: str = _SKILL,
    sha: str = _SHA,
) -> SkillRead:
    return SkillRead(skill, path, start, end, total, sha)


def _fact(start: int, end: int, total: int, *, path: str = f"skills/{_SKILL}/{_DOC}") -> dict:
    return {
        "path": path,
        "line_start": start,
        "line_end": end,
        "total_lines": total,
        "sha256": _SHA,
    }


def _activation(
    *, skill: str = _SKILL, sha: str = _SHA, body: bool = True, paths: tuple[str, ...] = (_DOC,)
) -> Activation:
    return Activation(skill, "builtin", _MD, tuple((path, sha) for path in paths), body)


def test_the_fact_keys_are_the_ones_the_runtime_forwards() -> None:
    """Two lists of strings, in two layers that cannot import each other, held together."""
    assert FACT_KEYS == TOOL_PROGRESS_FACT_KEYS


# --- the read rule ------------------------------------------------------------------------------


def test_contiguous_pages_that_reach_the_end_are_a_read() -> None:
    reads = [_lines(1, 40, 100), _lines(41, 90, 100), _lines(91, 100, 100)]
    assert documents_read_to_end(reads, [_activation()]) == {(_SKILL, _DOC)}


def test_the_order_the_pages_arrive_in_does_not_matter_and_overlap_is_harmless() -> None:
    reads = [_lines(50, 100, 100), _lines(1, 60, 100)]
    assert documents_read_to_end(reads, [_activation()]) == {(_SKILL, _DOC)}


def test_a_gap_a_missing_start_or_a_stop_halfway_is_not_a_read() -> None:
    activations = [_activation()]
    assert documents_read_to_end([_lines(1, 40, 100), _lines(50, 100, 100)], activations) == set()
    assert documents_read_to_end([_lines(40, 100, 100)], activations) == frozenset()
    assert documents_read_to_end([_lines(1, 50, 100)], activations) == frozenset()


def test_only_pages_of_the_digest_the_skill_was_activated_with_count() -> None:
    """A card a command changed is another document: reading it, however whole, is no read."""
    edited = "b" * 64
    activations = [_activation()]
    assert documents_read_to_end([_lines(1, 100, 100, sha=edited)], activations) == frozenset()
    # Pages of two digests do not combine either, and the Skill's own whole copy still counts.
    mixed = [_lines(1, 50, 100), _lines(51, 100, 100, sha=edited)]
    assert documents_read_to_end(mixed, activations) == frozenset()
    assert documents_read_to_end([*mixed, _lines(1, 100, 100)], activations) == {(_SKILL, _DOC)}


def test_a_document_the_activation_does_not_name_is_never_a_required_read() -> None:
    other = _lines(1, 10, 10, path="references/other.md")
    assert documents_read_to_end([other], [_activation()]) == frozenset()
    assert documents_read_to_end([_lines(1, 10, 10)], []) == frozenset()


def test_a_file_of_no_lines_is_read_by_any_read_of_it_and_the_same_path_in_two_skills_is_two() -> (
    None
):
    assert documents_read_to_end([_lines(1, 0, 0)], [_activation()]) == {(_SKILL, _DOC)}
    reads = [_lines(1, 100, 100, skill="a"), _lines(1, 50, 100, skill="b")]
    activations = [_activation(skill="a"), _activation(skill="b")]
    assert documents_read_to_end(reads, activations) == {("a", _DOC)}


# --- the activation fact ------------------------------------------------------------------------


def test_an_activation_is_stated_as_facts_a_result_can_keep_and_read_back_whole() -> None:
    activation = _activation(paths=("references/a.md", "references/b.md"))
    stated = bounded_tool_facts(activation.facts())
    assert stated == activation.facts()
    assert activation_from_facts(stated or {}) == activation


def test_a_damaged_or_absent_activation_is_none() -> None:
    good = _activation().facts()
    assert activation_from_facts({}) is None
    for damaged in (
        {**good, "skill": ""},
        {**good, "skill_md": "abc"},
        {**good, "required": {_DOC: "abc"}},
        {**good, "required": [_DOC]},
        {**good, "body": "yes"},
        {k: v for k, v in good.items() if k != "tier"},
    ):
        assert activation_from_facts(damaged) is None, damaged


# --- the Session's record ----------------------------------------------------------------------


def test_a_read_in_an_earlier_run_counts_until_the_skill_is_activated_with_another_text() -> None:
    record = SkillRecord()
    record.activate(_activation())
    record.add_read(_lines(1, 100, 100))
    assert record.read_to_end() == {(_SKILL, _DOC)}

    # The Skill was upgraded: the card has another digest now, and the earlier read is of the old one.
    record.activate(_activation(sha="d" * 64))
    assert record.read_to_end() == frozenset()
    record.add_read(_lines(1, 100, 100, sha="d" * 64))
    assert record.read_to_end() == {(_SKILL, _DOC)}


def test_the_record_is_built_from_the_events_of_each_run_in_the_order_the_runs_came() -> None:
    first = [
        *_call("c1", "load_skill", _SKILL, facts=_activation().facts()),
        *_call("c2", "read", f"skills/{_SKILL}", facts=_fact(1, 60, 100)),
    ]
    second = [
        # The same call id as the first Run's: a call id is unique inside its Run only.
        *_call("c1", "read", f"skills/{_SKILL}", facts=_fact(61, 100, 100)),
        *_call("c2", "load_skill", _SKILL, facts=_activation().facts()),
    ]
    record = SkillRecord()
    record.record_run(first)
    assert record.read_to_end() == frozenset()
    record.record_run(second)
    assert record.read_to_end() == {(_SKILL, _DOC)}


def test_a_failed_call_and_a_page_the_runtime_cut_are_no_read_and_no_activation() -> None:
    record = SkillRecord()
    record.record_run(
        [
            *_call("c1", "load_skill", _SKILL, facts=_activation().facts()),
            *_call("c2", "read", "x", outcome="failed", facts=_fact(1, 100, 100)),
        ]
    )
    assert record.read_to_end() == frozenset()
    record.record_run(
        [*_call("c3", "read", "x", observed_truncated=True, facts=_fact(1, 100, 100))]
    )
    assert record.read_to_end() == frozenset()
    record.record_run([*_call("c4", "read", "x", facts=_fact(1, 100, 100))])
    assert record.read_to_end() == {(_SKILL, _DOC)}

    refused = SkillRecord()
    refused.record_run(
        [*_call("c1", "load_skill", _SKILL, outcome="failed", facts=_activation().facts())]
    )
    assert refused.activation(_SKILL) is None


def test_a_skill_md_is_shown_once_a_load_that_handed_it_over_is_the_sessions_own() -> None:
    record = SkillRecord()
    # A Child's load handed the Child the page, not the Session's own model.
    record.record_run(
        [*_call("c1", "load_skill", _SKILL, child_session_id="s9", facts=_activation().facts())]
    )
    assert record.shown == set()
    # A load whose settlement was cut to the model's residual showed it a prefix only.
    record.record_run(
        [*_call("c2", "load_skill", _SKILL, observed_truncated=True, facts=_activation().facts())]
    )
    assert record.shown == set()
    # A load that only listed the files handed over no page.
    record.record_run([*_call("c3", "load_skill", _SKILL, facts=_activation(body=False).facts())])
    assert record.shown == set()
    record.record_run([*_call("c4", "load_skill", _SKILL, facts=_activation().facts())])
    assert record.shown == {(_SKILL, _MD)}


def test_copying_a_record_leaves_the_original_alone() -> None:
    record = SkillRecord()
    record.activate(_activation())
    duplicate = record.copy()
    duplicate.add_read(_lines(1, 100, 100))
    duplicate.activate(_activation(skill="other"))
    assert record.read_to_end() == frozenset()
    assert record.activation("other") is None
    assert duplicate.read_to_end() == {(_SKILL, _DOC)}


def test_the_event_keys_a_record_reads_are_collected_and_no_others() -> None:
    values = fact_values(
        {
            "call_id": "c1",
            "observed_truncated": True,
            "child_session_id": "s1",
            "facts": {**_fact(1, 2, 2), **_activation().facts(), "query": "x"},
        }
    )
    assert values["observed_truncated"] is True and values["child_session_id"] == "s1"
    assert "query" not in values and "call_id" not in values
    assert values["required"] == {_DOC: _SHA}


# --- one call's fact ----------------------------------------------------------------------------


def test_a_read_of_a_skill_file_is_a_read_of_that_skill_by_its_own_path() -> None:
    assert skill_read(_fact(1, 40, 100)) == _lines(1, 40, 100)
    assert skill_read(_fact(1, 40, 100, path=f"skills/{_SKILL}/a/b/c.md")) == _lines(
        1, 40, 100, path="a/b/c.md"
    )


def test_a_read_of_anything_else_is_no_skill_read() -> None:
    for path in ("notes/a.md", "src/skills/x/y.md", f"skills/{_SKILL}", "skills", "skills//a.md"):
        assert skill_read(_fact(1, 40, 100, path=path)) is None, path
    assert skill_read({}) is None


def test_a_fact_that_is_damaged_is_never_credited() -> None:
    damaged = [
        {**_fact(1, 40, 100), "line_end": 101},  # past the file
        {**_fact(1, 40, 100), "line_start": 0},
        {**_fact(1, 40, 100), "line_start": 103},
        {**_fact(1, 40, 100), "line_end": True},  # a bool is not a line
        {**_fact(1, 40, 100), "total_lines": "100"},
        {**_fact(1, 40, 100), "sha256": "abc"},
        {k: v for k, v in _fact(1, 40, 100).items() if k != "sha256"},
    ]
    for facts in damaged:
        assert skill_read(facts) is None, facts


# --- a Run's events -----------------------------------------------------------------------------


def _call(call_id: str, tool: str, label: str = "", *, outcome: str = "succeeded", **end):
    base = {"call_id": call_id, "tool_name": tool}
    return [
        ("tool_start", dict(base)),
        ("tool_progress", {**base, **({"object_label": label} if label else {})}),
        ("tool_end", {**base, "outcome": outcome, **end}),
    ]


def test_events_merge_into_one_load_record_per_load_skill_call_in_call_order() -> None:
    events = [
        *_call("c1", "load_skill", _SKILL),
        *_call("c2", "bash", "ls"),
        *_call("c3", "load_skill", "interactive-html"),
        *_call("c4", "load_skill", _SKILL, outcome="failed"),
    ]

    calls = skill_loads_from_events(events)

    assert [(call.call_id, call.skill, call.outcome) for call in calls] == [
        ("c1", _SKILL, "succeeded"),
        ("c3", "interactive-html", "succeeded"),
        ("c4", _SKILL, "failed"),
    ]


# --- what was declared and not read --------------------------------------------------------------


def test_an_any_of_entry_is_satisfied_by_reading_any_one_of_its_paths() -> None:
    entry = RequiredRead(paths=("references/a.html", "references/b.html"), when="before writing")
    read = frozenset({(_SKILL, "references/b.html")})

    assert missing_required_reads({_SKILL: [entry]}, [_SKILL], read) == ()
    assert missing_required_reads({_SKILL: [entry]}, [_SKILL], frozenset()) == ((_SKILL, entry),)


def test_only_loaded_skills_are_held_to_their_declarations_once_each_in_load_order() -> None:
    one = RequiredRead(paths=("references/one.md",), when="first")
    two = RequiredRead(paths=("references/two.md",), when="second")
    declared = {"alpha": [one], "beta": [two], "never-loaded": [one]}

    assert missing_required_reads(
        declared, ["beta", "alpha", "beta", "undeclared"], frozenset()
    ) == (
        ("beta", two),
        ("alpha", one),
    )


def test_a_path_read_in_another_skill_does_not_satisfy_this_one() -> None:
    entry = RequiredRead(paths=(_DOC,), when="always")
    assert missing_required_reads({_SKILL: [entry]}, [_SKILL], frozenset({("other", _DOC)})) == (
        (_SKILL, entry),
    )


def test_a_failed_attach_call_records_no_file() -> None:
    def call(call_id: str, outcome: str, digest: str) -> list[tuple[str, dict[str, object]]]:
        base = {"call_id": call_id, "tool_name": "attach_artifact"}
        return [
            ("tool_progress", {**base, "attached_file": "artifact-a", "attached_digest": digest}),
            ("tool_end", {**base, "outcome": outcome}),
        ]

    events = [*call("c1", "succeeded", _SHA), *call("c2", "failed", _MD)]

    assert attached_files_from_events(events) == (AttachedFile("artifact-a", _SHA),)
