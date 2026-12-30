# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The attempt's delivery ledger: reads, verifier evidence, and the preview an attach carries."""

import pytest

from dlightrag.engine.agent.skill_delivery import (
    ChangedFile,
    DeliveryLedger,
    PageProvenance,
    executes_verifier,
)
from dlightrag.engine.agent.skill_reads import Activation, RequiredRead
from dlightrag.engine.agent.skills import SealedArtifactDeclaration

_LABEL = "Unsealed research memo / 未封存研究备忘"
_SEALED_DECLARATION = SealedArtifactDeclaration(
    name="case.json", gate="scripts/verify_sealed_case.py", unsealed_label=_LABEL
)

_SKILL = "sealed-report"
_VERIFIER = "scripts/validate_model.py"
_GROUNDING = RequiredRead(
    paths=("references/grounding-protocol.md",),
    when="before the first number — identity, as-of, provenance tags, currency, halt conditions",
)


_CARD = "references/grounding-protocol.md"
_DIGEST = "a" * 64


def _activate(ledger: DeliveryLedger, *, digest: str = _DIGEST, skill: str = _SKILL) -> None:
    """The ledger is told what a ``load_skill`` activated, as its settlement states it."""
    ledger.record_call(
        tool_name="load_skill",
        facts=Activation(skill, "builtin", "c" * 64, ((_CARD, digest),), True).facts(),
        failed=False,
    )


def _read(
    ledger: DeliveryLedger,
    path: str,
    *,
    start: int = 1,
    end: int = 10,
    skill: str = _SKILL,
    digest: str = _DIGEST,
) -> None:
    """The ledger is told what a ``read`` of a Skill's file returned, as its settlement states it."""
    ledger.record_call(
        tool_name="read",
        facts={
            "path": f"skills/{skill}/{path}",
            "line_start": start,
            "line_end": end,
            "total_lines": 10,
            "sha256": digest,
        },
        failed=False,
    )


def _ledger(
    *,
    verifier: str | None = _VERIFIER,
    required_reads: tuple[RequiredRead, ...] = (_GROUNDING,),
) -> DeliveryLedger:
    ledger = DeliveryLedger()
    ledger.record_load(
        skill=_SKILL,
        verifier=verifier,
        required_reads=required_reads,
    )
    _activate(ledger)
    return ledger


def test_a_declared_read_the_attempt_did_not_make_is_reported() -> None:
    ledger = _ledger()

    preview = ledger.preview()

    assert preview is not None
    assert preview.skills == (_SKILL,)
    assert [(row.skill, row.paths) for row in preview.missing_reads] == [
        (_SKILL, ("references/grounding-protocol.md",))
    ]
    text = preview.text()
    assert "Delivery record preview" in text
    # The path is the one a model can ``read`` from the workspace root, and the line says what counts.
    assert (
        f"not read: skills/{_SKILL}/references/grounding-protocol.md (declared by {_SKILL}: before "
        "the first number"
    ) in text
    assert "`read` it to its last line, which is the only reading that counts" in text


def test_a_whole_document_read_covers_the_declaration() -> None:
    ledger = _ledger()
    _read(ledger, "references/grounding-protocol.md")

    preview = ledger.preview()

    assert preview is not None
    assert preview.missing_reads == ()


def test_half_a_document_or_a_shell_or_another_tool_is_not_a_read() -> None:
    ledger = _ledger()
    _read(ledger, "references/grounding-protocol.md", end=4)
    ledger.record_execution(
        tool_name="bash",
        command="cat skills/sealed-report/references/grounding-protocol.md",
        failed=False,
    )
    ledger.record_call(tool_name="bash", facts={"path": "skills/sealed-report/x"}, failed=False)

    preview = ledger.preview()

    assert preview is not None and len(preview.missing_reads) == 1
    # The rest of the page, from a read that returned it, closes the gap.
    _read(ledger, "references/grounding-protocol.md", start=5)
    closed = ledger.preview()
    assert closed is not None and closed.missing_reads == ()


def test_a_copy_a_command_changed_is_not_a_read_of_the_skills_card() -> None:
    ledger = _ledger()
    _read(ledger, _CARD, digest="b" * 64)

    preview = ledger.preview()

    assert preview is not None and len(preview.missing_reads) == 1
    _read(ledger, _CARD)
    closed = ledger.preview()
    assert closed is not None and closed.missing_reads == ()


def test_a_read_in_an_earlier_run_of_the_session_covers_the_declaration() -> None:
    ledger = _ledger()
    ledger.restore_session(
        [
            [
                ("tool_end", {"call_id": "c1", "tool_name": "load_skill", "facts": _activated()}),
                ("tool_end", {"call_id": "c2", "tool_name": "read", "facts": _read_facts()}),
            ]
        ]
    )

    preview = ledger.preview()

    assert preview is not None and preview.missing_reads == ()


def test_a_skill_upgraded_since_the_earlier_read_has_it_read_again() -> None:
    ledger = DeliveryLedger()
    ledger.restore_session(
        [[("tool_end", {"call_id": "c2", "tool_name": "read", "facts": _read_facts()})]]
    )
    ledger.record_load(skill=_SKILL, verifier=None, required_reads=(_GROUNDING,))
    _activate(ledger, digest="d" * 64)

    preview = ledger.preview()

    assert preview is not None and len(preview.missing_reads) == 1


def test_files_the_workspace_no_longer_holds_as_the_skill_does_are_named_on_the_preview() -> None:
    ledger = _ledger(verifier=None)
    _read(ledger, _CARD)
    changed = (ChangedFile(_SKILL, _CARD), ChangedFile(_SKILL, "SKILL.md"))

    preview = ledger.preview(changed_files=changed)

    assert preview is not None
    text = preview.text()
    assert f"skills/{_SKILL}/{_CARD}, skills/{_SKILL}/SKILL.md" in text
    assert f"`load_skill` {_SKILL} puts the Skill's own copy back" in text
    assert "a document you had already read to its last line stays read" in text
    # A copy nobody changed says nothing.
    assert ledger.preview_text() == ""


def _activated() -> dict:
    return Activation(_SKILL, "builtin", "c" * 64, ((_CARD, _DIGEST),), True).facts()


def _read_facts() -> dict:
    return {
        "path": f"skills/{_SKILL}/{_CARD}",
        "line_start": 1,
        "line_end": 10,
        "total_lines": 10,
        "sha256": _DIGEST,
    }


def test_a_command_naming_the_verifier_is_evidence_that_it_ran() -> None:
    ledger = _ledger()
    _read(ledger, "references/grounding-protocol.md")
    ledger.record_execution(
        tool_name="bash",
        command="python scripts/validate_model.py case.draft.json --write-audit "
        "--page artifacts/report.html",
        failed=False,
    )

    preview = ledger.preview()

    assert preview is not None
    assert preview.verifiers[0].passed is True
    # Everything the record would report is covered: the preview says nothing.
    assert preview.text() == ""


def test_a_failed_command_naming_the_verifier_is_not_attestation() -> None:
    ledger = _ledger()
    ledger.record_execution(
        tool_name="bash",
        command="python scripts/validate_model.py case.draft.json",
        failed=True,
    )

    preview = ledger.preview()

    assert preview is not None
    assert preview.verifiers[0].failed is True
    text = preview.text()
    assert f"a command naming {_SKILL}'s verifier {_VERIFIER} ran and failed" in text


def test_a_skill_with_no_verifier_and_no_missing_read_has_no_preview_text() -> None:
    ledger = _ledger(verifier=None, required_reads=())
    ledger.record_load(
        skill="interactive-html",
        verifier=None,
        required_reads=(),
    )

    preview = ledger.preview()

    assert preview is not None
    assert preview.verifiers == ()
    assert preview.missing_reads == ()
    assert preview.text() == ""


def test_no_loaded_skill_means_no_preview() -> None:
    assert DeliveryLedger().preview() is None
    assert DeliveryLedger().preview_text() == ""


def test_an_attachment_with_no_loaded_skill_states_the_reader_record() -> None:
    """The reader will meet ``unattested``; the attach and the checkpoint say so while it can be fixed."""
    ledger = DeliveryLedger()

    assert ledger.no_skill_delivery() == ()

    ledger.record_attachment("report.html")
    lines = ledger.no_skill_delivery()

    assert len(lines) == 1
    assert "unattested" in lines[0]
    assert "report.html" in lines[0]
    # A second attach of the same file is the same finding, said once.
    ledger.record_attachment("report.html")
    assert ledger.no_skill_delivery() == lines

    # Once a Skill is loaded, the preview speaks for the delivery and this line is gone.
    ledger.record_load(
        skill=_SKILL,
        verifier=_VERIFIER,
        required_reads=(_GROUNDING,),
    )
    assert ledger.no_skill_delivery() == ()


def test_an_html_page_without_the_toolkit_provenance_is_reported() -> None:
    ledger = _ledger(verifier=None, required_reads=())

    text = ledger.preview_text(page=PageProvenance(file="report.html", toolkit_built=False))

    assert "carries no report-source block" in text
    assert "report.html" in text


def test_an_unreadable_page_is_no_finding() -> None:
    ledger = _ledger(verifier=None, required_reads=())

    assert ledger.preview_text(page=None) == ""


def test_the_preview_carries_the_record_never_a_refusal() -> None:
    text = _ledger().preview_text()

    assert "nothing here is enforced" in text
    assert "withholds nothing" in text


@pytest.mark.parametrize(
    ("command", "runs"),
    [
        ("python3 -u -X utf8 -W ignore scripts/case_validate.py case.json", True),
        ("cd scripts && ./case_validate.py case.json", True),
        ("PYTHONUTF8=1 python case_validate.py case.json", True),
        ("grep -n python scripts/case_validate.py", False),
        ("echo python case_validate.py", False),
        ("cd scripts && grep -n 'def check_' case_validate.py", False),
        ("python scripts/other.py", False),
        ("cp scripts/case_validate.py .", False),
        ("ls artifacts && python3 scripts/case_validate.py x", True),
        ("cp -r kit/scripts . && python3 scripts/case_validate.py x", True),
        ("cd scripts\npython3.14 case_validate.py x", True),
        ("find . -name case_validate.py", False),
        ("chmod +x scripts/case_validate.py", False),
        ("python3 -c \"open('scripts/case_validate.py')\"", False),
        ("python3 scripts/case_validate.py x | tail -20", False),
        ("python3 scripts/case_validate.py x; echo done", False),
        ("python3 scripts/case_validate.py x || true", False),
        ("python3 scripts/case_validate.py x && echo sealed", True),
        ("python3 scripts/case_validate.py.bak x", False),
    ],
)
def test_a_command_runs_the_verifier_by_what_it_starts_with(command: str, runs: bool) -> None:
    assert executes_verifier(command, "scripts/case_validate.py") is runs


def test_a_verifier_passes_by_its_exit_code_and_not_by_what_it_printed() -> None:
    ledger = _ledger()
    command = "python scripts/validate_model.py case.draft.json --write-audit"

    ledger.record_execution(tool_name="bash", command=command, failed=True)
    ledger.record_execution(tool_name="bash", command=command, failed=False)
    preview = ledger.preview()
    assert preview is not None and preview.verifiers[0].passed is True

    unrun = _ledger()
    unrun.record_execution(tool_name="bash", command=f"grep -n check_ {_VERIFIER}", failed=False)
    reading = unrun.preview()
    assert reading is not None and reading.verifiers[0].passed is False
    assert "no command recorded so far" in reading.text()


def test_the_answer_label_follows_the_gate_attestation_not_the_reads_or_the_verifier() -> None:
    """A loaded Skill that declares a sealed artifact labels the answer until its gate attests one."""
    ledger = DeliveryLedger()
    ledger.record_load(
        skill="interactive-html",
        verifier=None,
        required_reads=(),
    )
    other = ledger.preview()
    assert other is not None and other.unsealed_labels == ()  # no declaration, no label

    ledger.record_load(
        skill=_SKILL,
        verifier=_VERIFIER,
        required_reads=(),
        sealed_artifact=_SEALED_DECLARATION,
    )
    loaded = ledger.preview()
    assert loaded is not None
    assert loaded.sealed_skills == (_SKILL,)
    assert loaded.unsealed_labels == (_LABEL,)

    ledger.record_execution(tool_name="bash", command=f"python {_VERIFIER} c.json", failed=False)
    verified = ledger.preview()
    assert verified is not None
    assert verified.unsealed_labels == (_LABEL,)  # a clean verifier run is not a seal

    ledger.record_sealed_attestation(_SKILL, "artifact-case")
    sealed = ledger.preview()
    assert sealed is not None
    assert sealed.unsealed_labels == ()
    assert sealed.sealed_attested == (_SKILL,)


def test_a_seal_the_gate_attested_answers_for_the_verifier_however_its_command_was_written() -> (
    None
):
    """A Run that sealed, attached and was attested was told that its verifier had never run, because the command ended in an
    `echo`: a round more over a long history, for a proof the gate had just read from the file itself."""
    ledger = DeliveryLedger()
    ledger.record_load(
        skill=_SKILL, verifier=_VERIFIER, required_reads=(), sealed_artifact=_SEALED_DECLARATION
    )
    ledger.record_execution(
        tool_name="bash", command=f"python {_VERIFIER} c.json; echo EXIT=$?", failed=False
    )
    before = ledger.preview()
    assert before is not None and "no command recorded so far" in before.text()

    ledger.record_sealed_attestation(_SKILL, "artifact-case")
    after = ledger.preview()
    assert after is not None and after.text() == ""

    ledger.withdraw_attestations({"artifact-case"})
    withdrawn = ledger.preview()
    assert withdrawn is not None and "no command recorded so far" in withdrawn.text()


def test_a_refused_attested_file_takes_the_attestation_back_until_the_gate_attests_again() -> None:
    ledger = DeliveryLedger()
    ledger.record_load(
        skill=_SKILL,
        verifier=_VERIFIER,
        required_reads=(),
        sealed_artifact=_SEALED_DECLARATION,
    )
    ledger.record_sealed_attestation(_SKILL, "artifact-case")
    assert ledger.withdraw_attestations({"artifact-page"}) == ()

    assert ledger.withdraw_attestations({"artifact-case"}) == (_LABEL,)
    # Said again for the answer that settles, whatever is refused by then.
    assert ledger.withdraw_attestations(()) == (_LABEL,)
    withdrawn = ledger.preview()
    assert withdrawn is not None
    assert withdrawn.unsealed_labels == (_LABEL,)

    ledger.record_sealed_attestation(_SKILL, "artifact-case")
    assert ledger.withdraw_attestations(()) == ()


def test_a_gate_refusal_is_a_finding_and_a_later_attestation_supersedes_it() -> None:
    ledger = DeliveryLedger()
    ledger.record_sealed_refusal(
        _SKILL, "case.json", ("the seal does not cover the current bytes",)
    )
    assert (
        ledger.preview() is None
    )  # no Skill was loaded: the preview is not this record's business

    ledger.record_load(
        skill=_SKILL,
        verifier=_VERIFIER,
        required_reads=(),
        sealed_artifact=_SEALED_DECLARATION,
    )
    ledger.record_execution(tool_name="bash", command=f"python {_VERIFIER} c.json", failed=False)
    refused = ledger.preview()
    assert refused is not None
    assert refused.sealed_refused == (
        ("case.json", _SKILL, "the seal does not cover the current bytes"),
    )
    assert refused.unsealed_labels == (_LABEL,)
    assert "gate refused case.json" in refused.text()

    ledger.record_sealed_attestation(_SKILL, "artifact-case")
    repaired = ledger.preview()
    assert repaired is not None
    assert repaired.sealed_refused == ()
    assert repaired.lines() == ()
