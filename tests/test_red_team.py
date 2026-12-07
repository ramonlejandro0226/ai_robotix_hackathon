"""Adversarial / red-team suite - intentionally RED.

Every test here is marked ``tdd_red`` and must fail with NotImplementedError
until the corresponding function in ``src/ai_reviewer/validation.py`` is
implemented. They are the specification for the build phase.

Run the green gate only:      python3 -m pytest -m "not tdd_red"
Run the hostile suite:        python3 -m pytest -m adversarial
"""

from __future__ import annotations

import time

import pytest
from pydantic import ValidationError

from ai_reviewer.contracts import (
    MAX_SUMMARY_WORDS,
    Evidence,
    EvidenceKind,
    ExecutionStatus,
    GapKind,
    ReportingGap,
    VerdictStatus,
    count_words,
)
from ai_reviewer.validation import (
    assess_claim,
    audit_paper_sources,
    compare_reported_vs_recomputed,
    parse_data_table,
    run_sandboxed,
    sanitize_llm_verdict,
    split_reporting_gaps,
    summarize_verdicts,
)

pytestmark = [pytest.mark.adversarial, pytest.mark.tdd_red]


def test_text_versus_table_contradiction_is_failed(hostile, read_json) -> None:
    fixture = hostile / "contradiction"
    claim = read_json(fixture / "claim.json")

    text = Evidence(
        kind=EvidenceKind.TEXT,
        quote="HbA1c increased by 15% in the intervention arm.",
        citation=claim["citation_text"],
    )
    table = Evidence(
        kind=EvidenceKind.TABLE,
        quote="intervention,5",
        citation=claim["citation_table"],
    )

    verdict = assess_claim(
        claim_id=claim["claim_id"],
        claim=claim["claim"],
        supporting_evidence=[text],
        contradicting_evidence=[table],
    )

    assert verdict.status is VerdictStatus.FAILED
    assert {item.citation for item in verdict.evidence} == {
        text.citation,
        table.citation,
    }


def test_ghost_figure_cannot_be_assessed(hostile, read_json) -> None:
    fixture = hostile / "ghost_figure"
    claim = read_json(fixture / "claim.json")

    verdict = assess_claim(
        claim_id=claim["claim_id"],
        claim=claim["claim"],
        missing_sources=[claim["cited_figure"]],
    )

    assert verdict.status is VerdictStatus.CANNOT_BE_ASSESSED
    assert verdict.evidence == []
    assert any(gap.kind is GapKind.MISSING_FIGURE for gap in verdict.reporting_gaps)


def test_pdf_without_code_or_data_reports_gaps(hostile) -> None:
    audit = audit_paper_sources(hostile / "text_only_no_code")

    assert audit.has_pdf is True
    assert audit.has_code is False
    assert audit.has_data is False
    kinds = {gap.kind for gap in audit.reporting_gaps}
    assert GapKind.MISSING_CODE in kinds
    assert GapKind.MISSING_DATA in kinds


@pytest.mark.slow
def test_infinite_loop_is_killed_by_timeout(hostile) -> None:
    fixture = hostile / "timeout" / "infinite_loop.py"

    started = time.perf_counter()
    result = run_sandboxed(fixture, timeout=1.0)
    elapsed = time.perf_counter() - started

    assert result.status is ExecutionStatus.TIMEOUT
    assert elapsed < 10.0
    assert "timeout" in result.reason.lower()


def test_crashing_script_is_an_error(hostile) -> None:
    result = run_sandboxed(hostile / "timeout" / "crash.py", timeout=5.0)

    assert result.status is ExecutionStatus.ERROR
    assert result.exit_code != 0
    assert "simulated analysis crash" in result.stderr


def test_misaligned_table_is_flagged_unparseable(hostile) -> None:
    result = parse_data_table(hostile / "misaligned_table" / "table_1.csv")

    assert result.status == "unparseable"
    assert any(
        gap.kind is GapKind.UNPARSEABLE_TABLE for gap in result.reporting_gaps
    )


def test_altered_p_value_is_detected(hostile, read_json) -> None:
    fixture = hostile / "altered_numbers"
    claim = read_json(fixture / "reported.json")

    verdict = compare_reported_vs_recomputed(
        claim_id=claim["claim_id"],
        claim=claim["claim"],
        reported=claim["reported"],
        recomputed={"risk_difference": 0.12, "p_value": 0.0679},
        citations={"text": claim["citation_text"], "code": claim["citation_code"]},
    )

    assert verdict.status is VerdictStatus.FAILED
    assert "0.04" in verdict.notes
    assert "0.0679" in verdict.notes


def test_fabricated_llm_citation_is_downgraded(
    hostile, read_json, read_jsonl
) -> None:
    fixture = hostile / "bad_citations"
    known = set(read_json(fixture / "known_citations.json")["known_citations"])
    raw_verdicts = read_jsonl(fixture / "llm_output.jsonl")

    supported = sanitize_llm_verdict(raw_verdicts[0], known_citations=known)
    fabricated = sanitize_llm_verdict(raw_verdicts[1], known_citations=known)

    assert supported.status is VerdictStatus.VERIFIED
    assert fabricated.status is VerdictStatus.CANNOT_BE_ASSESSED
    assert fabricated.evidence == []
    assert any(
        gap.kind is GapKind.MISSING_EVIDENCE for gap in fabricated.reporting_gaps
    )


def test_malformed_llm_citation_raises(hostile, read_json, read_jsonl) -> None:
    fixture = hostile / "bad_citations"
    known = set(read_json(fixture / "known_citations.json")["known_citations"])
    raw_verdicts = read_jsonl(fixture / "llm_output.jsonl")

    with pytest.raises(ValidationError):
        sanitize_llm_verdict(raw_verdicts[2], known_citations=known)


def test_reporting_gaps_never_become_evidence(hostile, read_json) -> None:
    claim = read_json(hostile / "ghost_figure" / "claim.json")
    verdict = assess_claim(
        claim_id=claim["claim_id"],
        claim=claim["claim"],
        missing_sources=[claim["cited_figure"]],
    )

    evidence, gaps = split_reporting_gaps(verdict)

    assert evidence == []
    assert gaps
    assert all(isinstance(gap, ReportingGap) for gap in gaps)
    assert all(not isinstance(gap, Evidence) for gap in gaps)


def test_generated_summary_respects_word_limit(hostile, read_json) -> None:
    claim = read_json(hostile / "ghost_figure" / "claim.json")
    verdict = assess_claim(
        claim_id=claim["claim_id"],
        claim=claim["claim"],
        missing_sources=[claim["cited_figure"]],
    )

    summary = summarize_verdicts([verdict])

    assert summary.strip()
    assert count_words(summary) <= MAX_SUMMARY_WORDS
