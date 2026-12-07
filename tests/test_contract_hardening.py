"""Contract-hardening regression suite - intentionally RED until contracts land.

Every case here reproduces a *real* bypass that ``red-team-breaker`` found
against ``src/ai_reviewer/contracts.py``.  The hardened contract must reject
all hostile inputs while still accepting the canonical forms.

The whole module is marked ``hardening`` so the contract gate can run with::

    python3 -m pytest -m "not (tdd_red or hardening)" -q

Nothing here imports implementation helpers: the fixtures are explicit
constants so a future change to ``tests/fixtures/hostile`` cannot silently
weaken this suite.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ai_reviewer.contracts import (
    MAX_SUMMARY_WORDS,
    ClaimVerdict,
    CollectionSummary,
    Evidence,
    ExecutionResult,
    ExecutionStatus,
    GapKind,
    PaperDossier,
    ReportingGap,
    SourceAudit,
    TableParseResult,
    VerdictStatus,
)

pytestmark = pytest.mark.hardening


# ---------------------------------------------------------------------------
# Helpers - valid baseline objects that hostile cases mutate one field at a time
# ---------------------------------------------------------------------------


def make_evidence(**overrides) -> Evidence:
    payload = {
        "quote": "HbA1c increased by 15% in the intervention arm.",
        "citation": "[01_Meigs | pág. 3]",
    }
    payload.update(overrides)
    return Evidence(**payload)


def make_gap(**overrides) -> ReportingGap:
    payload = {
        "kind": GapKind.MISSING_EVIDENCE,
        "description": "the source was not deposited with the paper",
    }
    payload.update(overrides)
    return ReportingGap(**payload)


def make_verdict(**overrides) -> ClaimVerdict:
    payload = {
        "claim_id": "C-01",
        "claim": "HbA1c increased by 15% in the intervention arm.",
        "status": VerdictStatus.VERIFIED,
        "evidence": [make_evidence()],
    }
    payload.update(overrides)
    return ClaimVerdict(**payload)


def make_dossier(summary: str) -> PaperDossier:
    return PaperDossier(paper_id="01_Meigs", summary=summary)


def make_collection(overview: str) -> CollectionSummary:
    return CollectionSummary(
        overview=overview,
        total_papers=0,
        total_claims=0,
        counts={},
    )


def words(count: int, joiner: str = " ") -> str:
    return joiner.join(["word"] * count)


# ---------------------------------------------------------------------------
# A) Citation grammar - only ASCII space, positive ASCII integers, no smuggling
# ---------------------------------------------------------------------------

INVALID_CITATIONS = [
    pytest.param("[P | pág.\n3]", id="newline-instead-of-space"),
    pytest.param("[P | pág.\t3]", id="tab-instead-of-space"),
    pytest.param("[P | pág.\u00a03]", id="nbsp-instead-of-space"),
    pytest.param("[P | pág. 3\u2028]", id="trailing-line-separator"),
    pytest.param("[P | pág. 0]", id="page-zero"),
    pytest.param("[P | table_1.csv:0]", id="line-zero"),
    pytest.param("[P | pág. -1]", id="negative-page"),
    pytest.param("[P | pág. 3, sección  ]", id="blank-section"),
    pytest.param("[P | pág. 3, Figura  ]", id="figure-without-identifier"),
    pytest.param("[P | pág. 3, Tabla 3, Figura 2]", id="table-and-figure"),
    pytest.param("[[P | pág. 3]", id="nested-leading-bracket"),
    pytest.param("[  | pág. 3]", id="empty-paper-id"),
    pytest.param("[P\x00 | pág. 3]", id="nul-in-paper-id"),
    pytest.param("[P\u001b[31m | pág. 3]", id="ansi-escape-in-paper-id"),
    pytest.param("[P | pág. \uff13]", id="fullwidth-digit-page"),
    pytest.param("[P | ../../etc/passwd:1]", id="path-traversal-location"),
    pytest.param("[P | pág. 3]\n", id="trailing-newline"),
    pytest.param("[P | pág. 3] ", id="trailing-space"),
]

VALID_CITATIONS = [
    pytest.param("[01_Meigs | pág. 3]", id="page-only"),
    pytest.param("[01_Meigs | pág. 3, sección Results]", id="page-and-section"),
    pytest.param(
        "[01_Meigs | pág. 12, sección Discussion, Figura 2]",
        id="page-section-figure",
    ),
    pytest.param("[04_Parsons | archivo:línea 42]", id="archivo-linea"),
    pytest.param("[02_Cohen | data/table_3.csv:12]", id="nested-data-path-line"),
    pytest.param("[05_Hostile | table_1.csv:2]", id="flat-table-path-line"),
]


@pytest.mark.parametrize("citation", INVALID_CITATIONS)
def test_citation_smuggling_is_rejected(citation: str) -> None:
    with pytest.raises(ValidationError):
        make_evidence(citation=citation)


@pytest.mark.parametrize("citation", VALID_CITATIONS)
def test_canonical_citations_are_still_accepted(citation: str) -> None:
    assert make_evidence(citation=citation).citation == citation


# ---------------------------------------------------------------------------
# B) 150-word limit - no giant tokens, no hyphen-joined word blobs, no empties
# ---------------------------------------------------------------------------

INVALID_SUMMARIES = [
    pytest.param("x" * 100_000, id="single-100k-char-token"),
    pytest.param("-".join(["word"] * 300), id="300-hyphen-joined-words"),
    pytest.param("", id="empty"),
    pytest.param("   ", id="whitespace-only"),
    pytest.param(words(MAX_SUMMARY_WORDS + 1), id="151-ascii-words"),
]

VALID_SUMMARIES = [
    pytest.param(words(MAX_SUMMARY_WORDS), id="exactly-150-ascii-words"),
    pytest.param(
        words(MAX_SUMMARY_WORDS, joiner="\u00a0"),
        id="exactly-150-nbsp-words",
    ),
]


@pytest.mark.parametrize("summary", INVALID_SUMMARIES)
def test_paper_dossier_rejects_unbounded_summaries(summary: str) -> None:
    with pytest.raises(ValidationError):
        make_dossier(summary)


@pytest.mark.parametrize("summary", VALID_SUMMARIES)
def test_paper_dossier_accepts_summaries_at_the_limit(summary: str) -> None:
    assert make_dossier(summary).summary == summary


@pytest.mark.parametrize("overview", INVALID_SUMMARIES)
def test_collection_overview_rejects_unbounded_summaries(overview: str) -> None:
    with pytest.raises(ValidationError):
        make_collection(overview)


@pytest.mark.parametrize("overview", VALID_SUMMARIES)
def test_collection_overview_accepts_summaries_at_the_limit(overview: str) -> None:
    assert make_collection(overview).overview == overview


# ---------------------------------------------------------------------------
# C) Coherence - whitespace is not evidence, paths are not free-form,
#    tables/executions/audits must explain themselves
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("quote", [" ", "\u00a0"], ids=["space", "nbsp"])
def test_verified_verdict_rejects_whitespace_only_evidence(quote: str) -> None:
    with pytest.raises(ValidationError):
        make_verdict(evidence=[make_evidence(quote=quote)])


@pytest.mark.parametrize("field", ["claim", "claim_id"])
def test_claim_fields_reject_whitespace_only_values(field: str) -> None:
    payload = {
        "claim_id": "C-01",
        "claim": "HbA1c increased by 15% in the intervention arm.",
        "status": VerdictStatus.CANNOT_BE_ASSESSED,
        "reporting_gaps": [make_gap()],
    }
    payload[field] = "   "
    with pytest.raises(ValidationError):
        ClaimVerdict(**payload)


def test_reporting_gap_description_rejects_whitespace_only_text() -> None:
    with pytest.raises(ValidationError):
        make_gap(description="   ")


def test_evidence_source_path_rejects_path_traversal() -> None:
    with pytest.raises(ValidationError):
        make_evidence(source_path="../../etc/passwd")


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param([], id="ok-with-no-rows"),
        pytest.param(
            [{"a": "1"}, {"a": "2", "b": "3"}],
            id="ok-with-misaligned-rows",
        ),
    ],
)
def test_ok_table_rejects_empty_or_misaligned_rows(rows: list[dict[str, str]]) -> None:
    with pytest.raises(ValidationError):
        TableParseResult(status="ok", rows=rows)


def test_collection_rejects_negative_counts() -> None:
    with pytest.raises(ValidationError):
        CollectionSummary(
            overview="ok",
            total_papers=1,
            total_claims=1,
            counts={VerdictStatus.VERIFIED: -1, VerdictStatus.FAILED: 2},
        )


def test_collection_rejects_by_paper_counts_that_do_not_add_up() -> None:
    # ``counts`` balances the global total; only ``by_paper`` is short one
    # verdict, so this isolates the per-paper sum rule.
    with pytest.raises(ValidationError):
        CollectionSummary(
            overview="ok",
            total_papers=1,
            total_claims=2,
            counts={VerdictStatus.VERIFIED: 2},
            by_paper={"p": {VerdictStatus.VERIFIED: 1}},
        )


def test_ok_execution_rejects_nonzero_exit_code() -> None:
    with pytest.raises(ValidationError):
        ExecutionResult(
            status=ExecutionStatus.OK,
            duration_s=0.1,
            exit_code=1,
        )


def test_execution_rejects_non_finite_duration() -> None:
    with pytest.raises(ValidationError):
        ExecutionResult(
            status=ExecutionStatus.OK,
            duration_s=float("inf"),
            exit_code=0,
        )


def test_error_execution_requires_a_reason() -> None:
    with pytest.raises(ValidationError):
        ExecutionResult(
            status=ExecutionStatus.ERROR,
            duration_s=0.1,
            exit_code=1,
            reason="",
        )


@pytest.mark.parametrize(
    "code_files",
    [
        pytest.param([], id="no-code-and-no-gap"),
        pytest.param(["analysis.py"], id="code-but-no-gap"),
    ],
)
def test_source_audit_without_pdf_requires_a_missing_evidence_gap(
    code_files: list[str],
) -> None:
    with pytest.raises(ValidationError):
        SourceAudit(paper_id="p", has_pdf=False, code_files=code_files)


def test_source_audit_rejects_empty_code_file_paths() -> None:
    with pytest.raises(ValidationError):
        SourceAudit(paper_id="p", has_pdf=True, code_files=[""])


# ---------------------------------------------------------------------------
# Positive controls - hardening must not become over-restrictive
# ---------------------------------------------------------------------------


def test_genuine_evidence_and_verdict_are_accepted() -> None:
    verdict = make_verdict()
    assert verdict.status is VerdictStatus.VERIFIED
    assert len(verdict.evidence) == 1


def test_evidence_with_safe_relative_source_path_is_accepted() -> None:
    evidence = make_evidence(source_path="data/table_3.csv")
    assert evidence.source_path == "data/table_3.csv"


def test_valid_reporting_gap_is_accepted() -> None:
    gap = make_gap(description="dataset was not deposited")
    assert gap.description == "dataset was not deposited"


def test_aligned_ok_table_is_accepted() -> None:
    result = TableParseResult(
        status="ok",
        rows=[{"a": "1", "b": "2"}, {"a": "3", "b": "4"}],
    )
    assert len(result.rows) == 2


def test_coherent_collection_summary_is_accepted() -> None:
    summary = CollectionSummary(
        overview="ok",
        total_papers=1,
        total_claims=2,
        counts={VerdictStatus.VERIFIED: 2},
        by_paper={"p": {VerdictStatus.VERIFIED: 2}},
    )
    assert sum(summary.counts.values()) == summary.total_claims


def test_successful_execution_with_zero_exit_code_is_accepted() -> None:
    result = ExecutionResult(
        status=ExecutionStatus.OK,
        duration_s=0.5,
        exit_code=0,
    )
    assert result.status is ExecutionStatus.OK


def test_failed_execution_with_a_reason_is_accepted() -> None:
    result = ExecutionResult(
        status=ExecutionStatus.ERROR,
        duration_s=0.5,
        exit_code=1,
        reason="simulated analysis crash",
    )
    assert result.reason


def test_source_audit_with_pdf_is_accepted() -> None:
    audit = SourceAudit(
        paper_id="p",
        has_pdf=True,
        code_files=["analysis.py"],
        data_files=["data.csv"],
    )
    assert audit.has_code is True


def test_source_audit_without_pdf_but_with_a_gap_is_accepted() -> None:
    audit = SourceAudit(
        paper_id="p",
        has_pdf=False,
        reporting_gaps=[make_gap(kind=GapKind.MISSING_EVIDENCE)],
    )
    assert audit.has_pdf is False
    assert audit.reporting_gaps
