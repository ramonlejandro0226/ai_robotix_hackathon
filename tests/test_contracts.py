"""Contract tests - these must stay GREEN.

They pin the Pydantic schemas that every downstream artefact has to satisfy.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ai_reviewer.contracts import (
    MAX_SUMMARY_WORDS,
    ClaimVerdict,
    CollectionSummary,
    Evidence,
    GapKind,
    PaperDossier,
    ReportingGap,
    VerdictStatus,
    count_words,
)

VALID_CITATIONS = [
    "[01_Meigs | pág. 3]",
    "[01_Meigs | pág. 3, sección Results]",
    "[01_Meigs | pág. 3, sección Results, Tabla 3]",
    "[01_Meigs | pág. 12, sección Discussion, Figura 2]",
    "[04_Parsons | archivo:línea 42]",
    "[02_Cohen | data/table_3.csv:12]",
]

INVALID_CITATIONS = [
    "[Meigs | pag 10]",
    "[Meigs | pág. tres]",
    "Meigs | pág. 10",
    "[Meigs] pág. 10",
    "[Meigs | ]",
    "pág. 10",
    "[Meigs | pág. 10] extra text",
]


def make_evidence(**overrides) -> Evidence:
    payload = {"quote": "HbA1c increased by 15%.", "citation": "[01_Meigs | pág. 3]"}
    payload.update(overrides)
    return Evidence(**payload)


def make_gap(**overrides) -> ReportingGap:
    payload = {"kind": GapKind.MISSING_DATA, "description": "dataset was not deposited"}
    payload.update(overrides)
    return ReportingGap(**payload)


def make_verdict(**overrides) -> ClaimVerdict:
    payload = {
        "claim_id": "C-01",
        "claim": "HbA1c increased by 15%.",
        "status": VerdictStatus.VERIFIED,
        "evidence": [make_evidence()],
    }
    payload.update(overrides)
    return ClaimVerdict(**payload)


def summary_of(words: int) -> str:
    return " ".join(["word"] * words)


@pytest.mark.parametrize("citation", VALID_CITATIONS)
def test_valid_citations_are_accepted(citation: str) -> None:
    assert make_evidence(citation=citation).citation == citation


@pytest.mark.parametrize("citation", INVALID_CITATIONS)
def test_invalid_citations_are_rejected(citation: str) -> None:
    with pytest.raises(ValidationError):
        make_evidence(citation=citation)


def test_evidence_forbids_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        Evidence(quote="x", citation="[01_Meigs | pág. 3]", confidence=0.9)


def test_verified_requires_evidence() -> None:
    with pytest.raises(ValidationError, match="requires at least one Evidence"):
        ClaimVerdict(
            claim_id="C-01", claim="x", status=VerdictStatus.VERIFIED, evidence=[]
        )


def test_failed_requires_evidence() -> None:
    with pytest.raises(ValidationError, match="requires at least one Evidence"):
        ClaimVerdict(claim_id="C-01", claim="x", status=VerdictStatus.FAILED)


def test_cannot_be_assessed_requires_a_reporting_gap() -> None:
    with pytest.raises(ValidationError, match="requires at least one ReportingGap"):
        ClaimVerdict(
            claim_id="C-01", claim="x", status=VerdictStatus.CANNOT_BE_ASSESSED
        )


def test_cannot_be_assessed_rejects_evidence() -> None:
    with pytest.raises(ValidationError, match="must not carry evidence"):
        ClaimVerdict(
            claim_id="C-01",
            claim="x",
            status=VerdictStatus.CANNOT_BE_ASSESSED,
            evidence=[make_evidence()],
            reporting_gaps=[make_gap()],
        )


def test_inconclusive_and_not_runnable_need_gaps() -> None:
    for status in (VerdictStatus.INCONCLUSIVE, VerdictStatus.NOT_RUNNABLE):
        with pytest.raises(ValidationError, match="requires at least one ReportingGap"):
            ClaimVerdict(claim_id="C-01", claim="x", status=status)


def test_reporting_gaps_are_a_separate_field_from_evidence() -> None:
    verdict = ClaimVerdict(
        claim_id="C-01",
        claim="x",
        status=VerdictStatus.CANNOT_BE_ASSESSED,
        reporting_gaps=[make_gap()],
    )
    assert verdict.evidence == []
    assert "reporting_gaps" in ClaimVerdict.model_fields
    assert "reporting_gaps" not in Evidence.model_fields


def test_paper_summary_at_limit_is_accepted() -> None:
    dossier = PaperDossier(paper_id="p", summary=summary_of(MAX_SUMMARY_WORDS))
    assert count_words(dossier.summary) == MAX_SUMMARY_WORDS


def test_paper_summary_over_limit_is_rejected() -> None:
    with pytest.raises(ValidationError, match=str(MAX_SUMMARY_WORDS)):
        PaperDossier(paper_id="p", summary=summary_of(MAX_SUMMARY_WORDS + 1))


def test_collection_overview_over_limit_is_rejected() -> None:
    with pytest.raises(ValidationError, match=str(MAX_SUMMARY_WORDS)):
        CollectionSummary(
            overview=summary_of(MAX_SUMMARY_WORDS + 1),
            total_papers=0,
            total_claims=0,
        )


def test_collection_counts_must_add_up_to_total_claims() -> None:
    with pytest.raises(ValidationError, match="add up"):
        CollectionSummary(
            overview="ok",
            total_papers=1,
            total_claims=3,
            counts={VerdictStatus.VERIFIED: 1, VerdictStatus.FAILED: 1},
        )


def test_dossier_survives_json_roundtrip() -> None:
    dossier = PaperDossier(
        paper_id="01_Meigs",
        summary="One claim was verified.",
        verdicts=[make_verdict()],
        reporting_gaps=[make_gap()],
    )
    payload = dossier.model_dump(mode="json")
    assert PaperDossier.model_validate(payload) == dossier
