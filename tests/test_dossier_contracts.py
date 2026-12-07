"""Hackathon dossier fields and deterministic recommendation rules."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ai_reviewer.contracts import (
    ClaimVerdict,
    CollectionSummary,
    Evidence,
    GapKind,
    PaperDossier,
    Recommendation,
    ReportingGap,
    VerdictStatus,
)
from ai_reviewer.validation import derive_recommendation


def _verdict(status: VerdictStatus, claim_id: str = "C-01") -> ClaimVerdict:
    citation = "[paper_1 | pág. 1]"
    evidence = (
        [Evidence(quote="Observed result in the article.", citation=citation)]
        if status in {VerdictStatus.VERIFIED, VerdictStatus.FAILED}
        else []
    )
    gaps = (
        [ReportingGap(kind=GapKind.MISSING_EVIDENCE, description="source missing")]
        if not evidence
        else []
    )
    return ClaimVerdict(
        claim_id=claim_id,
        claim="The reported result is 15%.",
        status=status,
        evidence=evidence,
        reporting_gaps=gaps,
        confidence=0.8,
    )


@pytest.mark.parametrize(
    "statuses,has_gaps,expected",
    [
        ([VerdictStatus.VERIFIED], False, Recommendation.ACCEPT),
        (
            [VerdictStatus.FAILED, VerdictStatus.VERIFIED],
            False,
            Recommendation.REJECT,
        ),
        (
            [VerdictStatus.FAILED, VerdictStatus.VERIFIED, VerdictStatus.VERIFIED],
            False,
            Recommendation.MAJOR_REVISION,
        ),
        (
            [VerdictStatus.VERIFIED],
            True,
            Recommendation.MINOR_REVISION,
        ),
        (
            [VerdictStatus.CANNOT_BE_ASSESSED],
            False,
            Recommendation.MAJOR_REVISION,
        ),
    ],
)
def test_recommendation_is_deterministic(statuses, has_gaps, expected) -> None:
    verdicts = [
        _verdict(status, f"C-{index:02}")
        for index, status in enumerate(statuses, start=1)
    ]

    recommendation, confidence = derive_recommendation(
        verdicts, has_reporting_gaps=has_gaps
    )

    assert recommendation is expected
    assert confidence == pytest.approx(0.8)


def test_empty_collection_findings_need_canonical_citations() -> None:
    with pytest.raises(ValidationError, match="canonical citation"):
        CollectionSummary(
            overview="No papers reviewed.",
            total_papers=0,
            total_claims=0,
            conflicting_findings=["A conflict was detected."],
        )


def test_paper_gap_channels_must_be_disjoint() -> None:
    gap = ReportingGap(kind=GapKind.MISSING_DATA, description="no dataset")

    with pytest.raises(ValidationError, match="must be disjoint"):
        PaperDossier(
            paper_id="paper_1",
            summary="No claims were assessed.",
            documented_problems=[gap],
            missing_information=[gap],
        )


def test_dossier_numbers_claims_consecutively() -> None:
    with pytest.raises(ValidationError, match="consecutive dossier order"):
        PaperDossier(
            paper_id="paper_1",
            summary="Two claims were assessed.",
            verdicts=[
                _verdict(VerdictStatus.VERIFIED, "C-01").model_copy(
                    update={"number": 1}
                ),
                _verdict(VerdictStatus.VERIFIED, "C-02").model_copy(
                    update={"number": 3}
                ),
            ],
        )
