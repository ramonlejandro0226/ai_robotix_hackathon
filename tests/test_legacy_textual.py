"""Phase-2 regression tests for the legacy textual verification channel.

Pinned bugs:

* ``verify_claims()`` raised ``NameError`` because it called
  ``validate_citation_format()`` without importing it.
* ``textual_verifier`` defined a broken local ``PROMPT_VERDICT`` that
  shadowed ``reviewer_ai.llm.provider.PROMPT_VERDICT``.
* ``_build_evidence_context()`` used an arbitrary ``1 <= page <= 100`` bound
  and a silent ``raw_text[:2000]`` fallback; it now returns
  ``(context, truncated)`` bounded by ``EVIDENCE_CONTEXT_MAX_CHARS``.
* Verdicts carried no ``claim_id`` / ``channel`` and a fabricated citation.
* ``claim_extractor`` was missing ``import json`` and silently truncated the
  paper at 8000 characters.

Every LLM call is mocked (``unittest.mock.patch``): no network traffic.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from ai_reviewer.contracts import GapKind, ReportingGap
from reviewer_ai.core.citations import validate_citation_format
from reviewer_ai.core.models import Claim, Paper
import reviewer_ai.llm.provider as provider_module
import reviewer_ai.verification.claim_extractor as extractor_module
import reviewer_ai.verification.textual_verifier as textual_module
from reviewer_ai.verification.claim_extractor import (
    CLAIM_EXTRACT_BUDGET_CHARS,
    extract_claims,
)
from reviewer_ai.verification.textual_verifier import (
    EVIDENCE_CONTEXT_MAX_CHARS,
    _build_evidence_context,
    verify_claims,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _paper(raw_text: str, paper_id: str = "01_Meigs") -> Paper:
    return Paper(
        paper_id=paper_id,
        path=Path("."),
        pdf_path=Path("paper.pdf"),
        raw_text=raw_text,
    )


def _verdict_payload(**overrides) -> str:
    payload = {
        "status": "verified",
        "confidence": 0.9,
        "evidence": "La evidencia respalda la afirmación.",
        "citation": "[01_Meigs | pág. 3]",
        "notes": "",
    }
    payload.update(overrides)
    return json.dumps(payload)


def _kinds(verdict) -> list:
    return [gap.kind for gap in verdict.reporting_gaps]


# ---------------------------------------------------------------------------
# verify_claims: valid LLM verdict -> claim_id, channel, valid citation
# ---------------------------------------------------------------------------


def test_verify_claims_sets_claim_id_channel_and_valid_citation() -> None:
    paper = _paper("\n--- PAGE 3 ---\nResults: HbA1c rose 15%.\n")
    claim = Claim(
        claim_id="C-07",
        text="HbA1c rose 15%",
        page=3,
        section="Results",
    )

    with patch.object(
        textual_module, "chat_completion", return_value=_verdict_payload()
    ) as mock_call:
        verdicts = verify_claims(paper, [claim], "openai", "gpt-4o-mini")

    assert len(verdicts) == 1
    verdict = verdicts[0]
    assert verdict.claim_id == "C-07"
    assert verdict.channel == "textual"
    assert verdict.status == "verified"
    assert verdict.confidence == 0.9
    # The citation the LLM returned satisfies the contract grammar...
    assert validate_citation_format(verdict.citation)
    assert verdict.citation == "[01_Meigs | pág. 3]"
    # ...and the LLM was actually called (still mock-friendly).
    assert mock_call.call_count == 1
    # No truncation -> no gap on a small paper.
    assert verdict.reporting_gaps == []


def test_verify_claims_falls_back_to_claim_location_when_llm_fails() -> None:
    """LLM down -> citation comes from the claim's own location, never invented."""
    paper = _paper("\n--- PAGE 3 ---\nResults: HbA1c rose 15%.\n")
    claim = Claim(
        claim_id="C-01",
        text="HbA1c rose 15%",
        page=3,
        section="Results",
        figure="2",
    )

    with patch.object(
        textual_module,
        "chat_completion",
        side_effect=RuntimeError("network down"),
    ):
        verdicts = verify_claims(paper, [claim], "openai", "gpt-4o-mini")

    verdict = verdicts[0]
    assert verdict.status == "inconclusive"
    # make_paper_citation() with the claim's page/section/figure.
    assert verdict.citation == "[01_Meigs | pág. 3, sección Results, Figura 2]"
    assert validate_citation_format(verdict.citation)
    assert "network down" in verdict.evidence.text
    assert GapKind.MISSING_EVIDENCE in _kinds(verdict)


# ---------------------------------------------------------------------------
# Fabricated / malformed LLM citations are never kept
# ---------------------------------------------------------------------------


def test_fabricated_llm_citation_is_rejected_not_repaired() -> None:
    paper = _paper("\n--- PAGE 3 ---\nResults: HbA1c rose 15%.\n")
    claim = Claim(claim_id="C-01", text="HbA1c rose 15%", page=3, section="Results")

    fabricated = "[01_Meigs | pág. 3 | sección Results]"  # legacy pipe format
    assert not validate_citation_format(fabricated)

    with patch.object(
        textual_module,
        "chat_completion",
        return_value=_verdict_payload(citation=fabricated),
    ):
        verdicts = verify_claims(paper, [claim], "openai", "gpt-4o-mini")

    verdict = verdicts[0]
    # Not the fabricated string, and not an invented page either: the claim's
    # own traceable location.
    assert verdict.citation == claim.trace_citation(paper.paper_id)
    assert verdict.citation == "[01_Meigs | pág. 3, sección Results]"
    assert validate_citation_format(verdict.citation)
    assert GapKind.MISSING_EVIDENCE in _kinds(verdict)
    rejected = [
        gap for gap in verdict.reporting_gaps if gap.kind == GapKind.MISSING_EVIDENCE
    ]
    assert rejected and fabricated in rejected[0].description


def test_rejected_citation_without_claim_location_yields_empty_citation() -> None:
    """No location on the claim -> citation stays "" (honest) + gap."""
    paper = _paper("\n--- PAGE 1 ---\nSome text.\n")
    claim = Claim(claim_id="C-02", text="Some claim without a page")
    assert claim.trace_citation(paper.paper_id) == ""

    with patch.object(
        textual_module,
        "chat_completion",
        return_value=_verdict_payload(citation="sin formato valido"),
    ):
        verdicts = verify_claims(paper, [claim], "openai", "gpt-4o-mini")

    verdict = verdicts[0]
    assert verdict.citation == ""
    assert not validate_citation_format(verdict.citation)
    assert GapKind.MISSING_EVIDENCE in _kinds(verdict)


def test_truncated_evidence_context_records_truncated_text_gap() -> None:
    """A context cut to the budget must surface a TRUNCATED_TEXT gap."""
    raw_text = "\n--- PAGE 1 ---\n" + ("palabra de relleno " * 500) + "\n"
    paper = _paper(raw_text)
    claim = Claim(claim_id="C-09", text="afirmación", page=1)

    context, truncated = _build_evidence_context(paper, claim)
    assert truncated is True

    with patch.object(
        textual_module, "chat_completion", return_value=_verdict_payload()
    ):
        verdicts = verify_claims(paper, [claim], "openai", "gpt-4o-mini")

    verdict = verdicts[0]
    assert GapKind.TRUNCATED_TEXT in _kinds(verdict)
    assert all(isinstance(gap, ReportingGap) for gap in verdict.reporting_gaps)
    assert len(context) <= EVIDENCE_CONTEXT_MAX_CHARS


# ---------------------------------------------------------------------------
# Single prompt: no local shadow of provider.PROMPT_VERDICT
# ---------------------------------------------------------------------------


def test_local_prompt_shadow_is_gone() -> None:
    assert textual_module.PROMPT_VERDICT is provider_module.PROMPT_VERDICT
    assert textual_module.PROMPT_VERDICT is not None
    assert "{{evidence_text}}" in textual_module.PROMPT_VERDICT


# ---------------------------------------------------------------------------
# _build_evidence_context: deterministic page chunks, documented budget
# ---------------------------------------------------------------------------


def test_evidence_context_small_paper_is_not_truncated() -> None:
    raw_text = (
        "\n--- PAGE 1 ---\nAbstract: short intro.\n"
        "\n--- PAGE 2 ---\nMethods: short method.\n"
    )
    paper = _paper(raw_text)
    claim = Claim(claim_id="C-01", text="short", page=1, section="Abstract")

    context, truncated = _build_evidence_context(paper, claim)

    assert isinstance(context, str)
    assert isinstance(truncated, bool)
    assert truncated is False
    assert "Abstract: short intro." in context
    # Only the chunk matching the claim's page/section is retrieved.
    assert "Methods: short method." not in context
    assert len(context) <= EVIDENCE_CONTEXT_MAX_CHARS


def test_evidence_context_large_paper_is_cut_to_budget_and_flagged() -> None:
    raw_text = "\n--- PAGE 1 ---\n" + ("word " * 3000) + "\n"
    assert len(raw_text) > EVIDENCE_CONTEXT_MAX_CHARS
    paper = _paper(raw_text)
    claim = Claim(claim_id="C-01", text="anything", page=1)

    context, truncated = _build_evidence_context(paper, claim)

    assert truncated is True
    assert len(context) <= EVIDENCE_CONTEXT_MAX_CHARS
    assert context  # still something to reason over


def test_evidence_context_section_match_is_case_insensitive() -> None:
    raw_text = "\n--- PAGE 2 ---\nWe report the RESULTS in this page.\n"
    paper = _paper(raw_text)
    claim = Claim(claim_id="C-01", text="a claim", section="results")

    context, truncated = _build_evidence_context(paper, claim)

    assert truncated is False
    assert "RESULTS" in context


def test_evidence_context_never_reads_beyond_the_marker_grammar() -> None:
    """No arbitrary page bound: page 42 on a 1-page paper still resolves."""
    raw_text = "\n--- PAGE 1 ---\nOnly one page here.\n"
    paper = _paper(raw_text)
    claim = Claim(claim_id="C-01", text="a claim", page=42)

    context, truncated = _build_evidence_context(paper, claim)

    assert truncated is False
    assert "Only one page here." in context


# ---------------------------------------------------------------------------
# extract_claims: import json, dedup, budget + TRUNCATED_TEXT gap
# ---------------------------------------------------------------------------


def test_extract_claims_parses_jsonl_and_dedupes_duplicate_texts() -> None:
    """json.loads per line (proves ``import json``), duplicates merged."""
    raw_text = "\n--- PAGE 1 ---\nTexto del artículo.\n"
    paper = _paper(raw_text)

    lines = [
        json.dumps(
            {
                "claim_id": "C-01",
                "text": "HbA1c rose by 15%.",
                "page": 1,
                "section": "Results",
                "figure": None,
                "table": None,
            }
        ),
        # Duplicate of C-01 after whitespace/case normalization.
        json.dumps(
            {
                "claim_id": "C-02",
                "text": "  hbA1c   ROSE by 15%. ",
                "page": 2,
                "section": "Results",
            }
        ),
        json.dumps(
            {
                "claim_id": "C-03",
                "text": "Risk doubled in carriers.",
                "page": 3,
                "section": "Discussion",
            }
        ),
        "this line is not json {",
    ]
    response = "\n".join(lines)

    # Backwards-compatible signature: only (paper, provider, model).
    with patch.object(
        extractor_module, "chat_completion", return_value=response
    ) as mock_call:
        claims = extract_claims(paper, "openai", "gpt-4o-mini")

    assert [c.claim_id for c in claims] == ["C-01", "C-03"]
    # First occurrence's metadata is kept.
    assert claims[0].page == 1
    assert claims[0].text == "HbA1c rose by 15%."
    assert mock_call.call_count == 1
    # The paper text was sent inside the prompt (json parsing happened).
    sent_prompt = mock_call.call_args[0][2][1]["content"]
    assert "Texto del artículo." in sent_prompt


def test_extract_claims_reports_truncation_through_gaps() -> None:
    page_body = "lorem ipsum dolor sit amet " * 200  # ~5.4k chars per page
    pages = [f"\n--- PAGE {n} ---\n{page_body}\n" for n in range(1, 8)]
    raw_text = "".join(pages)
    assert len(raw_text) > CLAIM_EXTRACT_BUDGET_CHARS
    paper = _paper(raw_text)

    gaps: list = []
    response = json.dumps({"claim_id": "C-01", "text": "alpha", "page": 1})

    with patch.object(
        extractor_module, "chat_completion", return_value=response
    ) as mock_call:
        claims = extract_claims(paper, "openai", "gpt-4o-mini", gaps=gaps)

    # Claims found so far are still returned.
    assert [c.claim_id for c in claims] == ["C-01"]
    # ...and the truncation is exposed to the caller.
    assert len(gaps) == 1
    assert isinstance(gaps[0], ReportingGap)
    assert gaps[0].kind == GapKind.TRUNCATED_TEXT
    assert "24000" in gaps[0].description

    # Whole pages only: pages 1-4 fit the budget, page 5 must not be sent.
    sent_prompt = mock_call.call_args[0][2][1]["content"]
    assert "--- PAGE 4 ---" in sent_prompt
    assert "--- PAGE 5 ---" not in sent_prompt


def test_extract_claims_small_paper_adds_no_gap() -> None:
    paper = _paper("\n--- PAGE 1 ---\nShort article.\n")
    gaps: list = []
    response = json.dumps({"claim_id": "C-01", "text": "beta", "page": 1})

    with patch.object(extractor_module, "chat_completion", return_value=response):
        claims = extract_claims(paper, "openai", "gpt-4o-mini", gaps=gaps)

    assert len(claims) == 1
    assert gaps == []
