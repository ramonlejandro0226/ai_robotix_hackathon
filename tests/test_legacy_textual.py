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
import re
from pathlib import Path
from unittest.mock import patch

import pytest
import pymupdf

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


@pytest.fixture(autouse=True)
def mock_embeddings(monkeypatch) -> None:
    monkeypatch.setattr(
        textual_module, "get_embedding", lambda _provider, _model, _text: [1.0, 0.0]
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _paper(raw_text: str, paper_id: str = "01_Meigs") -> Paper:
    paper = Paper(
        paper_id=paper_id,
        path=Path("."),
        pdf_path=Path("paper.pdf"),
        raw_text=raw_text,
    )
    paper.pdf_page_numbers = [
        int(number) for number in re.findall(r"--- PAGE (\d+) ---", raw_text)
    ]
    return paper


def _verdict_payload(**overrides) -> str:
    payload = {
        "status": "verified",
        "confidence": 0.9,
        "evidence": "HbA1c rose 15%.",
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
    # The claim's ghost figure is not cited because it is absent from the PDF.
    assert verdict.citation == "[01_Meigs | pág. 3, sección Results]"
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


@pytest.mark.parametrize(
    "citation",
    [
        "[01_Meigs | pág. 3, Figura 99]",
        "[01_Meigs | pág. 3, sección Ghost Section]",
    ],
)
def test_nonexistent_figure_or_section_is_not_accepted(citation: str) -> None:
    paper = _paper("\n--- PAGE 3 ---\nResults: HbA1c rose 15%.\n")
    claim = Claim(claim_id="C-01", text="HbA1c rose 15%", page=3)

    with patch.object(
        textual_module,
        "chat_completion",
        return_value=_verdict_payload(citation=citation),
    ):
        verdict = verify_claims(paper, [claim], "openai", "gpt-4o-mini")[0]

    assert verdict.status == "inconclusive"
    assert verdict.citation != citation
    assert GapKind.MISSING_EVIDENCE in _kinds(verdict)


def test_fabricated_quote_is_not_used_as_evidence() -> None:
    paper = _paper("\n--- PAGE 3 ---\nResults: HbA1c rose 15%.\n")
    claim = Claim(claim_id="C-01", text="HbA1c rose 15%", page=3)

    with patch.object(
        textual_module,
        "chat_completion",
        return_value=_verdict_payload(evidence="Fabricated result quote."),
    ):
        verdict = verify_claims(paper, [claim], "openai", "gpt-4o-mini")[0]

    assert verdict.status == "inconclusive"
    assert "Fabricated result quote." not in verdict.evidence.text
    assert GapKind.MISSING_EVIDENCE in _kinds(verdict)


@pytest.mark.parametrize(
    ("quote", "source"),
    [
        ("the result was 15% in the study", "The result was 15% in the\nstudy."),
        ("the result was 15% in the study", "The result was 15% in the\nstu-\ndy."),
        ("The ﬁnding was statistically significant", "The finding was statistically significant."),
        ("“the result was 15% in the study.”", '"The result was 15% in the study.”'),
    ],
)
def test_verbatim_quote_normalizes_pdf_text(quote: str, source: str) -> None:
    assert textual_module._is_verbatim_quote(quote, source)


def test_verbatim_quote_still_rejects_absent_text() -> None:
    assert not textual_module._is_verbatim_quote(
        "The result was 15% in the study",
        "The result was 19% in the study.",
    )


def test_nonexistent_page_and_file_line_citations_remain_rejected(
) -> None:
    paper = _paper("\n--- PAGE 3 ---\nResults: HbA1c rose 15%.\n")
    claim = Claim(claim_id="C-01", text="HbA1c rose 15%", page=3)
    citations = [
        "[01_Meigs | pág. 99]",
        "[01_Meigs | data/missing.csv:1]",
    ]

    for citation in citations:
        with patch.object(
            textual_module,
            "chat_completion",
            return_value=_verdict_payload(
                evidence="Results: HbA1c rose 15%.", citation=citation
            ),
        ):
            verdict = verify_claims(paper, [claim], "openai", "gpt-4o-mini")[0]
        assert verdict.status == "inconclusive"
        assert verdict.citation != citation


def test_real_page_with_uncheckable_section_is_canonicalized(
    tmp_path: Path,
) -> None:
    paper = _paper("\n--- PAGE 3 ---\nResults: HbA1c rose 15%.\n")
    paper.path = tmp_path
    paper.pdf_path = tmp_path / "paper.pdf"
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "Results: HbA1c rose 15%.")
    document.save(str(paper.pdf_path))
    document.close()
    claim = Claim(claim_id="C-01", text="HbA1c rose 15%", page=3)

    with patch.object(
        textual_module,
        "chat_completion",
        return_value=_verdict_payload(
            evidence="Results: HbA1c rose 15%.",
            citation="[01_Meigs | pág. 3, sección Invented Section]",
        ),
    ):
        verdict = verify_claims(paper, [claim], "openai", "gpt-4o-mini")[0]

    assert verdict.status == "verified"
    assert verdict.citation == "[01_Meigs | pág. 3]"


def test_existing_figure_and_verbatim_quote_can_be_verified() -> None:
    paper = _paper(
        "\n--- PAGE 1 ---\nResults: Figure 2 illustrates that HbA1c rose 15%.\n"
    )
    paper.pdf_figures = [{"page": 1, "image_count": 1}]
    claim = Claim(claim_id="C-01", text="HbA1c rose 15%", page=1)
    quote = "Figure 2 illustrates that HbA1c rose 15%."

    with patch.object(
        textual_module,
        "chat_completion",
        return_value=_verdict_payload(
            evidence=quote, citation="[01_Meigs | pág. 1, Figura 2]"
        ),
    ):
        verdict = verify_claims(paper, [claim], "openai", "gpt-4o-mini")[0]

    assert verdict.status == "verified"
    assert verdict.citation == "[01_Meigs | pág. 1, Figura 2]"
    assert verdict.evidence.text == quote


def test_figure_mention_without_extracted_figure_is_rejected() -> None:
    paper = _paper(
        "\n--- PAGE 1 ---\nResults: Figure 2 illustrates that HbA1c rose 15%.\n"
    )
    claim = Claim(claim_id="C-01", text="HbA1c rose 15%", page=1)

    with patch.object(
        textual_module,
        "chat_completion",
        return_value=_verdict_payload(
            evidence="Figure 2 illustrates that HbA1c rose 15%.",
            citation="[01_Meigs | pág. 1, Figura 2]",
        ),
    ):
        verdict = verify_claims(paper, [claim], "openai", "gpt-4o-mini")[0]

    assert verdict.status == "inconclusive"
    assert GapKind.MISSING_EVIDENCE in _kinds(verdict)


def test_supplement_pdf_citations_include_real_file_identity(tmp_path: Path) -> None:
    paper = _paper("\n--- PAGE 1 ---\nMain paper text.\n")
    paper.path = tmp_path
    supplement_path = tmp_path / "correction.pdf"
    supplement_path.write_bytes(b"fixture supplement placeholder")
    paper.supplementary = [supplement_path]
    paper.supplementary_text = (
        "\n--- SUPPLEMENT correction.pdf ---\n"
        "--- PAGE 1 ---\nResults: correction confirms HbA1c rose 15%.\n"
    )
    claim = Claim(claim_id="C-01", text="HbA1c rose 15%", page=1)
    citation = "[01_Meigs | pág. 1, sección Supplement correction.pdf Results]"
    quote = "Results: correction confirms HbA1c rose 15%."

    with patch.object(
        textual_module,
        "chat_completion",
        return_value=_verdict_payload(evidence=quote, citation=citation),
    ):
        verdict = verify_claims(paper, [claim], "openai", "gpt-4o-mini")[0]

    assert verdict.status == "verified"
    assert verdict.citation == citation


def test_embedding_similarity_ranks_relevant_page_first(monkeypatch) -> None:
    paper = _paper(
        "\n--- PAGE 1 ---\nBackground: unrelated baseline description.\n"
        "\n--- PAGE 2 ---\nResults: hazard ratio was 0.71.\n"
    )
    claim = Claim(claim_id="C-01", text="hazard ratio 0.71")

    def embedding(_provider, _model, text):
        return [1.0, 0.0] if "hazard ratio" in text.casefold() else [0.0, 1.0]

    monkeypatch.setattr(textual_module, "_embedding_is_configured", lambda: True)
    monkeypatch.setattr(textual_module, "get_embedding", embedding)

    context, _truncated = _build_evidence_context(paper, claim)

    assert context.index("Results:") < context.index("Background:")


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


def test_extract_claims_batches_real_paper_and_renumbers_deduplicated_claims(
    tmp_path: Path, monkeypatch
) -> None:
    raw_text = "".join(
        f"\n--- PAGE {number} ---\nResults: claim from page {number} is supported.\n"
        for number in range(1, 5)
    )
    paper = _paper(raw_text)
    paper.path = tmp_path
    paper.pdf_path = tmp_path / "paper.pdf"
    paper.pdf_path.write_bytes(b"fixture PDF marker")
    monkeypatch.setenv("CLAIM_EXTRACT_BUDGET_CHARS", "20")
    monkeypatch.setenv("CLAIM_EXTRACT_MAX_CLAIMS", "40")

    calls = []

    def fake_chat(_provider, _model, messages, temperature=0.0, **_kwargs):
        prompt = messages[-1]["content"]
        calls.append(prompt)
        page = int(re.search(r"--- PAGE (\d+) ---", prompt).group(1))
        text = (
            "The same result is reported."
            if page in {1, 2}
            else f"Distinct result from page {page}."
        )
        return json.dumps(
            {
                "claim_id": f"model-id-{page}",
                "text": text,
                "page": page,
                "reported_value": page,
                "reported_values": (
                    [{"value": 0.534, "label": "without score"}]
                    if page == 3
                    else []
                ),
            }
        )

    monkeypatch.setattr(extractor_module, "chat_completion", fake_chat)
    gaps = []
    claims = extract_claims(paper, "mock", "model", gaps=gaps)

    assert len(calls) == 4
    assert [claim.claim_id for claim in claims] == ["C-01", "C-02", "C-03"]
    assert [claim.page for claim in claims] == [1, 3, 4]
    assert claims[1].reported_values == [
        {"value": 0.534, "label": "without score"}
    ]
    assert gaps == []


def test_extract_claims_stops_at_configured_claim_cap_with_gap(
    tmp_path: Path, monkeypatch
) -> None:
    raw_text = "".join(
        f"\n--- PAGE {number} ---\nResults: unique result from page {number}.\n"
        for number in range(1, 5)
    )
    paper = _paper(raw_text)
    paper.path = tmp_path
    paper.pdf_path = tmp_path / "paper.pdf"
    paper.pdf_path.write_bytes(b"fixture PDF marker")
    monkeypatch.setenv("CLAIM_EXTRACT_BUDGET_CHARS", "20")
    monkeypatch.setenv("CLAIM_EXTRACT_MAX_CLAIMS", "2")
    calls = []

    def fake_chat(_provider, _model, messages, temperature=0.0, **_kwargs):
        prompt = messages[-1]["content"]
        calls.append(prompt)
        page = int(re.search(r"--- PAGE (\d+) ---", prompt).group(1))
        return json.dumps(
            {"claim_id": str(page), "text": f"Claim from page {page}.", "page": page}
        )

    monkeypatch.setattr(extractor_module, "chat_completion", fake_chat)
    gaps = []
    claims = extract_claims(paper, "mock", "model", gaps=gaps)

    assert [claim.claim_id for claim in claims] == ["C-01", "C-02"]
    assert len(calls) == 2
    assert len(gaps) == 1
    assert gaps[0].kind is GapKind.TRUNCATED_TEXT
    assert "2" in gaps[0].description
