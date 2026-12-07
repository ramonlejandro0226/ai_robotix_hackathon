"""Legacy citation layer tests: one grammar, shared with ``ai_reviewer.contracts``.

These tests pin the Phase-2 bug fixes:

* ``format_citation()`` used to emit ``[id | pág. 3 | sección X]`` (pipe
  separators everywhere) which its own validator rejected.
* ``validate_citation_format()`` used a private regex that drifted from the
  contract grammar.
* ``Claim.trace_citation()`` used to return an unbracketed string.
* ``Verdict`` had no ``claim_id``, so a claim could never be consolidated
  into a single verdict.
"""

from __future__ import annotations

import pytest

from ai_reviewer.contracts import CITATION_RE
from reviewer_ai.core.citations import (
    format_citation,
    make_paper_citation,
    parse_citation,
    validate_citation_format,
)
from reviewer_ai.core.models import Claim, Evidence, Verdict


# ---------------------------------------------------------------------------
# format_citation produces exactly what the contract grammar accepts
# ---------------------------------------------------------------------------


def test_format_page_only() -> None:
    citation = format_citation("01_Meigs", page=3)
    assert citation == "[01_Meigs | pág. 3]"
    assert CITATION_RE.fullmatch(citation)
    assert validate_citation_format(citation)


def test_format_page_and_section() -> None:
    citation = format_citation("01_Meigs", page=3, section="Results")
    assert citation == "[01_Meigs | pág. 3, sección Results]"
    assert CITATION_RE.fullmatch(citation)


def test_format_page_section_and_figure() -> None:
    citation = format_citation(
        "01_Meigs", page=12, section="Discussion", figure="2"
    )
    assert citation == "[01_Meigs | pág. 12, sección Discussion, Figura 2]"
    assert CITATION_RE.fullmatch(citation)


def test_format_table_without_section_is_still_valid() -> None:
    citation = format_citation("03_Strittmatter", page=5, table="3")
    assert citation == "[03_Strittmatter | pág. 5, Tabla 3]"
    assert CITATION_RE.fullmatch(citation)


def test_format_line_citation() -> None:
    citation = format_citation("04_Parsons", line_number=42)
    assert citation == "[04_Parsons | archivo:línea 42]"
    assert CITATION_RE.fullmatch(citation)


def test_format_file_line_citation() -> None:
    citation = format_citation(
        "02_Cohen", file="data/table_3.csv", line_number=12
    )
    assert citation == "[02_Cohen | data/table_3.csv:12]"
    assert CITATION_RE.fullmatch(citation)


def test_old_pipe_separator_format_is_rejected() -> None:
    """The historical bug: every part joined with ' | '."""
    legacy = "[01_Meigs | pág. 3 | sección Results]"
    assert not validate_citation_format(legacy)
    assert not CITATION_RE.fullmatch(legacy)


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "[01_Meigs | pág. 0]",
        "[01_Meigs | pág. 3]\n",
        "[01_Meigs | pág.\n3]",
        "[  | pág. 3]",
        "01_Meigs | pág. 3",
        "[01_Meigs | pág. 3, Tabla 3, Figura 2]",
    ],
)
def test_validate_rejects_malformed_citations(bad: str) -> None:
    assert not validate_citation_format(bad)


def test_make_paper_citation_requires_a_location() -> None:
    """No location known -> no citation. Never invent a page."""
    with pytest.raises(ValueError):
        make_paper_citation("01_Meigs")


def test_format_citation_rejects_figure_without_page() -> None:
    with pytest.raises(ValueError):
        format_citation("01_Meigs", figure="2")


def test_format_citation_rejects_mixed_line_and_page() -> None:
    with pytest.raises(ValueError):
        format_citation("01_Meigs", page=3, line_number=4)


def test_format_citation_rejects_blank_paper_id() -> None:
    with pytest.raises(ValueError):
        format_citation("   ", page=3)


# ---------------------------------------------------------------------------
# parse_citation round-trips every generated shape
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"page": 3}, {"page": 3, "section": None, "figure": None, "table": None, "line_number": None, "file": None}),
        (
            {"page": 3, "section": "Results"},
            {"page": 3, "section": "Results", "figure": None, "table": None, "line_number": None, "file": None},
        ),
        (
            {"page": 12, "section": "Discussion", "figure": "2"},
            {"page": 12, "section": "Discussion", "figure": "2", "table": None, "line_number": None, "file": None},
        ),
        (
            {"page": 5, "table": "3"},
            {"page": 5, "section": None, "figure": None, "table": "3", "line_number": None, "file": None},
        ),
        (
            {"line_number": 42},
            {"page": None, "section": None, "figure": None, "table": None, "line_number": 42, "file": None},
        ),
        (
            {"file": "data/table_3.csv", "line_number": 12},
            {"page": None, "section": None, "figure": None, "table": None, "line_number": 12, "file": "data/table_3.csv"},
        ),
    ],
)
def test_parse_round_trip(kwargs: dict, expected: dict) -> None:
    citation = format_citation("01_Meigs", **kwargs)
    parsed = parse_citation(citation)
    assert parsed["paper_id"] == "01_Meigs"
    for key, value in expected.items():
        assert parsed[key] == value, f"{key}: {parsed[key]} != {value}"


def test_parse_returns_empty_dict_for_garbage() -> None:
    parsed = parse_citation("[not a citation")
    assert parsed["paper_id"] == ""
    assert parsed["page"] is None


# ---------------------------------------------------------------------------
# Models use the same grammar
# ---------------------------------------------------------------------------


def test_claim_trace_citation_is_bracketed_and_valid() -> None:
    claim = Claim(claim_id="C-01", text="HbA1c rose 15%", page=3, section="Results")
    citation = claim.trace_citation("01_Meigs")
    assert citation == "[01_Meigs | pág. 3, sección Results]"
    assert CITATION_RE.fullmatch(citation)


def test_claim_trace_citation_keeps_a_valid_prebuilt_citation() -> None:
    canonical = format_citation("01_Meigs", page=7, figure="1")
    claim = Claim(claim_id="C-02", text="x", citation=canonical)
    assert claim.trace_citation("other_id") == canonical


def test_claim_trace_citation_rebuilds_an_invalid_prebuilt_citation() -> None:
    """A stale/legacy citation string must not survive into the output."""
    claim = Claim(
        claim_id="C-03",
        text="x",
        page=4,
        citation="[01_Meigs | pág. 4 | sección Methods]",
    )
    citation = claim.trace_citation("01_Meigs")
    assert citation == "[01_Meigs | pág. 4]"
    assert CITATION_RE.fullmatch(citation)


def test_claim_trace_citation_without_location_returns_empty() -> None:
    """No location -> empty citation (the caller must report a gap)."""
    claim = Claim(claim_id="C-04", text="x")
    assert claim.trace_citation("01_Meigs") == ""


def test_verdict_has_claim_id_for_consolidation() -> None:
    verdict = Verdict(
        status="verified",
        evidence=Evidence(source="[01_Meigs | pág. 3]", text="ok", location="pág. 3"),
        citation="[01_Meigs | pág. 3]",
        claim_id="C-01",
    )
    assert verdict.claim_id == "C-01"


def test_verdict_claim_id_defaults_to_empty() -> None:
    verdict = Verdict(
        status="verified",
        evidence=Evidence(source="", text="ok", location=""),
        citation="[01_Meigs | pág. 3]",
    )
    assert verdict.claim_id == ""
