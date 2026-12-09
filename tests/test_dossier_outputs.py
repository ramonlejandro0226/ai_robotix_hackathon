"""Contract-backed output tests for paper dossiers and collection summaries."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf

from ai_reviewer.contracts import CITATION_RE, VerdictStatus
from reviewer_ai.core.citations import make_paper_citation
from reviewer_ai.core.models import Claim, Evidence as LegacyEvidence, Paper, Verdict
from reviewer_ai.output.dossier_writer import write_dossier
from reviewer_ai.output.summary_writer import write_collection_summary
from reviewer_ai.ingest.pdf_parser import parse_pdf


def _paper(
    root: Path,
    paper_id: str,
    *,
    source_text: str,
    claim_text: str,
    status: str,
    quote: str,
) -> Paper:
    folder = root / paper_id
    folder.mkdir(parents=True)
    pdf_path = folder / "paper.pdf"
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), source_text)
    document.save(str(pdf_path))
    document.close()
    parsed = parse_pdf(pdf_path)

    paper = Paper(paper_id=paper_id, path=folder, pdf_path=pdf_path)
    paper.raw_text = parsed.full_text
    paper.pdf_page_numbers = sorted(parsed.page_texts)
    paper.pdf_tables = parsed.tables
    paper.pdf_figures = parsed.figures
    paper.claims = [
        Claim(claim_id="C-01", text=claim_text, page=1, section="Results")
    ]
    citation = make_paper_citation(paper_id, 1)
    paper.verdicts = [
        Verdict(
            status=status,
            evidence=LegacyEvidence(
                source=citation,
                text=quote,
                location="pág. 1",
            ),
            citation=citation,
            claim_id="C-01",
            confidence=0.8,
        )
    ]
    return paper


def test_dossier_downgrades_unverifiable_legacy_evidence(tmp_path: Path) -> None:
    paper = _paper(
        tmp_path,
        "paper_1",
        source_text="Results: The value was 15%.",
        claim_text="The value was 15%.",
        status="verified",
        quote="Invented value of 99%.",
    )

    paths = write_dossier(paper, tmp_path / "outputs")
    dossier = json.loads(paths["json"].read_text(encoding="utf-8"))

    assert dossier["verdicts"][0]["status"] == "Cannot be assessed"
    assert dossier["verdicts"][0]["evidence"] == []
    assert dossier["missing_information"]
    assert dossier["recommendation"] == "Major revision"
    markdown = paths["markdown"].read_text(encoding="utf-8")
    assert "Cannot be assessed" in markdown
    assert "[paper_id | ...]" not in markdown


def test_cannot_be_assessed_confidence_is_null_and_rendered_as_na(
    tmp_path: Path,
) -> None:
    paper = _paper(
        tmp_path,
        "paper_no_evidence",
        source_text="Results: The value was 15%.",
        claim_text="The value was 15%.",
        status="inconclusive",
        quote="No verifiable quote is available.",
    )

    paths = write_dossier(paper, tmp_path / "outputs")
    dossier = json.loads(paths["json"].read_text(encoding="utf-8"))

    assert dossier["verdicts"][0]["status"] == "inconclusive"
    assert dossier["verdicts"][0]["confidence"] is None
    assert "- Confidence: n/a" in paths["markdown"].read_text(encoding="utf-8")


def test_dossier_preserves_structured_numeric_provenance(tmp_path: Path) -> None:
    paper = _paper(
        tmp_path,
        "paper_numeric",
        source_text="Results: The value was 0.581.",
        claim_text="The value was 0.581.",
        status="verified",
        quote="The value was 0.581.",
    )
    claim = paper.claims[0]
    claim.reported_values = [
        {"value": 0.581, "row": "Sex", "column": "c_statistic_with_score"}
    ]
    claim.data_file = "data/table_3.csv"
    claim.row = "Sex"
    claim.column = "c_statistic_with_score"

    paths = write_dossier(paper, tmp_path / "outputs")
    dossier = json.loads(paths["json"].read_text(encoding="utf-8"))
    verdict = dossier["verdicts"][0]

    assert verdict["reported_values"] == [
        {
            "value": 0.581,
            "row": "Sex",
            "column": "c_statistic_with_score",
            "label": None,
        }
    ]
    assert verdict["data_file"] == "data/table_3.csv"
    assert verdict["row"] == "Sex"
    assert verdict["column"] == "c_statistic_with_score"


def test_collection_summary_has_cited_conflicts_shared_data_and_gaps(
    tmp_path: Path,
) -> None:
    first = _paper(
        tmp_path,
        "paper_1",
        source_text="Results: The treatment reduced the rate by 15%.",
        claim_text="The treatment reduced the rate by 15%.",
        status="verified",
        quote="The treatment reduced the rate by 15%.",
    )
    second = _paper(
        tmp_path,
        "paper_2",
        source_text="Results: The treatment reduced the rate by 5%.",
        claim_text="The treatment reduced the rate by 15%.",
        status="failed",
        quote="The treatment reduced the rate by 5%.",
    )
    manifest = {
        "source_manifest": [
            {
                "file": "data/shared_table.csv",
                "material_type": "Author supplementary table",
                "sha256": "abc123",
            }
        ]
    }
    first.metadata = manifest
    second.metadata = manifest

    paths = write_collection_summary([first, second], tmp_path / "summary")
    summary = json.loads(paths["json"].read_text(encoding="utf-8"))

    assert summary["total_papers"] == 2
    assert summary["total_claims"] == 2
    assert summary["counts"][VerdictStatus.VERIFIED.value] == 1
    assert summary["counts"][VerdictStatus.FAILED.value] == 1
    assert summary["conflicting_findings"]
    assert summary["shared_data"]
    assert summary["additional_evidence_needed"]
    for field in (
        "conflicting_findings",
        "shared_data",
        "additional_evidence_needed",
    ):
        assert all(
            any(CITATION_RE.fullmatch(match.group(0)) for match in CITATION_RE.finditer(item))
            for item in summary[field]
        )
    for field in ("documented_problems", "missing_information"):
        assert all(
            gap["citation"] and CITATION_RE.fullmatch(gap["citation"])
            for gap in summary[field]
        )
    markdown = paths["markdown"].read_text(encoding="utf-8")
    assert all(
        gap["citation"] in markdown
        for gap in summary["documented_problems"] + summary["missing_information"]
    )
    assert "100.0%" not in paths["markdown"].read_text(encoding="utf-8")
