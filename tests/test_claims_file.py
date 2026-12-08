"""Manual claims via ``--claims-file`` (Step 3)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
import pytest

from reviewer_ai.core.pipeline import run_full_review


def _make_paper(papers_dir: Path, paper_id: str = "Synthetic") -> Path:
    paper_dir = papers_dir / paper_id
    paper_dir.mkdir(parents=True)
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Results\nThe treatment reduced symptoms by 20 percent.")
    document.save(str(paper_dir / "paper.pdf"))
    document.close()
    return paper_dir


def _write_claims(path: Path, payload) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _run(papers_dir: Path, output_dir: Path, claims_file: Path | None = None) -> dict:
    return run_full_review(
        papers_dir=str(papers_dir),
        output_base=output_dir,
        llm_provider="openai",
        llm_model="mock-model",
        embedding_provider="openai",
        embedding_model="mock-embedding",
        sandbox_timeout=5,
        offline=True,
        claims_file=str(claims_file) if claims_file else None,
    )


def _simple_claim(claim_id: str, text: str) -> dict:
    return {
        "claim_id": claim_id,
        "text": text,
        "page": 1,
        "section": "Results",
    }


# ---------------------------------------------------------------------------
# Valid manual claims file -> claims_source=manual in dossier (MD + JSON)
# ---------------------------------------------------------------------------


def test_valid_claims_file_marks_dossier_as_manual(tmp_path: Path) -> None:
    papers_dir = tmp_path / "papers"
    _make_paper(papers_dir, "Synthetic")
    claims_path = _write_claims(
        tmp_path / "claims.json",
        {"Synthetic": [_simple_claim("C-01", "The treatment reduced symptoms.")]},
    )
    output_dir = tmp_path / "outputs"

    results = _run(papers_dir, output_dir, claims_file=claims_path)

    assert results["total_claims"] == 1
    dossier = json.loads(
        (output_dir / "dossiers" / "Synthetic.json").read_text(encoding="utf-8")
    )
    assert dossier["claims_source"] == "manual"
    markdown = (output_dir / "dossiers" / "Synthetic.md").read_text(encoding="utf-8")
    assert "Claims provided manually (not extracted by the system)" in markdown


# ---------------------------------------------------------------------------
# Invalid claims are discarded with a gap; the run continues
# ---------------------------------------------------------------------------


def test_invalid_claims_are_discarded_with_gap(tmp_path: Path) -> None:
    papers_dir = tmp_path / "papers"
    _make_paper(papers_dir, "Synthetic")
    claims_path = _write_claims(
        tmp_path / "claims.json",
        {
            "Synthetic": [
                _simple_claim("C-01", "The treatment reduced symptoms."),
                {"claim_id": "", "text": ""},
            ]
        },
    )
    output_dir = tmp_path / "outputs"

    results = _run(papers_dir, output_dir, claims_file=claims_path)

    assert results["total_claims"] == 1
    dossier = json.loads(
        (output_dir / "dossiers" / "Synthetic.json").read_text(encoding="utf-8")
    )
    assert dossier["claims_source"] == "manual"
    assert dossier["verdicts"]
    gap_kinds = [gap["kind"] for gap in dossier["reporting_gaps"]]
    assert "missing_evidence" in gap_kinds


# ---------------------------------------------------------------------------
# Papers not listed in the claims file keep the normal LLM extraction
# ---------------------------------------------------------------------------


def test_paper_not_listed_keeps_normal_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    papers_dir = tmp_path / "papers"
    _make_paper(papers_dir, "Synthetic")
    claims_path = _write_claims(
        tmp_path / "claims.json",
        {"OtherPaper": [_simple_claim("C-99", "Some other claim.")]},
    )
    output_dir = tmp_path / "outputs"

    def fake_chat(provider, model, messages, temperature=0.0, **kwargs):
        prompt = messages[-1].get("content", "") if messages else ""
        if "Extraer las afirmaciones" in prompt:
            return json.dumps(
                {
                    "claim_id": "C-01",
                    "text": "The treatment reduced symptoms by 20 percent.",
                    "page": 1,
                    "section": "Results",
                }
            )
        return json.dumps(
            {
                "status": "inconclusive",
                "confidence": 0.5,
                "evidence": "",
                "citation": "[Synthetic | pág. 1]",
                "notes": "",
            }
        )

    monkeypatch.setattr(
        "reviewer_ai.verification.claim_extractor.chat_completion", fake_chat
    )
    monkeypatch.setattr(
        "reviewer_ai.verification.textual_verifier.chat_completion", fake_chat
    )
    monkeypatch.setattr(
        "reviewer_ai.verification.textual_verifier.get_embedding",
        lambda provider, model, text: [1.0, 0.0],
    )

    results = run_full_review(
        papers_dir=str(papers_dir),
        output_base=output_dir,
        llm_provider="openai",
        llm_model="mock-model",
        embedding_provider="openai",
        embedding_model="mock-embedding",
        sandbox_timeout=5,
        offline=False,
        claims_file=str(claims_path),
    )

    assert results["total_claims"] == 1
    dossier = json.loads(
        (output_dir / "dossiers" / "Synthetic.json").read_text(encoding="utf-8")
    )
    assert dossier["claims_source"] == "llm"


# ---------------------------------------------------------------------------
# Manual claims against Meigs Table 3: 0.581 -> Verified, 0.59 -> Contradicted
# ---------------------------------------------------------------------------


def _meigs_claims() -> list:
    def entry(claim_id: str, value: float) -> dict:
        return {
            "claim_id": claim_id,
            "text": f"The model discrimination c statistic with score was {value}.",
            "page": 1,
            "section": "Results",
            "table": "Table 3",
            "reported_value": value,
            "unit": "",
            "source_location": "Table 3",
            "data_file": "data/table_3_model_discrimination.csv",
            "row": "Sex",
            "column": "c_statistic_with_score",
        }

    return [entry("C-01", 0.581), entry("C-02", 0.59)]


def test_manual_meigs_table3_claims_verified_and_contradicted(tmp_path: Path) -> None:
    papers_dir = tmp_path / "papers"
    meigs_dir = papers_dir / "01_Meigs_2008_Type_2_Diabetes"
    meigs_dir.mkdir(parents=True)
    document = pymupdf.open()
    document.new_page().insert_text(
        (72, 72),
        "Results\nTable 3\n"
        "The model discrimination c statistic with score was 0.581.\n"
        "The model discrimination c statistic with score was 0.59.",
    )
    document.save(str(meigs_dir / "paper.pdf"))
    document.close()
    data_dir = meigs_dir / "data"
    data_dir.mkdir()
    (data_dir / "table_3_model_discrimination.csv").write_text(
        "model,c_statistic_without_score,c_statistic_with_score,p_value_for_difference\n"
        "Sex,0.534,0.581,0.01\n"
        "Sex and self-reported family history,0.595,0.615,0.11\n"
        "Clinical risk factors,0.900,0.901,0.49\n",
        encoding="utf-8",
    )
    claims_path = _write_claims(tmp_path / "claims.json", {"01_Meigs_2008_Type_2_Diabetes": _meigs_claims()})

    results = _run(papers_dir, tmp_path / "outputs", claims_file=claims_path)

    dossier = json.loads(
        (tmp_path / "outputs" / "dossiers" / "01_Meigs_2008_Type_2_Diabetes.json").read_text(
            encoding="utf-8"
        )
    )
    statuses = [verdict["status"] for verdict in dossier["verdicts"]]
    assert statuses[0] == "verified"
    assert statuses[1] == "failed"
    assert results["verified"] == 1
    assert results["failed"] == 1


# ---------------------------------------------------------------------------
# Offline + manual claims: textual channel explicitly not assessed
# ---------------------------------------------------------------------------

def test_offline_manual_claim_without_data_is_cannot_be_assessed(
    tmp_path: Path,
) -> None:
    papers_dir = tmp_path / "papers"
    _make_paper(papers_dir, "Synthetic")
    claims_path = _write_claims(
        tmp_path / "claims.json",
        {"Synthetic": [_simple_claim("C-01", "The treatment reduced symptoms.")]},
    )
    output_dir = tmp_path / "outputs"

    _run(papers_dir, output_dir, claims_file=claims_path)

    dossier = json.loads(
        (output_dir / "dossiers" / "Synthetic.json").read_text(encoding="utf-8")
    )
    # The data channel cannot verify a claim with no numeric data source, and
    # offline mode never fabricated a textual verdict.
    assert dossier["verdicts"][0]["status"] == "inconclusive"
    descriptions = " ".join(
        gap["description"] for gap in dossier["reporting_gaps"]
    )
    assert "skipped textual verification" in descriptions
    markdown = (output_dir / "dossiers" / "Synthetic.md").read_text(encoding="utf-8")
    assert "Cannot be assessed" in markdown


# ---------------------------------------------------------------------------
# CLI wiring: --claims-file reaches the pipeline
# ---------------------------------------------------------------------------

def test_cli_passes_claims_file_to_pipeline(monkeypatch, tmp_path: Path) -> None:
    claims_path = _write_claims(
        tmp_path / "claims.json",
        {"Synthetic": [_simple_claim("C-01", "The treatment reduced symptoms.")]},
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "reviewer-ai",
            "review",
            str(tmp_path),
            "--offline",
            "--claims-file",
            str(claims_path),
        ],
    )
    from reviewer_ai.cli import main as cli_main

    mock_run = MagicMock()
    mock_run.return_value = {
        "total_papers": 0,
        "total_claims": 0,
        "verified": 0,
        "failed": 0,
        "inconclusive": 0,
        "not_runnable": 0,
        "papers": [],
        "summary_paths": {"markdown": Path("summary.md"), "json": Path("summary.json")},
    }
    with patch("reviewer_ai.cli.main.run_full_review", mock_run):
        cli_main.cli()

    assert mock_run.call_args.kwargs["claims_file"] == str(claims_path)
