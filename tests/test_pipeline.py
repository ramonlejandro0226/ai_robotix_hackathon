"""End-to-end pipeline tests using synthetic sources and mocked LLM calls."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
import pytest

from reviewer_ai.config import settings
from reviewer_ai.core.pipeline import run_full_review
from reviewer_ai.cli.main import cli


_QUOTE = "The treatment reduced symptoms by 20 percent."


def _make_paper(papers_dir: Path, paper_id: str = "Synthetic") -> Path:
    paper_dir = papers_dir / paper_id
    paper_dir.mkdir(parents=True)
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), f"Results\n{_QUOTE}")
    document.save(str(paper_dir / "paper.pdf"))
    document.close()
    return paper_dir


def _pipeline_args(papers_dir: Path, output_dir: Path) -> dict:
    return {
        "papers_dir": str(papers_dir),
        "output_base": output_dir,
        "llm_provider": "openai",
        "llm_model": "mock-model",
        "embedding_provider": "openai",
        "embedding_model": "mock-embedding",
        "sandbox_timeout": 5,
    }


def test_full_pipeline_with_mocked_llm_writes_validated_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    papers_dir = tmp_path / "papers"
    _make_paper(papers_dir)
    output_dir = tmp_path / "outputs"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def fake_chat(provider, model, messages, temperature=0.0, **kwargs):
        prompt = messages[-1].get("content", "") if messages else ""
        if "Extraer las afirmaciones" in prompt:
            return json.dumps(
                {
                    "claim_id": "C-01",
                    "text": _QUOTE,
                    "page": 1,
                    "section": "Results",
                }
            )
        return json.dumps(
            {
                "status": "verified",
                "confidence": 0.9,
                "evidence": _QUOTE,
                "citation": "[Synthetic | pág. 1]",
                "notes": "Mocked end-to-end LLM response.",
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

    results = run_full_review(**_pipeline_args(papers_dir, output_dir))

    dossier_json = output_dir / "dossiers" / "Synthetic.json"
    summary_json = output_dir / "summary" / "collection_summary.json"
    assert dossier_json.is_file()
    assert (output_dir / "dossiers" / "Synthetic.md").is_file()
    assert summary_json.is_file()
    assert (output_dir / "summary" / "collection_summary.md").is_file()
    dossier = json.loads(dossier_json.read_text(encoding="utf-8"))
    assert results["total_papers"] == 1
    assert results["total_claims"] == 1
    assert dossier["verdicts"][0]["status"] == "verified"
    assert dossier["verdicts"][0]["evidence"][0]["citation"] == (
        "[Synthetic | pág. 1]"
    )
    assert json.loads(summary_json.read_text(encoding="utf-8"))["total_papers"] == 1


def test_persistent_llm_failure_records_dossier_gap(tmp_path: Path, monkeypatch):
    papers_dir = tmp_path / "papers"
    _make_paper(papers_dir)
    output_dir = tmp_path / "output"

    def fail_extraction(*args, **kwargs):
        raise RuntimeError("503 provider unavailable")

    monkeypatch.setattr(
        "reviewer_ai.core.pipeline.extract_claims", fail_extraction
    )
    results = run_full_review(**{
        **_pipeline_args(papers_dir, output_dir),
    })
    dossier_path = output_dir / "dossiers" / "Synthetic.json"
    dossier = json.loads(dossier_path.read_text(encoding="utf-8"))
    descriptions = " ".join(
        gap["description"]
        for gap in dossier["reporting_gaps"]
    )
    assert "fallo del proveedor llm" in descriptions.casefold()
    assert results["total_claims"] == 0


def test_offline_cli_skips_llm_and_writes_dossier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    papers_dir = tmp_path / "papers"
    paper_dir = _make_paper(papers_dir, "OfflineSynthetic")
    (paper_dir / "analysis.py").write_text(
        "raise RuntimeError('offline mode must not execute this script')\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "offline-output"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(settings, "LLM_MODEL", "")

    def unexpected_llm_call(*args, **kwargs):
        pytest.fail("offline mode must not invoke claim extraction or verification")

    monkeypatch.setattr(
        "reviewer_ai.core.pipeline.extract_claims", unexpected_llm_call
    )
    monkeypatch.setattr(
        "reviewer_ai.core.pipeline.verify_claims", unexpected_llm_call
    )
    monkeypatch.setattr(
        "reviewer_ai.core.pipeline.verify_code_execution", unexpected_llm_call
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "reviewer-ai",
            "review",
            str(papers_dir),
            "--output",
            str(output_dir),
            "--offline",
        ],
    )

    cli()

    dossier_json = output_dir / "dossiers" / "OfflineSynthetic.json"
    assert dossier_json.is_file()
    dossier = json.loads(dossier_json.read_text(encoding="utf-8"))
    assert dossier["verdicts"] == []
    assert "Offline mode skipped LLM claim extraction" in str(
        dossier["missing_information"]
    )
    assert any(
        "Offline mode skipped sandbox execution" in gap["description"]
        for gap in dossier["documented_problems"]
    )
    assert "Modo offline" in capsys.readouterr().out
    assert (output_dir / "summary" / "collection_summary.json").is_file()
