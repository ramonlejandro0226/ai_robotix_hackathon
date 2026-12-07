"""Regression tests for the legacy ``reviewer_ai`` pipeline Phase-2 bug fixes.

Pinned bugs:

* ``code_parser`` lowercased ``extension`` but compared against ``".R"`` /
  ``".Rd"``, so R scripts and Rd files were never detected/classified.
* ``code_data_verifier`` used ``Claim`` without importing it, called
  ``make_paper_citation(..., line=1)`` (not a parameter), hardcoded
  ``timeout=30``, ran ``.ipynb`` files as R, fabricated ``verified`` data
  verdicts out of thin air, and appended an unrelated ``inconclusive`` row
  for every claim.
* ``pipeline`` had the same ``".R"`` case bug, never read ``supplements/``,
  wrote the collection summary twice (here and in the CLI), and produced
  several verdict rows per claim.
* ``summary_writer`` rendered a literal ``%%``; ``dossier_writer`` used a
  nested same-quote f-string (Python 3.12+ only).
* ``cli/main`` called ``write_collection_summary`` a second time and printed
  the ``'dossers'`` typo.
* ``sandbox/executor`` dropped the ``work_dir`` key on the unsupported-
  language path.

No real network or LLM calls: every ``chat_completion`` binding is patched.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import List, get_type_hints
from unittest.mock import patch

import nbformat
import pymupdf
import pytest

from ai_reviewer.contracts import GapKind, ReportingGap

from reviewer_ai.core.models import Claim, Evidence, Paper, Verdict
from reviewer_ai.core.pipeline import _consolidate_verdicts, run_full_review
from reviewer_ai.ingest.code_parser import parse_code_file
from reviewer_ai.output.dossier_writer import write_dossier
from reviewer_ai.output.summary_writer import write_collection_summary
from reviewer_ai.sandbox.executor import execute_code
from reviewer_ai.verification import code_data_verifier
from reviewer_ai.verification.code_data_verifier import (
    verify_code_execution,
    verify_data_against_claims,
)

FIXTURE_PDF = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "hostile"
    / "text_only_no_code"
    / "paper.pdf"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_paper(tmp_path: Path, paper_id: str = "00_Synthetic") -> Paper:
    folder = tmp_path / paper_id
    folder.mkdir(parents=True, exist_ok=True)
    pdf = folder / "paper.pdf"
    if not pdf.is_file():
        shutil.copy(FIXTURE_PDF, pdf)
    return Paper(paper_id=paper_id, path=folder, pdf_path=pdf)


def _verdict(
    status: str,
    claim_id: str,
    *,
    notes: str = "",
    channel: str = "textual",
    gaps: List[ReportingGap] | None = None,
) -> Verdict:
    return Verdict(
        status=status,  # type: ignore[arg-type]
        evidence=Evidence(source="[00_X | pág. 1]", text="evidence", location="pág. 1"),
        citation="[00_X | pág. 1]",
        notes=notes,
        claim_id=claim_id,
        channel=channel,
        reporting_gaps=list(gaps or []),
    )


def _write_csv(folder: Path, name: str, header: str, rows: List[str]) -> Path:
    data_dir = folder / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / name
    csv_path.write_text(
        "\n".join([header] + rows) + "\n", encoding="utf-8"
    )
    return csv_path


# ---------------------------------------------------------------------------
# bug 2: code_parser extension case handling
# ---------------------------------------------------------------------------


def test_parse_code_file_detects_r_script(tmp_path: Path) -> None:
    """`.R` must be detected: extension is lowercased, compare lowercased."""
    script = tmp_path / "analysis.R"
    script.write_text("x <- 1\nprint(x)\n", encoding="utf-8")

    result = parse_code_file(script)

    assert result.extension == ".r"
    assert result.language == "R"
    assert result.not_runnable_reason is None
    assert result.line_count == 2


def test_parse_code_file_classifies_rd_as_not_runnable(tmp_path: Path) -> None:
    """`.Rd` must be classified, not silently treated as an unknown code file."""
    doc = tmp_path / "package.Rd"
    doc.write_text("\\name{foo}\n\\alias{foo}\n", encoding="utf-8")

    result = parse_code_file(doc)

    assert result.extension == ".rd"
    assert result.not_runnable_reason is not None
    assert "documentation" in result.not_runnable_reason.lower()


def test_parse_code_file_classifies_rda_as_not_runnable(tmp_path: Path) -> None:
    data = tmp_path / "workspace.rda"
    data.write_bytes(b"RDX2\n")

    result = parse_code_file(data)

    assert result.not_runnable_reason is not None
    assert "binary r data" in result.not_runnable_reason.lower()


def test_parse_code_file_still_detects_python_and_notebooks(tmp_path: Path) -> None:
    script = tmp_path / "analysis.py"
    script.write_text("print('hi')\n", encoding="utf-8")
    assert parse_code_file(script).language == "python"

    nb = nbformat.v4.new_notebook()
    nb.cells.append(nbformat.v4.new_code_cell("print('hi')"))
    nb_path = tmp_path / "analysis.ipynb"
    nbformat.write(nb, str(nb_path))
    result = parse_code_file(nb_path)
    assert result.not_runnable_reason is None
    assert len(result.structured) == 1


# ---------------------------------------------------------------------------
# bug 1a: Claim must be importable/usable in annotations
# ---------------------------------------------------------------------------


def test_code_data_verifier_annotations_resolve_claim_type() -> None:
    hints = get_type_hints(verify_data_against_claims)
    assert hints["claims"] == List[Claim]
    assert hints["return"] == List[Verdict]


# ---------------------------------------------------------------------------
# bug 1e/1f: data verdicts -- no fabricated verification, one per claim
# ---------------------------------------------------------------------------


def test_verify_data_failed_when_reported_number_mismatches(tmp_path: Path) -> None:
    paper = _make_paper(tmp_path)
    paper.data_files.append(
        _write_csv(paper.path, "results.csv", "percentage", ["10", "10", "10"])
    )
    claim = Claim(
        claim_id="C-01",
        text="The intervention reduced HbA1c by 15.0% versus placebo.",
        page=1,
        section="Results",
    )

    verdicts = verify_data_against_claims(paper, [claim])

    assert len(verdicts) == 1
    v = verdicts[0]
    assert v.claim_id == "C-01"
    assert v.channel == "data"
    assert v.status == "failed"
    # The discrepancy text comes from compare_reported_vs_recomputed.
    assert "Statistical discrepancy detected" in v.notes
    assert "reported 15.0" in v.notes
    assert "recomputed 10.0" in v.notes


def test_verify_data_verified_when_recomputed_matches(tmp_path: Path) -> None:
    """verified requires the full extract -> recompute -> compare path."""
    paper = _make_paper(tmp_path)
    paper.data_files.append(
        _write_csv(paper.path, "results.csv", "percentage", ["10", "10", "10"])
    )
    claim = Claim(
        claim_id="C-02",
        text="The intervention reduced HbA1c by 10.0% versus placebo.",
        page=1,
        section="Results",
    )

    verdicts = verify_data_against_claims(paper, [claim])

    assert len(verdicts) == 1
    assert verdicts[0].status == "verified"
    assert verdicts[0].claim_id == "C-02"
    assert "match" in verdicts[0].notes


def test_verify_data_never_verifies_without_reported_value(tmp_path: Path) -> None:
    """No concrete reported number -> inconclusive + MISSING_EVIDENCE gap."""
    paper = _make_paper(tmp_path)
    paper.data_files.append(
        _write_csv(paper.path, "results.csv", "percentage", ["10", "10"])
    )
    claim = Claim(
        claim_id="C-03",
        text="The intervention improved outcomes substantially in our cohort.",
        page=2,
        section="Discussion",
    )

    verdicts = verify_data_against_claims(paper, [claim])

    assert len(verdicts) == 1
    v = verdicts[0]
    assert v.claim_id == "C-03"
    assert v.channel == "data"
    assert v.status == "inconclusive"
    assert v.status != "verified"
    assert GapKind.MISSING_EVIDENCE in [gap.kind for gap in v.reporting_gaps]
    assert any(
        "nothing to compare" in gap.description for gap in v.reporting_gaps
    )


def test_verify_data_with_reported_value_but_no_data_is_inconclusive(
    tmp_path: Path,
) -> None:
    paper = _make_paper(tmp_path)  # no data files at all
    claim = Claim(
        claim_id="C-04",
        text="The cohort mean = 3.2 kg/m2 at baseline.",
        page=3,
        section="Results",
    )

    verdicts = verify_data_against_claims(paper, [claim])

    assert len(verdicts) == 1
    v = verdicts[0]
    assert v.claim_id == "C-04"
    assert v.status == "inconclusive"
    assert GapKind.MISSING_DATA in [gap.kind for gap in v.reporting_gaps]


def test_verify_data_returns_at_most_one_verdict_per_claim(tmp_path: Path) -> None:
    paper = _make_paper(tmp_path)
    claims = [
        Claim(claim_id="C-01", text="n = 500 participants enrolled.", page=1),
        Claim(
            claim_id="C-02",
            text="The intervention improved outcomes substantially.",
            page=2,
        ),
    ]

    verdicts = verify_data_against_claims(paper, claims)

    assert len(verdicts) == len(claims)
    assert [v.claim_id for v in verdicts] == ["C-01", "C-02"]
    assert all(v.channel == "data" for v in verdicts)


# ---------------------------------------------------------------------------
# bug 1c/1d/1f: code execution verdicts
# ---------------------------------------------------------------------------


def test_verify_code_execution_returns_artefact_verdicts(tmp_path: Path) -> None:
    paper = _make_paper(tmp_path)
    script = paper.path / "analysis.R"
    script.write_text("x <- 1\n", encoding="utf-8")
    paper.code_files.append(script)

    verdicts = verify_code_execution(paper, timeout=10)

    assert len(verdicts) == 1
    v = verdicts[0]
    assert v.claim_id == ""
    assert v.channel == "code"
    assert v.status in {"verified", "failed", "not_runnable"}
    # Citation points at the real file, never at an invented page.
    assert "analysis.R:1" in v.citation


def test_verify_code_execution_runs_ipynb_as_python(tmp_path: Path) -> None:
    """Bug: `.ipynb` was executed as R. It must run its code cells as python."""
    paper = _make_paper(tmp_path)
    nb = nbformat.v4.new_notebook()
    nb.cells.append(nbformat.v4.new_code_cell("print('nb-ok')"))
    nb_path = paper.path / "analysis.ipynb"
    nbformat.write(nb, str(nb_path))
    paper.code_files.append(nb_path)

    verdicts = verify_code_execution(paper, timeout=30)

    assert len(verdicts) == 1
    v = verdicts[0]
    assert v.claim_id == ""
    assert v.channel == "code"
    assert v.status == "verified"
    assert "nb-ok" in v.evidence.text


def test_verify_code_execution_timeout_comes_from_settings_and_override(
    tmp_path: Path,
) -> None:
    paper = _make_paper(tmp_path)
    script = paper.path / "analysis.py"
    script.write_text("pass\n", encoding="utf-8")
    paper.code_files.append(script)
    fake_result = {
        "stdout": "",
        "stderr": "",
        "returncode": 0,
        "timed_out": False,
        "work_dir": str(paper.path),
    }

    with patch(
        "reviewer_ai.verification.code_data_verifier.execute_code",
        return_value=fake_result,
    ) as mock_exec:
        verify_code_execution(paper, timeout=7)
        assert mock_exec.call_args.kwargs["timeout"] == 7

    with patch(
        "reviewer_ai.verification.code_data_verifier.execute_code",
        return_value=fake_result,
    ) as mock_exec, patch(
        "reviewer_ai.verification.code_data_verifier.settings"
    ) as mock_settings:
        mock_settings.SANDBOX_TIMEOUT = 11
        verify_code_execution(paper)
        assert mock_exec.call_args.kwargs["timeout"] == 11


# ---------------------------------------------------------------------------
# bug 3d: one consolidated verdict per claim
# ---------------------------------------------------------------------------


def test_consolidate_data_failed_overrides_textual_verified() -> None:
    textual = [_verdict("verified", "C-01", notes="textual says ok")]
    data = [_verdict("failed", "C-01", notes="discrepancy", channel="data")]

    out = _consolidate_verdicts(textual, data, [])

    assert len(out) == 1
    assert out[0].claim_id == "C-01"
    assert out[0].status == "failed"
    assert "discrepancy" in out[0].notes


def test_consolidate_data_inconclusive_keeps_base_status_and_prefixes_notes() -> None:
    textual = [_verdict("verified", "C-01", notes="textual says ok")]
    data = [
        _verdict("inconclusive", "C-01", notes="nothing to compare", channel="data")
    ]

    out = _consolidate_verdicts(textual, data, [])

    assert len(out) == 1
    assert out[0].status == "verified"
    assert "data check:" in out[0].notes
    assert "nothing to compare" in out[0].notes


def test_consolidate_data_only_claim_becomes_the_verdict() -> None:
    data = [_verdict("failed", "C-07", notes="mismatch", channel="data")]

    out = _consolidate_verdicts([], data, [])

    assert len(out) == 1
    assert out[0].claim_id == "C-07"
    assert out[0].status == "failed"
    assert out[0].channel == "data"


def test_consolidate_artefacts_pass_through_after_claim_verdicts() -> None:
    textual = [_verdict("verified", "C-01")]
    code = [_verdict("not_runnable", "", notes="no Rscript", channel="code")]

    out = _consolidate_verdicts(textual, [], code)

    assert [v.claim_id for v in out] == ["C-01", ""]
    assert out[1].channel == "code"
    assert out[1].status == "not_runnable"


def test_consolidate_exactly_one_verdict_per_claim() -> None:
    textual = [
        _verdict("verified", "C-01", notes="t1"),
        _verdict("verified", "C-02", notes="t2"),
    ]
    data = [
        _verdict("failed", "C-01", notes="d1", channel="data"),
        _verdict("inconclusive", "C-02", notes="d2", channel="data"),
    ]
    code = [
        _verdict("verified", "", channel="code"),
        _verdict("failed", "", channel="code"),
    ]

    out = _consolidate_verdicts(textual, data, code)

    claim_ids = [v.claim_id for v in out if v.claim_id]
    assert claim_ids == ["C-01", "C-02"]
    assert len(claim_ids) == len(set(claim_ids))
    assert len(out) == 4  # 2 claim verdicts + 2 artefacts
    assert out[0].status == "failed"  # data failed wins
    assert out[1].status == "verified"  # data inconclusive keeps base
    assert "data check:" in out[1].notes
    assert all(v.claim_id == "" for v in out[2:])  # artefacts last


def test_consolidate_accumulates_reporting_gaps_from_all_channels() -> None:
    base_gap = ReportingGap(
        kind=GapKind.MISSING_FIGURE, description="figure never seen"
    )
    data_gap = ReportingGap(
        kind=GapKind.MISSING_DATA, description="no dataset deposited"
    )
    textual = [_verdict("verified", "C-01", gaps=[base_gap])]
    data = [
        _verdict(
            "inconclusive",
            "C-01",
            notes="nothing to compare",
            channel="data",
            gaps=[data_gap],
        )
    ]

    out = _consolidate_verdicts(textual, data, [])

    assert out[0].status == "verified"
    assert base_gap in out[0].reporting_gaps
    assert data_gap in out[0].reporting_gaps


# ---------------------------------------------------------------------------
# bug 3b/3c: full pipeline run
# ---------------------------------------------------------------------------


def test_run_full_review_end_to_end(tmp_path: Path) -> None:
    papers_dir = tmp_path / "papers"
    folder = papers_dir / "00_Synthetic"
    folder.mkdir(parents=True)
    shutil.copy(FIXTURE_PDF, folder / "paper.pdf")
    (folder / "analysis.R").write_text("x <- 1\n", encoding="utf-8")

    # Supplement PDF with a marker that must NOT leak into raw_text.
    supp_dir = folder / "supplements"
    supp_dir.mkdir()
    supplementary_table = supp_dir / "supplementary_table.csv"
    supplementary_table.write_text(
        "group,value\ncontrol,0.2\nintervention,0.3\n", encoding="utf-8"
    )
    supp_doc = pymupdf.open()
    supp_page = supp_doc.new_page()
    supp_page.insert_text((72, 72), "SUPPLEMENT-MARKER appendix material.")
    supp_doc.save(str(supp_dir / "appendix.pdf"))
    supp_doc.close()

    claims_jsonl = json.dumps(
        {
            "claim_id": "C-01",
            "text": "The adjusted hazard ratio was 0.71.",
            "page": 1,
            "section": "Results",
            "figure": None,
            "table": None,
        }
    )
    verdict_json = json.dumps(
        {
            "status": "verified",
            "confidence": 0.9,
            "evidence": "Synthetic textual evidence.",
            "citation": "[00_Synthetic | pág. 1]",
            "notes": "synthetic",
        }
    )

    def fake_chat(provider, model, messages, temperature=0.0, **kwargs):
        prompt = messages[-1].get("content", "") if messages else ""
        if "JSONL" in prompt or "Extraer las afirmaciones" in prompt:
            return claims_jsonl
        return verdict_json

    output_base = tmp_path / "outputs"
    with patch(
        "reviewer_ai.llm.provider.chat_completion", side_effect=fake_chat
    ), patch(
        "reviewer_ai.verification.claim_extractor.chat_completion",
        side_effect=fake_chat,
    ), patch(
        "reviewer_ai.verification.textual_verifier.chat_completion",
        side_effect=fake_chat,
    ), patch(
        "reviewer_ai.verification.textual_verifier.get_embedding",
        return_value=[1.0, 0.0],
    ), patch(
        "reviewer_ai.core.pipeline.get_embedding", return_value=[0.0]
    ):
        results = run_full_review(
            papers_dir=str(papers_dir),
            output_base=output_base,
            llm_provider="openai",
            llm_model="gpt-3.5-turbo",
            embedding_provider="openai",
            embedding_model="text-embedding-3-small",
            sandbox_timeout=5,
        )

    # Outputs written by the pipeline (dossiers + summary, each once).
    assert (output_base / "dossiers" / "00_Synthetic.md").is_file()
    assert (output_base / "dossiers" / "00_Synthetic.json").is_file()
    assert (output_base / "summary" / "collection_summary.md").is_file()
    assert (output_base / "summary" / "collection_summary.json").is_file()

    # summary_paths is returned by the pipeline (the CLI must not rewrite it).
    assert results["summary_paths"]["markdown"] == (
        output_base / "summary" / "collection_summary.md"
    )
    assert results["summary_paths"]["json"] == (
        output_base / "summary" / "collection_summary.json"
    )
    assert isinstance(results["summary_paths"]["markdown"], Path)
    assert results["total_papers"] == 1

    paper = results["papers"][0]
    # bug 3a: a `.R` file in the folder must be picked up (case bug).
    assert any(cf.name == "analysis.R" for cf in paper.code_files)

    # bug 3b: supplements are parsed into their own text field.
    assert any(sf.name == "appendix.pdf" for sf in paper.supplementary)
    assert "SUPPLEMENT-MARKER" in paper.supplementary_text
    assert supplementary_table in paper.data_files
    assert paper.raw_text.strip()
    assert "SUPPLEMENT-MARKER" not in paper.raw_text

    # bug 3d: at most ONE verdict per claim id.
    claim_ids = [v.claim_id for v in paper.verdicts if v.claim_id]
    assert len(claim_ids) == len(set(claim_ids))


# ---------------------------------------------------------------------------
# bug 4: summary_writer double percent
# ---------------------------------------------------------------------------


def test_write_collection_summary_single_percent(tmp_path: Path) -> None:
    paper = Paper(paper_id="01_Test", path=tmp_path, pdf_path=tmp_path / "paper.pdf")
    paper.claims.append(Claim(claim_id="C-01", text="Some claim.", page=1))
    pdf = pymupdf.open()
    pdf_page = pdf.new_page()
    pdf_page.insert_text((72, 72), "ok")
    pdf.save(str(paper.pdf_path))
    pdf.close()
    paper.raw_text = "\n--- PAGE 1 ---\nok\n"
    paper.pdf_page_numbers = [1]
    paper.verdicts.append(
        Verdict(
            status="verified",
            evidence=Evidence(
                source="[01_Test | pág. 1]", text="ok", location="pág. 1"
            ),
            citation="[01_Test | pág. 1]",
            claim_id="C-01",
        )
    )

    out = write_collection_summary([paper], tmp_path / "summary")

    assert out["markdown"].is_file()
    assert out["json"].is_file()
    md = out["markdown"].read_text(encoding="utf-8")
    assert "%%" not in md
    assert "100.0%" in md


# ---------------------------------------------------------------------------
# bug 5: dossier_writer Python 3.10 syntax
# ---------------------------------------------------------------------------


def test_write_dossier_renders_inconclusive_count_as_number(tmp_path: Path) -> None:
    paper = Paper(paper_id="02_Test", path=tmp_path, pdf_path=tmp_path / "paper.pdf")
    paper.claims.append(
        Claim(
            claim_id="C-01",
            text="A claim that needs additional evidence.",
            page=1,
        )
    )
    paper.verdicts.append(
        Verdict(
            status="inconclusive",
            evidence=Evidence(
                source="[02_Test | pág. 1]", text="nothing", location="pág. 1"
            ),
            citation="[02_Test | pág. 1]",
            notes="nothing to compare",
            claim_id="C-01",
        )
    )

    out = write_dossier(paper, tmp_path / "dossiers")

    assert out["markdown"].is_file()
    assert out["json"].is_file()
    md = out["markdown"].read_text(encoding="utf-8")
    # The count is rendered as a number, not as a literal generator expression.
    assert "- **Inconclusivas:** 1" in md
    assert "sum(1 for v in" not in md
    # Presentation layer renders inconclusive as "Cannot be assessed".
    assert "Cannot be assessed" in md


# ---------------------------------------------------------------------------
# bug 6: CLI does not write the summary twice, no 'dossers' typo
# ---------------------------------------------------------------------------


def test_cli_review_prints_dossiers_and_summary_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from reviewer_ai.cli.main import cli

    out_dir = tmp_path / "outputs"
    md_path = out_dir / "summary" / "collection_summary.md"
    json_path = out_dir / "summary" / "collection_summary.json"
    fake_results = {
        "total_papers": 1,
        "total_claims": 0,
        "verified": 0,
        "failed": 0,
        "inconclusive": 0,
        "not_runnable": 0,
        "papers": [],
        "summary_paths": {"markdown": md_path, "json": json_path},
    }

    with patch(
        "reviewer_ai.cli.main.run_full_review", return_value=fake_results
    ), patch(
        "reviewer_ai.cli.main.write_collection_summary"
    ) as mock_summary, patch.object(
        sys,
        "argv",
        ["reviewer-ai", "review", str(tmp_path), "--output", str(out_dir)],
    ):
        cli()

    # The pipeline owns the single summary write; the CLI must not call it.
    mock_summary.assert_not_called()

    captured = capsys.readouterr().out
    assert "dossiers" in captured
    assert "dossers" not in captured
    assert str(md_path) in captured


# ---------------------------------------------------------------------------
# bug 7: sandbox executor
# ---------------------------------------------------------------------------


def test_execute_code_timeout_kills_child() -> None:
    start = time.monotonic()
    result = execute_code(
        "import time\ntime.sleep(30)\n", timeout=1, language="python"
    )
    elapsed = time.monotonic() - start

    assert result["timed_out"] is True
    assert result["returncode"] == -1
    assert "work_dir" in result
    # subprocess.run kills the child on timeout; the call must return fast.
    assert elapsed < 15


def test_execute_code_returns_all_keys_on_success() -> None:
    result = execute_code("print('ok')", timeout=30, language="python")

    assert result["returncode"] == 0
    assert result["timed_out"] is False
    assert "ok" in result["stdout"]
    for key in ("stdout", "stderr", "returncode", "timed_out", "work_dir"):
        assert key in result


def test_execute_code_unsupported_language_returns_all_keys() -> None:
    result = execute_code("x <- 1", timeout=5, language="cobol")

    assert result["returncode"] == -1
    assert result["timed_out"] is False
    for key in ("stdout", "stderr", "returncode", "timed_out", "work_dir"):
        assert key in result


# ---------------------------------------------------------------------------
# bug 3c: the summary is written exactly once (by the pipeline)
# ---------------------------------------------------------------------------


def test_pipeline_is_the_single_summary_writer(tmp_path: Path) -> None:
    """Phase 6 returns the paths; nothing else may rewrite the summary."""
    papers_dir = tmp_path / "papers"
    folder = papers_dir / "00_Synthetic"
    folder.mkdir(parents=True)
    shutil.copy(FIXTURE_PDF, folder / "paper.pdf")

    def fake_chat(provider, model, messages, temperature=0.0, **kwargs):
        return json.dumps(
            {
                "status": "inconclusive",
                "confidence": 0.1,
                "evidence": "none",
                "citation": "[00_Synthetic | pág. 1]",
            }
        )

    output_base = tmp_path / "outputs"
    with patch(
        "reviewer_ai.llm.provider.chat_completion", side_effect=fake_chat
    ), patch(
        "reviewer_ai.verification.claim_extractor.chat_completion",
        side_effect=fake_chat,
    ), patch(
        "reviewer_ai.verification.textual_verifier.chat_completion",
        side_effect=fake_chat,
    ):
        results = run_full_review(
            papers_dir=str(papers_dir),
            output_base=output_base,
            llm_provider="openai",
            llm_model="gpt-3.5-turbo",
            embedding_provider="openai",
            embedding_model="text-embedding-3-small",
            sandbox_timeout=5,
        )

    summary_md = results["summary_paths"]["markdown"]
    summary_json = results["summary_paths"]["json"]
    assert summary_md.is_file()
    assert summary_json.is_file()
    # Deterministic content: written once, containing the single-paper stats.
    first_content = summary_md.read_text(encoding="utf-8")
    assert "**Total de papers revisados:** 1" in first_content
    assert "%%" not in first_content
