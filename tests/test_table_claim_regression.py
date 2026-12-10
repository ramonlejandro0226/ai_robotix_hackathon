from pathlib import Path
from types import SimpleNamespace
import json

import pandas as pd
import pymupdf
import inspect

from ai_reviewer.contracts import GapKind
from reviewer_ai.core.citations import normalize_table_figure_id
from reviewer_ai.core.models import Claim, Evidence, Paper, Verdict
from reviewer_ai.output.dossier_writer import write_dossier
from reviewer_ai.core.pipeline import run_full_review
from reviewer_ai.verification.code_data_verifier import (
    _apply_structured_correction,
    _apply_documented_correction,
    _extract_correction_targets,
    _resolve_claim_data_file,
    verify_data_against_claims,
)
import reviewer_ai.verification.code_data_verifier as code_data_verifier


def _paper(tmp_path: Path) -> Paper:
    folder = tmp_path / "synthetic"
    folder.mkdir()
    pdf = folder / "paper.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Results: Table 3")
    doc.save(str(pdf))
    doc.close()
    paper = Paper(paper_id="synthetic", path=folder, pdf_path=pdf)
    paper.raw_text = "--- PAGE 1 ---\nResults: Table 3"
    paper.pdf_page_numbers = [1]
    data_dir = folder / "data"
    data_dir.mkdir()
    table = data_dir / "table_3_model_discrimination.csv"
    table.write_text(
        "model,c_statistic_with_score,p_value_for_difference\n"
        "Sex,0.581,0.01\n"
        "Clinical risk factors,0.901,0.49\n",
        encoding="utf-8",
    )
    paper.data_files = [table]
    return paper


def test_code_verifier_uses_python310_compatible_replace() -> None:
    source = inspect.getsource(code_data_verifier)
    assert "copy.replace(" not in source
    assert "dataclasses.replace(" in source


def test_normalize_table_figure_ids() -> None:
    cases = {
        "Table 3": "3",
        "Tabla 3": "3",
        "Table 3.": "3",
        "Figure 1B": "1B",
        "Fig. 1b": "1B",
        "Figura 1B": "1B",
        "Supplementary Table S3": "S3",
        None: None,
        "": None,
        "nonsense": None,
    }
    for raw, expected in cases.items():
        assert normalize_table_figure_id(raw) == expected


def test_meigs_table3_claim_cases(tmp_path: Path) -> None:
    paper = _paper(tmp_path)

    equal = Claim(
        claim_id="C-01",
        text="Sex model c statistic is 0.581.",
        page=1,
        table="Table 3",
        reported_value=0.581,
        data_file="data/table_3_model_discrimination.csv",
        row="Sex",
        column="c_statistic_with_score",
    )
    mismatch = Claim(
        claim_id="C-02",
        text="Sex model c statistic is 0.59.",
        page=1,
        table="Table 3",
        reported_value=0.59,
        data_file="data/table_3_model_discrimination.csv",
        row="Sex",
        column="c_statistic_with_score",
    )
    no_location = Claim(
        claim_id="C-03",
        text="A c statistic is 0.59.",
        page=1,
        table="Table 3",
        reported_value=0.59,
        data_file="data/table_3_model_discrimination.csv",
    )
    p_mismatch = Claim(
        claim_id="C-04",
        text="Sex model p-value is 0.05.",
        page=1,
        table="Table 3",
        reported_value=0.05,
        data_file="data/table_3_model_discrimination.csv",
        row="Sex",
        column="p_value_for_difference",
    )

    verdicts = verify_data_against_claims(
        paper, [equal, mismatch, no_location, p_mismatch]
    )
    assert verdicts[0].status == "verified"
    assert verdicts[1].status == "failed"
    assert verdicts[2].status == "inconclusive"
    assert verdicts[3].status == "failed"
    assert "[synthetic | data/table_3_model_discrimination.csv:" in verdicts[1].notes
    assert "[synthetic | pág. 1" in verdicts[1].notes


def test_rounding_rule_and_missing_row_or_column(tmp_path: Path) -> None:
    paper = _paper(tmp_path)

    rounded = Claim(
        claim_id="C-01", text="0.58", page=1, table="Table 3",
        reported_value=0.58,
        data_file="data/table_3_model_discrimination.csv",
        row="Sex", column="c_statistic_with_score",
    )
    missing_row = Claim(
        claim_id="C-02", text="0.581", page=1, table="Table 3",
        reported_value=0.581,
        data_file="data/table_3_model_discrimination.csv",
        row="Missing", column="c_statistic_with_score",
    )
    missing_column = Claim(
        claim_id="C-03", text="0.581", page=1, table="Table 3",
        reported_value=0.581,
        data_file="data/table_3_model_discrimination.csv",
        row="Sex", column="missing_column",
    )
    verdicts = verify_data_against_claims(
        paper, [rounded, missing_row, missing_column]
    )
    assert verdicts[0].status == "verified"
    for verdict in verdicts[1:]:
        assert verdict.status == "inconclusive"
        assert any(g.kind is GapKind.MISSING_DATA for g in verdict.reporting_gaps)


def test_imprecise_values_do_not_verify_by_rounding(tmp_path: Path) -> None:
    paper = _paper(tmp_path)
    paper.data_files[0].write_text(
        "model,c_statistic_with_score,p_value_for_difference\n"
        "Sex,0.652,0.01\n",
        encoding="utf-8",
    )
    singular = Claim(
        claim_id="C-01",
        text="The c statistic is 0.7.",
        page=1,
        table="3",
        reported_value=0.7,
        data_file="data/table_3_model_discrimination.csv",
        row="Sex",
        column="c_statistic_with_score",
    )
    multiple = Claim(
        claim_id="C-02",
        text="The c statistic is 0.7.",
        page=1,
        table="3",
        data_file="data/table_3_model_discrimination.csv",
    )
    multiple.reported_values = [
        {"value": 0.7, "row": "Sex", "column": "c_statistic_with_score"}
    ]

    verdicts = verify_data_against_claims(paper, [singular, multiple])

    assert all(verdict.status == "inconclusive" for verdict in verdicts)
    assert all(
        "valores demasiado imprecisos para verificar" in verdict.notes
        for verdict in verdicts
    )

    paper.data_files[0].write_text(
        "model,c_statistic_with_score,p_value_for_difference\n"
        "Sex,0.7,0.01\n",
        encoding="utf-8",
    )
    exact = verify_data_against_claims(paper, [singular])[0]
    assert exact.status == "verified"


def test_multiple_reported_values_require_one_matching_row(tmp_path: Path) -> None:
    paper = _paper(tmp_path)
    table_path = paper.data_files[0]
    table_path.write_text(
        "model,c_statistic_without_score,c_statistic_with_score,p_value_for_difference\n"
        "Sex,0.534,0.581,0.01\n"
        "Age,0.612,0.619,0.02\n",
        encoding="utf-8",
    )
    matching = Claim(
        claim_id="C-01",
        text="C statistic was 0.534 without and 0.581 with score, P = 0.01.",
        page=1,
        table="3",
        data_file="data/table_3_model_discrimination.csv",
    )
    matching.reported_values = [
        {"value": 0.534, "column": "c_statistic_without_score"},
        {"value": 0.581, "column": "c_statistic_with_score"},
        {"value": 0.01, "column": "p_value_for_difference"},
    ]

    verdict = verify_data_against_claims(paper, [matching])[0]

    assert verdict.status == "verified"
    assert "[synthetic | data/table_3_model_discrimination.csv:" in verdict.notes

    partial = Claim(
        claim_id="C-02",
        text="C statistic was 0.534 without and 0.59 with score, P = 0.01.",
        page=1,
        table="3",
        data_file="data/table_3_model_discrimination.csv",
    )
    partial.reported_values = [
        {"value": 0.534, "column": "c_statistic_without_score"},
        {"value": 0.59, "column": "c_statistic_with_score"},
        {"value": 0.01, "column": "p_value_for_difference"},
    ]

    partial_verdict = verify_data_against_claims(paper, [partial])[0]
    assert partial_verdict.status == "inconclusive"
    assert any(
        gap.kind is GapKind.CONTRADICTORY_SOURCES
        and "2 de 3" in gap.description
        for gap in partial_verdict.reporting_gaps
    )


def test_numeric_content_match_does_not_use_substrings(tmp_path: Path) -> None:
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir()
    df = pd.DataFrame({"value": [1041, 0.50]})
    result = SimpleNamespace(df=df)
    claim = Claim(
        claim_id="C-01",
        text="41",
        reported_value=41,
        data_file="data.csv",
        page=1,
    )
    assert _resolve_claim_data_file(claim, {"data.csv": result}) == [("data.csv", result)]

    result2 = SimpleNamespace(df=pd.DataFrame({"value": [1041]}))
    matches = []
    for _, row in result2.df.iterrows():
        for value in row.tolist():
            try:
                matches.append(abs(float(value) - 41.0) <= 1e-12)
            except Exception:
                pass
    assert not any(matches)


def test_multisheet_xlsx_is_ambiguous_without_sheet_hint(tmp_path: Path) -> None:
    result = SimpleNamespace(
        df=pd.DataFrame(),
        sheets={
            "Table S1": pd.DataFrame({"value": [1]}),
            "Table S2": pd.DataFrame({"value": [2]}),
        },
    )
    claim = Claim(
        claim_id="C-01",
        text="value 1",
        reported_value=1,
        data_file="supplementary_tables.xlsx",
        table="Table S3",
        page=1,
    )
    assert _resolve_claim_data_file(
        claim, {"data/supplementary_tables.xlsx": result}
    ) == []


def test_table_identifier_resolves_meigs_file_without_data_file(
    tmp_path: Path,
) -> None:
    paper = _paper(tmp_path)
    target_file = paper.data_files[0]
    target_file.write_text(
        "model,c_statistic_without_score,c_statistic_with_score,p_value_for_difference\n"
        "Sex,0.534,0.581,0.01\n",
        encoding="utf-8",
    )
    distractor = target_file.with_name("table_30_controls.csv")
    distractor.write_text("model,value\nControls,30\n", encoding="utf-8")
    paper.data_files.append(distractor)
    claim = Claim(
        claim_id="C-01",
        text="Discrimination statistics differ by model.",
        page=1,
        table="3",
        reported_values=[
            {
                "value": 0.534,
                "row": "Sex",
                "column": "c_statistic_without_score",
            },
            {
                "value": 0.581,
                "row": "Sex",
                "column": "c_statistic_with_score",
            },
            {
                "value": 0.01,
                "row": "Sex",
                "column": "p_value_for_difference",
            },
        ],
    )
    resolved = _resolve_claim_data_file(
        claim,
        {
            "data/table_3_model_discrimination.csv": SimpleNamespace(
                df=pd.read_csv(target_file, dtype=str)
            ),
            "data/table_30_controls.csv": SimpleNamespace(
                df=pd.read_csv(distractor, dtype=str)
            ),
        },
    )

    assert len(resolved) == 1
    assert resolved[0][0] == "data/table_3_model_discrimination.csv"
    verdict = verify_data_against_claims(paper, [claim])[0]
    assert verdict.status == "verified"
    assert verdict.evidence.location == "Sex"
    assert "[synthetic | data/table_3_model_discrimination.csv:" in verdict.notes


def test_table_number_uses_boundaries_and_figure_id_matches_filename(
    tmp_path: Path,
) -> None:
    table3 = SimpleNamespace(df=pd.DataFrame({"value": [3]}))
    table30 = SimpleNamespace(df=pd.DataFrame({"value": [30]}))
    figure_1b = SimpleNamespace(df=pd.DataFrame({"value": [1]}))
    claim3 = Claim(
        claim_id="C-01", text="table result", page=1, table="3"
    )
    claim_figure = Claim(
        claim_id="C-02", text="figure result", page=1, figure="1B"
    )

    resolved_table = _resolve_claim_data_file(
        claim3,
        {
            "data/table_30_controls.csv": table30,
            "data/table_3_model.csv": table3,
        },
    )
    resolved_figure = _resolve_claim_data_file(
        claim_figure,
        {
            "data/figure_1b_counts.csv": figure_1b,
            "data/table_3_model.csv": table3,
        },
    )

    assert resolved_table == [("data/table_3_model.csv", table3)]
    assert resolved_figure == [("data/figure_1b_counts.csv", figure_1b)]


def test_multiple_files_matching_table_identifier_are_ambiguous() -> None:
    claim = Claim(claim_id="C-01", text="table", page=1, table="3")
    files = {
        "data/table_3_main.csv": SimpleNamespace(
            df=pd.DataFrame({"value": [1]})
        ),
        "data/table_3_supplement.csv": SimpleNamespace(
            df=pd.DataFrame({"value": [2]})
        ),
    }

    assert _resolve_claim_data_file(claim, files) == []


def test_source_location_table_label_resolves_normalized_filename() -> None:
    target = SimpleNamespace(df=pd.DataFrame({"value": [1]}))
    distractor = SimpleNamespace(df=pd.DataFrame({"value": [30]}))
    claim = Claim(
        claim_id="C-01",
        text="A result",
        page=1,
        source_location="Results, Table 3",
    )

    resolved = _resolve_claim_data_file(
        claim,
        {
            "data/table_30_controls.csv": distractor,
            "data/table3_model.csv": target,
        },
    )

    assert resolved == [("data/table3_model.csv", target)]


def test_content_resolution_scores_all_reported_values_and_requires_unique_winner(
) -> None:
    claim = Claim(
        claim_id="C-01",
        text="A claim containing multiple values.",
        reported_values=[
            {"value": 0.11},
            {"value": 0.22},
            {"value": 0.33},
        ],
    )
    best = SimpleNamespace(df=pd.DataFrame({"value": [0.11, 0.22, 0.33]}))
    partial = SimpleNamespace(df=pd.DataFrame({"value": [0.11, 0.90]}))
    winner = _resolve_claim_data_file(
        claim,
        {"data/candidate_a.csv": partial, "data/candidate_b.csv": best},
    )

    tied_a = SimpleNamespace(df=pd.DataFrame({"value": [0.11, 0.22]}))
    tied_b = SimpleNamespace(df=pd.DataFrame({"value": [0.22, 0.33]}))
    tied = _resolve_claim_data_file(
        claim,
        {"data/tied_a.csv": tied_a, "data/tied_b.csv": tied_b},
    )

    assert winner == [("data/candidate_b.csv", best)]
    assert tied == []


def test_extract_documented_correction_targets_handles_pasted_text() -> None:
    meigs = (
        "InTable2, publishedPValueshouldread4.6×10−5. "
        "InFigure1,PanelA,the curves are incorrect."
    )
    targets = _extract_correction_targets(meigs)
    assert "2" in targets["tables"]
    assert "1A" in targets["figures"]
    assert targets["structural_columns"] == []


def test_real_correction_pdfs_extract_generic_targets() -> None:
    root = Path(__file__).resolve().parents[1]
    meigs_pdf = (
        root
        / "AI_Robotix_Hackathon_Papers"
        / "01_Meigs_2008_Type_2_Diabetes"
        / "supplements"
        / "correction.pdf"
    )
    mathys_pdf = (
        root
        / "AI_Robotix_Hackathon_Papers"
        / "05_Mathys_2019_Alzheimers_Single_Cell"
        / "supplements"
        / "author_correction.pdf"
    )
    meigs_text = "\n".join(
        page.get_text("text") for page in pymupdf.open(str(meigs_pdf))
    )
    mathys_text = "\n".join(
        page.get_text("text") for page in pymupdf.open(str(mathys_pdf))
    )
    meigs_targets = _extract_correction_targets(meigs_text)
    mathys_targets = _extract_correction_targets(mathys_text)
    assert "2" in meigs_targets["tables"]
    assert "1A" in meigs_targets["figures"]
    assert "S2" in mathys_targets["tables"]
    assert {"early.pathology.mean", "late.pathology.mean"} <= set(
        mathys_targets["structural_columns"]
    )


def test_extract_documented_correction_targets_for_inverted_columns() -> None:
    mathys = (
        "In Supplementary Table 2, for worksheets Ex, In, Ast, Oli, Opc and Mic, "
        "the column labels early.pathology.mean and late.pathology.mean were inverted."
    )
    targets = _extract_correction_targets(mathys)
    assert "S2" in targets["tables"]
    assert {"Ex", "In", "Ast", "Oli", "Opc", "Mic"} <= set(targets["sheets"])
    assert {"early.pathology.mean", "late.pathology.mean"} <= set(
        targets["structural_columns"]
    )


def test_documented_correction_matches_claim_not_unrelated_claim() -> None:
    text = "InTable2, the published P value shouldread4.6×10−5."
    claim = Claim(claim_id="C-1", text="P=4.6e-5", page=1, table="Table 2")
    unrelated = Claim(claim_id="C-2", text="P=0.01", page=1, table="Table 3")
    matched, description = _apply_documented_correction(claim, text)
    unrelated_match, _ = _apply_documented_correction(unrelated, text)
    assert matched
    assert "corregida" in description.casefold()
    assert not unrelated_match


def test_correction_requires_matching_table_and_unit() -> None:
    claim = Claim(
        claim_id="C-01",
        text="Sex c statistic 0.581",
        table="Table 3",
        reported_value=0.581,
        unit="",
        page=1,
    )
    correction_text = (
        "Table 3 should read 0.619 instead of 0.581."
    )
    corrected = _apply_structured_correction(claim, correction_text)
    assert corrected.reported_value == 0.619

    unrelated = _apply_structured_correction(
        Claim(
            claim_id="C-02",
            text="Figure 1B",
            figure="Figure 1B",
            reported_value=41,
            page=1,
        ),
        "Table 3 should read 0.619 instead of 0.581.",
    )
    assert unrelated.reported_value == 41


def test_problem_claim_ids_do_not_break_dossier(tmp_path: Path) -> None:
    paper = _paper(tmp_path)
    paper.claims = [
        Claim(
            claim_id="C-01",
            text="Table 3 reports 0.581.",
            page=1,
            table="Table 3",
            figure="Figure 1B",
            reported_value=0.581,
            data_file="data/table_3_model_discrimination.csv",
            row="Sex",
            column="c_statistic_with_score",
        )
    ]
    paper.verdicts = verify_data_against_claims(paper, paper.claims)
    paths = write_dossier(paper, tmp_path / "out")
    assert paths["json"].is_file()


def test_mock_llm_integration_marks_cell_discrepancy_contradicted(
    tmp_path: Path, monkeypatch
) -> None:
    papers = tmp_path / "papers"
    folder = papers / "mock_paper"
    folder.mkdir(parents=True)
    doc = pymupdf.open()
    claim_text = "Sex model c statistic is 0.59."
    doc.new_page().insert_text((72, 72), "Table 3\n" + claim_text)
    doc.save(str(folder / "paper.pdf"))
    doc.close()
    data_dir = folder / "data"
    data_dir.mkdir()
    (data_dir / "table_3_model_discrimination.csv").write_text(
        "model,c_statistic_with_score,p_value_for_difference\n"
        "Sex,0.581,0.01\n",
        encoding="utf-8",
    )

    def fake_chat(provider, model, messages, temperature=0.0, **kwargs):
        prompt = messages[-1]["content"] if messages else ""
        if "Extraer las afirmaciones" in prompt:
            return json.dumps(
                {
                    "claim_id": "C-01",
                    "text": claim_text,
                    "page": 1,
                    "section": "Results",
                    "table": "Table 3",
                    "reported_value": 0.59,
                    "unit": "",
                    "source_location": "Table 3",
                    "data_file": "data/table_3_model_discrimination.csv",
                    "row": "Sex",
                    "column": "c_statistic_with_score",
                }
            )
        return json.dumps(
            {
                "status": "inconclusive",
                "confidence": 0.5,
                "evidence": "",
                "citation": "[mock_paper | pág. 1]",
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

    output = tmp_path / "output"
    run_full_review(
        papers_dir=str(papers),
        output_base=output,
        llm_provider="openai",
        llm_model="mock",
        embedding_provider="openai",
        embedding_model="mock",
        offline=False,
    )
    dossier = json.loads(
        (output / "dossiers" / "mock_paper.json").read_text(encoding="utf-8")
    )
    verdict = dossier["verdicts"][0]
    assert verdict["status"] == "failed"
    citations = " ".join(item["citation"] for item in verdict["evidence"])
    citations += " " + verdict["notes"]
    assert "[mock_paper | pág. 1" in citations
    assert "[mock_paper | data/table_3_model_discrimination.csv:" in citations
