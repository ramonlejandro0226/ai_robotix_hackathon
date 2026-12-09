from pathlib import Path

import pandas as pd

from ai_reviewer.contracts import ExtractedClaim
from reviewer_ai.core.models import Claim, Paper
from reviewer_ai.verification.claim_extractor import _validate_structured_fields
from reviewer_ai.verification.code_data_verifier import (
    _check_internal_consistency,
    _resolve_claim_data_file,
)


def test_extracted_claim_accepts_optional_numeric_provenance() -> None:
    claim = ExtractedClaim.model_validate(
        {
            "claim_id": "C-01",
            "text": "Table 2 reports 15%",
            "reported_value": 15,
            "unit": "%",
            "source_location": "Table 2",
            "data_file": "data/table_2.csv",
            "row": "overall",
            "column": "rate",
            "extra_ignored": "allowed only at extraction boundary",
        }
    )
    assert claim.reported_value == 15
    assert claim.data_file == "data/table_2.csv"


def test_extracted_claim_accepts_multiple_reported_values() -> None:
    claim = ExtractedClaim.model_validate(
        {
            "claim_id": "C-02",
            "text": "The statistic was 0.534 without and 0.581 with the score.",
            "reported_values": [
                {"value": 0.534, "label": "without score"},
                {
                    "value": 0.581,
                    "row": "Sex",
                    "column": "c_statistic_with_score",
                },
            ],
        }
    )

    assert [item.value for item in claim.reported_values] == [0.534, 0.581]
    assert claim.reported_values[1].row == "Sex"


def test_invalid_nested_reported_value_location_is_dropped_with_gap(
    tmp_path: Path,
) -> None:
    paper_dir = tmp_path / "paper"
    data_dir = paper_dir / "data"
    data_dir.mkdir(parents=True)
    table_path = data_dir / "table.csv"
    table_path.write_text("model,value\nSex,0.581\n", encoding="utf-8")
    paper = Paper(
        paper_id="paper",
        path=paper_dir,
        pdf_path=paper_dir / "paper.pdf",
        data_files=[table_path],
    )
    claim = Claim(
        claim_id="C-03",
        text="The value was 0.581.",
        data_file="data/table.csv",
        reported_values=[
            {"value": 0.581, "row": "missing", "column": "unknown"}
        ],
    )
    gaps = []

    _validate_structured_fields(claim, paper, gaps)

    assert claim.reported_values[0]["row"] is None
    assert claim.reported_values[0]["column"] is None
    assert gaps


def test_ambiguous_data_file_resolution_is_not_guessed(tmp_path: Path) -> None:
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir()
    first = paper_dir / "table_1.csv"
    second = paper_dir / "table_2.csv"
    pd.DataFrame({"value": [10]}).to_csv(first, index=False)
    pd.DataFrame({"value": [10]}).to_csv(second, index=False)
    data_files = {
        "data/table_1.csv": type("Result", (), {"df": pd.read_csv(first)})(),
        "data/table_2.csv": type("Result", (), {"df": pd.read_csv(second)})(),
    }
    claim = Claim(
        claim_id="C-01",
        text="The value is 10.",
        reported_value=10,
        source_location="Table",
        page=1,
    )
    assert _resolve_claim_data_file(claim, data_files) == []


def test_internal_count_sum_check_reports_mismatched_n() -> None:
    df = pd.DataFrame({"count": [100, 100, 100], "n": [400, None, None]})
    issues = _check_internal_consistency(df)
    assert any("differs from N" in issue for issue in issues)
