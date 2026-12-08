from pathlib import Path

import pandas as pd

from ai_reviewer.contracts import ExtractedClaim
from reviewer_ai.core.models import Claim, Paper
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
