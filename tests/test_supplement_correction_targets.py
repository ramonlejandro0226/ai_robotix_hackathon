"""Regression tests for supplement-correction target extraction.

Fragments below are copied from the real correction PDFs shipped with the
practice papers (Meigs 2008 and Mathys 2019), plus a whitespace-collapsed
variant that reproduces PDF text where spaces are lost.
"""

from __future__ import annotations

import re

from reviewer_ai.core.models import Claim
from reviewer_ai.verification.code_data_verifier import (
    _apply_documented_correction,
    _extract_correction_targets,
)


MEIGS_CORRECTION = (
    "In Table 2, the footnote symbol next to the P Value column head should "
    "be deleted, and in the data for rs864745, the value under Published P "
    "Value should read 4.6×10−5. In Figure 1, Panel A, the curves are "
    "incorrect relative to the y axis."
)

MATHYS_CORRECTION = (
    "In Supplementary Table 2, for the worksheets labelled ‘Ex’, ‘In’, ‘Ast’, "
    "‘Oli’, ‘Opc’ and ‘Mic’, the column labels ‘early.pathology.mean’ and "
    "‘late.\npathology.mean’ were inadvertently reversed under the "
    "‘early-pathology vs late-pathology differential expression’ heading "
    "(that is, columns Y and Z in each worksheet)."
)

MATHYS_CORRECTION_NO_SPACES = re.sub(r"\s+", "", MATHYS_CORRECTION)


def _claim(**kwargs) -> Claim:
    values = {"claim_id": "C-01", "text": "claim text", "page": 1}
    values.update(kwargs)
    return Claim(**values)


# ---------------------------------------------------------------------------
# Supplementary Table N must not register the bare Table N target
# ---------------------------------------------------------------------------


def test_mathys_targets_contain_only_supplementary_table_two() -> None:
    targets = _extract_correction_targets(MATHYS_CORRECTION)

    assert "S2" in targets["tables"]
    assert "2" not in targets["tables"]


def test_mathys_targets_when_spaces_are_lost() -> None:
    targets = _extract_correction_targets(MATHYS_CORRECTION_NO_SPACES)

    assert "S2" in targets["tables"]
    assert "2" not in targets["tables"]


def test_mathys_primary_table_two_is_not_flagged() -> None:
    primary = _claim(table="Table 2")
    supplementary = _claim(table="Supplementary Table 2")

    assert _apply_documented_correction(primary, MATHYS_CORRECTION)[0] is False
    assert _apply_documented_correction(
        primary, MATHYS_CORRECTION_NO_SPACES
    )[0] is False
    assert _apply_documented_correction(supplementary, MATHYS_CORRECTION)[0] is True


# ---------------------------------------------------------------------------
# Previously working Meigs targets must keep working
# ---------------------------------------------------------------------------


def test_meigs_table_and_figure_panels_are_preserved() -> None:
    targets = _extract_correction_targets(MEIGS_CORRECTION)

    assert "2" in targets["tables"]
    assert "3" not in targets["tables"]
    assert "1A" in targets["figures"]
    assert "1B" not in targets["figures"]

    assert _apply_documented_correction(_claim(table="Table 2"), MEIGS_CORRECTION)[0]
    assert not _apply_documented_correction(
        _claim(table="Table 3"), MEIGS_CORRECTION
    )[0]
    assert _apply_documented_correction(
        _claim(figure="Figure 1A"), MEIGS_CORRECTION
    )[0]
    assert not _apply_documented_correction(
        _claim(figure="Figure 1B"), MEIGS_CORRECTION
    )[0]


# ---------------------------------------------------------------------------
# Worksheets: quoted names only, compared by exact sheet name
# ---------------------------------------------------------------------------


def test_only_quoted_worksheet_names_are_extracted() -> None:
    targets = _extract_correction_targets(MATHYS_CORRECTION)

    assert set(targets["sheets"]) == {"Ex", "In", "Ast", "Oli", "Opc", "Mic"}
    assert not {"and", "the", "column", "labels", "early"} & set(
        targets["sheets"]
    )


def test_worksheet_names_when_spaces_are_lost() -> None:
    targets = _extract_correction_targets(MATHYS_CORRECTION_NO_SPACES)

    assert set(targets["sheets"]) == {"Ex", "In", "Ast", "Oli", "Opc", "Mic"}
    assert "and" not in targets["sheets"]


def test_sheet_match_uses_exact_real_sheet_name() -> None:
    corrected = _claim(data_file="data/supplementary_table_02.xlsx#Ex")

    assert _apply_documented_correction(corrected, MATHYS_CORRECTION)[0] is True


def test_stray_words_do_not_match_by_filename_substring() -> None:
    # "In" used to match "discrimination" because sheets were compared as
    # substrings of the file path.
    unrelated = _claim(data_file="data/discrimination.csv")

    assert _apply_documented_correction(unrelated, MATHYS_CORRECTION)[0] is False


def test_sheet_named_in_source_location_matches() -> None:
    corrected = _claim(
        data_file="data/supplementary_table_02.xlsx",
        source_location="Supplementary Table 2, worksheet Oli",
    )

    assert _apply_documented_correction(corrected, MATHYS_CORRECTION)[0] is True


def test_mathys_inverted_column_is_still_detected() -> None:
    claim = _claim(column="early.pathology.mean")

    assert _apply_documented_correction(claim, MATHYS_CORRECTION)[0] is True
