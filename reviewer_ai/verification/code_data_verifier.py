"""Verify data and code associated with a paper.

Responsibilities:
1. Recalcular métricas sobre datos (CSV/XLSX) y comparar con valores reportados en el paper.
2. Ejecutar scripts de código Python/R/notebooks en sandbox (timeout configurable) y capturar errores.
3. Clasificar hallazgos en: verified / failed / inconclusive / not_runnable.

Anti-fabrication rule (data channel): a data verdict may only be
``verified``/``failed`` when a concrete reported value was extracted from the
claim text with a deterministic regex AND that value was actually compared
through ``ai_reviewer.validation.compare_reported_vs_recomputed``.  When no
reported value can be extracted (or it cannot be recomputed from the data
files) the verdict is ``inconclusive`` -- the presentation layer renders that
as "Cannot be assessed" -- and it carries a ``ReportingGap`` explaining what
is missing.  Averaging a column and calling it "verified" is never allowed.

Every verdict returned by ``verify_data_against_claims`` is a *claim* verdict:
exactly one per claim, with ``claim_id`` set and ``channel="data"``.
Verdicts returned by ``verify_code_execution`` are *artefact* verdicts: one
per code file, with ``claim_id=""`` and ``channel="code"``.
"""

from __future__ import annotations

import re
import copy
import dataclasses
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nbformat
import pandas as pd  # noqa: F401, needed for metric recalculation

from reviewer_ai.config import settings

# Import the citation layer BEFORE any ``ai_reviewer`` module: it puts
# ``src/`` on sys.path so the contract layer is importable from the legacy
# package (the CLI runs with the repo root as CWD, not with ``pythonpath=src``).
from reviewer_ai.core.citations import (
    make_paper_citation,
    normalize_table_figure_id,
    validate_citation_format,
)
from reviewer_ai.core.models import Claim, Evidence, Paper, Verdict
from reviewer_ai.ingest.data_parser import parse_data_file
from reviewer_ai.sandbox.executor import execute_code

from ai_reviewer.contracts import GapKind, ReportingGap, VerdictStatus
from ai_reviewer.validation import compare_reported_vs_recomputed


# ---------------------------------------------------------------------------
# Reported-value extraction (deterministic regex over the claim text)
# ---------------------------------------------------------------------------

# Ordered on purpose: first match per key wins, so extraction is deterministic.
_REPORTED_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("percentage", re.compile(r"(\d+(?:\.\d+)?)\s*%")),
    ("p_value", re.compile(r"\bp\s*[=<>]\s*(0?\.\d+)")),
    ("risk_difference", re.compile(r"risk\s+difference\s*(?:of|=|:)?\s*(-?\d+(?:\.\d+)?)")),
    ("hazard_ratio", re.compile(r"\bHR\s*(?:=|:)?\s*(\d+(?:\.\d+)?)")),
    ("mean", re.compile(r"\bmean\s*(?:=|:)?\s*(\d+(?:\.\d+)?)")),
    ("n", re.compile(r"\bn\s*=\s*(\d+)")),
)

# Which data-file columns can recompute which reported key.
_COLUMN_HINTS: Dict[str, Tuple[str, ...]] = {
    "percentage": ("percent", "pct", "rate"),
    "p_value": ("p_value", "pvalue", "pval"),
    "risk_difference": ("risk_diff",),
    "hazard_ratio": ("hazard",),
}


def _extract_reported_values(claim_text: str) -> Dict[str, float]:
    """Extract concrete reported values from the claim text.

    Returns a mapping like ``{"percentage": 15.0}``.  An empty dict means the
    claim reports no concrete number and therefore has nothing to compare
    against recomputed data (never ``verified``).
    """
    found: Dict[str, float] = {}
    for key, pattern in _REPORTED_PATTERNS:
        match = pattern.search(claim_text)
        if match:
            try:
                found[key] = float(match.group(1))
            except (TypeError, ValueError):
                continue
    return found


def _recompute_values(
    wanted: Any, data_files: Dict[str, Any]
) -> Dict[str, Tuple[float, str]]:
    """Locate explicitly named metric values; never average an arbitrary column."""
    recomputed: Dict[str, Tuple[float, str]] = {}
    parsed = [
        (name, data_files[name])
        for name in sorted(data_files)
        if data_files[name].df is not None
    ]
    if not parsed:
        return recomputed
    wanted = set(wanted)

    if "n" in wanted:
        for name, res in parsed:
            for col in res.df.columns:
                if str(col).lower() in {"n", "count", "total", "sample_size", "participants"}:
                    series = pd.to_numeric(res.df[col], errors="coerce").dropna()
                    if len(series) > 0:
                        recomputed["n"] = (float(series.max()), name)
                        break
            if "n" in recomputed:
                break

    for key, hints in _COLUMN_HINTS.items():
        if key not in wanted:
            continue
        for name, res in parsed:
            for col in res.df.columns:
                col_lower = str(col).lower()
                if any(hint in col_lower for hint in hints):
                    series = pd.to_numeric(res.df[col], errors="coerce").dropna()
                    if len(series) > 0 and (len(series) == 1 or series.nunique() == 1):
                        recomputed[key] = (float(series.mean()), name)
                        break
            if key in recomputed:
                break

    return recomputed


def _resolve_sheet_candidate(
    claim: Claim,
    name: str,
    result: Any,
) -> List[Tuple[str, Any]]:
    """Resolve a named XLSX sheet; never choose one arbitrarily."""
    sheets = getattr(result, "sheets", None)
    if not sheets:
        return [(name, result)]
    hints = []
    for value in (claim.table, claim.figure, claim.source_location):
        if value:
            hints.append(str(value).lower())
    matches: dict[str, Any] = {}
    for sheet_name, df in sheets.items():
        sheet_lower = sheet_name.lower()
        if any(
            normalize_table_figure_id(hint)
            and normalize_table_figure_id(hint).lower() in sheet_lower
            for hint in hints
        ):
            matches[sheet_name] = df
    if len(matches) == 1:
        chosen = copy.copy(result)
        chosen.df = next(iter(matches.values()))
        return [(name + "#" + next(iter(matches)), chosen)]
    return []


def _claim_table_figure_tokens(claim: Claim) -> set[str]:
    """Create bounded filename patterns from normalized table/figure labels."""
    identifiers: list[tuple[str, object]] = []
    if claim.table:
        identifiers.append(("table", claim.table))
    if claim.figure:
        identifiers.append(("figure", claim.figure))

    for location in (claim.source_location or "",):
        for match in re.finditer(
            r"(?i)\b(table|tabla|figure|figura|fig\.?)\s*"
            r"([A-Za-z]?[0-9]+[A-Za-z0-9]*)\b",
            location,
        ):
            kind = match.group(1).casefold()
            identifiers.append(
                ("figure" if kind in {"figure", "figura", "fig."} else "table", match.group(2))
            )

    tokens: set[str] = set()
    for kind, raw_identifier in identifiers:
        identifier = normalize_table_figure_id(raw_identifier)
        if not identifier:
            continue
        tokens.add(
            rf"(?<![a-z0-9]){kind}_?{re.escape(identifier.casefold())}(?![a-z0-9])"
        )
    return tokens


def _resolve_claim_data_file(
    claim: Claim,
    data_files: Dict[str, Any],
) -> List[Tuple[str, Any]]:
    """Resolve a candidate file by explicit path/name or unambiguous content."""
    candidates: List[Tuple[str, Any]] = []
    explicit = (claim.data_file or "").replace("\\", "/").lower().strip()
    if explicit:
        for name, result in sorted(data_files.items()):
            if explicit == name.lower() or explicit.endswith("/" + name.lower()) or name.lower().endswith(explicit):
                candidates.append((name, result))
        if len(candidates) == 1:
            name, result = candidates[0]
            return _resolve_sheet_candidate(claim, name, result)
        if len(candidates) > 1:
            return []

    identifier_patterns = _claim_table_figure_tokens(claim)
    hint_matches: Dict[str, Any] = {}
    for name, result in sorted(data_files.items()):
        basename = name.casefold()
        if any(re.search(pattern, basename) for pattern in identifier_patterns):
            hint_matches[name] = result
    if len(hint_matches) == 1:
        name, result = next(iter(hint_matches.items()))
        return _resolve_sheet_candidate(claim, name, result)
    if len(hint_matches) > 1:
        return []

    target_values: list[float] = []
    for item in claim.reported_values:
        try:
            target_values.append(float(item["value"]))
        except (KeyError, TypeError, ValueError):
            continue
    if not target_values and claim.reported_value is not None:
        try:
            target_values.append(float(claim.reported_value))
        except (TypeError, ValueError):
            pass
    if not target_values:
        target_values.extend(_extract_reported_values(claim.text).values())

    content_scores: Dict[str, Tuple[Any, int]] = {}
    if target_values:
        for name, result in sorted(data_files.items()):
            sheets = getattr(result, "sheets", None)
            frames = list(sheets.values()) if sheets else [getattr(result, "df", None)]
            matched_values: set[int] = set()
            for df in frames:
                if df is None:
                    continue
                cells = df.to_numpy().ravel()
                for index, target in enumerate(target_values):
                    if any(_reported_matches(cell, target) for cell in cells):
                        matched_values.add(index)
            if matched_values:
                content_scores[name] = (result, len(matched_values))
    if content_scores:
        highest_score = max(score for _result, score in content_scores.values())
        winners = [
            (name, result)
            for name, (result, score) in content_scores.items()
            if score == highest_score
        ]
        if len(winners) == 1:
            name, result = winners[0]
            return _resolve_sheet_candidate(claim, name, result)
        return []
    if len(data_files) == 1:
        name, result = next(iter(sorted(data_files.items())))
        if getattr(result, "sheets", None):
            return _resolve_sheet_candidate(claim, name, result)
        return [(name, result)]
    return []


def _decimal_places(value: Any) -> int:
    text = str(value).strip().lower()
    if "e" in text:
        try:
            return max(0, -int(text.split("e", 1)[1]))
        except (TypeError, ValueError):
            return 0
    if "." not in text:
        return 0
    return len(text.rsplit(".", 1)[1])


def _has_sufficient_reported_precision(value: Any) -> bool:
    text = str(value).strip().lower()
    mantissa = text.split("e", 1)[0].lstrip("+-")
    if "e" not in text and _decimal_places(value) >= 2:
        return True
    digits = mantissa.replace(".", "")
    digits = digits.lstrip("0")
    if "." not in mantissa:
        digits = digits.rstrip("0")
    return len(digits) >= 2


def _rounding_matches(actual: Any, reported: Any) -> bool:
    places = _decimal_places(reported)
    return round(float(actual), places) == round(float(reported), places)


def _reported_matches(actual: Any, reported: Any) -> bool:
    try:
        actual_value = float(actual)
        reported_value = float(reported)
        return actual_value == reported_value or (
            _has_sufficient_reported_precision(reported)
            and _rounding_matches(actual_value, reported_value)
        )
    except (TypeError, ValueError):
        return str(actual).strip() == str(reported).strip()


def _has_imprecise_rounding_match(
    claim: Claim,
    resolved_files: List[Tuple[str, Any]],
) -> bool:
    reported_values = [item.get("value") for item in claim.reported_values]
    if not reported_values and claim.reported_value is not None:
        reported_values.append(claim.reported_value)
    for reported in reported_values:
        if reported is None or _has_sufficient_reported_precision(reported):
            continue
        try:
            target = float(reported)
        except (TypeError, ValueError):
            continue
        for _name, result in resolved_files:
            sheets = getattr(result, "sheets", None)
            frames = list(sheets.values()) if sheets else [getattr(result, "df", None)]
            for df in frames:
                if df is None:
                    continue
                for cell in df.to_numpy().ravel():
                    try:
                        actual = float(cell)
                        if actual != target and _rounding_matches(actual, target):
                            return True
                    except (TypeError, ValueError):
                        continue
    return False


def _multi_value_row_matches(
    df: pd.DataFrame,
    expected_values: List[Dict[str, Any]],
) -> List[Tuple[int, str, int, Dict[str, float]]]:
    """Find rows matching all or some declared values without guessing labels."""
    matches: List[Tuple[int, str, int, Dict[str, float]]] = []
    if not expected_values or df.empty or not len(df.columns):
        return matches

    requested_rows = {
        str(item["row"]).strip().casefold()
        for item in expected_values
        if item.get("row") is not None
    }
    if len(requested_rows) > 1:
        return matches

    for row_index, row in df.iterrows():
        row_label = str(row.iloc[0]).strip()
        if requested_rows and row_label.casefold() not in requested_rows:
            continue
        matched: Dict[str, float] = {}
        for value_index, item in enumerate(expected_values, start=1):
            reported = item.get("value")
            requested_column = item.get("column")
            columns = [
                column
                for column in df.columns
                if requested_column is None
                or str(column).strip().casefold()
                == str(requested_column).strip().casefold()
            ]
            found_value = None
            for column in columns:
                try:
                    actual = float(row[column])
                except (TypeError, ValueError):
                    continue
                if _reported_matches(actual, reported):
                    found_value = actual
                    break
            if found_value is not None:
                matched[f"value_{value_index}"] = found_value
        row_text = ",".join(str(item) for item in row.tolist())
        matches.append((int(row_index), row_label, len(matched), matched))
    return matches


def _assess_multiple_reported_values(
    claim: Claim,
    resolved_files: List[Tuple[str, Any]],
    paper_id: str,
    paper_citation: str,
) -> Optional[Verdict]:
    """Assess a multi-number claim only when one source row resolves it."""
    candidates: List[
        Tuple[str, int, str, int, Dict[str, float], str]
    ] = []
    for name, result in resolved_files:
        df = result.df
        if df is None:
            continue
        for row_index, row_label, count, matched in _multi_value_row_matches(
            df, claim.reported_values
        ):
            line_number = row_index + 2
            data_citation = make_paper_citation(
                paper_id, file=name, line_number=line_number
            )
            candidates.append(
                (
                    name,
                    row_index,
                    row_label,
                    count,
                    matched,
                    data_citation,
                )
            )
    if not candidates:
        return None

    best_count = max(item[3] for item in candidates)
    best = [item for item in candidates if item[3] == best_count]
    total = len(claim.reported_values)
    if best_count == total and len(best) == 1:
        name, _row_index, row_label, _count, matched, data_citation = best[0]
        reported = {
            f"value_{index}": item["value"]
            for index, item in enumerate(claim.reported_values, start=1)
        }
        precision_matched = {
            key: round(
                value,
                _decimal_places(claim.reported_values[int(key.split("_")[1]) - 1]["value"]),
            )
            for key, value in matched.items()
        }
        comparison = compare_reported_vs_recomputed(
            claim_id=claim.claim_id,
            claim=claim.text,
            reported=reported,
            recomputed=precision_matched,
            citations={"text": paper_citation, "code": data_citation},
        )
        if comparison.status is VerdictStatus.VERIFIED:
            return Verdict(
                status="verified",
                confidence=0.7,
                evidence=Evidence(
                    source=paper_citation,
                    text=claim.text[:5000],
                    location=row_label,
                ),
                citation=paper_citation,
                notes=(
                    f"All {total} reported values match the same data row "
                    f"{row_label!r}; {paper_citation} | {data_citation}"
                ),
                claim_id=claim.claim_id,
                channel="data",
            )

    if best_count > 0 and len(best) == 1 and best_count < total:
        name, _row_index, row_label, _count, matched, data_citation = best[0]
        unmatched = [
            str(item.get("label") or item.get("column") or f"valor {index}")
            for index, item in enumerate(claim.reported_values, start=1)
            if f"value_{index}" not in matched
        ]
        description = (
            f"Posible discrepancia: {best_count} de {total} valores coinciden "
            f"en la fila {row_label}; {', '.join(unmatched)} no aparece en esa fila. "
            f"{paper_citation} {data_citation}"
        )
        gap = ReportingGap(
            kind=GapKind.CONTRADICTORY_SOURCES,
            description=description[:500],
            citation=paper_citation or None,
        )
        return Verdict(
            status="inconclusive",
            confidence=0.0,
            evidence=Evidence(
                source=paper_citation,
                text=description,
                location=name,
            ),
            citation=paper_citation,
            notes=description,
            claim_id=claim.claim_id,
            channel="data",
            reporting_gaps=[gap],
        )

    source_name, _row_index, row_label, _count, _matched, data_citation = best[0]
    if best_count == 0:
        reason = "datos no localizables: ningún valor reportado coincide en una fila."
    else:
        reason = "datos no localizables: varias filas coinciden y la ubicación es ambigua."
    gap = ReportingGap(
        kind=GapKind.MISSING_DATA,
        description=f"{reason} {paper_citation} {data_citation}"[:500],
        citation=paper_citation or None,
    )
    return Verdict(
        status="inconclusive",
        confidence=0.0,
        evidence=Evidence(
            source=paper_citation,
            text=reason,
            location=source_name,
        ),
        citation=paper_citation,
        notes=f"{reason} fila candidata: {row_label}.",
        claim_id=claim.claim_id,
        channel="data",
        reporting_gaps=[gap],
    )


def _locate_reported_value(
    claim: Claim,
    df: pd.DataFrame,
    target: float,
) -> List[Tuple[float, int, str]]:
    """Resolve exactly one explicit cell, or one exact numeric cell only."""
    if claim.row is not None or claim.column is not None:
        if claim.row is None or claim.column is None:
            return []
        matching_columns = [
            col for col in df.columns
            if str(col).strip().casefold() == str(claim.column).strip().casefold()
        ]
        if len(matching_columns) != 1:
            return []
        if len(df.columns) == 0:
            return []
        row_label = str(claim.row).strip().casefold()
        first_col = df.iloc[:, 0]
        matching_rows = [
            index for index, value in first_col.items()
            if str(value).strip().casefold() == row_label
        ]
        if len(matching_rows) != 1:
            return []
        row_index = matching_rows[0]
        col = matching_columns[0]
        value = pd.to_numeric(pd.Series([df.loc[row_index, col]]), errors="coerce").iloc[0]
        if pd.isna(value):
            return []
        row_text = ",".join(str(item) for item in df.loc[row_index].tolist())
        return [(float(value), int(row_index) + 2, row_text)]

    matches: List[Tuple[float, int, str]] = []
    for row_index, row in df.iterrows():
        for col in df.columns:
            value = pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0]
            if pd.isna(value):
                continue
            if abs(float(value) - float(target)) <= 1e-12:
                row_text = ",".join(str(item) for item in row.tolist())
                matches.append((float(value), int(row_index) + 2, row_text))
    return matches if len(matches) == 1 else []


def _check_internal_consistency(df: pd.DataFrame) -> List[str]:
    """Cheap deterministic consistency checks over named count/frequency columns."""
    problems: List[str] = []
    lower_columns = {str(col).strip().lower(): col for col in df.columns}

    count_columns = [
        col for name, col in lower_columns.items()
        if name in {"count", "counts", "n", "total", "participants"}
    ]
    if count_columns:
        counts = pd.to_numeric(df[count_columns[0]], errors="coerce").dropna()
        if len(counts) > 1:
            total_names = {"n", "total", "n_total", "sample_size", "participants"}
            reported_total = None
            for name, col in lower_columns.items():
                if name in total_names:
                    vals = pd.to_numeric(df[col], errors="coerce").dropna()
                    if len(vals) == 1:
                        reported_total = float(vals.iloc[0])
            summed = float(counts.sum())
            if reported_total is not None and abs(summed - reported_total) > 1e-6:
                problems.append(f"count sum {summed:g} differs from N {reported_total:g}")

    estimate_col = next(
        (col for name, col in lower_columns.items() if name in {"estimate", "effect", "mean"}),
        None,
    )
    lower_ci = [name for name in lower_columns if "ci" in name or "confidence" in name]
    if estimate_col is not None and len(lower_ci) >= 2:
        estimate = pd.to_numeric(df[estimate_col], errors="coerce").dropna()
        ci_cols = [lower_columns[name] for name in lower_ci[:2]]
        ci_low = pd.to_numeric(df[ci_cols[0]], errors="coerce").dropna()
        ci_high = pd.to_numeric(df[ci_cols[1]], errors="coerce").dropna()
        if len(estimate) and len(ci_low) and len(ci_high):
            if float(estimate.iloc[0]) < float(ci_low.iloc[0]) or float(estimate.iloc[0]) > float(ci_high.iloc[0]):
                problems.append("the reported estimate lies outside its confidence interval")

    return problems


# ---------------------------------------------------------------------------
# Data verification
# ---------------------------------------------------------------------------

def _supplementary_id(value: str) -> str:
    """Canonical supplementary identifier: ``2`` -> ``S2``; ``S3`` stays."""
    upper = value.upper()
    return upper if upper.startswith("S") else "S" + upper


def _quoted_sheet_names(segment: str) -> list[str]:
    """Names wrapped in straight or typographic single/double quotes."""
    return [
        match.group(1)
        for match in re.finditer(
            r"['‘’\"“”]([A-Za-z][A-Za-z0-9_-]*)['‘’\"“”]", segment
        )
    ]


def _unquoted_sheet_names(segment: str) -> list[str]:
    """Comma/``and`` list fallback for sources that lost the quotes.

    Stops at the first clause that is not a single sheet name, so prose such
    as "the column labels ..." never leaks into the target list.
    """
    names: list[str] = []
    for chunk in segment.split(","):
        chunk_names: list[str] = []
        valid = True
        for piece in re.split(r"(?i)\band\b", chunk):
            words = re.findall(r"[A-Za-z][A-Za-z0-9_-]*", piece)
            if not words:
                continue
            if len(words) != 1:
                valid = False
                break
            chunk_names.append(words[0])
        if not valid:
            break
        names.extend(chunk_names)
    return names


def _extract_correction_targets(correction_text: str) -> dict[str, list[str]]:
    """Extract generic corrected table/figure/sheet/column targets."""
    text = re.sub(r"\s+", " ", correction_text or "")
    compact = re.sub(r"\s+", "", text)
    tables: set[str] = set()
    figures: set[str] = set()
    sheets: set[str] = set()
    columns: set[str] = set()

    # A "Supplementary Table N" target becomes only S<N>; the bare N must
    # never be registered, or claims about the main paper's Table N are
    # falsely marked as corrected.
    for match in re.finditer(
        r"(?is)(Supplementary\s*)?(?:Table|Tabla)\s*"
        r"([A-Za-z]?[0-9]+[A-Za-z0-9]*)",
        text,
    ):
        value = normalize_table_figure_id(match.group(2))
        if not value:
            continue
        if match.group(1):
            value = _supplementary_id(value)
        tables.add(value)

    for match in re.finditer(
        r"(?is)(?:Figure|Fig\.?|Figura)\s*([A-Za-z]?[0-9]+[A-Za-z0-9]*)",
        text,
    ):
        value = normalize_table_figure_id(match.group(1))
        if value:
            figures.add(value)
    panel_match = re.search(
        r"(?is)(?:Figure|Fig\.?|Figura)\s*([A-Za-z]?[0-9]+[A-Za-z0-9]*)"
        r"[\s,]*Panel\s*([A-Za-z])",
        text,
    )
    if panel_match:
        base = normalize_table_figure_id(panel_match.group(1)) or ""
        figures.add((base + panel_match.group(2).upper()).upper())

    # Tolerate pdf text with all whitespace removed.
    for match in re.finditer(
        r"(?i)(?:table|tabla)([A-Za-z]?[0-9]+[A-Za-z0-9]*)",
        compact,
    ):
        value = normalize_table_figure_id(match.group(1))
        if not value:
            continue
        prefix = compact[max(0, match.start() - 13):match.start()].casefold()
        if prefix.endswith("supplementary"):
            value = _supplementary_id(value)
        tables.add(value)
    for match in re.finditer(
        r"(?i)(?:figure|figura|fig)([A-Za-z]?[0-9]+[A-Za-z0-9]*)",
        compact,
    ):
        value = normalize_table_figure_id(match.group(1))
        if value:
            figures.add(value)

    sheet_match = re.search(
        r"(?is)worksheets?\s*(?:labelled|labeled|named)?\s*([^.;]*)",
        text,
    )
    if sheet_match:
        segment = sheet_match.group(1)
        # Prefer the explicitly quoted names; only fall back to a strict
        # comma/"and" list when the source lost its quotes (PDF variants).
        found = _quoted_sheet_names(segment) or _unquoted_sheet_names(segment)
        sheets.update(found)

    for match in re.finditer(
        r"(?i)\b([A-Za-z][A-Za-z0-9_-]*(?:\.[A-Za-z][A-Za-z0-9_-]*)+)\b",
        text,
    ):
        candidate = match.group(1)
        if candidate.casefold().endswith(".mean"):
            columns.add(candidate)
    column_text = re.sub(r"\.\s+", ".", text)
    for match in re.finditer(
        r"(?i)\b([A-Za-z][A-Za-z0-9_-]*(?:\.[A-Za-z][A-Za-z0-9_-]*)+)\b",
        column_text,
    ):
        candidate = match.group(1)
        if candidate.casefold().endswith(".mean"):
            columns.add(candidate)

    return {
        "tables": sorted(tables),
        "figures": sorted(figures),
        "sheets": sorted(sheets),
        "structural_columns": sorted(columns),
    }


def _claim_sheet_names(claim: Claim) -> set[str]:
    """Real sheet names explicitly attached to a claim.

    Only an explicit ``file.xlsx#Sheet`` attachment or a "worksheet X"
    mention counts; the file basename is never searched as a substring.
    """
    names: set[str] = set()
    data_file = (claim.data_file or "").replace("\\", "/")
    if "#" in data_file:
        sheet = data_file.rsplit("#", 1)[1].strip()
        if sheet:
            names.add(sheet.casefold())
    for value in (claim.source_location, claim.row, claim.column):
        if value is None:
            continue
        for match in re.finditer(
            r"(?i)\bworksheet\s*['‘’\"]?([A-Za-z][A-Za-z0-9_-]*)",
            str(value),
        ):
            names.add(match.group(1).casefold())
    return names


def _apply_documented_correction(
    claim: Claim,
    correction_text: str,
) -> tuple[bool, str]:
    """Detect whether a correction document applies to this claim."""
    targets = _extract_correction_targets(correction_text)
    claimed_table = normalize_table_figure_id(claim.table)
    claimed_figure = normalize_table_figure_id(claim.figure)
    claimed_tables = {claimed_table} if claimed_table else set()
    if claimed_table and re.search(r"(?i)\bsupplementary\b", str(claim.table)):
        claimed_tables.add(_supplementary_id(claimed_table))

    if claimed_tables & set(targets["tables"]):
        return True, (
            "La fuente fue corregida para la misma tabla; el valor original "
            "puede estar superado y debe evaluarse contra la corrección."
        )
    if claimed_figure and claimed_figure in targets["figures"]:
        return True, (
            "La fuente fue corregida para la misma figura; el valor original "
            "puede estar superado y debe evaluarse contra la corrección."
        )

    if claim.column and claim.column in targets["structural_columns"]:
        return True, (
            "La fuente fue corregida estructuralmente: una columna usada por "
            "el claim fue invertida o corregida."
        )

    claim_sheets = _claim_sheet_names(claim)
    if claim_sheets:
        corrected_sheets = {sheet.casefold() for sheet in targets["sheets"]}
        if claim_sheets & corrected_sheets:
            return True, (
                "La hoja indicada fue corregida estructuralmente."
            )
    return False, ""


def _apply_structured_correction(claim: Claim, correction_text: str) -> Claim:
    """Apply a named-table/figure correction only when source and value match."""
    if not correction_text or not (claim.table or claim.figure):
        return claim

    normalized_target = None
    if claim.table:
        normalized_target = (
            "table",
            (normalize_table_figure_id(claim.table) or "").upper(),
        )
    elif claim.figure:
        normalized_target = (
            "figure",
            (normalize_table_figure_id(claim.figure) or "").upper(),
        )

    id_pattern = re.compile(
        r"(?is)(table|tabla|figure|fig\.?|figura)\s*"
        r"([A-Za-z]?[0-9]+[A-Za-z0-9]*)"
    )
    marker_pattern = re.compile(
        r"(?is)(?:should\s+read|should\s+be|replaced\s+by|corrected\s+to)"
        r"\s*(-?\d+(?:\.\d+)?)"
    )
    for id_match in id_pattern.finditer(correction_text):
        kind = "table" if id_match.group(1).lower() in {"table", "tabla"} else "figure"
        label = normalize_table_figure_id(id_match.group(2)) or ""
        if normalized_target != (kind, label.upper()):
            continue
        start = max(0, id_match.start() - 80)
        end = min(len(correction_text), id_match.end() + 220)
        segment = correction_text[start:end]
        marker = marker_pattern.search(segment)
        if not marker:
            continue
        new_value = float(marker.group(1))
        if claim.reported_value is None:
            continue
        old_value = float(claim.reported_value)
        numbers = [
            float(value)
            for value in re.findall(r"-?\d+(?:\.\d+)?", segment)
        ]
        if not any(abs(value - old_value) <= 1e-12 for value in numbers):
            continue
        if claim.unit:
            unit = str(claim.unit).strip().casefold()
            segment_lower = segment.casefold()
            if unit in {"%", "percent", "percentage"}:
                if "%" not in segment_lower and "percent" not in segment_lower:
                    continue
        if abs(new_value - old_value) > 1e-12:
            return dataclasses.replace(claim, reported_value=new_value)
    return claim

def verify_data_against_claims(
    paper: Paper,
    claims: List[Claim],
) -> List[Verdict]:
    """Compare reported numbers in the claims with recomputed data metrics.

    Returns AT MOST ONE verdict per claim -- always ``claim_id=claim.claim_id``
    and ``channel="data"``.  A verdict is only ``verified``/``failed`` when a
    concrete reported value was extracted from the claim text and compared
    through ``compare_reported_vs_recomputed``; otherwise it is
    ``inconclusive`` with a ``ReportingGap`` that says what is missing.
    """
    verdicts: List[Verdict] = []

    # Build a map of available data files by basename
    data_files: Dict[str, Any] = {}
    for df_path in paper.data_files:
        try:
            result = parse_data_file(df_path)
            if result.df is not None:
                try:
                    rel = df_path.resolve().relative_to(paper.path.resolve()).as_posix()
                except ValueError:
                    rel = df_path.name
                data_files[rel.lower()] = result
        except Exception:
            pass  # skip files that cannot be parsed

    for claim in claims:
        resolved_claim = claim
        if paper.supplementary_text:
            documented_match, documented_description = _apply_documented_correction(
                claim, paper.supplementary_text
            )
            if documented_match:
                correction_citation = ""
                for supplement in paper.supplementary:
                    if supplement.suffix.lower() == ".pdf":
                        try:
                            rel = supplement.resolve().relative_to(paper.path.resolve()).as_posix()
                            correction_citation = make_paper_citation(
                                paper.paper_id, file=rel, line_number=1
                            )
                            break
                        except (ValueError, TypeError):
                            continue
                gap = ReportingGap(
                    kind=GapKind.CONTRADICTORY_SOURCES,
                    description=documented_description,
                    citation=correction_citation or None,
                )
                paper.reporting_gaps.append(gap)
                try:
                    claim_citation = claim.trace_citation(paper.paper_id)
                except (TypeError, ValueError):
                    claim_citation = ""
                verdicts.append(
                    Verdict(
                        status="inconclusive",
                        confidence=0.25,
                        evidence=Evidence(
                            source=claim_citation,
                            text=documented_description,
                            location="correction",
                        ),
                        citation=claim_citation,
                        notes=(
                            "La fuente fue corregida; el valor original puede estar "
                            "superado." + (
                                f" Corrección: {correction_citation}"
                                if correction_citation else ""
                            )
                        ),
                        claim_id=claim.claim_id,
                        channel="data",
                        reporting_gaps=[gap],
                    )
                )
                continue
            corrected_claim = _apply_structured_correction(
                claim, paper.supplementary_text
            )
            if corrected_claim is not claim:
                resolved_claim = corrected_claim
                paper.reporting_gaps.append(
                    ReportingGap(
                        kind=GapKind.CONTRADICTORY_SOURCES,
                        description=(
                            "La corrección sustituye el valor original "
                            f"{claim.reported_value} por {corrected_claim.reported_value} "
                            "para la misma tabla o figura."
                        ),
                    )
                )
        verdicts.append(_assess_claim_against_data(resolved_claim, data_files, paper.paper_id))

    return verdicts


def _assess_claim_against_data(
    claim: Claim,
    data_files: Dict[str, Any],
    paper_id: str,
) -> Verdict:
    """Produce the single data-channel verdict for one claim."""
    try:
        citation = claim.trace_citation(paper_id)
    except (TypeError, ValueError):
        citation = ""
    gaps: List[ReportingGap] = []
    if not citation:
        # No location known -> empty citation (never invent a page) + a gap.
        gaps.append(
            ReportingGap(
                kind=GapKind.OTHER,
                description=(
                    "Claim carries no page/section location; the data-check "
                    "citation was left empty instead of inventing one."
                ),
            )
        )

    reported: Dict[str, float] = {}
    if claim.reported_value is not None:
        try:
            reported["reported_value"] = float(claim.reported_value)
        except (TypeError, ValueError):
            pass
    if claim.reported_values:
        for index, item in enumerate(claim.reported_values, start=1):
            try:
                reported[f"value_{index}"] = float(item["value"])
            except (KeyError, TypeError, ValueError):
                continue
    if not reported:
        reported = _extract_reported_values(claim.text)

    if not reported:
        reason = (
            "No concrete reported value found in the claim text; there is "
            "nothing to compare against the recomputed data."
        )
        gaps.append(ReportingGap(kind=GapKind.MISSING_EVIDENCE, description=reason))
        return Verdict(
            status="inconclusive",
            confidence=0.5,
            evidence=Evidence(
                source=citation,
                text="Data check cannot be assessed: " + reason,
                location="",
            ),
            citation=citation,
            notes="Data check cannot be assessed: " + reason,
            claim_id=claim.claim_id,
            channel="data",
            reporting_gaps=gaps,
        )

    if not citation:
        gaps.append(
            ReportingGap(
                kind=GapKind.MISSING_EVIDENCE,
                description="Claim has no citable location; numeric comparison was skipped.",
            )
        )
        return Verdict(
            status="inconclusive",
            confidence=0.5,
            evidence=Evidence(source="", text="Data check cannot be assessed: claim location unavailable.", location=""),
            citation="",
            notes="Data check cannot be assessed: claim location unavailable.",
            claim_id=claim.claim_id,
            channel="data",
            reporting_gaps=gaps,
        )

    resolved_files = _resolve_claim_data_file(claim, data_files)
    if not resolved_files:
        gaps.append(
            ReportingGap(
                kind=GapKind.MISSING_DATA,
                description="datos no localizables: no se pudo resolver una tabla o archivo inequívocamente.",
            )
        )
        return Verdict(
            status="inconclusive",
            confidence=0.5,
            evidence=Evidence(
                source=citation,
                text="Data check cannot be assessed: reported value(s) could "
                "not be recomputed from the available data files.",
                location="",
            ),
            citation=citation,
            notes="Data check cannot be assessed: reported value(s) could not "
            "be recomputed from the available data files.",
            claim_id=claim.claim_id,
            channel="data",
            reporting_gaps=gaps,
        )

    if _has_imprecise_rounding_match(claim, resolved_files):
        reason = "valores demasiado imprecisos para verificar: la precisión reportada solo coincide tras redondeo."
        gaps.append(
            ReportingGap(kind=GapKind.MISSING_DATA, description=reason)
        )
        return Verdict(
            status="inconclusive",
            confidence=0.5,
            evidence=Evidence(
                source=citation,
                text="Data check cannot be assessed: " + reason,
                location="",
            ),
            citation=citation,
            notes="Data check cannot be assessed: " + reason,
            claim_id=claim.claim_id,
            channel="data",
            reporting_gaps=gaps,
        )

    if claim.reported_values:
        multiple_verdict = _assess_multiple_reported_values(
            claim, resolved_files, paper_id, citation
        )
        if multiple_verdict is not None:
            return multiple_verdict

    matches: List[Tuple[str, float, int, str]] = []
    for name, result in resolved_files:
        df = result.df
        if df is None:
            continue
        target = next(iter(reported.values()))
        found = _locate_reported_value(claim, df, target)
        for value, line_number, row_text in found:
            matches.append((name, value, line_number, row_text))

    # Legacy compatibility: only a named percentage column may be used when
    # the claim has no table/figure/location and no row/column at all.
    if not matches and not any(
        (claim.table, claim.figure, claim.source_location, claim.data_file, claim.row, claim.column)
    ):
        extracted = _extract_reported_values(claim.text)
        if "percentage" in extracted:
            recomputed_all = _recompute_values({"percentage"}, data_files)
            for value, source_name in recomputed_all.values():
                matches.append((source_name, value, 2, f"percentage: {value:g}"))

    if not matches:
        gaps.append(
            ReportingGap(
                kind=GapKind.MISSING_DATA,
                description="datos no localizables: el valor reportado no aparece en la tabla identificada.",
            )
        )
        return Verdict(
            status="inconclusive",
            confidence=0.5,
            evidence=Evidence(
                source=citation,
                text="Data check cannot be assessed: the reported value could not be located in the candidate table.",
                location="",
            ),
            citation=citation,
            notes="Data check cannot be assessed: datos no localizables.",
            claim_id=claim.claim_id,
            channel="data",
            reporting_gaps=gaps,
        )

    unique_matches = list(dict.fromkeys(matches))
    source_name, recomputed_value, line_number, exact_line = unique_matches[0]
    reported_value = next(iter(reported.values()))
    if claim.row is not None and claim.column is not None:
        k = _decimal_places(claim.reported_value)
        recomputed_value = round(recomputed_value, k)
    code_citation = _file_citation(paper_id, source_name)
    # Line 2+ is the actual CSV/XLSX export line; CSV files expose exact provenance.
    try:
        rel_path = next(
            p for p in data_files
            if p == source_name.lower()
        )
        code_citation = make_paper_citation(paper_id, file=rel_path, line_number=max(2, line_number))
    except (StopIteration, ValueError):
        pass

    consistency = _check_internal_consistency(data_files[source_name].df)
    consistency_note = ""
    if consistency:
        consistency_note = " Internal consistency issue: " + "; ".join(consistency)

    claim_verdict = compare_reported_vs_recomputed(
        claim_id=claim.claim_id,
        claim=claim.text,
        reported={"reported_value": reported_value},
        recomputed={"reported_value": recomputed_value},
        citations={"text": citation, "code": code_citation},
    )

    status = _STATUS_MAP.get(claim_verdict.status, "inconclusive")
    if consistency:
        status = "failed"
    return Verdict(
        status=status,
        confidence=0.8,
        evidence=Evidence(
            source=citation,
            text=claim.text[:5000],
            location=source_name,
        ),
        citation=citation,
        notes=(
            claim_verdict.notes
            + consistency_note
            + f" | {citation} | {code_citation}"
        ),
        claim_id=claim.claim_id,
        channel="data",
        reporting_gaps=list(claim_verdict.reporting_gaps) + gaps,
    )


_STATUS_MAP: Dict[Any, str] = {
    VerdictStatus.VERIFIED: "verified",
    VerdictStatus.FAILED: "failed",
    VerdictStatus.INCONCLUSIVE: "inconclusive",
    VerdictStatus.NOT_RUNNABLE: "not_runnable",
    VerdictStatus.CANNOT_BE_ASSESSED: "inconclusive",
}


# ---------------------------------------------------------------------------
# Code execution
# ---------------------------------------------------------------------------

def verify_code_execution(
    paper: Paper,
    *,
    timeout: Optional[int] = None,
) -> List[Verdict]:
    """Execute any executable code found in the paper's folder.

    For each code file (.py, .R, .ipynb), run it in the sandbox and collect
    results.  Non-executable files (.rda, .Rd) are already marked by the code
    parser; this function still reports them as ``not_runnable`` if they reach
    it.  ``timeout`` defaults to ``settings.SANDBOX_TIMEOUT``.

    Returns ARTEFACT verdicts -- one per code file, all with
    ``claim_id=""`` and ``channel="code"``.  They are not claim verdicts.
    """
    timeout_s = int(timeout) if timeout is not None else int(settings.SANDBOX_TIMEOUT)
    verdicts: List[Verdict] = []

    for code_file in paper.code_files:
        rel_path = _relative_to_paper(code_file, paper.path)
        try:
            result = _execute_and_analyze(
                code_file,
                paper.paper_id,
                timeout=timeout_s,
                relative_path=rel_path,
            )
        except Exception as e:
            citation = _file_citation(paper.paper_id, rel_path)
            result = Verdict(
                status="not_runnable",
                confidence=0.0,
                evidence=Evidence(
                    source=citation,
                    text=f"Error executing code: {e}",
                    location=rel_path,
                ),
                citation=citation,
                notes=f"Execution error: {e}",
                claim_id="",
                channel="code",
            )
        verdicts.append(result)

    return verdicts


def _relative_to_paper(code_file: Path, paper_path: Path) -> str:
    """POSIX-style path of ``code_file`` relative to the paper folder."""
    try:
        return code_file.resolve().relative_to(Path(paper_path).resolve()).as_posix()
    except ValueError:
        return code_file.name


def _file_citation(paper_id: str, rel_path: str) -> str:
    """Citation pointing at ``rel_path:1``.

    Falls back to a generic line citation when the path cannot be expressed
    in the contract grammar (spaces, unicode, ...).  Never invents a page.
    """
    candidate = rel_path.replace("\\", "/").lstrip("./")
    if validate_citation_format(f"[{paper_id} | {candidate}:1]"):
        return make_paper_citation(paper_id, file=candidate, line_number=1)
    return make_paper_citation(paper_id, line_number=1)


def _not_runnable(citation: str, location: str, reason: str) -> Verdict:
    return Verdict(
        status="not_runnable",
        confidence=0.0,
        evidence=Evidence(source=citation, text=reason, location=location),
        citation=citation,
        notes=reason,
        claim_id="",
        channel="code",
    )


def _notebook_code(path: Path) -> Optional[str]:
    """Concatenate the code cells of a notebook; ``None`` when there are none."""
    with path.open("r", encoding="utf-8") as handle:
        nb = nbformat.read(handle, as_version=4)
    cells = [
        str(cell.source).strip()
        for cell in nb.cells
        if cell.cell_type == "code" and str(cell.source).strip()
    ]
    if not cells:
        return None
    return "\n\n".join(cells)


def _execute_and_analyze(
    code_file: Path,
    paper_id: str,
    *,
    timeout: int,
    relative_path: str = "",
) -> Verdict:
    """Execute a single code file and return an artefact Verdict.

    Language detection by (lowercased) extension:
    ``.py`` -> python, ``.ipynb`` -> python (code cells extracted with
    nbformat), ``.r`` -> R, ``.rda``/``.rd`` -> not runnable with a reason,
    anything else -> not runnable with a reason.
    """
    rel_path = relative_path or code_file.name
    citation = _file_citation(paper_id, rel_path)
    suffix = code_file.suffix.lower()

    if suffix == ".rda":
        return _not_runnable(
            citation,
            rel_path,
            "Binary R data object; requires R runtime to load (not a script).",
        )
    if suffix == ".rd":
        return _not_runnable(
            citation, rel_path, "R documentation file; not executable code."
        )

    if suffix == ".py":
        language = "python"
        code = code_file.read_text(encoding="utf-8", errors="replace")
    elif suffix == ".r":
        language = "R"
        code = code_file.read_text(encoding="utf-8", errors="replace")
    elif suffix == ".ipynb":
        language = "python"
        try:
            code = _notebook_code(code_file)
        except Exception as e:
            return _not_runnable(citation, rel_path, f"Failed to parse .ipynb: {e}")
        if code is None:
            return _not_runnable(
                citation, rel_path, "Notebook contains no code cells."
            )
    else:
        return _not_runnable(
            citation, rel_path, f"Unsupported code extension: {suffix}"
        )

    # Execute in sandbox
    exec_result = execute_code(
        code,
        timeout=timeout,
        work_dir=code_file.parent,
        language=language,
    )

    # Build evidence description
    obs = []
    if exec_result["timed_out"]:
        obs.append(f"timeout after {timeout}s")
    if exec_result["returncode"] != 0:
        obs.append(f"exit code {exec_result['returncode']}")
    obs.append(f"stderr: {exec_result['stderr'][:200]}")

    evidence_text = " | ".join(obs) if obs else "executed successfully"

    # Determine verdict status
    if exec_result["timed_out"]:
        status = "not_runnable"
        confidence = 0.0
        notes = f"Execution timed out after {timeout} seconds."
    elif exec_result["returncode"] != 0:
        status = "failed"
        confidence = 0.6
        notes = f"Script failed with exit code {exec_result['returncode']}."
    else:
        status = "verified"
        confidence = 0.8
        notes = "Script executed without errors."
        evidence_text = f"Script executed successfully. stdout: {exec_result['stdout'][:200]}"

    return Verdict(
        status=status,
        confidence=confidence,
        evidence=Evidence(
            source=citation,
            text=evidence_text,
            location=rel_path,
        ),
        citation=citation,
        notes=notes,
        claim_id="",
        channel="code",
    )
