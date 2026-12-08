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
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nbformat
import pandas as pd  # noqa: F401, needed for metric recalculation

from reviewer_ai.config import settings

# Import the citation layer BEFORE any ``ai_reviewer`` module: it puts
# ``src/`` on sys.path so the contract layer is importable from the legacy
# package (the CLI runs with the repo root as CWD, not with ``pythonpath=src``).
from reviewer_ai.core.citations import make_paper_citation, validate_citation_format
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
            return candidates
        if len(candidates) > 1:
            return []

    hints = " ".join(
        str(value).lower()
        for value in (
            claim.source_location,
            claim.table,
            claim.figure,
            claim.data_file,
        )
        if value
    )
    hint_matches: Dict[str, Any] = {}
    for name, result in sorted(data_files.items()):
        basename = name.lower()
        if hints and any(
            token in basename
            for token in re.findall(r"(?:table|figure)\s*[0-9a-z]+", hints)
        ):
            hint_matches[name] = result
    if len(hint_matches) == 1:
        return list(hint_matches.items())
    if len(hint_matches) > 1:
        return []

    target = claim.reported_value
    if target is None:
        extracted = _extract_reported_values(claim.text)
        target = next(iter(extracted.values()), None)
    content_matches: Dict[str, Any] = {}
    if target is not None:
        target_text = str(target).lower()
        for name, result in sorted(data_files.items()):
            df = result.df
            if df is None:
                continue
            text = df.astype(str).to_csv(index=False).lower()
            if target_text in text:
                content_matches[name] = result
    if len(content_matches) == 1:
        return list(content_matches.items())
    if len(data_files) == 1:
        return list(sorted(data_files.items()))
    return []


def _locate_reported_value(
    claim: Claim,
    df: pd.DataFrame,
    target: float,
) -> List[Tuple[float, int, str]]:
    """Find an exact target in an explicitly requested row/column or named table."""
    columns = list(df.columns)
    if claim.column:
        matching_cols = [
            col for col in columns
            if str(col).strip().casefold() == str(claim.column).strip().casefold()
            or str(claim.column).strip().casefold() in str(col).strip().casefold()
        ]
    else:
        matching_cols = columns

    matches: List[Tuple[float, int, str]] = []
    for row_index, row in df.iterrows():
        row_text = ",".join(str(value) for value in row.tolist())
        if claim.row is not None:
            row_label = str(claim.row).strip().casefold()
            labels = [str(value).strip().casefold() for value in row.tolist()]
            if row_label not in labels:
                continue
        for col in matching_cols:
            value = pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0]
            if pd.isna(value):
                continue
            if abs(float(value) - float(target)) <= 1e-6:
                matches.append((float(value), int(row_index) + 2, row_text))
                break
    return matches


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
            correction = re.search(
                r"(?i)correction|corrigendum|author correction",
                paper.supplementary_text,
            )
            if correction:
                source_hint = " ".join(
                    str(value) for value in (
                        claim.table, claim.figure, claim.source_location
                    ) if value
                )
                if not source_hint or re.search(re.escape(source_hint), paper.supplementary_text, re.I):
                    # A correction may replace the reported value; only apply
                    # a same-unit numeric match from the correction text.
                    unit_pattern = re.escape(claim.unit) if claim.unit else r"[A-Za-z%]+"
                    corrected = re.search(
                        r"(?i)(?:correct(?:ed)?|replacement|should be)\D*"
                        r"(-?\d+(?:\.\d+)?)\s*" + unit_pattern,
                        paper.supplementary_text,
                    )
                    if corrected:
                        from dataclasses import replace
                        resolved_claim = replace(claim, reported_value=float(corrected.group(1)))
        verdicts.append(_assess_claim_against_data(resolved_claim, data_files, paper.paper_id))

    return verdicts


def _assess_claim_against_data(
    claim: Claim,
    data_files: Dict[str, Any],
    paper_id: str,
) -> Verdict:
    """Produce the single data-channel verdict for one claim."""
    citation = claim.trace_citation(paper_id)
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

    matches: List[Tuple[str, float, int, str]] = []
    for name, result in resolved_files:
        df = result.df
        if df is None:
            continue
        for key, target in reported.items():
            found = _locate_reported_value(claim, df, target)
            for value, line_number, row_text in found:
                matches.append((name, value, line_number, row_text))

    if not matches:
        fallback_wanted: set[str] = set(reported)
        extracted_keys = set(_extract_reported_values(claim.text))
        fallback_wanted.update(extracted_keys)
        recomputed_all = _recompute_values(fallback_wanted, data_files)
        for key, (value, source_name) in recomputed_all.items():
            matches.append((source_name, value, 2, f"{key}: {value:g}"))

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
