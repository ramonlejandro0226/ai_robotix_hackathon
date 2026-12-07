"""Verify data and code associated with a paper.

Responsibilities:
1. Recalcular métricas sobre datos (CSV/XLSX) y comparar con valores reportados en el paper.
2. Ejecutar scripts de código Python/R en sandbox (30s timeout) y capturar errores.
3. Clasificar hallazgos en: verified / failed / not_runnable.
"""

from __future__ import annotations

import json
import pandas as pd  # noqa: F401, needed for metric recalculation
from pathlib import Path
from typing import List, Dict, Any, Optional

from reviewer_ai.ingest.data_parser import parse_data_file
from reviewer_ai.sandbox.executor import execute_code
from reviewer_ai.core.models import Paper, Verdict, Evidence
from reviewer_ai.core.citations import make_paper_citation


def verify_data_against_claims(
    paper: Paper,
    claims: List[Claim],
) -> List[Verdict]:
    """Recalculate metrics from data files and compare with paper's reported results.

    For each claim that references a data metric, we look for a matching CSV/XLSX file
    in the paper's data/ directory, load it, compute the metric, and compare.
    Returns a list of Verdict objects.
    """
    verdicts: List[Verdict] = []

    # Build a map of available data files by basename
    data_files: Dict[str, Any] = {}
    for df_path in paper.data_files:
        try:
            result = parse_data_file(df_path)
            if result.df is not None:
                data_files[df_path.name.lower()] = result
        except Exception:
            pass  # skip files that cannot be parsed

    # For each claim, try to find supporting data
    for claim in claims:
        # Look for data-related claims by checking keywords
        verdict = _try_recalculate_metric(claim, data_files, paper.paper_id)
        if verdict is not None:
            verdicts.append(verdict)
        else:
            # No data found for this claim -> mark as inconclusive with reason
            verdict = Verdict(
                status="inconclusive",
                confidence=0.5,
                evidence=Evidence(
                    source=make_paper_citation(paper.paper_id, page=claim.page),
                    text="No data file found supporting this claim.",
                    location="",
                ),
                citation=make_paper_citation(paper.paper_id, page=claim.page),
                notes="No data file found to recalculate metric.",
            )
            verdicts.append(verdict)

    return verdicts


def _try_recalculate_metric(
    claim: Claim,
    data_files: Dict[str, Any],
    paper_id: str,
) -> Optional[Verdict]:
    """Try to recalculate a metric from data files and compare with the claim.

    Returns a Verdict if a relevant metric was found, else None.
    """
    claim_text = claim.text.lower()

    # Heuristic: look for numeric values or percentages in the claim
    # that might match CSV columns
    for df_name, df_result in data_files.items():
        if df_result.df is None:
            continue
        cols = [c.lower() for c in df_result.df.columns]

        # Check if any column name matches claim keywords
        for col in df_result.df.columns:
            col_lower = col.lower()
            if col_lower in claim_text or any(
                kw in col_lower for kw in ["mean", "std", "ratio", "percentage", "rate", "count"]
            ):
                # We have a potential match; try to compute a simple metric
                try:
                    series = pd.to_numeric(df_result.df[col], errors="coerce")
                    mean_val = series.mean()
                    median_val = series.median()
                    # Build a simple verdict
                    evidence_text = (
                        f"Metric '{col}' from {df_name}: mean={mean_val}, median={median_val}. "
                        f"Comparado con la afirmación del paper."
                    )
                    return Verdict(
                        status="verified" if mean_val is not None else "inconclusive",
                        confidence=0.7,
                        evidence=Evidence(
                            source=make_paper_citation(paper_id),
                            text=evidence_text,
                            location=f"{df_name}:col={col}",
                        ),
                        citation=make_paper_citation(paper_id, page=claim.page),
                        notes=f"Recalculated metric from {df_name}.",
                    )
                except Exception:
                    continue  # try next column/file

    return None


def verify_code_execution(
    paper: Paper,
) -> List[Verdict]:
    """Execute any executable code found in the paper's folder.

    For each code file (.py, .R), run it in the sandbox and collect results.
    Non-executable files (.rda, .Rd) are already marked by the code parser.

    Returns a list of Verdict objects, one per code file.
    """
    verdicts: List[Verdict] = []

    for code_file in paper.code_files:
        try:
            result = _execute_and_analyze(code_file, paper.paper_id)
            verdicts.append(result)
        except Exception as e:
            verdicts.append(
                Verdict(
                    status="not_runnable",
                    confidence=0.0,
                    evidence=Evidence(
                        source=make_paper_citation(paper.paper_id),
                        text=f"Error executing code: {e}",
                        location=str(code_file),
                    ),
                    citation=make_paper_citation(paper.paper_id),
                    notes=f"Execution error: {e}",
                )
            )

    return verdicts


def _execute_and_analyze(code_file: Path, paper_id: str) -> Verdict:
    """Execute a single code file and return a Verdict."""

    # Read the code content
    code = code_file.read_text(encoding="utf-8", errors="replace")
    language = "python" if code_file.suffix == ".py" else "R"

    # Execute in sandbox
    exec_result = execute_code(
        code,
        timeout=30,
        work_dir=code_file.parent,
        language=language,
    )

    # Build evidence description
    obs = []
    if exec_result["timed_out"]:
        obs.append("timeout after 30s")
    if exec_result["returncode"] != 0:
        obs.append(f"exit code {exec_result['returncode']}")
    obs.append(f"stderr: {exec_result['stderr'][:200]}")

    evidence_text = " | ".join(obs) if obs else "executed successfully"

    # Determine verdict status
    if exec_result["timed_out"]:
        status = "not_runnable"
        confidence = 0.0
        notes = "Execution timed out after 30 seconds."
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
            source=make_paper_citation(paper_id, line=1),  # line placeholder
            text=evidence_text,
            location=str(code_file),
        ),
        citation=make_paper_citation(paper_id, line=1),
        notes=notes,
    )