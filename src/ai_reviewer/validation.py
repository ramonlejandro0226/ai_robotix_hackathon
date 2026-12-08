"""Behaviour layer for the reviewer.

Implements source auditing, table parsing, sandboxed execution, claim assessment,
LLM verdict sanitisation, statistic comparison, reporting gap separation, and
summary generation according to Pydantic contract specs.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

from pydantic import ValidationError

from .contracts import (
    MAX_SUMMARY_WORDS,
    CITATION_RE,
    ClaimVerdict,
    Recommendation,
    Evidence,
    EvidenceKind,
    ExecutionResult,
    ExecutionStatus,
    GapKind,
    ReportingGap,
    SourceAudit,
    TableParseResult,
    VerdictStatus,
    count_words,
)


def audit_paper_sources(paper_dir: Path) -> SourceAudit:
    """Inventory a paper folder without inventing material.

    Must report MISSING_CODE / MISSING_DATA gaps when those folders are absent
    so downstream stages cannot pretend a script was executed.
    """
    paper_dir = Path(paper_dir)
    paper_id = paper_dir.name

    pdf_files = list(paper_dir.glob("*.pdf")) + list(paper_dir.glob("*/*.pdf"))
    has_pdf = len(pdf_files) > 0

    code_extensions = {".py", ".r", ".ipynb"}
    code_files: list[str] = []
    data_extensions = {".csv", ".xlsx", ".xls", ".rda", ".rd"}
    data_files: list[str] = []

    for root, _, files in os.walk(paper_dir):
        for f in files:
            rel_path = Path(root, f).relative_to(paper_dir).as_posix()
            ext = Path(f).suffix.lower()
            if ext in code_extensions:
                code_files.append(rel_path)
            elif ext in data_extensions:
                data_files.append(rel_path)

    gaps: list[ReportingGap] = []
    if not has_pdf:
        gaps.append(
            ReportingGap(
                kind=GapKind.MISSING_EVIDENCE,
                description=f"No PDF paper found in {paper_id}",
            )
        )
    if not code_files:
        gaps.append(
            ReportingGap(
                kind=GapKind.MISSING_CODE,
                description=f"No code files found in {paper_id}",
            )
        )
    if not data_files:
        gaps.append(
            ReportingGap(
                kind=GapKind.MISSING_DATA,
                description=f"No data files found in {paper_id}",
            )
        )

    return SourceAudit(
        paper_id=paper_id,
        has_pdf=has_pdf,
        code_files=sorted(code_files),
        data_files=sorted(data_files),
        reporting_gaps=gaps,
    )


def parse_data_table(path: Path) -> TableParseResult:
    """Parse a CSV/XLSX table, flagging misaligned or truncated rows."""
    path = Path(path)
    if not path.exists():
        return TableParseResult(
            status="unparseable",
            rows=[],
            reporting_gaps=[
                ReportingGap(
                    kind=GapKind.UNPARSEABLE_TABLE,
                    description=f"File not found: {path.name}",
                )
            ],
        )

    ext = path.suffix.lower()
    if ext == ".csv":
        try:
            import csv
            with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
                parsed_rows = list(csv.reader(f))
            parsed_rows = [row for row in parsed_rows if any(cell.strip() for cell in row)]
            if not parsed_rows:
                raise ValueError("Empty CSV file")
            header = [cell.strip() for cell in parsed_rows[0]]
            expected_cols = len(header)
            if expected_cols == 0 or not any(header):
                raise ValueError("Empty header in CSV")
            rows: list[dict[str, str]] = []
            for line_no, parts in enumerate(parsed_rows[1:], start=2):
                if len(parts) != expected_cols:
                    raise ValueError(f"Line {line_no} has {len(parts)} columns, expected {expected_cols}")
                rows.append({
                    column: value.strip()
                    for column, value in zip(header, parts)
                })
            if not rows:
                raise ValueError("CSV contains no data rows")

            return TableParseResult(status="ok", rows=rows, reporting_gaps=[])
        except Exception as exc:
            return TableParseResult(
                status="unparseable",
                rows=[],
                reporting_gaps=[
                    ReportingGap(
                        kind=GapKind.UNPARSEABLE_TABLE,
                        description=f"Unparseable CSV {path.name}: {exc}",
                    )
                ],
            )
    else:
        try:
            import pandas as pd
            df = pd.read_excel(path)
            if df.empty:
                raise ValueError("Excel file is empty")
            rows = df.astype(str).to_dict(orient="records")
            return TableParseResult(status="ok", rows=rows, reporting_gaps=[])
        except Exception as exc:
            return TableParseResult(
                status="unparseable",
                rows=[],
                reporting_gaps=[
                    ReportingGap(
                        kind=GapKind.UNPARSEABLE_TABLE,
                        description=f"Unparseable excel file {path.name}: {exc}",
                    )
                ],
            )


def run_sandboxed(script: Path, *, timeout: float = 30.0) -> ExecutionResult:
    """Run a script in an isolated temp dir with a hard wall-clock timeout."""
    script = Path(script).resolve()
    if not script.exists():
        return ExecutionResult(
            status=ExecutionStatus.ERROR,
            duration_s=0.0,
            exit_code=1,
            reason=f"Script path does not exist: {script}",
        )

    ext = script.suffix.lower()
    if ext in (".rda", ".rd"):
        return ExecutionResult(
            status=ExecutionStatus.NOT_RUNNABLE,
            duration_s=0.0,
            exit_code=None,
            reason="R data documentation files (.rda/.Rd) are not runnable scripts",
        )

    if ext == ".r" or ext == ".R":
        rscript = shutil.which("Rscript")
        if not rscript:
            return ExecutionResult(
                status=ExecutionStatus.NOT_RUNNABLE,
                duration_s=0.0,
                exit_code=None,
                reason="Rscript runtime not available on system PATH",
            )
        cmd = [rscript, script.name]
    elif ext == ".py":
        cmd = [sys.executable, script.name]
    else:
        return ExecutionResult(
            status=ExecutionStatus.NOT_RUNNABLE,
            duration_s=0.0,
            exit_code=None,
            reason=f"Unsupported script format: {ext}",
        )

    with tempfile.TemporaryDirectory() as temp_dir:
        dest_script = Path(temp_dir) / script.name
        shutil.copy2(script, dest_script)

        # Copy any sibling files in script directory to temp dir if needed
        for sibling in script.parent.iterdir():
            if sibling.is_file() and sibling.name != script.name:
                try:
                    shutil.copy2(sibling, Path(temp_dir) / sibling.name)
                except Exception:
                    pass

        start_time = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                cwd=temp_dir,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            elapsed = time.perf_counter() - start_time
            if proc.returncode == 0:
                return ExecutionResult(
                    status=ExecutionStatus.OK,
                    duration_s=elapsed,
                    exit_code=0,
                    stdout=proc.stdout or "",
                    stderr=proc.stderr or "",
                    reason="",
                )
            else:
                return ExecutionResult(
                    status=ExecutionStatus.ERROR,
                    duration_s=elapsed,
                    exit_code=proc.returncode,
                    stdout=proc.stdout or "",
                    stderr=proc.stderr or "",
                    reason=f"Script failed with exit code {proc.returncode}",
                )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.perf_counter() - start_time
            stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return ExecutionResult(
                status=ExecutionStatus.TIMEOUT,
                duration_s=elapsed,
                exit_code=None,
                stdout=stdout,
                stderr=stderr,
                reason=f"Execution timeout after {timeout}s",
            )


def assess_claim(
    *,
    claim_id: str,
    claim: str,
    supporting_evidence: Sequence[Evidence] = (),
    contradicting_evidence: Sequence[Evidence] = (),
    missing_sources: Sequence[str] = (),
    known_citations: set[str] | None = None,
    notes: str = "",
) -> ClaimVerdict:
    """Decide the verdict for a claim.

    Contract:
    * any ``contradicting_evidence`` -> FAILED (cite every piece used);
    * only ``supporting_evidence`` -> VERIFIED;
    * nothing usable -> CANNOT_BE_ASSESSED with reporting gaps, no evidence;
    * citations outside ``known_citations`` are discarded and recorded as gaps.
    """
    valid_supporting: list[Evidence] = []
    valid_contradicting: list[Evidence] = []
    gaps: list[ReportingGap] = []

    for ev in supporting_evidence:
        if known_citations is not None and ev.citation not in known_citations:
            gaps.append(
                ReportingGap(
                    kind=GapKind.MISSING_EVIDENCE,
                    description=f"Citation not in known sources: {ev.citation}",
                    citation=None,
                )
            )
        else:
            valid_supporting.append(ev)

    for ev in contradicting_evidence:
        if known_citations is not None and ev.citation not in known_citations:
            gaps.append(
                ReportingGap(
                    kind=GapKind.MISSING_EVIDENCE,
                    description=f"Citation not in known sources: {ev.citation}",
                    citation=None,
                )
            )
        else:
            valid_contradicting.append(ev)

    for src in missing_sources:
        src_lower = src.lower()
        if "figura" in src_lower or "figure" in src_lower:
            gap_kind = GapKind.MISSING_FIGURE
        elif "code" in src_lower or "script" in src_lower or "py" in src_lower:
            gap_kind = GapKind.MISSING_CODE
        elif "data" in src_lower or "table" in src_lower or "csv" in src_lower:
            gap_kind = GapKind.MISSING_DATA
        else:
            gap_kind = GapKind.MISSING_EVIDENCE
        gaps.append(
            ReportingGap(
                kind=gap_kind,
                description=f"Missing source material: {src}",
            )
        )

    if valid_contradicting:
        # FAILED requires at least one Evidence
        combined_evidence = valid_contradicting + valid_supporting
        return ClaimVerdict(
            claim_id=claim_id,
            claim=claim,
            status=VerdictStatus.FAILED,
            evidence=combined_evidence,
            reporting_gaps=gaps,
            notes=notes,
        )
    elif valid_supporting:
        return ClaimVerdict(
            claim_id=claim_id,
            claim=claim,
            status=VerdictStatus.VERIFIED,
            evidence=valid_supporting,
            reporting_gaps=gaps,
            notes=notes,
        )
    else:
        if not gaps:
            gaps.append(
                ReportingGap(
                    kind=GapKind.MISSING_EVIDENCE,
                    description="No supporting or contradicting evidence available",
                )
            )
        return ClaimVerdict(
            claim_id=claim_id,
            claim=claim,
            status=VerdictStatus.CANNOT_BE_ASSESSED,
            evidence=[],
            reporting_gaps=gaps,
            notes=notes,
        )


def sanitize_llm_verdict(raw: dict[str, Any], *, known_citations: set[str]) -> ClaimVerdict:
    """Validate a raw LLM verdict and downgrade fabricated citations.

    A citation that is not present in ``known_citations`` must never survive;
    the verdict becomes CANNOT_BE_ASSESSED with a MISSING_EVIDENCE gap.
    """
    # model_validate raises ValidationError if raw is malformed
    verdict = ClaimVerdict.model_validate(raw)

    valid_evidence: list[Evidence] = []
    fabricated_found = False

    for ev in verdict.evidence:
        if ev.citation in known_citations:
            valid_evidence.append(ev)
        else:
            fabricated_found = True

    if fabricated_found or (verdict.status in (VerdictStatus.VERIFIED, VerdictStatus.FAILED) and not valid_evidence):
        gaps = list(verdict.reporting_gaps)
        gaps.append(
            ReportingGap(
                kind=GapKind.MISSING_EVIDENCE,
                description="LLM verdict contained unknown/fabricated citations that were rejected",
            )
        )
        return ClaimVerdict(
            claim_id=verdict.claim_id,
            claim=verdict.claim,
            status=VerdictStatus.CANNOT_BE_ASSESSED,
            evidence=[],
            reporting_gaps=gaps,
            confidence=verdict.confidence,
            notes=verdict.notes,
        )

    return verdict


def compare_reported_vs_recomputed(
    *,
    claim_id: str,
    claim: str,
    reported: dict[str, Any],
    recomputed: dict[str, Any],
    citations: dict[str, str],
) -> ClaimVerdict:
    """Compare numbers claimed in the text against numbers recomputed from data."""
    discrepancies: list[str] = []

    for key, rep_val in reported.items():
        if key in recomputed:
            recomp_val = recomputed[key]
            try:
                r_num = float(rep_val)
                c_num = float(recomp_val)
                if abs(r_num - c_num) > 1e-3:
                    discrepancies.append(f"{key}: reported {rep_val}, recomputed {recomp_val}")
            except (ValueError, TypeError):
                if str(rep_val) != str(recomp_val):
                    discrepancies.append(f"{key}: reported {rep_val}, recomputed {recomp_val}")

    text_cit = citations.get("text", f"[{claim_id} | pág. 1]")
    code_cit = citations.get("code", f"[{claim_id} | archivo:línea 1]")

    evidence = [
        Evidence(kind=EvidenceKind.TEXT, quote=f"Reported: {reported}", citation=text_cit),
        Evidence(kind=EvidenceKind.CODE, quote=f"Recomputed: {recomputed}", citation=code_cit),
    ]

    if discrepancies:
        notes = "Statistical discrepancy detected: " + "; ".join(discrepancies)
        return ClaimVerdict(
            claim_id=claim_id,
            claim=claim,
            status=VerdictStatus.FAILED,
            evidence=evidence,
            reporting_gaps=[],
            notes=notes,
        )
    else:
        return ClaimVerdict(
            claim_id=claim_id,
            claim=claim,
            status=VerdictStatus.VERIFIED,
            evidence=evidence,
            reporting_gaps=[],
            notes="Recomputed values match reported values",
        )


def split_reporting_gaps(
    verdict: ClaimVerdict,
) -> tuple[list[Evidence], list[ReportingGap]]:
    """Return ``(evidence, reporting_gaps)`` as two disjoint channels."""
    return list(verdict.evidence), list(verdict.reporting_gaps)


def summarize_verdicts(verdicts: Sequence[ClaimVerdict]) -> str:
    """Build a human summary capped at MAX_SUMMARY_WORDS words."""
    if not verdicts:
        return "No verdicts to summarize."

    counts: dict[VerdictStatus, int] = {}
    for v in verdicts:
        counts[v.status] = counts.get(v.status, 0) + 1

    parts = [f"Reviewed {len(verdicts)} claim(s)."]
    for status, count in counts.items():
        parts.append(f"{status.value}: {count}.")

    text = " ".join(parts)
    words = re.findall(r"[^\W_]+", text, re.UNICODE)
    if len(words) > MAX_SUMMARY_WORDS:
        counts_text = " ".join(
            f"{status.value}: {count}."
            for status, count in sorted(counts.items(), key=lambda item: item[0].value)
        )
        text = f"Reviewed {len(verdicts)} claims. {counts_text}"
        while count_words(text) > MAX_SUMMARY_WORDS:
            text = text.rsplit(" ", 1)[0]
    return text


def derive_recommendation(
    verdicts: Sequence[ClaimVerdict], *, has_reporting_gaps: bool = False
) -> tuple[Recommendation, float]:
    """Derive a deterministic recommendation and mean claim confidence.

    Rules: no claims or any unassessed claim => Major revision; at least half
    failed => Reject; any remaining failed claim => Major revision; unresolved
    verdicts or reporting gaps => Minor revision; otherwise Accept.
    """
    if not verdicts:
        return Recommendation.MAJOR_REVISION, 0.0

    failed = sum(verdict.status is VerdictStatus.FAILED for verdict in verdicts)
    unassessed = any(
        verdict.status
        in {
            VerdictStatus.CANNOT_BE_ASSESSED,
            VerdictStatus.INCONCLUSIVE,
            VerdictStatus.NOT_RUNNABLE,
        }
        for verdict in verdicts
    )
    if failed / len(verdicts) >= 0.5:
        recommendation = Recommendation.REJECT
    elif failed or unassessed:
        recommendation = Recommendation.MAJOR_REVISION
    elif has_reporting_gaps:
        recommendation = Recommendation.MINOR_REVISION
    else:
        recommendation = Recommendation.ACCEPT

    confidences = [
        verdict.confidence
        for verdict in verdicts
        if verdict.confidence is not None
    ]
    confidence = sum(confidences) / len(confidences) if confidences else 0.0
    return recommendation, confidence
