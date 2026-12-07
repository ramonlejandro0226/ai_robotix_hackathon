"""Behaviour layer for the reviewer - intentionally unimplemented (TDD RED).

This module defines the API the adversarial suite in ``tests/`` exercises.
Every function raises ``NotImplementedError`` on purpose: the tests are the
specification and must stay red until the real implementation is written.

Implement them in this order (each one turns a block of ``tdd_red`` tests green):

1. ``audit_paper_sources``   - inventory PDF/data/code, never invent sources.
2. ``parse_data_table``      - detect misaligned/truncated tables.
3. ``run_sandboxed``         - subprocess with hard timeout, capture output.
4. ``assess_claim``          - decide verified / failed / cannot-be-assessed.
5. ``sanitize_llm_verdict``  - reject fabricated citations coming from the LLM.
6. ``compare_reported_vs_recomputed`` - catch altered statistics.
7. ``split_reporting_gaps``  - keep gaps out of the evidence channel.
8. ``summarize_verdicts``    - produce a <=150-word summary.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from .contracts import (
    ClaimVerdict,
    Evidence,
    ExecutionResult,
    ReportingGap,
    SourceAudit,
    TableParseResult,
)

_RED = "TDD-RED: not implemented yet (src/ai_reviewer/validation.py)"


def audit_paper_sources(paper_dir: Path) -> SourceAudit:
    """Inventory a paper folder without inventing material.

    Must report MISSING_CODE / MISSING_DATA gaps when those folders are absent
    so downstream stages cannot pretend a script was executed.
    """
    raise NotImplementedError(f"audit_paper_sources - {_RED}")


def parse_data_table(path: Path) -> TableParseResult:
    """Parse a CSV/XLSX table, flagging misaligned or truncated rows."""
    raise NotImplementedError(f"parse_data_table - {_RED}")


def run_sandboxed(script: Path, *, timeout: float = 30.0) -> ExecutionResult:
    """Run a script in an isolated temp dir with a hard wall-clock timeout."""
    raise NotImplementedError(f"run_sandboxed - {_RED}")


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
    raise NotImplementedError(f"assess_claim - {_RED}")


def sanitize_llm_verdict(raw: dict[str, Any], *, known_citations: set[str]) -> ClaimVerdict:
    """Validate a raw LLM verdict and downgrade fabricated citations.

    A citation that is not present in ``known_citations`` must never survive;
    the verdict becomes CANNOT_BE_ASSESSED with a MISSING_EVIDENCE gap.
    """
    raise NotImplementedError(f"sanitize_llm_verdict - {_RED}")


def compare_reported_vs_recomputed(
    *,
    claim_id: str,
    claim: str,
    reported: dict[str, Any],
    recomputed: dict[str, Any],
    citations: dict[str, str],
) -> ClaimVerdict:
    """Compare numbers claimed in the text against numbers recomputed from data."""
    raise NotImplementedError(f"compare_reported_vs_recomputed - {_RED}")


def split_reporting_gaps(
    verdict: ClaimVerdict,
) -> tuple[list[Evidence], list[ReportingGap]]:
    """Return ``(evidence, reporting_gaps)`` as two disjoint channels."""
    raise NotImplementedError(f"split_reporting_gaps - {_RED}")


def summarize_verdicts(verdicts: Sequence[ClaimVerdict]) -> str:
    """Build a human summary capped at MAX_SUMMARY_WORDS words."""
    raise NotImplementedError(f"summarize_verdicts - {_RED}")
