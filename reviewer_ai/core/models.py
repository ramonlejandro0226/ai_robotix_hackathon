"""Data models for the AI scientific paper reviewer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, List, Dict, Any

import json

from reviewer_ai.core.citations import (
    format_citation,
    normalize_table_figure_id,
    validate_citation_format,
)

try:  # pragma: no cover - src/ is always on the path under pytest
    from ai_reviewer.contracts import ReportingGap
except Exception:  # pragma: no cover
    ReportingGap = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Core entities
# ---------------------------------------------------------------------------

@dataclass
class Claim:
    """A main claim/affirmation extracted from a paper."""

    claim_id: str  # e.g. "C-01", or auto-generated
    text: str
    # Exact location where the claim appears in the paper
    page: Optional[int] = None
    section: Optional[str] = None  # e.g. "Abstract", "Introduction", "Results", "Conclusion"
    figure: Optional[str] = None  # e.g. "Figure 3"
    table: Optional[str] = None   # e.g. "Table 2"
    # Optional structured numeric provenance.  These fields must come from
    # the extracted claim or a named source table/figure; they are never
    # inferred by averaging arbitrary data-frame columns.
    reported_value: Optional[Any] = None
    unit: Optional[str] = None
    source_location: Optional[str] = None
    data_file: Optional[str] = None
    row: Optional[Any] = None
    column: Optional[str] = None
    reported_values: List[Dict[str, Any]] = field(default_factory=list)
    # Normalised citation string for tracing
    citation: str = ""  # filled later: "[paper_id | pág. X, sección Y, Figura/Tabla Z]"

    def trace_citation(self, paper_id: str) -> str:
        """Return the canonical citation ``[paper_id | ...]`` if not already set.

        Returns ``""`` when the claim carries no location: an empty citation is
        honest, a made-up page is not. Callers must record a reporting gap.
        """
        if self.citation and validate_citation_format(self.citation):
            return self.citation
        if self.page is None:
            return ""
        figure = normalize_table_figure_id(self.figure)
        table = normalize_table_figure_id(self.table)
        try:
            return format_citation(
                paper_id,
                page=self.page,
                section=self.section,
                figure=figure,
                table=table,
            )
        except (TypeError, ValueError):
            return ""


@dataclass
class Evidence:
    """Pieces of evidence (text, table, figure) that support or contradict a claim."""

    source: str  # e.g. "paper.pdf pág. 5", "table_3_model_discrimination.csv línea 12"
    text: str
    location: str  # e.g. "pág. 5, sección 3.2"


@dataclass
class Verdict:
    """The verification result for a single claim."""

    status: Literal["verified", "failed", "inconclusive", "not_runnable"]
    evidence: Evidence
    citation: str  # exact citation [paper_id | ...]
    confidence: float = 1.0  # 0.0 - 1.0
    notes: str = ""  # free-form explanation
    # Link to the claim this verdict settles. "" means the verdict belongs to
    # an artefact (a code file, a data file) rather than to a claim.
    claim_id: str = ""
    # Which channel produced this verdict: textual / data / code.
    channel: str = "textual"
    # Reporting gaps (ai_reviewer.contracts.ReportingGap). Kept separate from
    # evidence on purpose: a gap is never evidence.
    reporting_gaps: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Paper-level container
# ---------------------------------------------------------------------------

@dataclass
class Paper:
    """Representation of a scientific paper being reviewed."""

    paper_id: str  # folder name, e.g. "01_Meigs_2008_Type_2_Diabetes"
    path: Path  # absolute path to the paper folder
    pdf_path: Path
    claims: List[Claim] = field(default_factory=list)
    verdicts: List[Verdict] = field(default_factory=list)
    data_files: List[Path] = field(default_factory=list)  # CSVs, XLSX, XLS
    code_files: List[Path] = field(default_factory=list)   # .py, .R, .ipynb
    supplementary: List[Path] = field(default_factory=list)  # extra PDFs
    raw_text: str = ""  # extracted full text (for LLM context)
    supplementary_text: str = ""  # extracted text of supplements/*.pdf
    pdf_page_numbers: List[int] = field(default_factory=list)
    pdf_tables: List[Dict[str, Any]] = field(default_factory=list)
    pdf_figures: List[Dict[str, Any]] = field(default_factory=list)
    reporting_gaps: List[Any] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)  # source URLs, checksums, etc.
    # Provenance of the claims: "llm" (extracted) or "manual" (``--claims-file``).
    claims_source: str = "llm"


# ---------------------------------------------------------------------------
# Collection-level summary
# ---------------------------------------------------------------------------

@dataclass
class CollectionSummary:
    """Aggregated results across all reviewed papers."""

    total_papers: int = 0
    total_claims: int = 0
    verified: int = 0
    failed: int = 0
    inconclusive: int = 0
    not_runnable: int = 0
    by_paper: Dict[str, Dict[str, int]] = field(default_factory=dict)  # paper_id -> verdict counts
    common_failures: List[str] = field(default_factory=list)
    execution_stats: Dict[str, Any] = field(default_factory=dict)  # code/data verification stats

    # JSON-serialisable
    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_papers": self.total_papers,
            "total_claims": self.total_claims,
            "verified": self.verified,
            "failed": self.failed,
            "inconclusive": self.inconclusive,
            "not_runnable": self.not_runnable,
            "by_paper": dict(self.by_paper),
            "common_failures": list(self.common_failures),
            "execution_stats": dict(self.execution_stats),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CollectionSummary:
        obj = cls()
        for key in data:
            setattr(obj, key, data[key])
        return obj