"""Data models for the AI scientific paper reviewer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, List, Dict, Any

import json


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
    # Normalised citation string for tracing
    citation: str = ""  # filled later: "[paper_id | pág. X, sección Y, Figura/Tabla Z]"

    def trace_citation(self, paper_id: str) -> str:
        """Return the formatted citation if not already set."""
        if self.citation:
            return self.citation
        parts: list[str] = [paper_id]
        if self.page is not None:
            parts.append(f"pág. {self.page}")
        if self.section:
            parts.append(f"sección {self.section}")
        if self.figure:
            parts.append(f"Figura {self.figure}")
        if self.table:
            parts.append(f"Tabla {self.table}")
        return " | ".join(parts)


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
    metadata: Dict[str, Any] = field(default_factory=dict)  # source URLs, checksums, etc.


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