"""New reviewer core (contract layer).

The legacy orchestration still lives in the top-level ``reviewer_ai`` package.
This package is the TDD target: ``contracts`` is implemented, while the
behaviour in ``validation`` is intentionally stubbed so the adversarial suite
in ``tests/`` stays red until it is built.
"""

from .contracts import (
    CITATION_RE,
    MAX_QUOTE_CHARS,
    MAX_SUMMARY_CHARS,
    MAX_SUMMARY_WORDS,
    ClaimVerdict,
    CollectionSummary,
    Evidence,
    EvidenceKind,
    ExecutionResult,
    ExecutionStatus,
    GapKind,
    PaperDossier,
    ReportingGap,
    SourceAudit,
    TableParseResult,
    VerdictStatus,
    count_words,
)

__all__ = [
    "CITATION_RE",
    "MAX_QUOTE_CHARS",
    "MAX_SUMMARY_CHARS",
    "MAX_SUMMARY_WORDS",
    "ClaimVerdict",
    "CollectionSummary",
    "Evidence",
    "EvidenceKind",
    "ExecutionResult",
    "ExecutionStatus",
    "GapKind",
    "PaperDossier",
    "ReportingGap",
    "SourceAudit",
    "TableParseResult",
    "VerdictStatus",
    "count_words",
]
