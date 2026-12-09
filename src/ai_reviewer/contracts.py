"""Pydantic contracts for the AI paper reviewer.

These models are the single source of truth for every artefact the pipeline
emits. Dossiers, collection summaries and raw LLM responses are validated
here *before* anything is written to disk, so a malformed citation or an
invented piece of evidence can never reach the output.

Contract highlights
-------------------
* Citations are strictly ``[paper_id | pág. X, sección Y, Figura/Tabla Z]``
  or ``[paper_id | archivo:línea]``: ASCII spaces only, positive ASCII
  integers, no path traversal, no embedded newlines/NUL/ANSI.
* ``VerdictStatus.VERIFIED`` / ``FAILED`` require at least one ``Evidence``
  whose ``quote`` is not blank.
* ``VerdictStatus.CANNOT_BE_ASSESSED`` carries no evidence and must explain
  itself through ``reporting_gaps``.
* Reporting gaps live in their own field; they are never evidence.
* Paper and collection summaries are capped at ``MAX_SUMMARY_WORDS`` words
  and ``MAX_SUMMARY_CHARS`` characters.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_SUMMARY_WORDS = 150
MAX_SUMMARY_CHARS = 5_000
MAX_QUOTE_CHARS = 5_000

# Citation grammar. Identifiers are deliberately narrow so smuggled
# characters (``[``, NUL, ANSI, unicode digits) can never match.
_IDENT = r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}"
_SECTION = (
    r"[A-Za-z0-9ÁÉÍÓÚÜÑáéíóúüñ]"
    r"[A-Za-z0-9ÁÉÍÓÚÜÑáéíóúüñ ._&/()-]{0,79}"
)
_PAGE = r"[1-9][0-9]{0,5}"
_FILE = r"[A-Za-z0-9][A-Za-z0-9._/-]{0,255}"

# [paper_id | pág. X, sección Y, Figura/Tabla Z]
# [paper_id | archivo:línea 12]
# [paper_id | data/table_3.csv:12]
CITATION_RE = re.compile(
    r"\[(?P<paper_id>"
    + _IDENT
    + r") \| (?P<location>(?:pág\. "
    + _PAGE
    + r"(?:, sección "
    + _SECTION
    + r")?(?:, (?:Figura|Tabla) "
    + _IDENT
    + r")?|archivo:línea "
    + _PAGE
    + r"|"
    + _FILE
    + r":"
    + _PAGE
    + r"))\]"
)


def count_words(text: str) -> int:
    """Count alphanumeric word tokens.

    Splitting on whitespace alone lets ``"word-" * 300`` pass as one token and
    an unbounded 100k-character token pass as one word. Counting runs of
    letters/digits treats hyphens and NBSP as separators, which is the
    conservative reading for a hard limit.
    """
    return len(re.findall(r"[^\W_]+", text, re.UNICODE))


def _require_non_blank(value: str, label: str) -> str:
    if not value.strip():
        raise ValueError(f"{label} must not be blank")
    return value


def _require_citation(value: str) -> str:
    """Validate one citation without normalising it (no implicit strip)."""
    if not CITATION_RE.fullmatch(value):
        raise ValueError(
            "citation must match '[paper_id | pág. X, sección Y, Figura/Tabla Z]' "
            f"or '[paper_id | archivo:línea]', got {value!r}"
        )
    if ".." in value:
        raise ValueError("citation must not contain path traversal ('..')")
    return value


def _require_safe_path(value: str, label: str) -> str:
    _require_non_blank(value, label)
    if "\x00" in value:
        raise ValueError(f"{label} must not contain NUL bytes")
    if ".." in value or value.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", value):
        raise ValueError(f"{label} must be a safe relative path")
    return value


def _validate_summary_text(value: str, label: str) -> str:
    _require_non_blank(value, label)
    if len(value) > MAX_SUMMARY_CHARS:
        raise ValueError(
            f"{label} has {len(value)} characters; the contract allows at most "
            f"{MAX_SUMMARY_CHARS}"
        )
    words = count_words(value)
    if words > MAX_SUMMARY_WORDS:
        raise ValueError(
            f"{label} has {words} words; the contract allows at most "
            f"{MAX_SUMMARY_WORDS}"
        )
    return value


class VerdictStatus(str, Enum):
    VERIFIED = "verified"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"
    NOT_RUNNABLE = "not_runnable"
    CANNOT_BE_ASSESSED = "Cannot be assessed"


class EvidenceKind(str, Enum):
    TEXT = "text"
    TABLE = "table"
    FIGURE = "figure"
    CODE = "code"
    DATA = "data"


class GapKind(str, Enum):
    MISSING_EVIDENCE = "missing_evidence"
    MISSING_FIGURE = "missing_figure"
    MISSING_CODE = "missing_code"
    MISSING_DATA = "missing_data"
    UNPARSEABLE_TABLE = "unparseable_table"
    UNRUNNABLE_CODE = "unrunnable_code"
    CONTRADICTORY_SOURCES = "contradictory_sources"
    TRUNCATED_TEXT = "truncated_text"
    OTHER = "other"


class Recommendation(str, Enum):
    ACCEPT = "Accept"
    MINOR_REVISION = "Minor revision"
    MAJOR_REVISION = "Major revision"
    REJECT = "Reject"


class DataCodeStatus(str, Enum):
    VERIFIED = "verified"
    FAILED = "failed"
    CANNOT_BE_ASSESSED = "cannot_be_assessed"


class ReportedValue(BaseModel):
    """One concrete value stated by a claim and its optional table location."""

    model_config = ConfigDict(extra="forbid")

    value: float | int | str
    row: str | int | None = None
    column: str | None = None
    label: str | None = None


class ExtractedClaim(BaseModel):
    """Structured, optional numeric provenance for an extracted claim."""

    model_config = ConfigDict(extra="ignore")

    claim_id: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=2_000)
    page: int | None = Field(default=None, ge=1)
    section: str | None = None
    figure: str | None = None
    table: str | None = None
    reported_value: float | int | str | None = None
    reported_values: list[ReportedValue] = Field(default_factory=list)
    unit: str | None = None
    source_location: str | None = None
    data_file: str | None = None
    row: str | int | None = None
    column: str | None = None


class ExecutionStatus(str, Enum):
    OK = "ok"
    ERROR = "error"
    TIMEOUT = "timeout"
    NOT_RUNNABLE = "not_runnable"


class Evidence(BaseModel):
    """A verbatim piece of the source that supports or contradicts a claim."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: EvidenceKind = EvidenceKind.TEXT
    quote: str = Field(min_length=1, max_length=MAX_QUOTE_CHARS)
    citation: str
    source_path: str | None = None

    @field_validator("quote")
    @classmethod
    def _quote_must_have_content(cls, value: str) -> str:
        return _require_non_blank(value, "quote")

    @field_validator("citation")
    @classmethod
    def _citation_must_match_contract(cls, value: str) -> str:
        return _require_citation(value)

    @field_validator("source_path")
    @classmethod
    def _source_path_must_be_safe(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_safe_path(value, "source_path")


class ReportingGap(BaseModel):
    """A known hole in the source material. Never upgrade this to evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: GapKind
    description: str = Field(min_length=1, max_length=500)
    citation: str | None = None

    @field_validator("description")
    @classmethod
    def _description_must_have_content(cls, value: str) -> str:
        return _require_non_blank(value, "reporting gap description")

    @field_validator("citation")
    @classmethod
    def _optional_citation_must_match_contract(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_citation(value)


class ClaimVerdict(BaseModel):
    """Verification result for one extracted claim."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(min_length=1, max_length=64)
    number: int | None = Field(default=None, ge=1)
    claim: str = Field(min_length=1, max_length=2_000)
    claim_citation: str | None = None
    status: VerdictStatus
    evidence: list[Evidence] = Field(default_factory=list)
    reporting_gaps: list[ReportingGap] = Field(default_factory=list)
    reported_values: list[ReportedValue] = Field(default_factory=list)
    data_file: str | None = None
    row: str | int | None = None
    column: str | None = None
    confidence: float | None = Field(
        default=1.0, ge=0.0, le=1.0, allow_inf_nan=False
    )
    notes: str = ""

    @field_validator("claim_id", "claim")
    @classmethod
    def _text_must_have_content(cls, value: str) -> str:
        return _require_non_blank(value, "claim field")

    @field_validator("claim_citation")
    @classmethod
    def _claim_citation_must_match_contract(
        cls, value: str | None
    ) -> str | None:
        if value is None:
            return None
        return _require_citation(value)

    @model_validator(mode="after")
    def _status_must_be_coherent(self) -> "ClaimVerdict":
        deciding = {VerdictStatus.VERIFIED, VerdictStatus.FAILED}
        explained = {
            VerdictStatus.CANNOT_BE_ASSESSED,
            VerdictStatus.INCONCLUSIVE,
            VerdictStatus.NOT_RUNNABLE,
        }

        if self.status in deciding and not self.evidence:
            raise ValueError(f"{self.status.value} requires at least one Evidence")

        if self.status is VerdictStatus.CANNOT_BE_ASSESSED and self.evidence:
            raise ValueError(
                "Cannot be assessed must not carry evidence; "
                "record the absence as a ReportingGap instead"
            )

        if self.status in explained and not self.reporting_gaps:
            raise ValueError(
                f"{self.status.value} requires at least one ReportingGap explaining why"
            )

        return self


class PaperDossier(BaseModel):
    """Everything the reviewer produced for a single paper."""

    model_config = ConfigDict(extra="forbid")

    paper_id: str = Field(min_length=1, max_length=128)
    summary: str
    verdicts: list[ClaimVerdict] = Field(default_factory=list)
    reporting_gaps: list[ReportingGap] = Field(default_factory=list)
    documented_problems: list[ReportingGap] = Field(default_factory=list)
    missing_information: list[ReportingGap] = Field(default_factory=list)
    questions_for_authors: list[str] = Field(default_factory=list)
    recommendation: Recommendation = Recommendation.MAJOR_REVISION
    recommendation_confidence: float = Field(
        default=0.0, ge=0.0, le=1.0, allow_inf_nan=False
    )
    data_code_check: DataCodeStatus = DataCodeStatus.CANNOT_BE_ASSESSED
    # Where the claims came from: "llm" (extraction) or "manual" (``--claims-file``).
    claims_source: str = Field(default="llm", max_length=32)

    @field_validator("paper_id")
    @classmethod
    def _paper_id_must_have_content(cls, value: str) -> str:
        return _require_non_blank(value, "paper_id")

    @field_validator("summary")
    @classmethod
    def _summary_contract(cls, value: str) -> str:
        return _validate_summary_text(value, "summary")

    @field_validator("questions_for_authors")
    @classmethod
    def _questions_must_have_content(cls, values: list[str]) -> list[str]:
        for question in values:
            _require_non_blank(question, "question for authors")
        return values

    @model_validator(mode="after")
    def _gap_channels_must_be_disjoint(self) -> "PaperDossier":
        documented = {
            (gap.kind, gap.description, gap.citation)
            for gap in self.documented_problems
        }
        missing = {
            (gap.kind, gap.description, gap.citation)
            for gap in self.missing_information
        }
        if documented & missing:
            raise ValueError(
                "documented problems and missing information must be disjoint"
            )
        numbers = [verdict.number for verdict in self.verdicts]
        if any(number is not None for number in numbers):
            expected = list(range(1, len(numbers) + 1))
            if numbers != expected:
                raise ValueError("numbered claims must use consecutive dossier order")
        return self

    @property
    def gaps_from_verdicts(self) -> list[ReportingGap]:
        return [gap for verdict in self.verdicts for gap in verdict.reporting_gaps]


class CollectionSummary(BaseModel):
    """Aggregated view over every reviewed paper."""

    model_config = ConfigDict(extra="forbid")

    overview: str
    total_papers: int = Field(ge=0)
    total_claims: int = Field(ge=0)
    counts: dict[VerdictStatus, int] = Field(default_factory=dict)
    by_paper: dict[str, dict[VerdictStatus, int]] = Field(default_factory=dict)
    reporting_gaps: list[ReportingGap] = Field(default_factory=list)
    documented_problems: list[ReportingGap] = Field(default_factory=list)
    missing_information: list[ReportingGap] = Field(default_factory=list)
    conflicting_findings: list[str] = Field(default_factory=list)
    shared_data: list[str] = Field(default_factory=list)
    additional_evidence_needed: list[str] = Field(default_factory=list)

    @field_validator("overview")
    @classmethod
    def _overview_contract(cls, value: str) -> str:
        return _validate_summary_text(value, "overview")

    @model_validator(mode="after")
    def _counts_must_add_up(self) -> "CollectionSummary":
        if any(value < 0 for value in self.counts.values()):
            raise ValueError("counts must be non-negative")
        if sum(self.counts.values()) != self.total_claims:
            raise ValueError(
                f"counts add up to {sum(self.counts.values())} but "
                f"total_claims is {self.total_claims}"
            )

        for paper_id, paper_counts in self.by_paper.items():
            if any(value < 0 for value in paper_counts.values()):
                raise ValueError(f"by_paper[{paper_id!r}] contains a negative count")

        if self.by_paper:
            per_paper_total = sum(
                sum(paper_counts.values()) for paper_counts in self.by_paper.values()
            )
            if per_paper_total != self.total_claims:
                raise ValueError(
                    f"by_paper counts add up to {per_paper_total} but "
                    f"total_claims is {self.total_claims}"
                )

        documented = {
            (gap.kind, gap.description, gap.citation)
            for gap in self.documented_problems
        }
        missing = {
            (gap.kind, gap.description, gap.citation)
            for gap in self.missing_information
        }
        if documented & missing:
            raise ValueError(
                "documented problems and missing information must be disjoint"
            )

        for field_name in (
            "conflicting_findings",
            "shared_data",
            "additional_evidence_needed",
        ):
            for statement in getattr(self, field_name):
                _require_non_blank(statement, field_name)
                citations = list(CITATION_RE.finditer(statement))
                if not citations:
                    raise ValueError(
                        f"each {field_name} statement must include a canonical citation"
                    )
                for citation in citations:
                    _require_citation(citation.group(0))

        return self


class ExecutionResult(BaseModel):
    """Outcome of running a paper's script inside the sandbox."""

    model_config = ConfigDict(extra="forbid")

    status: ExecutionStatus
    duration_s: float = Field(ge=0.0, allow_inf_nan=False)
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    reason: str = ""

    @model_validator(mode="after")
    def _execution_must_be_coherent(self) -> "ExecutionResult":
        if self.status is ExecutionStatus.OK and self.exit_code not in (None, 0):
            raise ValueError("an OK execution must have exit_code 0 (or None)")

        if self.status in {
            ExecutionStatus.ERROR,
            ExecutionStatus.TIMEOUT,
            ExecutionStatus.NOT_RUNNABLE,
        } and not self.reason.strip():
            raise ValueError(f"a {self.status.value} execution must state a reason")

        if self.status is ExecutionStatus.TIMEOUT and "timeout" not in self.reason.lower():
            raise ValueError("a TIMEOUT result must state the timeout in its reason")

        return self


class TableParseResult(BaseModel):
    """Result of parsing a CSV/XLSX table belonging to a paper."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "unparseable"]
    rows: list[dict[str, str]] = Field(default_factory=list)
    reporting_gaps: list[ReportingGap] = Field(default_factory=list)

    @model_validator(mode="after")
    def _rows_must_be_coherent(self) -> "TableParseResult":
        if self.status == "ok":
            if not self.rows:
                raise ValueError("an ok table must contain at least one row")
            keys = set(self.rows[0])
            if not keys:
                raise ValueError("an ok table must have at least one column")
            if any(set(row) != keys for row in self.rows):
                raise ValueError("an ok table must have aligned rows")
        elif not self.reporting_gaps:
            raise ValueError("an unparseable table must report at least one ReportingGap")
        return self


class SourceAudit(BaseModel):
    """Inventory of what a paper folder actually contains."""

    model_config = ConfigDict(extra="forbid")

    paper_id: str = Field(min_length=1, max_length=128)
    has_pdf: bool
    code_files: list[str] = Field(default_factory=list)
    data_files: list[str] = Field(default_factory=list)
    reporting_gaps: list[ReportingGap] = Field(default_factory=list)

    @field_validator("paper_id")
    @classmethod
    def _paper_id_must_have_content(cls, value: str) -> str:
        return _require_non_blank(value, "paper_id")

    @field_validator("code_files", "data_files")
    @classmethod
    def _file_paths_must_be_safe(cls, values: list[str]) -> list[str]:
        return [_require_safe_path(value, "file path") for value in values]

    @model_validator(mode="after")
    def _missing_pdf_needs_a_gap(self) -> "SourceAudit":
        if not self.has_pdf and not any(
            gap.kind is GapKind.MISSING_EVIDENCE for gap in self.reporting_gaps
        ):
            raise ValueError(
                "a paper without a PDF must report a MISSING_EVIDENCE gap"
            )
        return self

    @property
    def has_code(self) -> bool:
        return bool(self.code_files)

    @property
    def has_data(self) -> bool:
        return bool(self.data_files)
