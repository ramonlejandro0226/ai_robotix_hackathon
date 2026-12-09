"""Verify claims against the paper's textual evidence using LLM re-ranking.

For each claim, the system:
1. Retrieves relevant passages from the paper (by page/section/figure/table).
2. Asks the LLM to produce a verdict (verified / failed / inconclusive) with a citation.

Phase-2 honesty rules (do not regress):

* There is exactly ONE verdict prompt: ``reviewer_ai.llm.provider.PROMPT_VERDICT``.
  This module imports it; it must never define a local shadow.
* ``_build_evidence_context()`` returns ``(context, truncated)``. The context is
  assembled from deterministic page chunks (``--- PAGE n ---`` markers emitted by
  ``reviewer_ai.ingest.pdf_parser``) and is cut to at most
  ``EVIDENCE_CONTEXT_MAX_CHARS`` characters. A cut is never silent: the caller
  records a ``TRUNCATED_TEXT`` reporting gap on the verdict.
* A citation that fails ``validate_citation_format()`` is never repaired or
  invented: the verdict falls back to the claim's own recorded location (or
  ``""`` when the claim has no location) and records a ``MISSING_EVIDENCE`` gap.
"""

from __future__ import annotations

import math
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from pydantic import ValidationError

from reviewer_ai.config import settings
from reviewer_ai.core.models import Claim, Evidence, Paper, Verdict
# ``reviewer_ai.core.citations`` puts ``src/`` on ``sys.path`` when imported,
# which is why it is imported before ``ai_reviewer.contracts`` below.
from reviewer_ai.core.citations import make_paper_citation, parse_citation
from reviewer_ai.llm.json_utils import parse_llm_json
from reviewer_ai.llm.provider import PROMPT_VERDICT, chat_completion, get_embedding
from ai_reviewer.contracts import (
    ClaimVerdict,
    Evidence as ContractEvidence,
    EvidenceKind,
    GapKind,
    ReportingGap,
    VerdictStatus,
)
from ai_reviewer.validation import sanitize_llm_verdict


# The evidence context is bounded; any actual cut is recorded as a gap.
try:
    EVIDENCE_CONTEXT_MAX_CHARS = max(
        1, int(os.getenv("EVIDENCE_CONTEXT_MAX_CHARS", "12000"))
    )
except ValueError:
    EVIDENCE_CONTEXT_MAX_CHARS = 12000
_LEGACY_EVIDENCE_CONTEXT_MAX_CHARS = 6000

# Page markers emitted by reviewer_ai.ingest.pdf_parser:
# ``\n--- PAGE <n> ---\n<text>\n`` per page.
_PAGE_MARKER_RE = re.compile(r"--- PAGE (\d+) ---")
_SUPPLEMENT_MARKER_RE = re.compile(r"--- SUPPLEMENT ([A-Za-z0-9._/-]+) ---")
_SECTION_HEADING_RE = re.compile(
    r"^\s*(?:(?:\d+(?:\.\d+)*|[IVX]+)\s+)?"
    r"(Abstract|Introduction|Background|Methods?|Materials and Methods|"
    r"Results?|Discussion|Conclusion|Conclusions|References|"
    r"Supplementary (?:Methods|Results|Information))\s*[:.]?\s*(.*)$",
    re.IGNORECASE,
)
_FIGURE_RE = re.compile(r"\b(?:Figure|Fig\.?)\s*([A-Za-z0-9][A-Za-z0-9._-]*)", re.I)
_TABLE_RE = re.compile(r"\bTable\s*([A-Za-z0-9][A-Za-z0-9._-]*)", re.I)
_TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".py", ".r", ".ipynb"}


@dataclass(frozen=True)
class EvidenceChunk:
    page: Optional[int]
    section: Optional[str]
    text: str
    citation: str
    source_label: Optional[str] = None

# Contract statuses; anything else from the LLM becomes "inconclusive".
_VALID_STATUSES = frozenset(
    {"verified", "failed", "inconclusive", "not_runnable"}
)


# ---------------------------------------------------------------------------
# Page-chunk retrieval
# ---------------------------------------------------------------------------


def _split_page_chunks(raw_text: str) -> List[Tuple[Optional[int], str]]:
    """Split parser output into page-numbered source text."""
    if not raw_text:
        return []

    matches = list(_PAGE_MARKER_RE.finditer(raw_text))
    if not matches:
        return [(None, raw_text)]

    chunks: List[Tuple[Optional[int], str]] = []
    preamble = raw_text[: matches[0].start()]
    if preamble.strip():
        chunks.append((None, preamble))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw_text)
        body = raw_text[match.end():end].strip()
        chunks.append((int(match.group(1)), body))
    return chunks


def _page_evidence_chunks(paper: Paper) -> List[EvidenceChunk]:
    """Split main/supplement PDF pages by section and cite existing sources."""
    result: List[EvidenceChunk] = []
    documents: List[Tuple[Optional[str], str]] = [(None, paper.raw_text or "")]
    supplementary = paper.supplementary_text or ""
    existing_supplements = {
        Path(path).name for path in paper.supplementary if Path(path).is_file()
    }
    supplement_matches = list(_SUPPLEMENT_MARKER_RE.finditer(supplementary))
    for index, match in enumerate(supplement_matches):
        end = (
            supplement_matches[index + 1].start()
            if index + 1 < len(supplement_matches)
            else len(supplementary)
        )
        if match.group(1) in existing_supplements:
            documents.append((match.group(1), supplementary[match.end():end]))
    if supplementary.strip() and not supplement_matches:
        # Legacy callers may provide one supplement without a file marker.
        if (
            len(existing_supplements) == 1
            and len(paper.supplementary) == 1
        ):
            documents.append((paper.supplementary[0].name, supplementary))

    for source_label, document_text in documents:
        for page_number, body in _split_page_chunks(document_text):
            if (
                source_label is None
                and page_number is not None
                and page_number not in paper.pdf_page_numbers
            ):
                continue
            if not body.strip():
                continue
            sections: List[Tuple[Optional[str], List[str]]] = []
            current_section: Optional[str] = None
            current_lines: List[str] = []
            for line in body.splitlines():
                heading = _SECTION_HEADING_RE.match(line)
                if heading:
                    if current_lines:
                        sections.append((current_section, current_lines))
                    current_section = heading.group(1).strip()
                    current_lines = [line]
                else:
                    current_lines.append(line)
            if current_lines:
                sections.append((current_section, current_lines))

            for section, lines in sections:
                text = "\n".join(lines).strip()
                if not text:
                    continue
                citation = ""
                if page_number is not None:
                    citation_section = section
                    if source_label:
                        citation_section = (
                            f"Supplement {source_label}"
                            + (f" {section}" if section else "")
                        )
                    try:
                        citation = make_paper_citation(
                            paper.paper_id,
                            page_number,
                            section=citation_section,
                        )
                    except ValueError:
                        citation = make_paper_citation(
                            paper.paper_id, page_number
                        )
                result.append(
                    EvidenceChunk(
                        page=page_number,
                        section=section,
                        text=text,
                        citation=citation,
                        source_label=source_label,
                    )
                )
    return result


def _source_citations(paper: Paper) -> dict[str, str]:
    """Map only citations backed by text/pages/files that actually exist."""
    sources: dict[str, str] = {}
    page_chunks = _page_evidence_chunks(paper)
    pages: dict[Tuple[Optional[str], int], List[EvidenceChunk]] = {}
    for chunk in page_chunks:
        if chunk.page is None:
            continue
        pages.setdefault((chunk.source_label, chunk.page), []).append(chunk)
        if chunk.citation:
            sources[chunk.citation] = chunk.text

    for (source_label, page_number), chunks in pages.items():
        page_text = "\n".join(chunk.text for chunk in chunks)
        page_section = f"Supplement {source_label}" if source_label else None
        sources[
            make_paper_citation(
                paper.paper_id, page_number, section=page_section
            )
        ] = page_text
        if source_label is None and any(
            figure.get("page") == page_number and figure.get("image_count", 0) > 0
            for figure in paper.pdf_figures
        ):
            for match in _FIGURE_RE.finditer(page_text):
                number = match.group(1)
                citation = make_paper_citation(
                    paper.paper_id,
                    page_number,
                    section=page_section,
                    figure=number,
                )
                sources[citation] = page_text
        if source_label is None and any(
            table.get("page") == page_number for table in paper.pdf_tables
        ):
            for match in _TABLE_RE.finditer(page_text):
                number = match.group(1)
                citation = make_paper_citation(
                    paper.paper_id,
                    page_number,
                    section=page_section,
                    table=number,
                )
                sources[citation] = page_text

    file_paths = list(paper.data_files) + list(paper.code_files)
    for file_path in file_paths:
        path = Path(file_path)
        if path.suffix.lower() not in _TEXT_EXTENSIONS or not path.is_file():
            continue
        try:
            relative = path.resolve().relative_to(Path(paper.path).resolve()).as_posix()
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except (OSError, ValueError):
            continue
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                citation = make_paper_citation(
                    paper.paper_id, file=relative, line_number=line_number
                )
            except ValueError:
                continue
            sources[citation] = line
    return sources


def _cosine_similarity(left: List[float], right: List[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def _is_verbatim_quote(quote: object, source: str) -> bool:
    if not isinstance(quote, str):
        return False

    def normalize(value: str) -> str:
        value = unicodedata.normalize("NFKC", value)
        value = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", value)
        value = value.translate(
            str.maketrans(
                {
                    "\u2018": "'",
                    "\u2019": "'",
                    "\u201a": "'",
                    "\u201b": "'",
                    "\u201c": '"',
                    "\u201d": '"',
                    "\u201e": '"',
                    "\u201f": '"',
                    "\u2010": "-",
                    "\u2011": "-",
                    "\u2012": "-",
                    "\u2013": "-",
                    "\u2014": "-",
                    "\u2212": "-",
                }
            )
        )
        return re.sub(r"\s+", " ", value).strip().casefold()

    normalized_quote = normalize(quote)
    if len(normalized_quote) < 12:
        return False
    return normalized_quote in normalize(source)


def _embedding_is_configured() -> bool:
    provider = settings.EMBEDDING_PROVIDER
    model = settings.EMBEDDING_MODEL.strip()
    if provider == "anthropic":
        return True
    if provider == "openai_compatible":
        # Local hashed fallback is always available; only call the endpoint
        # when the user explicitly chose an embedding model.
        return bool(model)
    key_name = {
        "openai": "OPENAI_API_KEY",
        "google": "GOOGLE_API_KEY",
    }.get(provider)
    return bool(model and key_name and os.getenv(key_name))


def _rank_evidence_chunks(
    paper: Paper, claim: Claim
) -> Tuple[List[EvidenceChunk], Optional[str]]:
    """Rank page/section chunks by semantic similarity, with a local fallback."""
    chunks = _page_evidence_chunks(paper)
    if not chunks:
        return [], None

    selected = list(range(len(chunks)))
    if claim.page is not None:
        page_matches = [i for i, chunk in enumerate(chunks) if chunk.page == claim.page]
        if page_matches:
            selected = page_matches
    section = (claim.section or "").strip().casefold()
    if section:
        section_matches = [
            i for i in selected
            if chunks[i].section and chunks[i].section.casefold() == section
        ]
        if not section_matches:
            section_matches = [
                i for i in selected if section in chunks[i].text.casefold()
            ]
        if section_matches:
            selected = section_matches

    fallback_reason: Optional[str] = None
    try:
        if not _embedding_is_configured():
            raise RuntimeError("embedding API not configured; using local retrieval")
        query_vector = get_embedding(
            settings.EMBEDDING_PROVIDER, settings.EMBEDDING_MODEL, claim.text
        )
        vectors = [
            get_embedding(
                settings.EMBEDDING_PROVIDER,
                settings.EMBEDDING_MODEL,
                chunks[index].text,
            )
            for index in selected
        ]
    except Exception as exc:
        # A failed configured embedding service is visible to the dossier; the
        # deterministic local hashed vector still permits useful retrieval.
        if _embedding_is_configured():
            fallback_reason = f"{type(exc).__name__}: {str(exc)[:160]}"
        query_vector = get_embedding("anthropic", "", claim.text)
        vectors = [
            get_embedding("anthropic", "", chunks[index].text)
            for index in selected
        ]

    ranked = sorted(
        zip(selected, vectors),
        key=lambda item: (
            -_cosine_similarity(query_vector, item[1]),
            item[0],
        ),
    )
    return [chunks[index] for index, _vector in ranked], fallback_reason


def _retrieve_evidence_context(
    paper: Paper, claim: Claim
) -> Tuple[str, bool, List[EvidenceChunk], Optional[str]]:
    ranked, fallback_reason = _rank_evidence_chunks(paper, claim)
    budget = (
        EVIDENCE_CONTEXT_MAX_CHARS
        if Path(paper.pdf_path).is_file()
        else min(EVIDENCE_CONTEXT_MAX_CHARS, _LEGACY_EVIDENCE_CONTEXT_MAX_CHARS)
    )
    parts: List[str] = []
    used_chunks: List[EvidenceChunk] = []
    used_chars = 0
    truncated = False
    for chunk in ranked:
        label = f"{chunk.citation}\n" if chunk.citation else ""
        part = label + chunk.text
        separator = "\n\n" if parts else ""
        remaining = budget - used_chars - len(separator)
        if remaining <= 0:
            truncated = True
            break
        if len(part) > remaining:
            parts.append(part[:remaining])
            truncated = True
            break
        parts.append(part)
        used_chunks.append(chunk)
        used_chars += len(separator) + len(part)
    context = "\n\n".join(parts)
    return context, truncated, used_chunks, fallback_reason


def _build_evidence_context(paper: Paper, claim: Claim) -> Tuple[str, bool]:
    """Build a bounded semantic context from page/section chunks."""
    context, truncated, _chunks, _fallback_reason = _retrieve_evidence_context(
        paper, claim
    )
    return context, truncated


# ---------------------------------------------------------------------------
# Claim-location citations (never invented)
# ---------------------------------------------------------------------------


def _claim_location_citation(
    paper: Paper, claim: Claim, known_citations: dict[str, str]
) -> str:
    """Choose a claim location only when it maps to real extracted source text."""
    if claim.page is None:
        return ""
    candidates: List[str] = []
    for section, figure, table in (
        (claim.section, claim.figure, claim.table),
        (claim.section, None, None),
        (None, None, None),
    ):
        try:
            candidate = make_paper_citation(
                paper.paper_id,
                claim.page,
                section=section,
                figure=figure,
                table=table,
            )
        except ValueError:
            continue
        if candidate in known_citations and candidate not in candidates:
            candidates.append(candidate)
    return candidates[0] if candidates else ""


def _canonicalize_llm_citation(
    paper: Paper,
    citation: object,
    known_citations: dict[str, str],
) -> object:
    """Drop uncheckable page sections; keep file and figure/table citations strict."""
    if not isinstance(citation, str) or citation in known_citations:
        return citation
    parsed = parse_citation(citation)
    page = parsed.get("page")
    if page is None or not Path(paper.pdf_path).is_file():
        return citation
    try:
        page_citation = make_paper_citation(paper.paper_id, page)
    except ValueError:
        return citation
    if page_citation not in known_citations:
        return citation
    if parsed.get("figure") or parsed.get("table"):
        try:
            figure_citation = make_paper_citation(
                paper.paper_id, page, figure=parsed.get("figure")
            ) if parsed.get("figure") else ""
            table_citation = make_paper_citation(
                paper.paper_id, page, table=parsed.get("table")
            ) if parsed.get("table") else ""
        except ValueError:
            return page_citation
        if figure_citation in known_citations:
            return figure_citation
        if table_citation in known_citations:
            return table_citation
    return page_citation


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def verify_claims(
    paper: Paper,
    claims: List[Claim],
    llm_provider: str,
    llm_model: str,
) -> List[Verdict]:
    """Verify each claim against the paper and return a list of Verdict objects.

    Each Verdict carries status, confidence, evidence, an exact citation and
    is linked back to its claim (``claim_id``, ``channel="textual"``).
    """
    verdicts: List[Verdict] = []
    known_sources = _source_citations(paper)

    for claim in claims:
        evidence_context, truncated, _retrieved, fallback_reason = (
            _retrieve_evidence_context(paper, claim)
        )

        prompt = (
            PROMPT_VERDICT.replace("{{claim_text}}", claim.text)
            .replace("{{page}}", str(claim.page) if claim.page else "desconocido")
            .replace("{{section}}", claim.section if claim.section else "desconocida")
            .replace("{{evidence_text}}", evidence_context)
            + "\nCita únicamente una de las citas canónicas visibles en el contexto. "
            "La evidencia debe ser una cita textual, no una paráfrasis."
        )

        messages = [
            {"role": "system", "content": "Evalúa si la evidencia respalda la afirmación. Responde SOLO con JSON."},
            {"role": "user", "content": prompt},
        ]

        reporting_gaps: List[ReportingGap] = []
        llm_error: Optional[str] = None
        verdict_data: dict = {}

        try:
            response_text = chat_completion(llm_provider, llm_model, messages, temperature=0.0)
            # Tolerant parse: JSONL / array / fenced / prose-wrapped answers.
            parsed_verdicts = parse_llm_json(response_text)
            if parsed_verdicts:
                verdict_data = parsed_verdicts[0]
            else:
                raise ValueError(
                    "no se pudo recuperar un objeto JSON de la respuesta del LLM"
                )
        except Exception as e:
            llm_error = str(e)

        raw_citation = _canonicalize_llm_citation(
            paper, verdict_data.get("citation"), known_sources
        )
        raw_evidence = verdict_data.get("evidence")
        if truncated:
            reporting_gaps.append(
                ReportingGap(
                    kind=GapKind.TRUNCATED_TEXT,
                    description=(
                        "La evidencia textual se recortó a "
                        + str(
                            EVIDENCE_CONTEXT_MAX_CHARS
                            if Path(paper.pdf_path).is_file()
                            else min(
                                EVIDENCE_CONTEXT_MAX_CHARS,
                                _LEGACY_EVIDENCE_CONTEXT_MAX_CHARS,
                            )
                        )
                        + " caracteres para armar el contexto del claim "
                        + claim.claim_id
                        + "."
                    ),
                )
            )
        if fallback_reason:
            reporting_gaps.append(
                ReportingGap(
                    kind=GapKind.OTHER,
                    description=(
                        "Embedding retrieval failed; local retrieval was used: "
                        + fallback_reason
                    )[:500],
                )
            )

        requested_status = verdict_data.get("status", "inconclusive")
        if isinstance(requested_status, str):
            requested_status = requested_status.casefold()
        if requested_status not in _VALID_STATUSES:
            requested_status = "inconclusive"

        try:
            confidence = float(verdict_data.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        if not math.isfinite(confidence):
            confidence = 0.0

        notes = verdict_data.get("notes", "")
        if not isinstance(notes, str):
            notes = str(notes)

        citation_is_known = (
            isinstance(raw_citation, str) and raw_citation in known_sources
        )
        normalized_status = requested_status
        normalized_evidence: List[dict] = []
        quote_is_verbatim = (
            citation_is_known
            and _is_verbatim_quote(raw_evidence, known_sources[raw_citation])
        )
        if (
            requested_status in {"verified", "failed"}
            and citation_is_known
            and quote_is_verbatim
        ):
            normalized_evidence = [
                ContractEvidence(
                    kind=EvidenceKind.TEXT,
                    quote=raw_evidence.strip()[:5000],
                    citation=raw_citation,
                ).model_dump()
            ]
        elif requested_status in {"verified", "failed"}:
            normalized_status = VerdictStatus.CANNOT_BE_ASSESSED.value
            if not citation_is_known:
                shown_citation = (
                    raw_citation[:200]
                    if isinstance(raw_citation, str)
                    else "(missing)"
                )
                gap_description = (
                    "LLM verdict cited a location not present in extracted "
                    "paper pages or existing source files: " + shown_citation
                )
            else:
                gap_description = (
                    "LLM evidence quote was not found verbatim in the cited "
                    "source; the positive/negative verdict was rejected."
                )
            reporting_gaps.append(
                ReportingGap(
                    kind=GapKind.MISSING_EVIDENCE,
                    description=gap_description,
                )
            )
        elif requested_status in {"inconclusive", "not_runnable"}:
            reporting_gaps.append(
                ReportingGap(
                    kind=GapKind.MISSING_EVIDENCE,
                    description=(
                        "The LLM could not establish a source-backed verdict."
                    ),
                )
            )

        if llm_error is not None:
            normalized_status = VerdictStatus.CANNOT_BE_ASSESSED.value
            reporting_gaps.append(
                ReportingGap(
                    kind=GapKind.MISSING_EVIDENCE,
                    description=(
                        "No LLM verdict was available: " + llm_error[:300]
                    ),
                )
            )

        normalized = {
            "claim_id": claim.claim_id,
            "claim": claim.text,
            "status": normalized_status,
            "evidence": normalized_evidence,
            "reporting_gaps": [gap.model_dump() for gap in reporting_gaps],
            "confidence": confidence,
            "notes": notes,
        }
        try:
            sanitized = sanitize_llm_verdict(
                normalized, known_citations=set(known_sources)
            )
        except ValidationError as exc:
            # Malformed model output is explicitly downgraded, never allowed
            # to escape into the legacy dossier as a positive finding.
            sanitized = ClaimVerdict(
                claim_id=claim.claim_id,
                claim=claim.text,
                status=VerdictStatus.CANNOT_BE_ASSESSED,
                evidence=[],
                reporting_gaps=[
                    ReportingGap(
                        kind=GapKind.MISSING_EVIDENCE,
                        description=(
                            "Malformed LLM verdict was rejected: "
                            + str(exc)[:350]
                        ),
                    )
                ],
                confidence=0.0,
                notes="LLM output failed contract validation.",
            )

        if sanitized.status in {VerdictStatus.VERIFIED, VerdictStatus.FAILED}:
            evidence_item = sanitized.evidence[0]
            citation_str = evidence_item.citation
            evidence_text = evidence_item.quote
            status = sanitized.status.value
        else:
            citation_str = (
                raw_citation
                if citation_is_known
                else _claim_location_citation(paper, claim, known_sources)
            )
            evidence_text = (
                "Error al obtener veredicto del LLM: " + llm_error
                if llm_error is not None
                else "No se aceptó evidencia suficiente para verificar el claim."
            )
            status = (
                "not_runnable"
                if sanitized.status is VerdictStatus.NOT_RUNNABLE
                else "inconclusive"
            )

        verdict = Verdict(
            status=status,
            confidence=sanitized.confidence,
            evidence=Evidence(
                source=citation_str,
                text=evidence_text,
                location=(
                    parse_citation(citation_str).get("file")
                    or (
                        f"pág. {parse_citation(citation_str)['page']}"
                        if parse_citation(citation_str).get("page")
                        else ""
                    )
                ),
            ),
            citation=citation_str,
            notes=sanitized.notes,
            claim_id=claim.claim_id,
            channel="textual",
            reporting_gaps=sanitized.reporting_gaps,
        )
        verdicts.append(verdict)

    return verdicts
