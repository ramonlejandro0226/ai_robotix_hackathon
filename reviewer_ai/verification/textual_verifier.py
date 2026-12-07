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

import json
import re
from typing import List, Optional, Tuple

from reviewer_ai.core.models import Claim, Evidence, Paper, Verdict
# ``reviewer_ai.core.citations`` puts ``src/`` on ``sys.path`` when imported,
# which is why it is imported before ``ai_reviewer.contracts`` below.
from reviewer_ai.core.citations import make_paper_citation, validate_citation_format
from reviewer_ai.llm.provider import PROMPT_VERDICT, chat_completion
from ai_reviewer.contracts import GapKind, ReportingGap


# Documented budget: the evidence context handed to the LLM is never longer
# than this. When the assembled context has to be cut to fit, the caller must
# record a TRUNCATED_TEXT reporting gap (never a silent truncation).
EVIDENCE_CONTEXT_MAX_CHARS = 6000

# Page markers emitted by reviewer_ai.ingest.pdf_parser:
# ``\n--- PAGE <n> ---\n<text>\n`` per page.
_PAGE_MARKER_RE = re.compile(r"--- PAGE (\d+) ---")

# Contract statuses; anything else from the LLM becomes "inconclusive".
_VALID_STATUSES = frozenset(
    {"verified", "failed", "inconclusive", "not_runnable"}
)


# ---------------------------------------------------------------------------
# Page-chunk retrieval
# ---------------------------------------------------------------------------


def _split_page_chunks(raw_text: str) -> List[Tuple[Optional[int], str]]:
    """Split parser output into ``(page_number, chunk)`` pairs.

    The marker itself stays at the start of its chunk so every chunk can be
    matched and quoted on its own. Text before the first marker (if any) is
    kept as an unnumbered preamble chunk. A raw text without markers becomes a
    single ``(None, raw_text)`` chunk.
    """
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
        chunks.append((int(match.group(1)), raw_text[match.start():end]))
    return chunks


def _select_page_chunks(
    chunks: List[Tuple[Optional[int], str]],
    claim: Claim,
) -> List[str]:
    """Deterministically pick the chunks relevant to ``claim``.

    Order of preference:
    1. chunks whose page number equals ``claim.page``;
    2. chunks containing ``claim.section`` (case-insensitive);
    3. if neither matched (unknown page/section, or the claim carries no
       location), every chunk in page order -- still bounded by the budget.
    """
    wanted_pages = {claim.page} if claim.page is not None else set()
    section = (claim.section or "").strip().casefold()

    selected: List[str] = []
    seen: set = set()

    def add(index: int) -> None:
        if index not in seen:
            seen.add(index)
            selected.append(chunks[index][1])

    for index, (page_number, _text) in enumerate(chunks):
        if page_number in wanted_pages:
            add(index)

    if section:
        for index, (_page_number, text) in enumerate(chunks):
            if section in text.casefold():
                add(index)

    if not selected:
        return [text for _page_number, text in chunks]
    return selected


def _build_evidence_context(paper: Paper, claim: Claim) -> Tuple[str, bool]:
    """Build the evidence context for ``claim``.

    Returns ``(context, truncated)``:

    * ``context`` is never longer than ``EVIDENCE_CONTEXT_MAX_CHARS``;
    * ``truncated`` is True when the assembled context had to be cut to fit
      that budget. The caller MUST surface the cut as a reporting gap --
      truncation is never silent.
    """
    chunks = _split_page_chunks(paper.raw_text or "")
    parts = _select_page_chunks(chunks, claim)
    assembled = "\n".join(parts)

    if len(assembled) <= EVIDENCE_CONTEXT_MAX_CHARS:
        return assembled, False
    return assembled[:EVIDENCE_CONTEXT_MAX_CHARS], True


# ---------------------------------------------------------------------------
# Claim-location citations (never invented)
# ---------------------------------------------------------------------------


def _claim_location_citation(paper: Paper, claim: Claim) -> str:
    """Citation built from the claim's OWN recorded location, or ``""``.

    Uses ``make_paper_citation`` with the claim's page/section/figure/table.
    No location (or a location the contract grammar cannot express) -> ``""``:
    an empty citation is honest, a made-up page is not.
    """
    if claim.page is None:
        return ""
    try:
        return make_paper_citation(
            paper.paper_id,
            claim.page,
            claim.section,
            claim.figure,
            claim.table,
        )
    except ValueError:
        return ""


def _trace_citation(paper: Paper, claim: Claim) -> str:
    """``claim.trace_citation(paper.paper_id)`` guarded against ValueError."""
    try:
        return claim.trace_citation(paper.paper_id)
    except ValueError:
        return ""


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

    for claim in claims:
        # Build evidence context (may be cut to budget -> gap, never silent)
        evidence_context, truncated = _build_evidence_context(paper, claim)

        prompt = (
            PROMPT_VERDICT.replace("{{claim_text}}", claim.text)
            .replace("{{page}}", str(claim.page) if claim.page else "desconocido")
            .replace("{{section}}", claim.section if claim.section else "desconocida")
            .replace("{{evidence_text}}", evidence_context)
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
            parsed = json.loads(response_text.strip())
            if not isinstance(parsed, dict):
                raise ValueError("la respuesta del LLM no es un objeto JSON")
            verdict_data = parsed
        except Exception as e:
            # If LLM fails, mark as inconclusive (never invent a citation).
            llm_error = str(e)

        # --- Citation: keep only what satisfies the contract grammar ---
        raw_citation = verdict_data.get("citation")
        if isinstance(raw_citation, str) and validate_citation_format(raw_citation):
            citation_str = raw_citation
        else:
            if llm_error is not None:
                citation_str = _claim_location_citation(paper, claim)
                short_error = llm_error[:200]
                description = (
                    "No se pudo obtener un veredicto del LLM ("
                    + short_error
                    + "); la cita sale de la ubicación registrada del claim, vacía si no tiene."
                )
            else:
                # Do NOT invent a citation for a rejected one.
                citation_str = _trace_citation(paper, claim)
                if isinstance(raw_citation, str) and raw_citation:
                    shown = raw_citation[:200]
                else:
                    shown = "(el LLM no devolvió cita)"
                description = (
                    "Cita del LLM rechazada por validate_citation_format: "
                    + shown
                    + "; se usa la ubicación registrada del claim, vacía si no tiene."
                )
            reporting_gaps.append(
                ReportingGap(kind=GapKind.MISSING_EVIDENCE, description=description[:500])
            )

        # --- Context truncation: cut context -> gap, never silent ---
        if truncated:
            reporting_gaps.append(
                ReportingGap(
                    kind=GapKind.TRUNCATED_TEXT,
                    description=(
                        "La evidencia textual se recortó a "
                        + str(EVIDENCE_CONTEXT_MAX_CHARS)
                        + " caracteres para armar el contexto del claim "
                        + claim.claim_id
                        + "."
                    ),
                )
            )

        # --- Status / confidence / free text ---
        status = verdict_data.get("status", "inconclusive")
        if status not in _VALID_STATUSES:
            status = "inconclusive"

        try:
            confidence = float(verdict_data.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0

        if llm_error is not None:
            evidence_text = "Error al obtener veredicto del LLM: " + llm_error
        else:
            evidence_text = verdict_data.get("evidence", "")
            if not isinstance(evidence_text, str):
                evidence_text = str(evidence_text)

        notes = verdict_data.get("notes", "")
        if not isinstance(notes, str):
            notes = str(notes)

        verdict = Verdict(
            status=status,
            confidence=confidence,
            evidence=Evidence(
                source=citation_str,
                text=evidence_text,
                location="",
            ),
            citation=citation_str,
            notes=notes,
            claim_id=claim.claim_id,
            channel="textual",
            reporting_gaps=reporting_gaps,
        )
        verdicts.append(verdict)

    return verdicts
