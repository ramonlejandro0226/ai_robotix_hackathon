"""Extract main claims (affirmations) from a scientific paper using the LLM."""

from __future__ import annotations

import json
import re
from typing import List, Optional, Tuple
from pydantic import ValidationError

# ``reviewer_ai.core.citations`` (imported via ``reviewer_ai.core.models``)
# puts ``src/`` on ``sys.path`` before ``ai_reviewer.contracts`` resolves.
from reviewer_ai.core.models import Claim, Paper
from ai_reviewer.contracts import ExtractedClaim, GapKind, ReportingGap
from reviewer_ai.llm.provider import chat_completion, PROMPT_EXTRACT_CLAIMS


# Documented budget: total characters of paper text sent to the LLM for one
# extraction call. Whole pages are taken until the budget is exhausted -- a
# page is never cut in half. When the paper does not fit, the claims found so
# far are returned and a TRUNCATED_TEXT reporting gap is available to any
# caller that passes a ``gaps`` list.
CLAIM_EXTRACT_BUDGET_CHARS = 24000

# Page markers emitted by reviewer_ai.ingest.pdf_parser:
# ``\n--- PAGE <n> ---\n<text>\\n`` (same grammar as textual_verifier).
_PAGE_MARKER_RE = re.compile(r"--- PAGE (\d+) ---")


def _split_page_chunks(raw_text: str) -> List[Tuple[Optional[int], str]]:
    """Split parser output into ``(page_number, chunk)`` pairs.

    Kept in sync with ``reviewer_ai.verification.textual_verifier``: the pdf
    parser writes ``--- PAGE <n> ---`` per page and the marker stays at the
    start of its chunk. Text before the first marker becomes an unnumbered
    preamble chunk.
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


def _take_pages_within_budget(raw_text: str) -> Tuple[str, bool]:
    """Return ``(text, truncated)`` with whole pages under the budget.

    Pages are taken in order while ``used + len(page) <=
    CLAIM_EXTRACT_BUDGET_CHARS``. ``truncated`` is True when at least one page
    was left out -- the caller must surface that as a reporting gap.

    Degenerate case: if the very first page alone exceeds the budget, it is
    sent whole rather than sending an empty article (sending nothing would
    silently yield zero claims). The gap still reports the over-budget cut.
    """
    chunks = [text for _page_number, text in _split_page_chunks(raw_text)]
    if not chunks:
        return "", False

    taken: List[str] = []
    used = 0
    truncated = False
    for chunk in chunks:
        if used + len(chunk) <= CLAIM_EXTRACT_BUDGET_CHARS:
            taken.append(chunk)
            used += len(chunk)
        else:
            truncated = True
            break

    if not taken:
        return chunks[0], True
    return "".join(taken), truncated


def extract_claims(
    paper: Paper,
    llm_provider: str,
    llm_model: str,
    gaps: Optional[List] = None,
) -> List[Claim]:
    """Extract claims from a paper by sending its text to the LLM.

    The text sent is assembled from whole page chunks and stays under
    ``CLAIM_EXTRACT_BUDGET_CHARS`` characters.

    When the paper does NOT fit the budget, the claims found so far are
    returned AND the truncation is exposed: if the caller passes
    ``gaps=[]``, a ``ReportingGap(kind=GapKind.TRUNCATED_TEXT)`` is appended
    to it. Callers that pass only ``(paper, provider, model)`` keep the old
    behaviour (``gaps`` is simply not used).

    Duplicate claim texts are merged across chunks: same normalized text ->
    one claim, keeping the first occurrence's metadata.
    """
    paper_text, truncated = _take_pages_within_budget(paper.raw_text or "")

    if truncated and gaps is not None:
        gaps.append(
            ReportingGap(
                kind=GapKind.TRUNCATED_TEXT,
                description=(
                    "El artículo supera el presupuesto de "
                    + str(CLAIM_EXTRACT_BUDGET_CHARS)
                    + " caracteres: solo se enviaron las primeras páginas "
                    "completas al LLM."
                ),
            )
        )

    prompt = PROMPT_EXTRACT_CLAIMS.replace("{{paper_text}}", paper_text)

    # Send to LLM: messages format expects role "system" or "user"
    messages = [
        {"role": "system", "content": "Extrae afirmaciones principales de papers científicos. Responde en formato JSON."},
        {"role": "user", "content": prompt},
    ]

    try:
        response_text = chat_completion(llm_provider, llm_model, messages, temperature=0.0)
    except Exception as e:
        raise RuntimeError(f"LLM call failed during claim extraction: {e}")

    # Parse JSONL output from LLM
    claims: List[Claim] = []
    seen_texts: set = set()
    for line in response_text.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            if gaps is not None:
                gaps.append(
                    ReportingGap(
                        kind=GapKind.MISSING_EVIDENCE,
                        description=(
                            "An LLM claim response line was not valid JSON and "
                            "was discarded."
                        ),
                    )
                )
            continue  # skip malformed lines
        if not isinstance(data, dict):
            continue

        try:
                extracted = ExtractedClaim.model_validate(data)
        except ValidationError:
                text = data.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                if gaps is not None:
                    gaps.append(
                        ReportingGap(
                            kind=GapKind.MISSING_EVIDENCE,
                            description=(
                                "An LLM claim contained invalid structured fields "
                                "and was degraded to an unstructured claim."
                            ),
                        )
                    )
                extracted = ExtractedClaim(
                    claim_id=str(data.get("claim_id") or f"C-{len(claims)+1}"),
                    text=text,
                )

        text = extracted.text
        if not text.strip():
            if gaps is not None:
                gaps.append(
                    ReportingGap(
                        kind=GapKind.MISSING_EVIDENCE,
                        description=(
                            "An LLM claim response without claim text was "
                            "discarded."
                        ),
                    )
                )
            continue

        # Deduplicate by normalized text (whitespace + case); keep the first
        # occurrence's metadata (claim_id, page, section, figure, table).
        normalized = " ".join(text.split()).casefold()
        if normalized in seen_texts:
            continue
        seen_texts.add(normalized)

        claim_id = extracted.claim_id or f"C-{len(claims)+1}"

        claim = Claim(
            claim_id=claim_id,
            text=text,
            page=extracted.page,
            section=extracted.section,
            figure=extracted.figure,
            table=extracted.table,
            reported_value=extracted.reported_value,
            unit=extracted.unit,
            source_location=extracted.source_location,
            data_file=extracted.data_file,
            row=extracted.row,
            column=extracted.column,
            # citation will be filled later during textual verification
        )
        claims.append(claim)

    if not claims and gaps is not None and not gaps:
        gaps.append(
            ReportingGap(
                kind=GapKind.MISSING_EVIDENCE,
                description="The LLM returned no usable claims for this paper.",
            )
        )
    return claims
