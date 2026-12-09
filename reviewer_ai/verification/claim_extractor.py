"""Extract main claims (affirmations) from a scientific paper using the LLM."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from pydantic import ValidationError
import pandas as pd

# ``reviewer_ai.core.citations`` (imported via ``reviewer_ai.core.models``)
# puts ``src/`` on ``sys.path`` before ``ai_reviewer.contracts`` resolves.
from reviewer_ai.core.models import Claim, Paper
from reviewer_ai.core.citations import normalize_table_figure_id
from ai_reviewer.contracts import ExtractedClaim, GapKind, ReportingGap
from reviewer_ai.llm.json_utils import parse_llm_json
from reviewer_ai.llm.provider import chat_completion, PROMPT_EXTRACT_CLAIMS


# Compatibility budget used only when callers provide no on-disk source PDF.
CLAIM_EXTRACT_BUDGET_CHARS = 24000
# Production defaults for page-aligned extraction batches and per-paper claims.
CLAIM_EXTRACT_DEFAULT_BUDGET_CHARS = 12000
CLAIM_EXTRACT_MAX_CLAIMS = 40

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


def _environment_limit(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, str(default))))
    except (TypeError, ValueError):
        return default


def _batch_page_chunks(raw_text: str, budget: int) -> List[str]:
    """Pack whole, priority-ordered pages into bounded extraction requests."""
    pages = [text for _page, text in _split_page_chunks(raw_text)]
    pages.sort(
        key=lambda page: (
            0
            if re.search(r"(?i)\b(?:results?|tables?|figures?|fig\.?)\b", page)
            else 1,
            int(match.group(1)) if (match := _PAGE_MARKER_RE.search(page)) else 0,
        )
    )
    batches: List[str] = []
    current: List[str] = []
    current_chars = 0
    for page in pages:
        if current and current_chars + len(page) > budget:
            batches.append("".join(current))
            current = []
            current_chars = 0
        current.append(page)
        current_chars += len(page)
        if current_chars >= budget:
            batches.append("".join(current))
            current = []
            current_chars = 0
    if current:
        batches.append("".join(current))
    return batches


def _build_data_context(paper: Paper, max_chars: int = 4000) -> str:
    """List real data filenames, headers and first-column labels for extraction."""
    lines: list[str] = []
    for path in sorted(paper.data_files):
        try:
            relative = path.resolve().relative_to(paper.path.resolve()).as_posix()
        except ValueError:
            relative = path.name
        ext = path.suffix.lower()
        if ext == ".csv":
            df = pd.read_csv(path, dtype=str, nrows=20)
            lines.append(
                f"{relative} | columns={list(df.columns)!r} | "
                f"first_column={df.iloc[:, 0].dropna().astype(str).head(10).tolist()!r}"
            )
        elif ext in {".xlsx", ".xls"}:
            try:
                sheets = pd.read_excel(path, sheet_name=None, dtype=str)
                for sheet_name, df in sheets.items():
                    if df.empty:
                        continue
                    lines.append(
                        f"{relative}#{sheet_name} | columns={list(df.columns)!r} | "
                        f"first_column={df.iloc[:, 0].dropna().astype(str).head(10).tolist()!r}"
                    )
            except Exception:
                continue
    context = "\n".join(lines)
    return context[:max_chars]


def _validate_structured_fields(
    claim: Claim,
    paper: Paper,
    gaps: Optional[List[ReportingGap]],
) -> Claim:
    """Null out structured fields that do not exist in the real data inventory."""
    data_file = (claim.data_file or "").replace("\\", "/").strip()
    if data_file:
        matches: list[Path] = []
        for path in paper.data_files:
            try:
                relative = path.resolve().relative_to(paper.path.resolve()).as_posix()
            except ValueError:
                relative = path.name
            if data_file == relative or data_file.endswith("/" + relative) or relative.endswith(data_file):
                matches.append(path)
        if len(matches) != 1:
            claim.data_file = None
            if gaps is not None:
                gaps.append(
                    ReportingGap(
                        kind=GapKind.MISSING_DATA,
                        description="datos no localizables: data_file no existe o es ambiguo.",
                    )
                )

    nested_locations = [
        item
        for item in claim.reported_values
        if item.get("column") is not None or item.get("row") is not None
    ]
    if claim.column or claim.row or nested_locations:
        resolved_path = None
        if claim.data_file:
            for path in paper.data_files:
                try:
                    relative = path.resolve().relative_to(paper.path.resolve()).as_posix()
                except ValueError:
                    relative = path.name
                if relative == claim.data_file or relative.endswith(claim.data_file):
                    resolved_path = path
                    break
        if resolved_path is not None:
            try:
                if resolved_path.suffix.lower() == ".csv":
                    dfs = {"": pd.read_csv(resolved_path, dtype=str)}
                else:
                    dfs = pd.read_excel(resolved_path, sheet_name=None, dtype=str)
            except Exception:
                dfs = {}
            columns: set[str] = set()
            row_values: set[str] = set()
            for df in dfs.values():
                columns.update(str(col) for col in df.columns)
                if len(df.columns):
                    row_values.update(
                        str(value) for value in df.iloc[:, 0].dropna().tolist()
                    )
            if claim.column and claim.column not in columns:
                claim.column = None
                if gaps is not None:
                    gaps.append(
                        ReportingGap(
                            kind=GapKind.MISSING_DATA,
                            description="datos no localizables: la columna indicada no existe.",
                        )
                    )
            if claim.row is not None and str(claim.row) not in row_values:
                claim.row = None
                if gaps is not None:
                    gaps.append(
                        ReportingGap(
                            kind=GapKind.MISSING_DATA,
                            description="datos no localizables: la fila indicada no existe.",
                        )
                    )
            for item in claim.reported_values:
                if item.get("column") is not None and str(item["column"]) not in columns:
                    item["column"] = None
                    if gaps is not None:
                        gaps.append(
                            ReportingGap(
                                kind=GapKind.MISSING_DATA,
                                description=(
                                    "datos no localizables: una columna reportada "
                                    "no existe."
                                ),
                            )
                        )
                if item.get("row") is not None and str(item["row"]) not in row_values:
                    item["row"] = None
                    if gaps is not None:
                        gaps.append(
                            ReportingGap(
                                kind=GapKind.MISSING_DATA,
                                description=(
                                    "datos no localizables: una fila reportada "
                                    "no existe."
                                ),
                            )
                        )
        else:
            for item in claim.reported_values:
                item["row"] = None
                item["column"] = None
    return claim


def extract_claims(
    paper: Paper,
    llm_provider: str,
    llm_model: str,
    gaps: Optional[List] = None,
) -> List[Claim]:
    """Extract claims in page-aligned batches and merge duplicate responses.

    Papers with an on-disk PDF use the configurable 12,000-character default
    and 40-claim cap. Each page is sent whole, Results/Table/Figure pages are
    prioritized, and reaching the cap creates a visible truncation gap.
    """
    has_source_pdf = Path(paper.pdf_path).is_file()
    if has_source_pdf:
        budget = _environment_limit(
            "CLAIM_EXTRACT_BUDGET_CHARS",
            CLAIM_EXTRACT_DEFAULT_BUDGET_CHARS,
        )
        max_claims = _environment_limit(
            "CLAIM_EXTRACT_MAX_CLAIMS", CLAIM_EXTRACT_MAX_CLAIMS
        )
        text_batches = _batch_page_chunks(paper.raw_text or "", budget)
        legacy_truncated = False
    else:
        # Preserve the bounded legacy behavior for callers without a source PDF;
        # production reviews always batch the extracted, on-disk paper.
        paper_text, legacy_truncated = _take_pages_within_budget(
            paper.raw_text or ""
        )
        text_batches = [paper_text] if paper_text else []
        max_claims = CLAIM_EXTRACT_MAX_CLAIMS
        budget = CLAIM_EXTRACT_BUDGET_CHARS

    if legacy_truncated and gaps is not None:
        gaps.append(
            ReportingGap(
                kind=GapKind.TRUNCATED_TEXT,
                description=(
                    "El artículo supera el presupuesto de "
                    + str(budget)
                    + " caracteres: solo se enviaron las primeras páginas "
                    "completas al LLM."
                ),
            )
        )

    data_context = _build_data_context(paper)
    claims: List[Claim] = []
    seen_texts: set = set()
    cap_reached = False
    for batch_index, paper_text in enumerate(text_batches):
        prompt = (
            PROMPT_EXTRACT_CLAIMS
            .replace("{{paper_text}}", paper_text)
            .replace("{{data_context}}", data_context or "No data files found.")
        )
        messages = [
            {"role": "system", "content": "Extrae afirmaciones principales de papers científicos. Responde en formato JSON."},
            {"role": "user", "content": prompt},
        ]
        try:
            response_text = chat_completion(
                llm_provider, llm_model, messages, temperature=0.0
            )
        except Exception as e:
            raise RuntimeError(f"LLM call failed during claim extraction: {e}")

        for data in parse_llm_json(response_text):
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

            normalized = " ".join(text.split()).casefold()
            if normalized in seen_texts:
                continue
            seen_texts.add(normalized)

            if len(claims) >= max_claims:
                cap_reached = True
                break

            claim = Claim(
                claim_id=(
                    extracted.claim_id
                    if not has_source_pdf
                    else f"C-{len(claims) + 1:02d}"
                ),
                text=text,
                page=extracted.page,
                section=extracted.section,
                figure=normalize_table_figure_id(extracted.figure),
                table=normalize_table_figure_id(extracted.table),
                reported_value=extracted.reported_value,
                reported_values=[
                    value.model_dump(exclude_none=True)
                    for value in extracted.reported_values
                ],
                unit=extracted.unit,
                source_location=extracted.source_location,
                data_file=extracted.data_file,
                row=extracted.row,
                column=extracted.column,
            )
            claim = _validate_structured_fields(claim, paper, gaps)
            claims.append(claim)

        if cap_reached or (
            has_source_pdf
            and len(claims) >= max_claims
            and batch_index < len(text_batches) - 1
        ):
            cap_reached = True
            break

    if cap_reached and gaps is not None:
        gaps.append(
            ReportingGap(
                kind=GapKind.TRUNCATED_TEXT,
                description=(
                    "Se alcanzó el límite configurable de "
                    f"{max_claims} claims; el resto del artículo no se evaluó."
                ),
            )
        )

    if not claims and gaps is not None and not gaps:
        gaps.append(
            ReportingGap(
                kind=GapKind.MISSING_EVIDENCE,
                description="The LLM returned no usable claims for this paper.",
            )
        )
    return claims


def build_claims_from_manual(
    entries: List[Dict[str, Any]],
    paper: Paper,
    gaps: Optional[List[ReportingGap]] = None,
) -> List[Claim]:
    """Build claims from a manually provided claims payload.

    Used by the CLI ``--claims-file`` flow: every entry is validated with
    ``ExtractedClaim`` (same fields as LLM extraction). Invalid entries are
    discarded with a reporting gap instead of breaking the run; the rest are
    converted into ``Claim`` objects with the same normalisation rules.
    """
    claims: List[Claim] = []
    seen_texts: set = set()
    for data in entries:
        if not isinstance(data, dict):
            if gaps is not None:
                gaps.append(
                    ReportingGap(
                        kind=GapKind.MISSING_EVIDENCE,
                        description="A claim entry that is not a JSON object was discarded.",
                    )
                )
            continue
        fallback_id = f"C-{len(claims) + 1}"
        try:
            extracted = ExtractedClaim.model_validate(data)
        except ValidationError:
            text = data.get("text")
            if not isinstance(text, str) or not text.strip():
                if gaps is not None:
                    gaps.append(
                        ReportingGap(
                            kind=GapKind.MISSING_EVIDENCE,
                            description="A claim without valid claim text was discarded.",
                        )
                    )
                continue
            if gaps is not None:
                gaps.append(
                    ReportingGap(
                        kind=GapKind.MISSING_EVIDENCE,
                        description=(
                            "A claim contained invalid structured fields "
                            "and was degraded to an unstructured claim."
                        ),
                    )
                )
            extracted = ExtractedClaim(
                claim_id=str(data.get("claim_id") or fallback_id),
                text=text,
            )

        text = extracted.text
        if not text.strip():
            if gaps is not None:
                gaps.append(
                    ReportingGap(
                        kind=GapKind.MISSING_EVIDENCE,
                        description="A claim without claim text was discarded.",
                    )
                )
            continue

        normalized = " ".join(text.split()).casefold()
        if normalized in seen_texts:
            continue
        seen_texts.add(normalized)

        claim_id = extracted.claim_id or fallback_id
        claim = Claim(
            claim_id=claim_id,
            text=text,
            page=extracted.page,
            section=extracted.section,
            figure=normalize_table_figure_id(extracted.figure),
            table=normalize_table_figure_id(extracted.table),
            reported_value=extracted.reported_value,
            reported_values=[
                value.model_dump(exclude_none=True)
                for value in extracted.reported_values
            ],
            unit=extracted.unit,
            source_location=extracted.source_location,
            data_file=extracted.data_file,
            row=extracted.row,
            column=extracted.column,
            citation="",
        )
        claim = _validate_structured_fields(claim, paper, gaps)
        claims.append(claim)
    return claims
