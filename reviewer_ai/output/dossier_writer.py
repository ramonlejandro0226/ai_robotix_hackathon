"""Build contract-validated Markdown and JSON dossiers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

from reviewer_ai.core.citations import (
    make_paper_citation,
    parse_citation,
    validate_citation_format,
)
from reviewer_ai.core.models import Paper, Verdict
from ai_reviewer.contracts import (
    CITATION_RE,
    ClaimVerdict,
    DataCodeStatus,
    Evidence,
    EvidenceKind,
    GapKind,
    PaperDossier,
    ReportingGap,
    VerdictStatus,
)
from ai_reviewer.validation import (
    audit_paper_sources,
    derive_recommendation,
)
from ai_reviewer.contracts import count_words


def _source_evidence(paper: Paper, verdict: Verdict) -> Evidence | None:
    citation = verdict.citation
    if not citation or not validate_citation_format(citation):
        return None

    from reviewer_ai.verification.textual_verifier import (
        _is_verbatim_quote,
        _source_citations,
    )

    sources = _source_citations(paper)
    source_text = sources.get(citation)
    quote = verdict.evidence.text.strip()
    if not source_text:
        parsed = parse_citation(citation)
        page = parsed.get("page")
        if page is not None:
            for candidate, candidate_text in sources.items():
                candidate_parsed = parse_citation(candidate)
                if (
                    candidate_parsed.get("page") == page
                    and _is_verbatim_quote(quote, candidate_text)
                ):
                    source_text = candidate_text
                    break
    if not source_text or not quote or not _is_verbatim_quote(quote, source_text):
        return None

    parsed = parse_citation(citation)
    source_path = parsed.get("file")
    if parsed.get("figure"):
        kind = EvidenceKind.FIGURE
    elif parsed.get("table"):
        kind = EvidenceKind.TABLE
    elif source_path:
        extension = Path(source_path).suffix.lower()
        kind = (
            EvidenceKind.DATA
            if extension in {".csv", ".xlsx", ".xls"}
            else EvidenceKind.CODE
        )
    else:
        kind = EvidenceKind.TEXT
    return Evidence(
        kind=kind,
        quote=quote[:5000],
        citation=citation,
        source_path=source_path,
    )


def _to_contract_verdict(
    paper: Paper, verdict: Verdict, number: int
) -> ClaimVerdict:
    claim = next(
        (item for item in paper.claims if item.claim_id == verdict.claim_id), None
    )
    if claim is None:
        raise ValueError(
            f"Verdict {verdict.claim_id!r} has no matching extracted claim"
        )
    from reviewer_ai.verification.textual_verifier import _source_citations

    known_sources = _source_citations(paper)
    claim_citation = ""
    if claim.citation in known_sources:
        claim_citation = claim.citation
    if not claim_citation and claim.page is not None:
        try:
            traced = claim.trace_citation(paper.paper_id)
        except ValueError:
            traced = ""
        if traced in known_sources:
            claim_citation = traced
    if not claim_citation and claim.page is not None:
        for section in (claim.section, None):
            try:
                candidate = make_paper_citation(
                    paper.paper_id, claim.page, section=section
                )
            except ValueError:
                continue
            if candidate in known_sources:
                claim_citation = candidate
                break

    status_map = {
        "verified": VerdictStatus.VERIFIED,
        "failed": VerdictStatus.FAILED,
        "inconclusive": VerdictStatus.INCONCLUSIVE,
        "not_runnable": VerdictStatus.NOT_RUNNABLE,
    }
    status = status_map.get(verdict.status, VerdictStatus.CANNOT_BE_ASSESSED)
    gaps = list(verdict.reporting_gaps)
    evidence: List[Evidence] = []

    if status in {VerdictStatus.VERIFIED, VerdictStatus.FAILED}:
        validated_evidence = _source_evidence(paper, verdict)
        if validated_evidence is None:
            status = VerdictStatus.CANNOT_BE_ASSESSED
            gaps.append(
                ReportingGap(
                    kind=GapKind.MISSING_EVIDENCE,
                    description=(
                        "The legacy finding did not contain a verbatim quote "
                        "from its cited source and was downgraded."
                    ),
                )
            )
        else:
            evidence.append(validated_evidence)
            if verdict.channel == "data":
                for match in CITATION_RE.finditer(verdict.notes):
                    data_citation = match.group(0)
                    parsed_citation = parse_citation(data_citation)
                    if not parsed_citation.get("file"):
                        continue
                    source_text = known_sources.get(data_citation)
                    if not source_text:
                        continue
                    quote = next(
                        (line.strip() for line in source_text.splitlines() if line.strip()),
                        "",
                    )
                    if not quote:
                        continue
                    evidence.append(
                        Evidence(
                            kind=EvidenceKind.DATA,
                            quote=quote[:5000],
                            citation=data_citation,
                        )
                    )

    if status in {
        VerdictStatus.CANNOT_BE_ASSESSED,
        VerdictStatus.INCONCLUSIVE,
        VerdictStatus.NOT_RUNNABLE,
    } and not gaps:
        gaps.append(
            ReportingGap(
                kind=GapKind.MISSING_EVIDENCE,
                description="No usable source-backed evidence was available.",
            )
        )

    return ClaimVerdict(
        claim_id=claim.claim_id,
        number=number,
        claim=claim.text,
        claim_citation=claim_citation or None,
        status=status,
        evidence=evidence,
        reporting_gaps=gaps,
        reported_values=claim.reported_values,
        data_file=claim.data_file,
        row=claim.row,
        column=claim.column,
        confidence=(
            verdict.confidence
            if status in {VerdictStatus.VERIFIED, VerdictStatus.FAILED}
            else None
        ),
        notes=verdict.notes,
    )


def _extract_paper_summary(paper: Paper) -> str:
    """Extract a traceable abstract summary; claims are only a fallback."""
    text = paper.raw_text or ""
    abstract_match = re.search(
        r"(?is)\bAbstract\b\s*[:.\n-]*(.{40,5000}?)(?=\n\s*(?:[1-9][0-9]*(?:\.[0-9]+)*\s+)?"
        r"(?:Introduction|Background|Methods|Materials and Methods|Results)\b|$)",
        text,
    )
    if abstract_match:
        abstract = re.sub(r"\s+", " ", abstract_match.group(1)).strip()
        abstract = re.sub(r"^[-—:\s]+", "", abstract)
        words = re.findall(r"[^\W_]+", abstract, re.UNICODE)
        if len(words) > 150:
            abstract = " ".join(abstract.split()[:150]).rstrip(".,;:") + "..."
        page = 1
        marker = re.search(r"--- PAGE (\d+) ---", text)
        if marker:
            try:
                page = int(marker.group(1))
            except ValueError:
                page = 1
        citation = make_paper_citation(paper.paper_id, page=page, section="Abstract")
        summary = f"{abstract} {citation}"
        while count_words(summary) > 150:
            abstract_words = abstract.split()
            if len(abstract_words) <= 1:
                break
            abstract = " ".join(abstract_words[:-1]).rstrip(".,;:")
            summary = f"{abstract} {citation}"
        return summary

    claim_texts = [
        claim.text.strip()
        for claim in paper.claims
        if claim.text and claim.text.strip()
    ]
    if claim_texts:
        summary = re.sub(r"\s+", " ", " ".join(claim_texts[:5])).strip()
        citations = []
        for claim in paper.claims[:5]:
            try:
                traced = claim.trace_citation(paper.paper_id)
            except (TypeError, ValueError):
                traced = ""
            if traced:
                citations.append(traced)
        if citations:
            summary += " " + " ".join(dict.fromkeys(citations))
        while count_words(summary) > 150:
            summary_words = summary.split()
            if len(summary_words) <= 1:
                break
            # Remove prose words only, preserving the final citation.
            citation_count = len(re.findall(r"[^\W_]+", citations[-1], re.UNICODE))
            if len(summary_words) <= citation_count:
                break
            summary = " ".join(summary_words[:-citation_count-1] + summary_words[-citation_count:])
        return summary

    first_text = re.sub(r"\s+", " ", text).strip()
    if first_text:
        page = min(paper.pdf_page_numbers) if paper.pdf_page_numbers else 1
        citation = make_paper_citation(paper.paper_id, page=page)
        summary = f"{first_text} {citation}"
        while count_words(summary) > 150:
            summary_words = summary.split()
            citation_words = len(re.findall(r"[^\W_]+", citation, re.UNICODE))
            if len(summary_words) <= citation_words:
                break
            summary = " ".join(summary_words[:-citation_words-1] + summary_words[-citation_words:])
        return summary
    return "Summary unavailable because no extracted paper text or claims are present."


def _unique_gaps(gaps: List[ReportingGap]) -> List[ReportingGap]:
    unique: dict[tuple, ReportingGap] = {}
    for gap in gaps:
        unique[(gap.kind, gap.description, gap.citation)] = gap
    return list(unique.values())


def _build_dossier(paper: Paper) -> PaperDossier:
    claim_verdicts = [verdict for verdict in paper.verdicts if verdict.claim_id]
    verdicts = [
        _to_contract_verdict(paper, verdict, number)
        for number, verdict in enumerate(claim_verdicts, start=1)
    ]
    audit = audit_paper_sources(paper.path)
    gaps = _unique_gaps(
        [
            *audit.reporting_gaps,
            *paper.reporting_gaps,
            *(gap for verdict in verdicts for gap in verdict.reporting_gaps),
        ]
    )
    problem_kinds = {
        GapKind.UNPARSEABLE_TABLE,
        GapKind.UNRUNNABLE_CODE,
        GapKind.CONTRADICTORY_SOURCES,
        GapKind.TRUNCATED_TEXT,
    }
    documented = [gap for gap in gaps if gap.kind in problem_kinds]
    missing = [gap for gap in gaps if gap.kind not in problem_kinds]
    recommendation, confidence = derive_recommendation(
        verdicts, has_reporting_gaps=bool(gaps)
    )
    evaluated = sum(
        verdict.status in {VerdictStatus.VERIFIED, VerdictStatus.FAILED}
        for verdict in verdicts
    )
    if evaluated == 0:
        confidence = min(confidence, 0.25)

    data_code_verdicts = [
        verdict
        for verdict in paper.verdicts
        if verdict.channel in {"data", "code"}
    ]
    if any(verdict.status == "failed" for verdict in data_code_verdicts):
        data_code_check = DataCodeStatus.FAILED
    elif data_code_verdicts and all(
        verdict.status == "verified" for verdict in data_code_verdicts
    ):
        data_code_check = DataCodeStatus.VERIFIED
    else:
        data_code_check = DataCodeStatus.CANNOT_BE_ASSESSED

    questions: list[str] = []
    for verdict in verdicts:
        if verdict.status is VerdictStatus.FAILED:
            questions.append(
                f"¿Puede aclarar el valor reportado para {verdict.claim_id} "
                "y proporcionar la tabla, cifra o denominador de origen?"
            )
        elif verdict.status is VerdictStatus.CANNOT_BE_ASSESSED:
            correction_gaps = [
                gap for gap in verdict.reporting_gaps
                if gap.kind is GapKind.CONTRADICTORY_SOURCES
            ]
            if correction_gaps:
                questions.append(
                    f"¿Puede confirmar qué versión corregida corresponde a "
                    f"{verdict.claim_id} y proporcionar el dato actualizado?"
                )
                continue
            questions.append(
                f"¿Qué dato, archivo, página o denominador permite evaluar "
                f"{verdict.claim_id}?"
            )
    questions = list(dict.fromkeys(questions))
    summary = _extract_paper_summary(paper)
    return PaperDossier(
        paper_id=paper.paper_id,
        summary=summary,
        verdicts=verdicts,
        reporting_gaps=gaps,
        documented_problems=documented,
        missing_information=missing,
        questions_for_authors=questions,
        recommendation=recommendation,
        recommendation_confidence=confidence,
        data_code_check=data_code_check,
        claims_source=paper.claims_source or "llm",
    )


def _render_dossier(paper: Paper, dossier: PaperDossier) -> str:
    status_labels = {
        VerdictStatus.VERIFIED: "Verified",
        VerdictStatus.FAILED: "Contradicted",
        VerdictStatus.CANNOT_BE_ASSESSED: "Cannot be assessed",
        VerdictStatus.INCONCLUSIVE: "Cannot be assessed",
        VerdictStatus.NOT_RUNNABLE: "Cannot be assessed",
    }
    lines = [
        f"# Dossier de revisión: {paper.paper_id}",
        "",
        f"**Paper ID:** {paper.paper_id}",
        "",
        (
            "**Claims provided manually (not extracted by the system).**"
            if dossier.claims_source == "manual"
            else f"**Claims source:** {dossier.claims_source}"
        ),
        "",
        "## Summary",
        "",
        dossier.summary,
        "",
        "## Main claims and evidence check",
        "",
    ]
    if dossier.verdicts:
        for verdict in dossier.verdicts:
            lines.append(
                f"{verdict.number}. **{verdict.claim_id} — "
                f"{status_labels[verdict.status]}**: {verdict.claim}"
                + (
                    f" {verdict.claim_citation}"
                    if verdict.claim_citation
                    else " (source location unavailable)"
                )
            )
            for item in verdict.evidence:
                lines.append(f"   - Evidence: “{item.quote}” {item.citation}")
            if verdict.notes:
                lines.append(f"   - Notes: {verdict.notes}")
            confidence = (
                f"{verdict.confidence:.2f}"
                if verdict.confidence is not None
                else "n/a"
            )
            lines.append(f"   - Confidence: {confidence}")
            lines.append("")
    else:
        lines.extend(["No claims could be assessed.", ""])

    check_labels = {
        DataCodeStatus.VERIFIED: "Verified",
        DataCodeStatus.FAILED: "Failed",
        DataCodeStatus.CANNOT_BE_ASSESSED: "Cannot be assessed",
    }
    verified_count = sum(verdict.status == "verified" for verdict in paper.verdicts)
    failed_count = sum(verdict.status == "failed" for verdict in paper.verdicts)
    not_runnable_count = sum(
        verdict.status == "not_runnable" for verdict in paper.verdicts
    )
    inconclusive_count = sum(
        verdict.status == "inconclusive" for verdict in paper.verdicts
    )
    lines.extend(
        [
            "## Data and code check",
            "",
            check_labels[dossier.data_code_check],
            f"- **Claims verificadas:** {verified_count}",
            f"- **Claims fallidas:** {failed_count}",
            f"- **Claims no ejecutables:** {not_runnable_count}",
            f"- **Inconclusivas:** {inconclusive_count}",
            "",
            "## Documented reporting problems",
            "",
        ]
    )
    lines.extend(
        f"- {gap.description}" + (f" {gap.citation}" if gap.citation else "")
        for gap in dossier.documented_problems
    )
    if not dossier.documented_problems:
        lines.append("- None identified.")
    lines.extend(["", "## Missing information", ""])
    lines.extend(
        f"- {gap.description}" + (f" {gap.citation}" if gap.citation else "")
        for gap in dossier.missing_information
    )
    if not dossier.missing_information:
        lines.append("- None identified.")
    lines.extend(["", "## Questions for the authors", ""])
    lines.extend(f"- {question}" for question in dossier.questions_for_authors)
    if not dossier.questions_for_authors:
        lines.append("- None.")
    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            f"**{dossier.recommendation.value}** "
            f"(confidence: {dossier.recommendation_confidence:.2f})",
            "",
        ]
    )
    if dossier.recommendation_confidence < 0.5:
        lines.append(
            "Nota: evidencia insuficiente; esta recomendación no debe interpretarse "
            "como una determinación editorial definitiva."
        )
    return "\n".join(lines)


def write_dossier(paper: Paper, output_dir: Path) -> Dict[str, Path]:
    """Validate a hackathon dossier before writing Markdown and JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / f"{paper.paper_id}.md"
    json_path = output_dir / f"{paper.paper_id}.json"

    dossier = _build_dossier(paper)
    payload = dossier.model_dump(mode="json")
    validated = PaperDossier.model_validate(payload)
    md_path.write_text(_render_dossier(paper, validated), encoding="utf-8")
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"markdown": md_path, "json": json_path}
