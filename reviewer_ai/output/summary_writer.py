"""Build a contract-validated collection summary."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

from reviewer_ai.core.citations import make_paper_citation
from reviewer_ai.core.models import Paper
from reviewer_ai.output.dossier_writer import _build_dossier
from ai_reviewer.contracts import (
    ClaimVerdict,
    CollectionSummary,
    GapKind,
    ReportingGap,
    VerdictStatus,
)


_DATA_MATERIAL_RE = re.compile(r"data|table|workbook|extract|dataset|processed", re.I)


def _citation_for_paper(
    paper: Paper, verdicts: List[ClaimVerdict] | tuple = ()
) -> str:
    for verdict in verdicts:
        if verdict.evidence:
            return verdict.evidence[0].citation
    for data_path in paper.data_files:
        if data_path.suffix.lower() != ".csv" or not data_path.is_file():
            continue
        try:
            relative = data_path.resolve().relative_to(paper.path.resolve()).as_posix()
            first_data_line = next(
                (
                    (line_number, line)
                    for line_number, line in enumerate(
                        data_path.read_text(
                            encoding="utf-8", errors="replace"
                        ).splitlines(),
                        start=1,
                    )
                    if line.strip()
                ),
                None,
            )
        except (OSError, ValueError):
            continue
        if first_data_line:
            return make_paper_citation(
                paper.paper_id,
                file=relative,
                line_number=first_data_line[0],
            )
    if paper.pdf_page_numbers:
        return make_paper_citation(paper.paper_id, min(paper.pdf_page_numbers))
    return ""


def _conflicting_findings(
    papers: List[Paper], dossiers: List
) -> List[str]:
    grouped: Dict[str, List[Tuple[Paper, ClaimVerdict]]] = {}
    for paper, dossier in zip(papers, dossiers):
        for verdict in dossier.verdicts:
            key = " ".join(verdict.claim.casefold().split())
            grouped.setdefault(key, []).append((paper, verdict))

    conflicts = []
    for findings in grouped.values():
        statuses = {verdict.status for _paper, verdict in findings}
        if not (
            VerdictStatus.VERIFIED in statuses and VerdictStatus.FAILED in statuses
        ):
            continue
        citations = []
        for paper, verdict in findings:
            if verdict.status in {VerdictStatus.VERIFIED, VerdictStatus.FAILED}:
                citations.extend(item.citation for item in verdict.evidence)
        if citations:
            claim = findings[0][1].claim
            unique_citations = list(dict.fromkeys(citations))
            conflicts.append(
                f"Conflicting outcomes for {claim!r}: "
                + " versus ".join(unique_citations)
            )
    return conflicts


def _shared_data(papers: List[Paper]) -> List[str]:
    grouped: Dict[str, List[Tuple[Paper, dict]]] = {}
    for paper in papers:
        for entry in paper.metadata.get("source_manifest", []):
            material = str(entry.get("material_type", ""))
            if not _DATA_MATERIAL_RE.search(material):
                continue
            digest = str(entry.get("sha256", "")).strip().lower()
            name = Path(str(entry.get("file", ""))).name.casefold()
            key = "sha256:" + digest if digest else "name:" + name
            if key not in {"sha256:", "name:"}:
                grouped.setdefault(key, []).append((paper, entry))

    findings = []
    for identity, entries in grouped.items():
        paper_ids = {paper.paper_id for paper, _entry in entries}
        if len(paper_ids) < 2:
            continue
        citations = [
            _citation_for_paper(paper)
            for paper, _entry in entries
            if _citation_for_paper(paper)
        ]
        if not citations:
            continue
        file_names = sorted(
            {str(entry.get("file", "")) for _paper, entry in entries}
        )
        findings.append(
            "Shared data source "
            + ", ".join(file_names)
            + f" ({identity}) appears in papers "
            + ", ".join(sorted(paper_ids))
            + ": "
            + " ".join(dict.fromkeys(citations))
        )
    content_groups: Dict[str, List[Tuple[Paper, Path]]] = {}
    for paper in papers:
        for data_path in paper.data_files:
            if not data_path.is_file():
                continue
            digest = __import__("hashlib").sha256(
                data_path.read_bytes()
            ).hexdigest()
            content_groups.setdefault(digest, []).append((paper, data_path))
    for digest, entries in content_groups.items():
        paper_ids = {paper.paper_id for paper, _path in entries}
        if len(paper_ids) < 2:
            continue
        citations = [
            _citation_for_paper(paper)
            for paper, _path in entries
            if _citation_for_paper(paper)
        ]
        if citations:
            names = sorted({path.name for _paper, path in entries})
            findings.append(
                "Studies share identical table content "
                + ", ".join(names)
                + f" (sha256:{digest}) across "
                + ", ".join(sorted(paper_ids))
                + ": " + " ".join(dict.fromkeys(citations))
            )
    return findings


def _additional_evidence_needed(papers: List[Paper], dossiers) -> List[str]:
    statements = []
    for paper, dossier in zip(papers, dossiers):
        citation = _citation_for_paper(paper, dossier.verdicts)
        for gap in dossier.missing_information:
            if gap.kind is GapKind.MISSING_EVIDENCE:
                continue
            if not citation:
                continue
            statements.append(f"{paper.paper_id}: {gap.description} {citation}")
    return list(dict.fromkeys(statements))


def _cited_gaps(
    papers: List[Paper], dossiers, *, documented: bool
) -> List[ReportingGap]:
    cited = []
    for paper, dossier in zip(papers, dossiers):
        citation = _citation_for_paper(paper, dossier.verdicts)
        gaps = dossier.documented_problems if documented else dossier.missing_information
        for gap in gaps:
            if gap.citation or not citation:
                cited.append(gap)
                continue
            if gap.kind is GapKind.MISSING_EVIDENCE:
                cited.append(gap)
                continue
            cited.append(
                ReportingGap(
                    kind=gap.kind,
                    description=gap.description,
                    citation=citation,
                )
            )
    return cited


def _build_summary(papers: List[Paper]) -> CollectionSummary:
    dossiers = [_build_dossier(paper) for paper in papers]
    all_verdicts = [verdict for dossier in dossiers for verdict in dossier.verdicts]
    statuses = list(VerdictStatus)
    counts = {
        status: sum(verdict.status is status for verdict in all_verdicts)
        for status in statuses
    }
    by_paper = {
        paper.paper_id: {
            status: sum(verdict.status is status for verdict in dossier.verdicts)
            for status in statuses
        }
        for paper, dossier in zip(papers, dossiers)
    }
    total_claims = len(all_verdicts)
    all_gaps = [gap for dossier in dossiers for gap in dossier.reporting_gaps]
    summary = CollectionSummary(
        overview=(
            f"Reviewed {len(papers)} papers and {total_claims} claims. "
            f"Verified: {counts[VerdictStatus.VERIFIED]}; "
            f"contradicted: {counts[VerdictStatus.FAILED]}; "
            f"cannot be assessed: "
            f"{counts[VerdictStatus.CANNOT_BE_ASSESSED] + counts[VerdictStatus.INCONCLUSIVE] + counts[VerdictStatus.NOT_RUNNABLE]}."
        ),
        total_papers=len(papers),
        total_claims=total_claims,
        counts=counts,
        by_paper=by_paper,
        reporting_gaps=all_gaps,
        documented_problems=_cited_gaps(papers, dossiers, documented=True),
        missing_information=_cited_gaps(papers, dossiers, documented=False),
        conflicting_findings=_conflicting_findings(papers, dossiers),
        shared_data=_shared_data(papers),
        additional_evidence_needed=_additional_evidence_needed(papers, dossiers),
    )
    return CollectionSummary.model_validate(summary.model_dump(mode="json"))


def _render_summary(summary: CollectionSummary) -> str:
    total = summary.total_claims
    lines = [
        "# Collection summary",
        "",
        f"**Total de papers revisados:** {summary.total_papers}",
        f"**Total de afirmaciones (claims):** {summary.total_claims}",
        "",
        summary.overview,
        "",
        "## Overall findings",
        "",
    ]
    for status in VerdictStatus:
        rendered = (
            summary.counts.get(status, 0) / total * 100 if total else 0.0
        )
        lines.append(
            f"- **{status.value}:** {summary.counts.get(status, 0)} "
            f"({rendered:.1f}%)"
        )

    lines.extend(["", "## Conflicting findings", ""])
    lines.extend(f"- {item}" for item in summary.conflicting_findings)
    if not summary.conflicting_findings:
        lines.append("- None identified.")
    lines.extend(["", "## Documented reporting problems", ""])
    lines.extend(
        f"- {gap.description}" + (f" {gap.citation}" if gap.citation else "")
        for gap in summary.documented_problems
    )
    if not summary.documented_problems:
        lines.append("- None identified.")
    lines.extend(["", "## Missing information", ""])
    lines.extend(
        f"- {gap.description}" + (f" {gap.citation}" if gap.citation else "")
        for gap in summary.missing_information
    )
    if not summary.missing_information:
        lines.append("- None identified.")
    lines.extend(["", "## Studies sharing data", ""])
    lines.extend(f"- {item}" for item in summary.shared_data)
    if not summary.shared_data:
        lines.append("- None identified.")
    lines.extend(["", "## Additional evidence needed", ""])
    lines.extend(f"- {item}" for item in summary.additional_evidence_needed)
    if not summary.additional_evidence_needed:
        lines.append("- None identified.")
    lines.append("")
    return "\n".join(lines)


def write_collection_summary(
    papers: List[Paper], output_dir: Path
) -> Dict[str, Path]:
    """Validate the collection summary before writing Markdown and JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "collection_summary.md"
    json_path = output_dir / "collection_summary.json"

    summary = _build_summary(papers)
    payload = summary.model_dump(mode="json")
    validated = CollectionSummary.model_validate(payload)
    md_path.write_text(_render_summary(validated), encoding="utf-8")
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"markdown": md_path, "json": json_path}
