"""Write the collection-wide summary: Markdown + JSON aggregation of all paper dossiers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from reviewer_ai.core.models import CollectionSummary, Paper, Verdict
from reviewer_ai.core.citations import make_paper_citation


def write_collection_summary(papers: List[Paper], output_dir: Path) -> Dict[str, Path]:
    """Write the global collection summary as Markdown and JSON.

    Args:
        papers: List of Paper objects that have been fully reviewed.
        output_dir: Directory where to write the summary files.

    Returns:
        Dict with paths to the written files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    md_path = output_dir / "collection_summary.md"
    json_path = output_dir / "collection_summary.json"

    # --- Aggregate statistics ---
    total_papers = len(papers)
    all_claims: List[Any] = []
    all_verdicts: List[Verdict] = []

    for p in papers:
        all_claims.extend(p.claims)
        all_verdicts.extend(p.verdicts)

    total_claims = len(all_claims)
    verified = sum(1 for v in all_verdicts if v.status == "verified")
    failed = sum(1 for v in all_verdicts if v.status == "failed")
    inconclusive = sum(1 for v in all_verdicts if v.status == "inconclusive")
    not_runnable = sum(1 for v in all_verdicts if v.status == "not_runnable")

    # By paper breakdown
    by_paper: Dict[str, Dict[str, int]] = {}
    for p in papers:
        p_verified = sum(1 for v in p.verdicts if v.status == "verified")
        p_failed = sum(1 for v in p.verdicts if v.status == "failed")
        p_not_runnable = sum(1 for v in p.verdicts if v.status == "not_runnable")
        p_inconclusive = sum(1 for v in p.verdicts if v.status == "inconclusive")
        by_paper[p.paper_id] = {
            "total": len(p.verdicts),
            "verified": p_verified,
            "failed": p_failed,
            "inconclusive": p_inconclusive,
            "not_runnable": p_not_runnable,
        }

    # Common failures (status reasons from not_runnable verdicts)
    common_failures: List[str] = []
    for v in all_verdicts:
        if v.status == "not_runnable" and v.notes:
            common_failures.append(v.notes)
        if v.status == "failed" and v.evidence.text:
            common_failures.append(v.evidence.text[:100])

    # Execution stats from code verification
    execution_stats: Dict[str, Any] = {
        "total_code_files": sum(len(p.code_files) for p in papers),
        "executed": sum(1 for v in all_verdicts if v.status == "verified"),
        "failed": sum(1 for v in all_verdicts if v.status == "failed"),
        "not_runnable": sum(1 for v in all_verdicts if v.status == "not_runnable"),
    }

    summary = CollectionSummary(
        total_papers=total_papers,
        total_claims=total_claims,
        verified=verified,
        failed=failed,
        inconclusive=inconclusive,
        not_runnable=not_runnable,
        by_paper=by_paper,
        common_failures=list(set(common_failures)),
        execution_stats=execution_stats,
    )

    # --- Build Markdown content ---
    md_lines: list[str] = []

    md_lines.append("# Resumen global de la colección de papers")
    md_lines.append("")
    md_lines.append(f"**Total de papers revisados:** {total_papers}")
    md_lines.append(f"**Total de afirmaciones (claims):** {total_claims}")
    md_lines.append("")

    # Metrics table
    md_lines.append("## Métricas generales")
    md_lines.append("")
    md_lines.append(f"- **Verificadas:** {verified} ({verified/total_claims*100:.1f}%%)" if total_claims > 0 else "- **Verificadas:** 0 (0.0%)")
    md_lines.append(f"- **Fallidas:** {failed} ({failed/total_claims*100:.1f}%%)" if total_claims > 0 else "- **Fallidas:** 0 (0.0%)")
    md_lines.append(f"- **Inconclusivas:** {inconclusive} ({inconclusive/total_claims*100:.1f}%%)" if total_claims > 0 else "- **Inconclusivas:** 0 (0.0%)")
    md_lines.append(f"- **No ejecutables:** {not_runnable} ({not_runnable/total_claims*100:.1f}%%)" if total_claims > 0 else "- **No ejecutables:** 0 (0.0%)")
    md_lines.append("")

    # By paper breakdown
    md_lines.append("## Desglose por paper")
    md_lines.append("")
    for pid, stats in by_paper.items():
        md_lines.append(f"- **{pid}:** {stats['verified']} verified, {stats['failed']} failed, "
                        f"{stats['not_runnable']} not_runnable, {stats['inconclusive']} inconclusive "
                        f"({stats['total']} claims)")
    md_lines.append("")

    # Common failures
    md_lines.append("## Fallos y problemas comunes")
    md_lines.append("")
    if common_failures:
        for f in list(set(common_failures))[:10]:  # top 10 unique
            md_lines.append(f"- {f}")
    else:
        md_lines.append("Ningún fallo común identificado.")
    md_lines.append("")

    # Code execution stats
    md_lines.append("## Ejecución de código y datos")
    md_lines.append("")
    md_lines.append(f"- **Archivos de código ejecutados:** {execution_stats['total_code_files']}")
    md_lines.append(f"- **Ejecutados exitosamente:** {execution_stats['executed']}")
    md_lines.append(f"- **Fallaron:** {execution_stats['failed']}")
    md_lines.append(f"- **No fueron ejecutables:** {execution_stats['not_runnable']}")
    md_lines.append("")

    # Global assessment
    md_lines.append("## Evaluación global")
    md_lines.append("")
    if verified == total_claims and total_claims > 0:
        md_lines.append("Todas las afirmaciones de todos los papers están verificadas.")
    elif verified == 0 and total_claims > 0:
        md_lines.append("Ninguna afirmación fue verificada. Revisar las causas (faltante de datos, código no ejecutable, evidencia insuficiente).")
    else:
        md_lines.append(f"Hallazgos mixtos: {verified} de {total_claims} afirmaciones verificadas.")
    md_lines.append("")

    # Footer
    md_lines.append("---")
    md_lines.append("*Generado automáticamente por el sistema AI Reviewer AI.*")
    md_lines.append(f"*Fecha: {__import__('datetime').datetime.now().isoformat()}*")

    # Write Markdown
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # --- Build JSON data ---
    json_data = summary.to_dict()
    # Add per-paper verdict summaries
    papers_summary = []
    for p in papers:
        p_verified = sum(1 for v in p.verdicts if v.status == "verified")
        p_failed = sum(1 for v in p.verdicts if v.status == "failed")
        p_not_runnable = sum(1 for v in p.verdicts if v.status == "not_runnable")
        p_inconclusive = sum(1 for v in p.verdicts if v.status == "inconclusive")
        papers_summary.append({
            "paper_id": p.paper_id,
            "total_claims": len(p.claims),
            "total_verdicts": len(p.verdicts),
            "verified": p_verified,
            "failed": p_failed,
            "inconclusive": p_inconclusive,
            "not_runnable": p_not_runnable,
        })
    json_data["by_paper"] = by_paper
    json_data["papers_summary"] = papers_summary
    json_data["common_failures"] = list(set(common_failures))

    json_path.write_text(json.dumps(json_data, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"markdown": md_path, "json": json_path}