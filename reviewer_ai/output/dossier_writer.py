"""Write the dossier for a single paper: Markdown + JSON output."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from reviewer_ai.core.models import Paper, Verdict, Claim, CollectionSummary
from reviewer_ai.core.citations import parse_citation, format_citation, validate_citation_format


def write_dossier(paper: Paper, output_dir: Path) -> Dict[str, Path]:
    """Write the dossier for a single paper as Markdown and JSON.

    Returns a dict with paths to the written files.
    """
    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    md_path = output_dir / f"{paper.paper_id}.md"
    json_path = output_dir / f"{paper.paper_id}.json"

    # --- Build Markdown content ---
    md_lines: list[str] = []

    # Header
    md_lines.append(f"# Dossier de revisión: {paper.paper_id}")
    md_lines.append("")
    md_lines.append(f"**Paper ID:** {paper.paper_id}")
    md_lines.append(f"**Ruta:** {paper.path}")
    md_lines.append("")

    # Paper metadata (from sources.csv if available)
    md_lines.append("## Metadatos del paper")
    md_lines.append(f"- **PDF:** {paper.pdf_path.name}")
    md_lines.append(f"- **Archivos de datos:** {', '.join(p.name for p in paper.data_files)}")
    md_lines.append(f"- **Archivos de código:** {', '.join(p.name for p in paper.code_files)}")
    md_lines.append(f"- **Suplementos:** {', '.join(p.name for p in paper.supplementary)}")
    md_lines.append("")

    # Claims and verdicts
    md_lines.append("## Afirmaciones (claims) y veredictos")
    md_lines.append("")

    if paper.verdicts:
        for v in paper.verdicts:
            status_label = {
                "verified": "✓ VERIFIED",
                "failed": "✗ FAILED",
                # The data channel reports "inconclusive" when nothing could
                # be compared; the presentation layer renders that as
                # "Cannot be assessed".
                "inconclusive": "? Cannot be assessed",
                "not_runnable": "≀ NOT RUNNABLE",
            }.get(v.status, v.status)
            citation = v.citation or "[paper_id | ...]"
            md_lines.append(f"- **{status_label}** — {citation}")
            md_lines.append(f"  - *Evidencia*: {v.evidence.text[:120]}...")
            md_lines.append(f"  - *Confianza*: {v.confidence:.2f}")
            if v.notes:
                md_lines.append(f"  - *Notas*: {v.notes}")
    else:
        md_lines.append("No claims were verified or no verdicts available.")
    md_lines.append("")

    # Data & code verification summary
    md_lines.append("## Verificación de datos y código")
    md_lines.append("")
    verified_count = sum(1 for v in paper.verdicts if v.status == "verified")
    failed_count = sum(1 for v in paper.verdicts if v.status == "failed")
    not_runnable_count = sum(1 for v in paper.verdicts if v.status == "not_runnable")
    # Assigned first: nested same-quote f-strings are Python 3.12+ only.
    inconclusive_count = sum(1 for v in paper.verdicts if v.status == "inconclusive")
    md_lines.append(f"- **Claims verificadas:** {verified_count}")
    md_lines.append(f"- **Claims fallidas:** {failed_count}")
    md_lines.append(f"- **Claims no ejecutables:** {not_runnable_count}")
    md_lines.append(f"- **Inconclusivas:** {inconclusive_count}")
    md_lines.append("")

    # Overall assessment
    md_lines.append("## Evaluación general")
    md_lines.append("")
    if not paper.verdicts:
        md_lines.append("No se pudieron generar veredictos para este paper.")
    elif all(v.status == "verified" for v in paper.verdicts):
        md_lines.append("Todas las afirmaciones principales del paper están respaldadas por la evidencia.")
    elif all(v.status in ("failed", "not_runnable") for v in paper.verdicts):
        md_lines.append("Ninguna afirmación principal pudo ser verificada. Revisar la sección de notas por causa.")
    else:
        md_lines.append("Hallazgos mixtos: algunas afirmaciones están verificadas, otras no.")
    md_lines.append("")

    # Footer / tracing
    md_lines.append("---")
    md_lines.append("*Generado automáticamente por el sistema AI Reviewer AI.*")
    md_lines.append(f"*Fecha: {__import__('datetime').datetime.now().isoformat()}*")

    # Write Markdown
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # --- Build JSON content ---
    verdicts_dict = []
    for v in paper.verdicts:
        verdicts_dict.append({
            "status": v.status,
            "confidence": v.confidence,
            "evidence": {
                "source": v.evidence.source,
                "text": v.evidence.text,
                "location": v.evidence.location,
            },
            "citation": v.citation,
            "notes": v.notes,
        })

    collection_meta = {}
    if paper.metadata:
        collection_meta = paper.metadata

    json_data = {
        "paper_id": paper.paper_id,
        "pdf_path": str(paper.pdf_path),
        "data_files": [str(p) for p in paper.data_files],
        "code_files": [str(p) for p in paper.code_files],
        "supplementary": [str(p) for p in paper.supplementary],
        "total_claims": len(paper.claims),
        "total_verdicts": len(paper.verdicts),
        "verified": verified_count,
        "failed": failed_count,
        "inconclusive": inconclusive_count,
        "not_runnable": not_runnable_count,
        "verdicts": verdicts_dict,
        "metadata": collection_meta,
    }

    json_path.write_text(json.dumps(json_data, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"markdown": md_path, "json": json_path}