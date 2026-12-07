"""Orchestrator: recorre la carpeta de papers y ejecuta todas las fases de revisión."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from reviewer_ai.config import settings
from reviewer_ai.ingest.pdf_parser import parse_pdf
from reviewer_ai.ingest.data_parser import parse_data_file
from reviewer_ai.ingest.code_parser import parse_code_file
from reviewer_ai.core.models import Paper, Claim, Verdict, Evidence, CollectionSummary
from reviewer_ai.verification.claim_extractor import extract_claims
from reviewer_ai.verification.textual_verifier import verify_claims
from reviewer_ai.verification.code_data_verifier import verify_data_against_claims, verify_code_execution
from reviewer_ai.output.dossier_writer import write_dossier
from reviewer_ai.output.summary_writer import write_collection_summary
from reviewer_ai.llm.provider import chat_completion, get_embedding


def run_full_review(
    *,
    papers_dir: str,
    output_base: Path,
    llm_provider: str,
    llm_model: str,
    embedding_provider: str,
    embedding_model: str,
    sandbox_timeout: int = 30,
) -> Dict[str, Any]:
    """Run the complete review pipeline on a directory of papers.

    Returns a dict with aggregated results.
    """
    papers_path = Path(papers_dir).resolve()
    if not papers_path.is_dir():
        raise FileNotFoundError(f"Directorio de papers no encontrado: {papers_dir}")

    # Ensure output directories exist
    dossier_dir = output_base / "dossiers"
    summary_dir = output_base / "summary"
    logs_dir = output_base / "logs"
    dossier_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # ── Phase 1: Ingestión ──
    print("📦 Fase 1: Ingestión y parseo de sources...")
    papers: List[Paper] = []

    # Read sources.csv if available for metadata
    sources_path = papers_path / "sources.csv"
    sources_meta: Dict[str, dict] = {}
    if sources_path.is_file():
        import csv
        with open(sources_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # row keys: file, material_type, source_url, description, sha256
                fname = row.get("file", "")
                if fname:
                    sources_meta[fname] = {
                        "source_url": row.get("source_url", ""),
                        "description": row.get("description", ""),
                        "sha256": row.get("sha256", ""),
                    }

    # Iterate over subfolders (each is a paper)
    paper_folders = sorted([d for d in papers_path.iterdir() if d.is_dir()])
    print(f"   Encontradas {len(paper_folders)} carpetas de papers.")

    for folder in paper_folders:
        paper_id = folder.name
        print(f"   Procesando paper: {paper_id}")

        # Create Paper object
        paper = Paper(paper_id=paper_id, path=folder, pdf_path=folder / "paper.pdf")

        # ── Phase 1a: Extract raw text from PDF ──
        pdf_file = folder / "paper.pdf"
        if pdf_file.is_file():
            pdf_result = parse_pdf(pdf_file)
            paper.raw_text = pdf_result.full_text
            # Store table/figure info if needed
        else:
            print(f"      ⚠️  No se encontró paper.pdf en {folder}")

        # ── Phase 1b: Parse data files (CSV, XLSX, XLS) ──
        data_dir = folder / "data"
        if data_dir.is_dir():
            for df in sorted(data_dir.iterdir()):
                if df.is_file():
                    try:
                        parsed = parse_data_file(df)
                        if parsed.df is not None:
                            paper.data_files.append(df)
                    except Exception as e:
                        print(f"      ⚠️  No se pudo parsear {df.name}: {e}")

        # ── Phase 1c: Parse code files (.py, .R, .ipynb) ──
        code_dir = folder  # code can be at the root of the folder
        for cf in sorted(code_dir.rglob("*")):
            if cf.is_file():
                ext = cf.suffix.lower()
                if ext in {".py", ".R", ".ipynb"}:
                    try:
                        parsed = parse_code_file(cf)
                        if not parsed.not_runnable_reason:
                            paper.code_files.append(cf)
                        else:
                            print(f"      ℹ️  {cf.name}: {parsed.not_runnable_reason}")
                    except Exception as e:
                        print(f"      ⚠️  Error parseando {cf.name}: {e}")

        # ── Phase 1d: Supplementary files ──
        supp_dir = folder / "supplements"
        if supp_dir.is_dir():
            for sf in sorted(supp_dir.iterdir()):
                if sf.is_file():
                    paper.supplementary.append(sf)

        # Load sources metadata if available
        # The folder name may match the 'file' column in sources.csv (e.g. "01_Meigs_2008_Type_2_Diabetes")
        if paper_id in sources_meta:
            paper.metadata = sources_meta[paper_id]

        # ── Phase 2: Extracción de claims ──
        print(f"   Fase 2: Extrayendo claims...")
        try:
            claims = extract_claims(paper, llm_provider, llm_model)
            paper.claims = claims
        except Exception as e:
            print(f"   ❌ Error extrayendo claims: {e}")
            # Continue with empty claims

        # ── Phase 3: Verificación textual ──
        print(f"   Fase 3: Verificando claims textualmente...")
        if paper.claims:
            try:
                verdicts = verify_claims(paper, paper.claims, llm_provider, llm_model)
                paper.verdicts = verdicts
            except Exception as e:
                print(f"   ❌ Error en verificación textual: {e}")
        else:
            paper.verdicts = []

        # ── Phase 4: Verificación de datos y código ──
        print(f"   Fase 4: Verificación de datos y código...")
        try:
            data_verdicts = verify_data_against_claims(paper, paper.claims)
            code_verdicts = verify_code_execution(paper)
            paper.verdicts.extend(data_verdicts)
            paper.verdicts.extend(code_verdicts)
        except Exception as e:
            print(f"   ❌ Error en verificación de datos/código: {e}")

        papers.append(paper)

    # ── Phase 5: Escribir dossiers individuales ──
    print("📝 Fase 5: Escribiendo dossiers individuales...")
    for paper in papers:
        try:
            write_dossier(paper, dossier_dir)
        except Exception as e:
            print(f"   ❌ Error escribiendo dossier para {paper.paper_id}: {e}")

    # ── Phase 6: Resumen global de colección ──
    print("📊 Fase 6: Generando resumen de colección...")
    try:
        write_collection_summary(papers, summary_dir)
    except Exception as e:
        print(f"   ❌ Error generando resumen de colección: {e}")

    # ── Aggregate results ──
    total_claims = sum(len(p.claims) for p in papers)
    all_verdicts: List[Verdict] = []
    for p in papers:
        all_verdicts.extend(p.verdicts)

    verified = sum(1 for v in all_verdicts if v.status == "verified")
    failed = sum(1 for v in all_verdicts if v.status == "failed")
    inconclusive = sum(1 for v in all_verdicts if v.status == "inconclusive")
    not_runnable = sum(1 for v in all_verdicts if v.status == "not_runnable")

    # Print per-paper summary
    print("\n--- Resumen por paper ---")
    for p in papers:
        v_counts = {}
        for v in p.verdicts:
            v_counts[v.status] = v_counts.get(v.status, 0) + 1
        print(f"  {p.paper_id}: {v_counts}")

    return {
        "total_papers": len(papers),
        "total_claims": total_claims,
        "verified": verified,
        "failed": failed,
        "inconclusive": inconclusive,
        "not_runnable": not_runnable,
        "papers": papers,
    }