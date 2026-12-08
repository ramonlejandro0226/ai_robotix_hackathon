"""Orchestrator: recorre la carpeta de papers y ejecuta todas las fases de revisión."""

from __future__ import annotations

import json
import csv
import shutil
import tempfile
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any, Dict, List, Optional

from reviewer_ai.config import settings
from reviewer_ai.ingest.pdf_parser import parse_pdf
from reviewer_ai.ingest.data_parser import parse_data_file
from reviewer_ai.ingest.code_parser import parse_code_file
from reviewer_ai.core.models import Paper, Claim, Verdict, Evidence, CollectionSummary
from reviewer_ai.verification.claim_extractor import build_claims_from_manual, extract_claims
from reviewer_ai.verification.textual_verifier import verify_claims
from reviewer_ai.verification.code_data_verifier import verify_data_against_claims, verify_code_execution
from reviewer_ai.output.dossier_writer import write_dossier
from reviewer_ai.output.summary_writer import write_collection_summary
from reviewer_ai.llm.provider import chat_completion, get_embedding
from reviewer_ai.llm.provider import _safe_error_summary
from ai_reviewer.contracts import GapKind, ReportingGap


def _load_claims_index(path: Path, papers_path: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Load a ``--claims-file`` payload into a ``{paper_id: [entries]}`` index."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    index: Dict[str, List[Dict[str, Any]]] = {}
    if isinstance(payload, list):
        folders = (
            sorted([d for d in papers_path.iterdir() if d.is_dir()])
            if papers_path.is_dir()
            else []
        )
        if len(folders) == 1:
            index[folders[0].name] = payload
    elif isinstance(payload, dict):
        for paper_id, entries in payload.items():
            if isinstance(entries, list):
                index[str(paper_id)] = entries
    return index


def run_full_review(
    *,
    papers_dir: str,
    output_base: Path,
    llm_provider: str,
    llm_model: str,
    embedding_provider: str,
    embedding_model: str,
    sandbox_timeout: int = 30,
    offline: bool = False,
    claims_file: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the complete review pipeline on a directory of papers.

    Returns a dict with aggregated results.

    ``claims_file`` (``--claims-file``) provides manual claims as
    ``{ "<paper_id>": [ {claim...} ] }`` (or a single list for one-paper runs);
    those papers skip LLM claim extraction entirely.
    """
    papers_path = Path(papers_dir).resolve()
    if not papers_path.is_dir():
        raise FileNotFoundError(f"Directorio de papers no encontrado: {papers_dir}")

    claims_index: Dict[str, List[Dict[str, Any]]] = {}
    if claims_file:
        claims_index = _load_claims_index(Path(claims_file), papers_path)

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
    sources_meta: Dict[str, List[dict]] = {}
    if sources_path.is_file():
        with open(sources_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # row keys: file, material_type, source_url, description, sha256
                fname = row.get("file", "")
                if fname:
                    manifest_path = PurePosixPath(fname.replace("\\", "/"))
                    if len(manifest_path.parts) < 2:
                        continue
                    paper_name = manifest_path.parts[0]
                    sources_meta.setdefault(paper_name, []).append({
                        "file": PurePosixPath(*manifest_path.parts[1:]).as_posix(),
                        "material_type": row.get("material_type", ""),
                        "source_url": row.get("source_url", ""),
                        "description": row.get("description", ""),
                        "sha256": row.get("sha256", ""),
                    })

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
            paper.pdf_page_numbers = sorted(pdf_result.page_texts)
            paper.pdf_tables = pdf_result.tables
            paper.pdf_figures = pdf_result.figures
        else:
            print(f"      ⚠️  No se encontró paper.pdf en {folder}")

        # ── Phase 1b: Parse data files, including supplementary tables ──
        data_extensions = {".csv", ".xlsx", ".xls"}
        for data_path in sorted(folder.rglob("*")):
            if not data_path.is_file() or data_path.suffix.lower() not in data_extensions:
                continue
            try:
                parsed = parse_data_file(data_path)
                if parsed.df is not None:
                    paper.data_files.append(data_path)
            except Exception as e:
                print(f"      ⚠️  No se pudo parsear {data_path.name}: {e}")

        # ── Phase 1c: Parse code files (.py, .R, .ipynb) ──
        code_dir = folder  # code can be at the root of the folder
        for cf in sorted(code_dir.rglob("*")):
            if cf.is_file():
                ext = cf.suffix.lower()  # lowercased, so compare lowercased
                if ext in {".py", ".r", ".ipynb"}:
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
            supp_texts: List[str] = []
            for sf in sorted(supp_dir.iterdir()):
                if sf.is_file():
                    paper.supplementary.append(sf)
                    # Parse supplement PDFs into their OWN text field:
                    # supplementary_text is never mixed into raw_text.
                    if sf.suffix.lower() == ".pdf":
                        try:
                            supp_result = parse_pdf(sf)
                            if supp_result.full_text.strip():
                                supp_texts.append(
                                    f"\n--- SUPPLEMENT {sf.name} ---\n"
                                    + supp_result.full_text
                                )
                        except Exception as e:
                            print(f"      ⚠️  No se pudo parsear suplemento {sf.name}: {e}")
            paper.supplementary_text = "\n".join(supp_texts)

        # Attach file-level provenance from sources.csv to its paper.
        if paper_id in sources_meta:
            paper.metadata["source_manifest"] = sources_meta[paper_id]

        # ── Phase 2: Extracción de claims ──
        print(f"   Fase 2: Extrayendo claims...")
        if claims_file and paper_id in claims_index and claims_index[paper_id]:
            # Manual claims provided by the user via --claims-file: skip the
            # LLM extraction channel for this paper.
            manual_gaps: List[ReportingGap] = []
            paper.claims = build_claims_from_manual(
                [entry for entry in claims_index[paper_id] if isinstance(entry, dict)],
                paper,
                gaps=manual_gaps,
            )
            paper.reporting_gaps.extend(manual_gaps)
            paper.claims_source = "manual"
            if not paper.claims:
                paper.reporting_gaps.append(
                    ReportingGap(
                        kind=GapKind.MISSING_EVIDENCE,
                        description=(
                            "No valid claims were provided manually for this "
                            "paper; the claims file was ignored."
                        ),
                    )
                )
        elif offline:
            paper.claims = []
            paper.reporting_gaps.append(
                ReportingGap(
                    kind=GapKind.MISSING_EVIDENCE,
                    description=(
                        "Offline mode skipped LLM claim extraction; no claims "
                        "were generated or verified."
                    ),
                )
            )
        else:
            try:
                extraction_gaps: List[ReportingGap] = []
                claims = extract_claims(
                    paper, llm_provider, llm_model, gaps=extraction_gaps
                )
                paper.claims = claims
                paper.reporting_gaps.extend(extraction_gaps)
            except Exception as e:
                print(f"   ❌ Error extrayendo claims: {e}")
                paper.reporting_gaps.append(
                    ReportingGap(
                        kind=GapKind.MISSING_EVIDENCE,
                        description=(
                            "Fallo del proveedor LLM durante extracción: "
                            + _safe_error_summary(e)
                        ),
                    )
                )
                # Continue with empty claims

        # ── Phase 3: Verificación textual ──
        print(f"   Fase 3: Verificando claims textualmente...")
        if paper.claims and not offline:
            try:
                verdicts = verify_claims(paper, paper.claims, llm_provider, llm_model)
                # verify_claims emits one verdict per claim, in claim order.
                # Backfill claim_id positionally so the phase-4 consolidation
                # can group textual verdicts with their claim even when the
                # textual verifier did not set claim_id itself.
                for idx, v in enumerate(verdicts):
                    if not v.claim_id and idx < len(paper.claims):
                        v.claim_id = paper.claims[idx].claim_id
                paper.verdicts = verdicts
            except Exception as e:
                print(f"   ❌ Error en verificación textual: {e}")
                paper.reporting_gaps.append(
                    ReportingGap(
                        kind=GapKind.MISSING_EVIDENCE,
                        description=(
                            "Fallo del proveedor LLM durante verificación textual: "
                            + _safe_error_summary(e)
                        ),
                    )
                )
        else:
            paper.verdicts = []
            if offline and paper.claims:
                paper.reporting_gaps.append(
                    ReportingGap(
                        kind=GapKind.MISSING_EVIDENCE,
                        description=(
                            "Offline mode skipped textual verification (LLM); "
                            "the textual channel was not assessed. Only the "
                            "deterministic data channel ran."
                        ),
                    )
                )

        # ── Phase 4: Verificación de datos y código ──
        print(f"   Fase 4: Verificación de datos y código...")
        textual_verdicts: List[Verdict] = list(paper.verdicts)
        data_verdicts: List[Verdict] = []
        code_verdicts: List[Verdict] = []
        try:
            data_verdicts = verify_data_against_claims(paper, paper.claims)
        except Exception as e:
            print(f"   ❌ Error en verificación de datos: {e}")
        try:
            if offline and paper.code_files:
                paper.reporting_gaps.append(
                    ReportingGap(
                        kind=GapKind.UNRUNNABLE_CODE,
                        description=(
                            "Offline mode skipped sandbox execution of code files; "
                            "no code verdicts were generated."
                        ),
                    )
                )
            elif not offline:
                code_verdicts = verify_code_execution(
                    paper, timeout=sandbox_timeout
                )
        except Exception as e:
            print(f"   ❌ Error en verificación de código: {e}")
        # ONE consolidated verdict per claim (artefact verdicts pass through).
        paper.verdicts = _consolidate_verdicts(
            textual_verdicts, data_verdicts, code_verdicts
        )

        papers.append(paper)

    # ── Phase 5: Escribir dossiers individuales ──
    print("📝 Fase 5: Escribiendo dossiers individuales...")
    for paper in papers:
        try:
            write_dossier(paper, dossier_dir)
        except Exception as e:
            raise RuntimeError(
                f"Failed to write validated dossier for {paper.paper_id}: {e}"
            ) from e

    # ── Phase 6: Resumen global de colección ──
    print("📊 Fase 6: Generando resumen de colección...")
    # Written exactly ONCE, here; the CLI only prints these paths.
    written = write_collection_summary(papers, summary_dir)
    summary_paths: Dict[str, Path] = {
        "markdown": Path(written["markdown"]),
        "json": Path(written["json"]),
    }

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
        "summary_paths": summary_paths,
    }


def _consolidate_verdicts(
    textual_verdicts: List[Verdict],
    data_verdicts: List[Verdict],
    code_verdicts: List[Verdict],
) -> List[Verdict]:
    """Consolidate the three verification channels into ONE verdict per claim.

    Deterministic rule, applied in this order:

    * Verdicts are grouped by ``claim_id``.  Verdicts with ``claim_id == ""``
      are artefact verdicts (e.g. one per code file): they pass through
      unchanged and are emitted AFTER the claim verdicts, in input order
      (textual, data, then code channel).
    * The textual verdict is the base for its claim.
    * data verdict ``failed`` -> consolidated status ``failed``.
    * data verdict ``verified`` AND base ``verified`` -> stays ``verified``.
    * any other data status (``inconclusive``, ``not_runnable``, or
      ``verified`` when the base is not ``verified``) -> base status
      unchanged; the data verdict's ``notes`` are appended to the base notes
      prefixed with ``"data check: "`` (the same prefixed notes are appended
      when the data channel overturns the base to ``failed``, so the reason
      survives).
    * If there is no textual verdict for a claim, the data verdict becomes
      the claim's verdict (as-is).
    * ``claim_id`` is kept on every consolidated verdict and
      ``reporting_gaps`` are accumulated from all channels.

    The base (textual) Verdict objects are updated in place.
    """
    bases: Dict[str, Verdict] = {}
    order: List[str] = []
    artefacts: List[Verdict] = []

    for v in textual_verdicts:
        if not v.claim_id:
            artefacts.append(v)
        elif v.claim_id not in bases:
            bases[v.claim_id] = v
            order.append(v.claim_id)
        else:
            bases[v.claim_id].reporting_gaps.extend(v.reporting_gaps)

    for v in list(data_verdicts) + list(code_verdicts):
        if not v.claim_id:
            # Artefact verdicts (contract: code verdicts carry claim_id="").
            artefacts.append(v)
            continue
        base = bases.get(v.claim_id)
        if base is None:
            # No textual verdict for this claim -> the data verdict IS it.
            bases[v.claim_id] = v
            order.append(v.claim_id)
            continue
        if v.status == "failed":
            base.status = "failed"
            base.evidence = v.evidence
            base.citation = v.citation
        elif v.status == "verified" and base.status == "verified":
            pass  # stays verified
        else:
            pass  # inconclusive/other -> base status unchanged
        if v.notes:
            prefix_note = f"data check: {v.notes}"
            base.notes = (
                f"{base.notes} {prefix_note}" if base.notes else prefix_note
            )
        base.reporting_gaps.extend(v.reporting_gaps)

    consolidated: List[Verdict] = [bases[claim_id] for claim_id in order]
    consolidated.extend(artefacts)
    return consolidated