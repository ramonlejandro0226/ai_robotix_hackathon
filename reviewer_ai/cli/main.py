"""CLI entry point for the AI Scientific Paper Reviewer."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from reviewer_ai.config import settings
from reviewer_ai.core.pipeline import run_full_review

# Imported for backwards compatibility (callers/tests may patch it), but the
# CLI deliberately does NOT call it: the pipeline writes the collection
# summary exactly once (phase 6) and hands its paths back via
# ``results["summary_paths"]``.
from reviewer_ai.output.summary_writer import write_collection_summary  # noqa: F401


def cli() -> None:
    parser = argparse.ArgumentParser(
        prog="reviewer-ai",
        description="IA Reviewer: revisa colecciones de artículos científicos con LLM y embeddings.",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # review command
    review_parser = subparsers.add_parser("review", help="Revisar una carpeta de papers")
    review_parser.add_argument(
        "papers_dir",
        type=str,
        help="Ruta a la carpeta que contiene las subcarpetas de papers (ej. AI_Robotix_Hackathon_Papers)",
    )
    review_parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Directorio base para outputs (default: ./outputs)",
    )
    review_parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="Timeout en segundos para ejecución de código sandbox (default: 30)",
    )
    review_parser.add_argument(
        "--offline",
        action="store_true",
        help=(
            "Generar dossiers sin llamar a proveedores LLM ni ejecutar scripts "
            "(los claims quedan sin evaluar)"
        ),
    )
    review_parser.add_argument(
        "--no-cache",
        action="store_true",
        help=(
            "Desactivar la caché en disco de respuestas del LLM "
            "(LLM_CACHE=off; por defecto la CLI activa la caché)"
        ),
    )
    review_parser.add_argument(
        "--claims-file",
        type=str,
        default=None,
        help=(
            "Archivo JSON con claims manuales: {\"<paper_id>\": [ {claim} ] } "
            "(o lista para un único paper). Sustituye la extracción por LLM."
        ),
    )

    args = parser.parse_args()

    if args.command == "review":
        _cmd_review(args)
    else:
        parser.print_help()
        sys.exit(1)


def _cmd_review(args: argparse.Namespace) -> None:
    """Execute the review pipeline."""

    # Override settings with CLI args if provided
    papers_dir = args.papers_dir
    # Always a Path: `str / "summary"` would raise TypeError.
    output_base = Path(args.output) if args.output else settings.output_path

    print(f"🔍 Iniciando revisión de papers en: {papers_dir}")
    print(f"📁 Output base: {output_base}")
    if args.offline:
        print("🤖 Modo offline: no se llamarán proveedores LLM")
    else:
        print(f"🤖 LLM Provider: {settings.LLM_PROVIDER} / {settings.LLM_MODEL}")
    # The CLI enables the response cache by default; --no-cache turns it off.
    # Restore the previous value afterwards so the process never leaks state.
    previous_cache = os.environ.get("LLM_CACHE")
    os.environ["LLM_CACHE"] = "off" if getattr(args, "no_cache", False) else "on"
    try:
        results = run_full_review(
            papers_dir=papers_dir,
            output_base=output_base,
            llm_provider=settings.LLM_PROVIDER,
            llm_model=settings.LLM_MODEL,
            embedding_provider=settings.EMBEDDING_PROVIDER,
            embedding_model=settings.EMBEDDING_MODEL,
            sandbox_timeout=args.timeout,
            offline=args.offline,
            claims_file=args.claims_file,
        )
    except Exception as e:
        print(f"❌ Error fatal durante la revisión: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        if previous_cache is None:
            os.environ.pop("LLM_CACHE", None)
        else:
            os.environ["LLM_CACHE"] = previous_cache

    # Print summary
    print("\n" + "=" * 60)
    print("✅ Revisión completada")
    print("=" * 60)
    print(f"Papers procesados: {results['total_papers']}")
    print(f"Claims extraídas: {results['total_claims']}")
    print(f"  - Verificadas: {results['verified']}")
    print(f"  - Fallidas: {results['failed']}")
    print(f"  - Inconclusivas: {results['inconclusive']}")
    print(f"  - No ejecutables: {results['not_runnable']}")

    # The collection summary was already written by the pipeline (phase 6);
    # never write it a second time here -- just report the paths.
    summary_paths = results.get("summary_paths") or {}
    summary_md = summary_paths.get("markdown", "")
    print(f"📄 Dossiers individuales: {results['total_papers']} archivos en {output_base / 'dossiers'}")
    print(f"📊 Resumen de colección escrito en: {summary_md}")

    # Print a couple of examples
    if results["papers"]:
        sample = results["papers"][0]
        print(f"\n📃 Dossier de ejemplo: {sample.paper_id}.md")
        print(f"   - Claims: {len(sample.claims)}")
        print(f"   - Veredictos: {len(sample.verdicts)}")
        v0 = sample.verdicts[0] if sample.verdicts else None
        if v0:
            print(f"   - Primer veredicto: {v0.status} (confianza={v0.confidence:.2f})")


def main() -> None:
    """Entry point for console_scripts."""
    cli()


if __name__ == "__main__":
    main()