"""Copy generated review artefacts into ``examples/`` for documentation.

Usage (from the repository root):

    python examples/scripts/export_examples.py
    python examples/scripts/export_examples.py --source outputs_offline
    python examples/scripts/export_examples.py --dest examples/generated

The script only copies ``dossiers/*.md|.json`` and ``summary/*.md|.json`` from
each source directory; it never copies ``.env``, logs, or the LLM cache.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

SUBDIRS = ("dossiers", "summary")
ALLOWED_SUFFIXES = {".md", ".json"}
DEFAULT_DEST = Path("examples")


def discover_sources() -> list[Path]:
    """Return every top-level ``outputs*`` directory, sorted by name."""
    return sorted(
        (path for path in Path(".").glob("outputs*") if path.is_dir()),
        key=lambda path: path.name,
    )


def export_source(source: Path, dest: Path) -> list[Path]:
    """Copy the review artefacts of one output directory; return copied paths."""
    copied: list[Path] = []
    for subdir in SUBDIRS:
        source_dir = source / subdir
        if not source_dir.is_dir():
            continue
        destination_dir = dest / source.name / subdir
        destination_dir.mkdir(parents=True, exist_ok=True)
        for file_path in sorted(source_dir.iterdir()):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in ALLOWED_SUFFIXES:
                continue
            destination = destination_dir / file_path.name
            shutil.copy2(file_path, destination)
            copied.append(destination)
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export review dossiers and summaries into examples/."
    )
    parser.add_argument(
        "--source",
        action="append",
        default=None,
        help=(
            "Output directory to export (repeatable). "
            "Defaults to every top-level outputs* directory."
        ),
    )
    parser.add_argument(
        "--dest",
        default=str(DEFAULT_DEST),
        help="Destination directory (default: examples).",
    )
    args = parser.parse_args()

    dest = Path(args.dest)
    sources = [Path(item) for item in args.source] if args.source else discover_sources()

    if not sources:
        raise SystemExit("No output directories found; run the review pipeline first.")

    total = 0
    for source in sources:
        if not source.is_dir():
            print(f"Skipping {source}: not a directory")
            continue
        copied = export_source(source, dest)
        total += len(copied)
        print(f"Exported {len(copied)} files from {source} -> {dest / source.name}")

    print(f"Done: {total} files exported into {dest}")


if __name__ == "__main__":
    main()
