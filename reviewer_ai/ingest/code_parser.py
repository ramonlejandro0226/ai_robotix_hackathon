"""Parser for source code files (.py, .R, .ipynb) accompanying scientific papers.

Also detects non-executable files (e.g. .rda, .Rd) and classifies them
as ``not_runnable`` with an appropriate reason.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

import nbformat


class CodeFileResult:
    """Result of parsing a code file."""

    def __init__(self, filepath: Path):
        self.filepath = filepath
        self.extension = filepath.suffix.lower()
        self.language: str = "python"  # default
        self.content: str = ""
        self.structured: List[Dict] = []  # for notebooks: list of cells with source/metadata
        self.line_count: int = 0
        self.not_runnable_reason: Optional[str] = None  # set if code cannot be executed


def parse_code_file(filepath: Path) -> CodeFileResult:
    """Parse a source code file and return a CodeFileResult."""

    result = CodeFileResult(filepath)

    # --- Non-executable metadata files ---
    # NOTE: ``result.extension`` is lowercased, so every comparison below
    # must use lowercased extensions (".rd", not ".Rd").
    if result.extension in {".rda", ".rd", ".md", ".txt"}:
        result.not_runnable_reason = _classify_not_runnable(filepath)
        return result

    # --- Python scripts ---
    if result.extension == ".py":
        result.language = "python"
        result.content = filepath.read_text(encoding="utf-8", errors="replace")
        result.line_count = len(result.content.splitlines())
        # Try to detect if it's a Jupyter notebook in .py format (unlikely but possible)
        return result

    # --- R scripts ---
    if result.extension == ".r":
        result.language = "R"
        result.content = filepath.read_text(encoding="utf-8", errors="replace")
        result.line_count = len(result.content.splitlines())
        return result

    # --- Jupyter notebooks ---
    if result.extension == ".ipynb":
        result.language = "json-notebook"
        try:
            with filepath.open("r", encoding="utf-8") as f:
                nb = nbformat.read(f, as_version=4)
            cells = []
            for cell in nb.cells:
                if cell.cell_type == "code":
                    source = "".join(cell.source).strip()
                    cells.append({
                        "index": cell.metadata.get("id", cell.metadata.get("id", "")),
                        "source": source,
                        "execution_count": cell.execution_count,
                        "metadata": dict(cell.metadata),
                    })
            result.structured = cells
            result.content = nbformat.writes(nb)
            result.line_count = len(result.content.splitlines())
        except Exception as e:
            result.not_runnable_reason = f"Failed to parse .ipynb: {e}"
        return result

    # --- Unknown extension ---
    result.not_runnable_reason = f"Unsupported code language/extension: {result.extension}"
    return result


def _classify_not_runnable(filepath: Path) -> str:
    """Return a human-readable reason why the file is not runnable."""

    # ``filepath.name`` may keep the original case, so compare lowercased.
    name = filepath.name.lower()
    if name.endswith(".rda"):
        return "Binary R data object; requires R runtime to load (not a script)."
    if name.endswith(".rd"):
        return "R documentation file; not executable code."
    if name.endswith(".md") or name.endswith(".txt"):
        return "Markdown/text file; not executable code."
    return f"File type '{filepath.suffix}' not recognized as executable code."