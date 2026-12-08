"""Citation generation and validation for the [paper_id | ...] format.

There is exactly ONE citation grammar in this project: ``CITATION_RE`` from
``ai_reviewer.contracts``. This module is a thin wrapper around it so the
legacy pipeline (``reviewer_ai``) and the new contract layer cannot drift
apart.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Optional

# Make ``src/`` importable when the legacy package runs from the repo root.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SRC = _PROJECT_ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ai_reviewer.contracts import CITATION_RE  # noqa: E402

# Kept for backwards compatibility with anything importing the old name.
CITATION_PATTERN = CITATION_RE


def normalize_table_figure_id(value: object) -> Optional[str]:
    """Reduce an LLM table/figure label to the citation identifier."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"^[\[\(]+|[\]\)\.]+$", "", text).strip()
    match = re.match(
        r"(?i)^(?:supplementary\s+)?(?:table|tabla|figure|figura|fig)\.?\s*(.+)$",
        text,
    )
    if match:
        text = match.group(1).strip()
    text = text.rstrip(".")
    if not re.fullmatch(r"[A-Za-z]?[0-9]+[A-Za-z0-9]*", text):
        return None
    return text.upper()


# ---------------------------------------------------------------------------
# Citation format: [paper_id | pág. X, sección Y, Figura/Tabla Z]
#                or  [paper_id | archivo:línea N]
#                or  [paper_id | data/file.csv:N]
# ---------------------------------------------------------------------------

_PAGE_RE = re.compile(
    r"^pág\. ([1-9][0-9]{0,5})(?:, sección (.+?))?(?:, (Figura|Tabla) (.+))?$"
)
_LINE_RE = re.compile(r"^archivo:línea ([1-9][0-9]{0,5})$")
_FILE_RE = re.compile(r"^(.+):([1-9][0-9]{0,5})$")


def parse_citation(citation_str: str) -> dict:
    """Parse a citation string like '[paper_id | pág. 3, sección Results, Figura 2]'.

    Returns a dict with keys: paper_id, page, section, figure, table,
    line_number, file. Unknown/unparsable citations return empty values.
    """
    empty = {
        "paper_id": "",
        "page": None,
        "section": None,
        "figure": None,
        "table": None,
        "line_number": None,
        "file": None,
    }
    if not citation_str:
        return dict(empty)

    m = CITATION_RE.fullmatch(citation_str)
    if not m:
        return dict(empty)

    paper_id = m.group("paper_id")
    location = m.group("location")

    page_m = _PAGE_RE.match(location)
    if page_m:
        return {
            "paper_id": paper_id,
            "page": int(page_m.group(1)),
            "section": page_m.group(2),
            "figure": page_m.group(4) if page_m.group(3) == "Figura" else None,
            "table": page_m.group(4) if page_m.group(3) == "Tabla" else None,
            "line_number": None,
            "file": None,
        }

    line_m = _LINE_RE.match(location)
    if line_m:
        return {
            "paper_id": paper_id,
            "page": None,
            "section": None,
            "figure": None,
            "table": None,
            "line_number": int(line_m.group(1)),
            "file": None,
        }

    file_m = _FILE_RE.match(location)
    if file_m:
        return {
            "paper_id": paper_id,
            "page": None,
            "section": None,
            "figure": None,
            "table": None,
            "line_number": int(file_m.group(2)),
            "file": file_m.group(1),
        }

    return dict(empty)


def format_citation(
    paper_id: str,
    *,
    page: Optional[int] = None,
    section: Optional[str] = None,
    figure: Optional[str] = None,
    table: Optional[str] = None,
    line_number: Optional[int] = None,
    file: Optional[str] = None,
) -> str:
    """Build a citation string that satisfies ``CITATION_RE`` exactly.

    Two shapes are possible:

    * ``[paper_id | pág. X, sección Y, Figura/Tabla Z]`` (page-based);
    * ``[paper_id | archivo:línea N]`` or ``[paper_id | file:N]`` (line-based).

    Raises ``ValueError`` when the requested combination cannot be expressed
    in the canonical grammar (e.g. a figure without a page).
    """
    if not paper_id or not paper_id.strip():
        raise ValueError("paper_id must not be blank")

    line_based = line_number is not None or file is not None
    if line_based:
        if page is not None or section or figure or table:
            raise ValueError(
                "line-based citations cannot mix page/section/figure/table"
            )
        if line_number is None:
            raise ValueError("line-based citations require line_number")
        if file:
            return f"[{paper_id} | {file}:{line_number}]"
        return f"[{paper_id} | archivo:línea {line_number}]"

    if page is None:
        if section or figure or table:
            raise ValueError("section/figure/table citations require a page")
        raise ValueError("a citation requires either a page or a line_number")

    parts = [f"pág. {page}"]
    if section:
        parts.append(f"sección {section}")
    if figure:
        parts.append(f"Figura {figure}")
    if table:
        parts.append(f"Tabla {table}")

    citation = f"[{paper_id} | {', '.join(parts)}]"
    if not CITATION_RE.fullmatch(citation):
        raise ValueError(f"citation does not satisfy the contract grammar: {citation!r}")
    return citation


def validate_citation_format(citation_str: str) -> bool:
    """Return True iff the citation matches the canonical contract grammar."""
    if not citation_str:
        return False
    return bool(CITATION_RE.fullmatch(citation_str))


# ---------------------------------------------------------------------------
# Convenience: given a Paper ID and a location description, produce a citation
# ---------------------------------------------------------------------------

def make_paper_citation(
    paper_id: str,
    page: Optional[int] = None,
    section: Optional[str] = None,
    figure: Optional[str] = None,
    table: Optional[str] = None,
    *,
    line_number: Optional[int] = None,
    file: Optional[str] = None,
) -> str:
    """Generate ``[paper_id | pág. X, sección Y, Figura/Tabla Z]``."""
    return format_citation(
        paper_id,
        page=page,
        section=section,
        figure=figure,
        table=table,
        line_number=line_number,
        file=file,
    )
