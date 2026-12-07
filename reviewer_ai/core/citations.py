from __future__ import annotations

"""Citation generation and validation for the [paper_id | ...] format."""

import re

from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Citation format: [paper_id | pág. X, sección Y, Figura/Tabla Z]
#                or  [paper_id | archivo:línea]
# ---------------------------------------------------------------------------

CITATION_PATTERN = re.compile(
    r"\[([^\]]+)\]\s*\|\s*"  # the [paper_id] part
    r"(?:pág\.\s*(\d+)\s*(?:,\s*sección\s*([^\]]+))?)?"  # optional: pág. X, sección Y
    r"(?:,\s*(?:Figura|Tabla)\s*([^\]]+))?"  # optional: Figura/Tabla Z
    r"(?:\s*:\s*(\d+))?"  # optional: archivo:línea number
    r"\s*\]",
    re.IGNORECASE,
)


def parse_citation(citation_str: str) -> dict:
    """Parse a citation string like '[paper_id | pág. 3, sección Results, Figura 2]'.

    Returns a dict with keys: paper_id, page, section, figure, table, line_number.
    """
    if not citation_str:
        return {"paper_id": "", "page": None, "section": None, "figure": None, "table": None, "line_number": None}

    m = CITATION_PATTERN.match(citation_str.strip())
    if not m:
        # Try simple [paper_id | archivo:línea] format
        simple = re.match(r"\[([^\]]+)\]\s*\|\s*archivo:\s*(\d+)", citation_str.strip(), re.IGNORECASE)
        if simple:
            return {
                "paper_id": simple.group(1).strip(),
                "page": None,
                "section": None,
                "figure": None,
                "table": None,
                "line_number": int(simple.group(2)),
            }
        return {"paper_id": "", "page": None, "section": None, "figure": None, "table": None, "line_number": None}

    return {
        "paper_id": m.group(1).strip(),
        "page": int(m.group(2)) if m.group(2) else None,
        "section": m.group(3).strip() if m.group(3) else None,
        "figure": m.group(4).strip() if m.group(4) else None,
        "table": m.group(5).strip() if m.group(5) else None,
        "line_number": int(m.group(6)) if m.group(6) else None,
    }


def format_citation(paper_id: str, *, page: Optional[int] = None,
                    section: Optional[str] = None,
                    figure: Optional[str] = None,
                    table: Optional[str] = None,
                    line_number: Optional[int] = None) -> str:
    """Build a citation string in the required format."""

    parts: list[str] = [paper_id]

    if page is not None:
        parts.append(f"pág. {page}")
    if section:
        parts.append(f"sección {section}")
    if figure:
        parts.append(f"Figura {figure}")
    if table:
        parts.append(f"Tabla {table}")
    if line_number is not None:
        parts.append(f"archivo:línea {line_number}")

    return f"[{' | '.join(parts)}]"


def validate_citation_format(citation_str: str) -> bool:
    """Return True if the citation matches the expected pattern."""
    return bool(CITATION_PATTERN.match(citation_str.strip()))


# ---------------------------------------------------------------------------
# Convenience: given a Paper ID and a location description, produce a citation
# ---------------------------------------------------------------------------

def make_paper_citation(paper_id: str, page: Optional[int] = None,
                        section: Optional[str] = None,
                        figure: Optional[str] = None,
                        table: Optional[str] = None) -> str:
    """Generate [paper_id | pág. X, sección Y, Figura/Tabla Z]."""
    return format_citation(paper_id, page=page, section=section,
                           figure=figure, table=table)