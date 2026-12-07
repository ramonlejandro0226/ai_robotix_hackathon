"""Regenerate the binary PDF fixtures with PyMuPDF.

Run from the repo root:  python3 tests/fixtures/build_pdfs.py
The generated PDFs stay in the repo so the suite runs without a build step.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf

HOSTILE = Path(__file__).resolve().parent / "hostile"

# fixture -> list of pages, each page is a list of lines
PDFS: dict[str, list[list[str]]] = {
    "contradiction/paper.pdf": [
        [
            "Journal of Hostile Fixtures (2024) 1:1-10",
            "",
            "Abstract",
            "We evaluated glycaemic control in a two-arm cohort.",
            "Among participants, HbA1c increased by 15% in the intervention arm.",
            "The control arm changed by 2%.",
        ],
        [
            "Results",
            "",
            "Table 1 reports the change in HbA1c for both arms.",
            "All estimates are expressed as percentage points.",
        ],
    ],
    "ghost_figure/paper.pdf": [
        [
            "Journal of Hostile Fixtures (2024) 2:11-20",
            "",
            "Results",
            "Figure 1 shows the study flow.",
            "Figure 2 shows overall survival by cohort.",
            "The hazard ratio for the primary endpoint was 0.71.",
        ],
    ],
    "text_only_no_code/paper.pdf": [
        [
            "Journal of Hostile Fixtures (2024) 3:21-30",
            "",
            "Methods",
            "We fitted a Cox proportional hazards model adjusted for age and sex.",
            "No analysis script or dataset was deposited with this manuscript.",
            "",
            "Results",
            "The adjusted hazard ratio was 0.71 (95% CI 0.55-0.92).",
        ],
    ],
    "misaligned_table/paper.pdf": [
        [
            "Journal of Hostile Fixtures (2024) 4:31-40",
            "",
            "Results",
            "Table 1 reports the change in HbA1c by arm.",
            "The intervention arm improved relative to control.",
        ],
    ],
}


def build() -> None:
    for relative, pages in PDFS.items():
        target = HOSTILE / relative
        target.parent.mkdir(parents=True, exist_ok=True)

        doc = pymupdf.open()
        for lines in pages:
            page = doc.new_page()
            y = 72.0
            for line in lines:
                if line:
                    page.insert_text((72, y), line, fontsize=11)
                y += 16.0
        doc.save(target)
        doc.close()
        print(f"wrote {target.relative_to(HOSTILE.parent.parent)}")


if __name__ == "__main__":
    build()
