"""PDF parser for scientific papers: extract text by page, tables, figures."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pymupdf  # PyMuPDF
import pdfplumber


class PDFParseResult:
    """Result of parsing a PDF paper."""

    def __init__(self):
        self.full_text: str = ""  # concatenated text with page markers
        self.page_texts: Dict[int, str] = {}  # page_num (1-based) -> text
        self.tables: List[Dict] = []  # list of table dicts with page, caption, html
        self.figures: List[Dict] = []  # list of figure dicts with page, caption
        self.raw_meta: dict = {}  # any extra metadata from PDF


def parse_pdf(pdf_path: Path) -> PDFParseResult:
    """Extract text, tables and figures from a scientific paper PDF."""

    result = PDFParseResult()

    # --- Try pdfplumber first (better table extraction) ---
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            fitz_doc = None
            try:
                fitz_doc = pymupdf.open(str(pdf_path))
            except Exception:
                fitz_doc = None
            for i, page in enumerate(pdf.pages):
                page_num = i + 1  # 1-based
                text = page.extract_text(x_tolerance=2, char_tolerance=2) or ""
                if fitz_doc is not None and i < len(fitz_doc):
                    fitz_text = fitz_doc[i].get_text("text") or ""
                    if fitz_text.count(" ") > text.count(" ") and len(fitz_text) >= len(text):
                        text = fitz_text
                result.page_texts[page_num] = text
                result.full_text += f"\n--- PAGE {page_num} ---\n{text}\n"

                # Extract tables
                tables = page.extract_tables()
                if tables:
                    for t_idx, table in enumerate(tables):
                        # table is a list of lists; join rows for caption
                        caption = _derive_table_caption(table, page_num)
                        result.tables.append({
                            "page": page_num,
                            "table_index": t_idx,
                            "data": table,
                            "caption": caption,
                        })

                # Extract figure annotations (legends, captions)
                figs = page.extract_images()
                # pdfplumber also provides .xobject_names etc.; for now we just note image count
                if figs:
                    result.figures.append({
                        "page": page_num,
                        "image_count": len(figs),
                    })
            if fitz_doc is not None:
                fitz_doc.close()

    except Exception:
        # Fallback: pymupdf (fitz) basic text extraction
        try:
            doc = pymupdf.open(str(pdf_path))
            for i, page in enumerate(doc):
                page_num = i + 1
                text = page.get_text("text") or ""
                result.page_texts[page_num] = text
                result.full_text += f"\n--- PAGE {page_num} ---\n{text}\n"
            doc.close()
        except Exception as e:
            result.raw_meta["error"] = str(e)

    return result


def _derive_table_caption(table: List[List[str]], page_num: int) -> str:
    """Try to produce a simple caption from a table extracted as list-of-lists."""
    if not table:
        return f"Table (p. {page_num})"
    # Use first row as header, join with tabs
    header = "\t".join(str(c) for c in table[0] if c)
    return header or f"Table (p. {page_num})"