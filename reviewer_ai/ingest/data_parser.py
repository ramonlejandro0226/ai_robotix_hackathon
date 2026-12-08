"""Parser for data files (CSV, XLSX, XLS) accompanying scientific papers."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Optional, Any

import pandas as pd


class DataFileResult:
    """Result of parsing a data file."""

    def __init__(self, filepath: Path):
        self.filepath = filepath
        self.extension = filepath.suffix.lower()
        self.df: Optional[pd.DataFrame] = None
        self.columns: Optional[List[str]] = None
        self.row_count: int = 0
        self.summary: str = ""  # free-form summary of what's in the file
        self.raw_meta: dict = {}
        self.sheets: dict[str, pd.DataFrame] = {}


def parse_data_file(filepath: Path) -> DataFileResult:
    """Parse a CSV or Excel file and return a DataFileResult."""

    result = DataFileResult(filepath)

    if result.extension == ".csv":
        result = _parse_csv(filepath, result)
    elif result.extension in {".xlsx", ".xls"}:
        result = _parse_excel(filepath, result)
    else:
        result.raw_meta["error"] = f"Unsupported extension: {result.extension}"

    return result


def _parse_csv(filepath: Path, result: DataFileResult) -> DataFileResult:
    try:
        df = pd.read_csv(filepath, dtype=str, encoding="utf-8")
        result.df = df
        result.columns = list(df.columns)
        result.row_count = len(df)
        # Simple summary: first few rows preview
        result.summary = df.head(5).to_csv(index=False)
    except Exception as e:
        result.raw_meta["error"] = str(e)
    return result


def _parse_excel(filepath: Path, result: DataFileResult) -> DataFileResult:
    try:
        # Try reading all sheets
        xls = pd.ExcelFile(filepath, engine="openpyxl" if result.extension == ".xlsx" else "xlrd")
        sheet_names = xls.sheet_names
        dfs = {}
        for sheet in sheet_names:
            df = pd.read_excel(filepath, sheet_name=sheet, dtype=str, engine="openpyxl" if result.extension == ".xlsx" else "xlrd")
            dfs[sheet] = df
            result.summary += f"\n--- Sheet: {sheet} ---\n{df.head(3).to_csv(index=False)}\n"

        # Use the first sheet as the main DataFrame
        if dfs:
            result.df = list(dfs.values())[0]
            result.sheets = dfs
            result.columns = list(result.df.columns)
            result.row_count = len(result.df)
        else:
            result.df = pd.DataFrame()
            result.columns = []
            result.row_count = 0
    except Exception as e:
        result.raw_meta["error"] = str(e)
    return result