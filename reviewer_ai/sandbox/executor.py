"""Sandboxed execution of code snippets extracted from papers.

Provides a safe subprocess-based sandbox with timeout, working directory
isolation, and stdout/stderr capture.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Any, Optional


def execute_code(
    code: str,
    *,
    timeout: int = 30,
    work_dir: Optional[Path] = None,
    language: str = "python",
) -> Dict[str, Any]:
    """Execute code in an isolated subprocess with a timeout.

    ``timeout`` is a wall-clock limit in seconds (int-friendly).  The child is
    launched with ``subprocess.run(..., timeout=timeout)`` plus
    ``start_new_session=True``: on timeout ``subprocess.run`` kills the child
    (on Windows via ``TerminateProcess``), so a timed-out run cannot leave the
    child running.

    Returns a dict with keys: stdout, stderr, returncode, timed_out, work_dir.
    """
    timeout = int(timeout)
    # Create an isolated temp directory if not provided
    if work_dir is None:
        work_dir = Path(tempfile.mkdtemp(prefix="ai_reviewer_sandbox_"))
    else:
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

    # Prepare the command based on language
    if language == "python":
        # Write the script to a temp file and run it
        script_path = work_dir / "temp_script.py"
        script_path.write_text(code, encoding="utf-8")

        cmd = [os.sys.executable, str(script_path)]
    elif language == "R":
        # Write the R script to a temp file and run it
        script_path = work_dir / "temp_script.R"
        script_path.write_text(code, encoding="utf-8")
        cmd = ["Rscript", str(script_path)]
    else:
        # Unknown language; return error (same keys as every other path)
        return {
            "stdout": "",
            "stderr": f"Unsupported language: {language}",
            "returncode": -1,
            "timed_out": False,
            "work_dir": str(work_dir),
        }

    # Execute with timeout
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(work_dir),
            start_new_session=True,
        )
        return {
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "returncode": proc.returncode,
            "timed_out": False,
            "work_dir": str(work_dir),
        }
    except subprocess.TimeoutExpired:
        # subprocess.run already killed the child before raising.
        return {
            "stdout": "",
            "stderr": f"Execution timed out after {timeout} seconds",
            "returncode": -1,
            "timed_out": True,
            "work_dir": str(work_dir),
        }