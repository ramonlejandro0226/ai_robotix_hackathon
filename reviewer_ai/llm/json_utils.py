"""Tolerant JSON parsing for LLM responses.

LLMs do not always answer with a single clean JSON document: they wrap JSON in
code fences, prefix it with prose, emit JSONL (one object per line) or return a
JSON array.  ``parse_llm_json`` never raises: it strips BOM / code fences,
tries a strict ``json.loads`` of the whole text and, failing that, recovers
every JSON object embedded in the text with ``json.JSONDecoder().raw_decode``.

The recovery walk is index-based (no repeated slicing), scans at most
``MAX_LLM_JSON_CHARS`` characters and only accepts JSON objects, ignoring any
other JSON value.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

#: Sane cap on the characters scanned during tolerant recovery. Keeping the
#: window bounded avoids pathological quadratic rescanning of oversized
#: responses while staying far above any realistic single claim/verdict payload.
MAX_LLM_JSON_CHARS = 100_000

# Fenced code block: "```json\n{...}\n```" -> keep the inner content.
_CODE_FENCE_RE = re.compile(r"```[^\n`]*\n(.*?)```", re.DOTALL)


def _strip_code_fences(text: str) -> str:
    """Remove ``` fences (with optional language tag) keeping the content."""
    stripped = _CODE_FENCE_RE.sub(r"\1", text)
    # Stray fence markers without a closing block.
    return stripped.replace("```", "")


def _as_objects(value: Any) -> List[Dict[str, Any]]:
    """Normalise a parsed JSON value into a list of objects."""
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    return []


def _loads(text: str) -> Any:
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return None


def _recover(text: str) -> List[Dict[str, Any]]:
    """Recover every JSON object in ``text`` using ``raw_decode`` scans."""
    decoder = json.JSONDecoder()
    window = text[:MAX_LLM_JSON_CHARS]
    length = len(window)
    found: List[Dict[str, Any]] = []
    index = 0
    while index < length:
        start = window.find("{", index)
        if start == -1:
            break
        try:
            value, end = decoder.raw_decode(window, start)
        except (ValueError, TypeError, RecursionError):
            index = start + 1
            continue
        found.extend(_as_objects(value))
        if isinstance(end, int) and end > start:
            index = end
        else:
            index = start + 1
    return found


def parse_llm_json(text: Any) -> List[Dict[str, Any]]:
    """Best-effort extraction of JSON objects from an LLM response.

    Never raises.  Accepts a single JSON object, a JSON array of objects or
    JSONL (one object per line), with optional code fences and prose around.
    Returns an empty list when no JSON object can be recovered.
    """
    try:
        if text is None:
            return []
        raw = text if isinstance(text, str) else str(text)
        cleaned = _strip_code_fences(raw).lstrip("\ufeff").strip()
        if not cleaned:
            return []
        value = _loads(cleaned)
        objects = _as_objects(value) if value is not None else []
        if objects:
            return objects
        return _recover(cleaned)
    except Exception:
        # Tolerant contract: never let a malformed LLM answer raise.
        return []
