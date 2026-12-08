"""Tolerant LLM JSON parsing: JSONL, arrays, fences and prose must never crash.

``reviewer_ai.llm.json_utils.parse_llm_json`` is the single recovery entry
point used by the claim extractor and the textual verifier.  It must never
raise and must return a list of JSON objects (ignoring non-object values).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from reviewer_ai.core.models import Claim, Paper
import reviewer_ai.verification.claim_extractor as extractor_module
import reviewer_ai.verification.textual_verifier as textual_module
from reviewer_ai.verification.claim_extractor import extract_claims
from reviewer_ai.verification.textual_verifier import verify_claims
from reviewer_ai.llm.json_utils import parse_llm_json


def _obj(claim_id: str, text: str) -> dict:
    return {
        "claim_id": claim_id,
        "text": text,
        "page": 1,
        "section": "Results",
    }


def test_clean_jsonl_returns_one_object_per_line() -> None:
    response = "\n".join(
        json.dumps(_obj(f"C-0{i}", f"Claim number {i}")) for i in range(1, 4)
    )
    parsed = parse_llm_json(response)
    assert [item["claim_id"] for item in parsed] == ["C-01", "C-02", "C-03"]


def test_code_fence_json_is_stripped() -> None:
    response = "```json\n" + json.dumps(_obj("C-01", "Claim number 1")) + "\n```"
    parsed = parse_llm_json(response)
    assert len(parsed) == 1
    assert parsed[0]["claim_id"] == "C-01"


def test_prose_before_and_after_json_is_tolerated() -> None:
    response = (
        "Sure! Here is the JSON you asked for.\n"
        + json.dumps(_obj("C-01", "Claim number 1"))
        + "\n\nLet me know if you need more."
    )
    parsed = parse_llm_json(response)
    assert len(parsed) == 1
    assert parsed[0]["claim_id"] == "C-01"


def test_json_array_is_flattened_to_objects() -> None:
    response = json.dumps(
        [_obj("C-01", "Claim number 1"), _obj("C-02", "Claim number 2")]
    )
    parsed = parse_llm_json(response)
    assert [item["claim_id"] for item in parsed] == ["C-01", "C-02"]


def test_json_array_inside_code_fence_is_recovered() -> None:
    response = "```json\n" + json.dumps([_obj("C-01", "Claim number 1")]) + "\n```"
    parsed = parse_llm_json(response)
    assert len(parsed) == 1
    assert parsed[0]["claim_id"] == "C-01"


def test_indented_multiline_object_is_recovered() -> None:
    response = json.dumps(_obj("C-01", "Claim number 1"), indent=2)
    parsed = parse_llm_json(response)
    assert len(parsed) == 1
    assert parsed[0]["claim_id"] == "C-01"


def test_two_objects_separated_by_prose() -> None:
    first = json.dumps(_obj("C-01", "First claim"))
    second = json.dumps(_obj("C-02", "Second claim"))
    parsed = parse_llm_json(f"Here you go: {first}\nThanks! {second}")
    assert [item["claim_id"] for item in parsed] == ["C-01", "C-02"]


def test_response_without_json_returns_empty_list_without_raising() -> None:
    assert parse_llm_json("Sorry, I cannot help with that.") == []
    assert parse_llm_json("") == []
    assert parse_llm_json("   \n  ") == []


def test_quotes_inside_json_strings_are_handled() -> None:
    payload = '{"claim_id": "C-01", "text": "The \\"mean\\" value was 5.", "page": 1}'
    parsed = parse_llm_json(f"```json\n{payload}\n```")
    assert len(parsed) == 1
    assert parsed[0]["text"] == 'The "mean" value was 5.'
    assert parsed[0]["claim_id"] == "C-01"


def test_non_object_json_values_are_ignored() -> None:
    assert parse_llm_json("[1, 2, 3]") == []
    assert parse_llm_json('"just a string"') == []


def test_extractor_recovers_claims_from_fenced_json_array() -> None:
    """A fenced JSON array response must yield claims, not zero."""
    paper = Paper(
        paper_id="01_Meigs",
        path=Path("."),
        pdf_path=Path("paper.pdf"),
        raw_text="\n--- PAGE 1 ---\nTexto del artículo.\n",
    )
    response = json.dumps(
        [
            {
                "claim_id": "C-01",
                "text": "HbA1c rose by 15%.",
                "page": 1,
                "section": "Results",
            },
            {
                "claim_id": "C-02",
                "text": "Risk doubled in carriers.",
                "page": 2,
                "section": "Discussion",
            },
        ]
    )
    with patch.object(extractor_module, "chat_completion", return_value=response):
        claims = extract_claims(paper, "openai", "gpt-4o-mini")

    assert [claim.claim_id for claim in claims] == ["C-01", "C-02"]


def test_verifier_takes_first_object_of_array_response() -> None:
    """A fenced JSON array verdict response: first object wins."""
    paper = Paper(
        paper_id="01_Meigs",
        path=Path("."),
        pdf_path=Path("paper.pdf"),
        raw_text="\n--- PAGE 3 ---\nResults: HbA1c rose 15%.\n",
    )
    paper.pdf_page_numbers = [3]
    claim = Claim(
        claim_id="C-01", text="HbA1c rose 15%", page=3, section="Results"
    )
    verdict = json.dumps(
        [
            {
                "status": "verified",
                "confidence": 0.9,
                "evidence": "HbA1c rose 15%.",
                "citation": "[01_Meigs | pág. 3]",
                "notes": "",
            },
            {
                "status": "failed",
                "confidence": 0.8,
                "evidence": "Other",
                "citation": "[01_Meigs | pág. 9]",
                "notes": "",
            },
        ]
    )

    with patch.object(
        textual_module, "chat_completion", return_value=verdict
    ), patch.object(
        textual_module, "get_embedding", lambda _p, _m, _t: [1.0, 0.0]
    ):
        verdicts = verify_claims(paper, [claim], "openai", "gpt-4o-mini")

    assert len(verdicts) == 1
    assert verdicts[0].status == "verified"
    assert verdicts[0].claim_id == "C-01"
