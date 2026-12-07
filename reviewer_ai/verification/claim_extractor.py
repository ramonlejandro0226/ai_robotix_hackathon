"""Extract main claims (affirmations) from a scientific paper using the LLM."""

from __future__ import annotations

from pathlib import Path
from typing import List

from reviewer_ai.core.models import Claim, Paper
from reviewer_ai.llm.provider import chat_completion, PROMPT_EXTRACT_CLAIMS


def extract_claims(paper: Paper, llm_provider: str, llm_model: str) -> List[Claim]:
    """Extract claims from a paper by sending its text to the LLM.

    Returns a list of Claim objects with basic metadata.
    """
    # Build the prompt with the paper's raw text
    paper_text = paper.raw_text[:8000]  # truncate to avoid token limits

    prompt = PROMPT_EXTRACT_CLAIMS.replace("{{paper_text}}", paper_text)

    # Send to LLM: messages format expects role "system" or "user"
    messages = [
        {"role": "system", "content": "Extrae afirmaciones principales de papers científicos. Responde en formato JSON."},
        {"role": "user", "content": prompt},
    ]

    try:
        response_text = chat_completion(llm_provider, llm_model, messages, temperature=0.0)
    except Exception as e:
        raise RuntimeError(f"LLM call failed during claim extraction: {e}")

    # Parse JSONL output from LLM
    claims: List[Claim] = []
    for line in response_text.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue  # skip malformed lines

        claim_id = data.get("claim_id", f"C-{len(claims)+1}")
        text = data.get("text", "")
        page = data.get("page")
        section = data.get("section")
        figure = data.get("figure")
        table = data.get("table")

        claim = Claim(
            claim_id=claim_id,
            text=text,
            page=page,
            section=section,
            figure=figure,
            table=table,
            # citation will be filled later during textual verification
        )
        claims.append(claim)

    return claims